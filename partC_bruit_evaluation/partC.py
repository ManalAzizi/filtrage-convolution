import csv
import os
import time

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity

from utils import img, conv2d, mse, psnr  # conv2d = celle de la personne A

os.makedirs("figures", exist_ok=True)
os.makedirs("resultats", exist_ok=True)
rng = np.random.default_rng(0)  # graine fixe : résultats reproductibles

# --------------------------------------------------------------------------
# Style des figures (palette catégorielle : bleu, orange, aqua ; gris = référence)
# --------------------------------------------------------------------------
BLEU, ORANGE, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#666666"
INK, GRID, BASE = "#191919", "#e7e7e7", "#c2c2c2"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": GRIS,
        "axes.edgecolor": BASE,
        "xtick.color": GRIS,
        "ytick.color": GRIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

MODES = {
    "zero": "constant",
    "replicate": "edge",
    "mirror": "reflect",
    "periodic": "wrap",
}


# Bruits
def bruit_gaussien(I, sigma=20.0):
    """Bruit additif g = f + b, b ~ N(0, sigma^2), puis écrêtage dans [0, 255]."""
    return np.clip(I + rng.normal(0.0, sigma, I.shape), 0, 255).round()


def bruit_poivre_sel(I, p=0.10):
    """Une proportion p de pixels est remplacée par 0 (poivre) ou 255 (sel)."""
    out = I.copy()
    r = rng.random(I.shape)
    out[r < p / 2] = 0
    out[(r >= p / 2) & (r < p)] = 255
    return out


# Noyaux et filtres
def moyenneur(k):
    return np.full((k, k), 1.0 / k**2)


def gauss1d(k, sigma=None):
    """Noyau gaussien 1D normalisé ; sigma = (k-1)/6 par défaut (taille ~ 6 sigma + 1)."""
    if sigma is None:
        sigma = (k - 1) / 6
    x = np.arange(k) - k // 2
    g = np.exp(-(x**2) / (2 * sigma**2))
    return g / g.sum()


def gaussien(k, sigma=None):
    g = gauss1d(k, sigma)
    return np.outer(g, g)  # séparable : h(x,y) = g(x) g(y)


def debruiter(nom, I, k):
    if nom == "Moyenneur":
        return conv2d(I, moyenneur(k), "mirror")
    if nom == "Gaussien":
        return conv2d(I, gaussien(k), "mirror")
    if nom == "Médian":
        return cv2.medianBlur(I.astype(np.uint8), k).astype(np.float64)
    raise ValueError(nom)


def ssim(a, b):
    return structural_similarity(a, b, data_range=255)


# Expériences de débruitage
SIGMA_B, P_SP = 20.0, 0.10
bruits = {
    "Gaussien": bruit_gaussien(img, SIGMA_B),
    "Poivre et sel": bruit_poivre_sel(img, P_SP),
}
tailles = [3, 5, 7, 9, 11, 13, 15]
filtres = ["Moyenneur", "Gaussien", "Médian"]

res = []
for bn, B in bruits.items():
    res.append(
        dict(
            bruit=bn,
            filtre="Image bruitée",
            k=0,
            mse=mse(img, B),
            psnr=psnr(img, B),
            ssim=ssim(img, B),
        )
    )
    for f in filtres:
        for k in tailles:
            D = debruiter(f, B, k)
            res.append(
                dict(
                    bruit=bn,
                    filtre=f,
                    k=k,
                    mse=mse(img, D),
                    psnr=psnr(img, D),
                    ssim=ssim(img, D),
                )
            )
            print(
                f"{bn:14s} {f:10s} k={k:2d}  PSNR={res[-1]['psnr']:.2f}  SSIM={res[-1]['ssim']:.3f}",
                flush=True,
            )


def get(bn, f, k):
    return next(r for r in res if r["bruit"] == bn and r["filtre"] == f and r["k"] == k)


with open("resultats/psnr_ssim.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["bruit", "filtre", "k", "mse", "psnr", "ssim"])
    w.writeheader()
    for r in res:
        w.writerow(
            {
                **r,
                "mse": f"{r['mse']:.2f}",
                "psnr": f"{r['psnr']:.2f}",
                "ssim": f"{r['ssim']:.4f}",
            }
        )

# Tableaux Markdown (faciles à coller dans le rapport)
with open("resultats/tableau_psnr.md", "w", encoding="utf-8") as fh:
    for bn in bruits:
        base = get(bn, "Image bruitée", 0)
        fh.write(
            f"### Bruit {bn.lower()} - PSNR (dB) ; image bruitée seule : "
            f"{base['psnr']:.2f} dB (SSIM {base['ssim']:.3f})\n\n"
        )
        fh.write("| Filtre | " + " | ".join(f"{k}x{k}" for k in tailles) + " |\n")
        fh.write("|---|" + "---|" * len(tailles) + "\n")
        for f in filtres:
            vals = [get(bn, f, k)["psnr"] for k in tailles]
            m = max(vals)
            cells = [f"**{v:.2f}**" if v == m else f"{v:.2f}" for v in vals]
            fh.write(f"| {f} | " + " | ".join(cells) + " |\n")
        fh.write("\n")


# Séparabilité : noyau 2D contre deux noyaux 1D
def conv2d_rect(I, h, pad="mirror"):
    """Comme conv2d mais accepte les noyaux rectangulaires (ex. 1 x k)."""
    h = h[::-1, ::-1]
    kh, kw = h.shape
    ph, pw = kh // 2, kw // 2
    P = np.pad(I, ((ph, ph), (pw, pw)), mode=MODES[pad])
    out = np.zeros_like(I)
    for i in range(I.shape[0]):
        for j in range(I.shape[1]):
            out[i, j] = np.sum(P[i : i + kh, j : j + kw] * h)
    return out


def conv2d_vec(I, h, pad="mirror"):
    """Version vectorisée : une somme d'images décalées par coefficient du noyau.
    Coût ~ (nombre de coefficients) opérations sur l'image entière."""
    h = h[::-1, ::-1]
    kh, kw = h.shape
    ph, pw = kh // 2, kw // 2
    P = np.pad(I, ((ph, ph), (pw, pw)), mode=MODES[pad])
    out = np.zeros_like(I)
    H, W = I.shape
    for a in range(kh):
        for b in range(kw):
            out += h[a, b] * P[a : a + H, b : b + W]
    return out


def chrono(f, n=1):
    best = np.inf
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t0)
    return best


# contrôle : conv2d_rect et conv2d (celle de A) donnent la même chose sur un noyau carré
assert np.allclose(
    conv2d_rect(img, gaussien(5), "mirror"), conv2d(img, gaussien(5), "mirror")
)

tailles_t = [3, 5, 7, 9, 11, 15]
tim = []
for k in tailles_t:
    h2 = moyenneur(k)
    hl = np.full((1, k), 1.0 / k)  # noyau ligne 1 x k
    hc = hl.T  # noyau colonne k x 1
    r2 = conv2d_rect(img, h2)
    r1 = conv2d_rect(conv2d_rect(img, hl), hc)
    t2_loop = chrono(lambda: conv2d_rect(img, h2), n=3)
    t1_loop = chrono(lambda: conv2d_rect(conv2d_rect(img, hl), hc), n=3)
    t2_vec = chrono(lambda: conv2d_vec(img, h2), n=5)
    t1_vec = chrono(lambda: conv2d_vec(conv2d_vec(img, hl), hc), n=5)
    # même vérification avec le noyau gaussien
    g = gauss1d(k)
    ecart_g = np.abs(
        conv2d_vec(img, np.outer(g, g))
        - conv2d_vec(conv2d_vec(img, g[None, :]), g[:, None])
    ).max()
    tim.append(
        dict(
            k=k,
            mult_2d=k * k,
            mult_1d=2 * k,
            theorie=k * k / (2 * k),
            t2_loop=t2_loop,
            t1_loop=t1_loop,
            t2_vec=t2_vec,
            t1_vec=t1_vec,
            ecart_moy=np.abs(r2 - r1).max(),
            ecart_gauss=ecart_g,
        )
    )
    print(
        f"k={k:2d}  boucles 2D={t2_loop:.3f}s 1D+1D={t1_loop:.3f}s | "
        f"vec 2D={t2_vec * 1e3:.2f}ms 1D+1D={t1_vec * 1e3:.2f}ms | "
        f"ecart={tim[-1]['ecart_moy']:.1e}",
        flush=True,
    )

with open("resultats/temps_separabilite.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(
        [
            "k",
            "mult_par_pixel_2D",
            "mult_par_pixel_1D+1D",
            "gain_theorique",
            "t_2D_boucles_s",
            "t_1D+1D_boucles_s",
            "gain_boucles",
            "t_2D_vectorise_ms",
            "t_1D+1D_vectorise_ms",
            "gain_vectorise",
            "ecart_max_moyenneur",
            "ecart_max_gaussien",
        ]
    )
    for t in tim:
        w.writerow(
            [
                t["k"],
                t["mult_2d"],
                t["mult_1d"],
                f"{t['theorie']:.2f}",
                f"{t['t2_loop']:.3f}",
                f"{t['t1_loop']:.3f}",
                f"{t['t2_loop'] / t['t1_loop']:.2f}",
                f"{t['t2_vec'] * 1e3:.2f}",
                f"{t['t1_vec'] * 1e3:.2f}",
                f"{t['t2_vec'] / t['t1_vec']:.2f}",
                f"{t['ecart_moy']:.1e}",
                f"{t['ecart_gauss']:.1e}",
            ]
        )

# Figures
# 5.1 L'image de référence et ses deux versions bruitées
fig, ax = plt.subplots(1, 3, figsize=(10, 3.9))
panneaux = [
    ("Image originale", img),
    (
        f"Bruit gaussien (σ = {SIGMA_B:.0f})\nPSNR = {get('Gaussien', 'Image bruitée', 0)['psnr']:.1f} dB",
        bruits["Gaussien"],
    ),
    (
        f"Poivre et sel ({P_SP:.0%} des pixels)\nPSNR = {get('Poivre et sel', 'Image bruitée', 0)['psnr']:.1f} dB",
        bruits["Poivre et sel"],
    ),
]
for a, (t, im) in zip(ax, panneaux):
    a.imshow(im, cmap="gray", vmin=0, vmax=255)
    a.set_title(t, fontsize=11)
    a.axis("off")
fig.savefig("figures/C_bruits.png")
plt.close(fig)

# 5.2 PSNR en fonction de la taille du noyau
COUL = dict(zip(filtres, [BLEU, ORANGE, AQUA]))


def courbe(bn, fichier):
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    base = get(bn, "Image bruitée", 0)["psnr"]
    for f in filtres:
        ys = [get(bn, f, k)["psnr"] for k in tailles]
        ax.plot(
            tailles,
            ys,
            color=COUL[f],
            lw=2,
            marker="o",
            ms=8,
            mec="white",
            mew=2,
            label=f,
            zorder=3,
        )
        kbest = tailles[int(np.argmax(ys))]
        ax.plot(
            [kbest],
            [max(ys)],
            marker="o",
            ms=13,
            mfc="none",
            mec=COUL[f],
            mew=2,
            zorder=4,
        )
    ax.axhline(base, color=GRIS, ls="--", lw=1.5, zorder=2)
    ax.text(
        tailles[-1] + 0.4,
        base,
        f"image bruitée\n{base:.1f} dB",
        color=GRIS,
        fontsize=9,
        va="center",
    )
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, base - 1.0), hi)
    ax.set_xticks(tailles)
    ax.set_xlim(2.5, 17.2)
    ax.set_xlabel("Taille du noyau (k × k)")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title(
        f"Bruit {bn.lower()} : PSNR après filtrage (cercle = maximum)",
        fontsize=11.5,
        loc="left",
    )
    ax.legend(frameon=False, loc="best", fontsize=10)
    fig.savefig(fichier)
    plt.close(fig)


courbe("Gaussien", "figures/C_psnr_gaussien.png")
courbe("Poivre et sel", "figures/C_psnr_poivre_sel.png")

# 5.3 Comparaison visuelle (chaque filtre à sa meilleure taille) + zoom
ZOOM = (slice(24, 88), slice(60, 124))


def comparaison(bn, fichier):
    B = bruits[bn]
    items = [
        ("Originale", img),
        (f"Bruitée\n{get(bn, 'Image bruitée', 0)['psnr']:.1f} dB", B),
    ]
    for f in filtres:
        kb = max(tailles, key=lambda k: get(bn, f, k)["psnr"])
        items.append(
            (f"{f} {kb}×{kb}\n{get(bn, f, kb)['psnr']:.1f} dB", debruiter(f, B, kb))
        )
    fig, axes = plt.subplots(2, 5, figsize=(14, 6.4))
    for j, (t, im) in enumerate(items):
        axes[0, j].imshow(im, cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(t, fontsize=11)
        axes[1, j].imshow(
            im[ZOOM], cmap="gray", vmin=0, vmax=255, interpolation="nearest"
        )
        for a in axes[:, j]:
            a.axis("off")
    axes[1, 0].text(
        -0.02,
        0.5,
        "zoom",
        transform=axes[1, 0].transAxes,
        rotation=90,
        ha="right",
        va="center",
        color=GRIS,
    )
    fig.suptitle(
        f"Bruit {bn.lower()} : chaque filtre à sa meilleure taille", fontsize=12, y=0.99
    )
    fig.savefig(fichier)
    plt.close(fig)


comparaison("Gaussien", "figures/C_comparaison_gaussien.png")
comparaison("Poivre et sel", "figures/C_comparaison_poivre_sel.png")

# 5.4 Pourquoi le moyenneur étale le bruit impulsionnel : un seul pixel aberrant
P = np.zeros((7, 7))
P[3, 3] = 255
M = conv2d(P, moyenneur(3), "zero")
Med = cv2.medianBlur(P.astype(np.uint8), 3).astype(np.float64)
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.7))
for a, (t, im) in zip(
    ax,
    [
        ("Un pixel aberrant (255)", P),
        (f"Moyenneur 3×3 : 9 pixels à {M[3, 3]:.0f}", M),
        ("Médian 3×3 : pixel éliminé", Med),
    ],
):
    a.imshow(im, cmap="gray", vmin=0, vmax=255)
    for (i, j), v in np.ndenumerate(im):
        a.text(
            j,
            i,
            f"{v:.0f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color="black" if v > 128 else "#bbbbbb",
        )
    a.set_title(t, fontsize=11)
    a.set_xticks([])
    a.set_yticks([])
    a.grid(False)
    for s in a.spines.values():
        s.set_visible(True)
fig.savefig("figures/C_etalement.png")
plt.close(fig)

# 5.5 Séparabilité : gain mesuré contre gain théorique
fig, ax = plt.subplots(figsize=(7.2, 4.3))
ks = [t["k"] for t in tim]
ax.plot(
    ks,
    [t["theorie"] for t in tim],
    color=GRIS,
    ls="--",
    lw=2,
    label="Théorie : k² / 2k",
    zorder=2,
)
ax.plot(
    ks,
    [t["t2_vec"] / t["t1_vec"] for t in tim],
    color=BLEU,
    lw=2,
    marker="o",
    ms=8,
    mec="white",
    mew=2,
    label="Mesuré (NumPy vectorisé)",
    zorder=3,
)
ax.plot(
    ks,
    [t["t2_loop"] / t["t1_loop"] for t in tim],
    color=ORANGE,
    lw=2,
    marker="o",
    ms=8,
    mec="white",
    mew=2,
    label="Mesuré (double boucle, conv2d)",
    zorder=3,
)
ax.set_xticks(ks)
ax.set_xlabel("Taille du noyau (k × k)")
ax.set_ylabel("Gain de temps (2D ÷ 1D+1D)")
ax.set_title(
    "Séparabilité : gain de temps du noyau 2D → deux noyaux 1D",
    fontsize=11.5,
    loc="left",
)
ax.legend(frameon=False, loc="upper left", fontsize=10)
ax.set_ylim(bottom=0)
fig.savefig("figures/C_separabilite.png")
plt.close(fig)

# 6. Résumé
print("\n=== MEILLEURS RÉGLAGES ===")
for bn in bruits:
    for f in filtres:
        kb = max(tailles, key=lambda k: get(bn, f, k)["psnr"])
        print(
            f"{bn:14s} {f:10s} k*={kb:2d}  PSNR={get(bn, f, kb)['psnr']:.2f} dB  "
            f"SSIM={get(bn, f, kb)['ssim']:.3f}"
        )
print("\nFait. Figures dans figures/, tableaux dans resultats/.")
