"""
Partie A - Étape 5 : mesurer objectivement le flou introduit par un lissage.

Deux mesures :
  1. la largeur de montée (10 % -> 90 %) d'une arête verticale idéale ;
  2. la netteté de l'image, mesurée par la variance de son laplacien.
On compare les familles moyenneur et gaussien en fonction de l'étendue du noyau
(son écart-type σ_eff), puis on regarde à σ_eff égal ce qui les distingue.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import img, box_kernel, gaussian_kernel, conv2d_fast, kernel_std, psnr

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

# arête verticale idéale
N = 129
arete = np.full((N, N), 20.0)
arete[:, N // 2:] = 220.0


def largeur_montee(profil):
    """Distance (en pixels) entre les niveaux 10 % et 90 % de la transition."""
    p = (profil - profil.min()) / (profil.max() - profil.min())
    x = np.arange(len(p))
    lo = np.where(p <= 1e-9)[0].max()
    hi = np.where(p >= 1 - 1e-9)[0].min()
    xs, ps = x[lo:hi + 1], p[lo:hi + 1]
    return np.interp(0.9, ps, xs) - np.interp(0.1, ps, xs)


def nettete(a):
    return cv2.Laplacian(a, cv2.CV_64F).var()


familles = {
    "Moyenneur": [box_kernel(n) for n in (3, 5, 7, 9, 11, 15, 21)],
    "Gaussien": [gaussian_kernel(s) for s in (0.5, 1, 1.5, 2, 3, 4, 5)],
}

resultats = {}
print(f"{'Famille':<11s}{'taille':>8s}{'σ_eff':>8s}{'montée 10-90 %':>16s}{'montée/σ_eff':>14s}{'netteté':>12s}")
for nom, noyaux in familles.items():
    sig, mont, net = [], [], []
    for h in noyaux:
        s = kernel_std(h)
        m = largeur_montee(conv2d_fast(arete, h, "replicate")[N // 2])
        n = nettete(conv2d_fast(img, h, "replicate"))
        sig.append(s); mont.append(m); net.append(n)
        print(f"{nom:<11s}{h.shape[0]:>6d}x{h.shape[0]:<2d}{s:>8.2f}{m:>16.2f}{m / s:>14.2f}{n:>12.1f}")
    resultats[nom] = (np.array(sig), np.array(mont), np.array(net))
print(f"\nNetteté de l'image originale : {nettete(img):.1f}")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for nom, (s, m, n) in resultats.items():
    axs[0].plot(s, m, "o-", label=nom)
    axs[1].semilogy(s, n, "o-", label=nom)
axs[0].set_xlabel("σ_eff du noyau (pixels)")
axs[0].set_ylabel("largeur de montée 10-90 % (pixels)")
axs[0].set_title("Flou d'une arête idéale")
axs[1].axhline(nettete(img), color="gray", ls=":", label="image originale")
axs[1].set_xlabel("σ_eff du noyau (pixels)")
axs[1].set_ylabel("variance du laplacien")
axs[1].set_title("Netteté de l'image filtrée")
for ax in axs:
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(OUT / "A05_flou_en_fonction_de_sigma.png", dpi=150)
plt.close(fig)

# --- À σ_eff égal : que change réellement la forme du noyau ? ---
h_box = box_kernel(9)
h_gau = gaussian_kernel(kernel_std(h_box))
a_box = conv2d_fast(img, h_box, "replicate")
a_gau = conv2d_fast(img, h_gau, "replicate")
diff = np.abs(a_box - a_gau)
print(f"\nMoyenneur 9x9 (σ_eff={kernel_std(h_box):.2f}) vs gaussien de même σ : "
      f"PSNR = {psnr(a_box, a_gau):.1f} dB, écart max = {diff.max():.1f} niveaux de gris")

zone = (slice(40, 140), slice(120, 220))
fig, axs = plt.subplots(1, 4, figsize=(15, 4))
for ax, a, t in zip(axs, (img, a_box, a_gau, diff),
                    ("Originale", "Moyenneur 9x9", f"Gaussien σ={kernel_std(h_box):.2f}",
                     "Différence absolue")):
    ax.imshow(a[zone], cmap="gray" if t != "Différence absolue" else "inferno")
    ax.set_title(t)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "A05_meme_sigma_formes_differentes.png", dpi=150)
plt.close(fig)
print("Figures enregistrées dans", OUT)