"""
Partie A - Étape 4 : mesurer réellement l'effet des bords.

Méthode : on dispose d'une image 512x512. On en extrait la partie centrale
256x256. La "vérité" est le filtrage de l'image complète 512x512, découpé au
centre : il n'a aucun effet de bord, puisque les vrais voisins existent.
On compare ensuite chaque mode de bord (zero, replicate, mirror, periodic)
appliqué directement sur la vignette 256x256 à cette vérité.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data
from utils import conv2d_fast, box_kernel, gaussian_kernel

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

complete = data.camera().astype(np.float64)       # 512 x 512
M = 128
vignette = complete[M:-M, M:-M]                   # 256 x 256
N = vignette.shape[0]
MODES = ("zero", "replicate", "mirror", "periodic")

# distance de chaque pixel au bord le plus proche
i = np.arange(N)
d1 = np.minimum(i, N - 1 - i)
dist = np.minimum(d1[:, None], d1[None, :])

filtres = {"Moyenneur 15x15": box_kernel(15), "Gaussien σ=3 (19x19)": gaussian_kernel(3)}

fig, axs = plt.subplots(len(filtres), len(MODES), figsize=(14, 7))
fig_p, axs_p = plt.subplots(1, len(filtres), figsize=(12, 4))

for r, (nom, h) in enumerate(filtres.items()):
    k = h.shape[0] // 2
    verite = conv2d_fast(complete, h, "replicate")[M:-M, M:-M]
    bande = dist < k
    print(f"\n=== {nom} : rayon {k}, {bande.mean() * 100:.1f} % des pixels sont dans la bande de bord ===")
    print(f"{'mode':<12s}{'MSE bande':>12s}{'MSE intérieur':>16s}{'erreur max':>12s}")

    erreurs = {m: np.abs(conv2d_fast(vignette, h, m) - verite) for m in MODES}
    vmax = max(e.max() for e in erreurs.values())

    for c, m in enumerate(MODES):
        e = erreurs[m]
        print(f"{m:<12s}{(e[bande] ** 2).mean():>12.2f}{(e[~bande] ** 2).mean():>16.2e}{e.max():>12.1f}")
        axs[r, c].imshow(np.sqrt(e), cmap="inferno", vmin=0, vmax=np.sqrt(vmax))
        axs[r, c].set_title(f"{m}", fontsize=10)
        axs[r, c].axis("off")
        profil = [(erreurs[m][dist == j] ** 2).mean() for j in range(k + 2)]
        axs_p[r].plot(range(k + 2), profil, "o-", label=m)
    axs[r, 0].text(-0.08, 0.5, nom, transform=axs[r, 0].transAxes, rotation=90,
                   va="center", ha="right", fontsize=10)
    axs_p[r].set_title(nom)
    axs_p[r].set_xlabel("distance au bord (pixels)")
    axs_p[r].set_ylabel("erreur quadratique moyenne")
    axs_p[r].axvline(k, color="gray", ls=":", lw=1)
    axs_p[r].legend(fontsize=8)
    axs_p[r].grid(alpha=0.3)

fig.suptitle("Erreur absolue (échelle racine carrée) par rapport au filtrage sans effet de bord")
fig.tight_layout()
fig.savefig(OUT / "A04_erreur_bords_cartes.png", dpi=150)
fig_p.tight_layout()
fig_p.savefig(OUT / "A04_erreur_bords_profils.png", dpi=150)
plt.close("all")
print("\nFigures enregistrées dans", OUT)