"""
Partie A - Étape 2 : la réponse impulsionnelle.

Idée : si l'on filtre une image qui ne contient qu'un seul pixel allumé
(une impulsion), le résultat est le noyau lui-même. On "voit" donc le filtre.
Cela permet aussi de visualiser la différence entre convolution et corrélation,
et de comparer l'étendue et le poids des différents noyaux.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import conv2d_fast, box_kernel, gaussian_kernel, kernel_std

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

N = 21
impulsion = np.zeros((N, N))
impulsion[N // 2, N // 2] = 1.0
c = N // 2

# ---------------------------------------------------------------
# 1. Convolution vs corrélation sur un noyau asymétrique
# ---------------------------------------------------------------
h_asym = np.arange(1, 26).reshape(5, 5) / 325.0       # somme = 1, aucune symétrie

rep_conv = conv2d_fast(impulsion, h_asym)[c - 2:c + 3, c - 2:c + 3]
rep_corr = conv2d_fast(impulsion, h_asym[::-1, ::-1])[c - 2:c + 3, c - 2:c + 3]  # = corrélation

fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for ax, M, titre in zip(axs, (h_asym, rep_conv, rep_corr),
                        ("Noyau h", "Réponse à l'impulsion\n(convolution)",
                         "Réponse à l'impulsion\n(corrélation)")):
    ax.imshow(M, cmap="viridis")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v * 325:.0f}", ha="center", va="center", color="white", fontsize=10)
    ax.set_title(titre)
    ax.axis("off")
fig.suptitle("La convolution restitue le noyau tel quel, la corrélation le retourne de 180°")
fig.tight_layout()
fig.savefig(OUT / "A02_convolution_vs_correlation.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------
# 2. Réponse impulsionnelle de quelques filtres de lissage
# ---------------------------------------------------------------
filtres = {
    "Moyenneur 7x7": box_kernel(7),
    "Gaussien σ=1,5": gaussian_kernel(1.5),
    "Gaussien σ=2,6": gaussian_kernel(2.6),
}

fig, axs = plt.subplots(1, len(filtres) + 1, figsize=(14, 3.6))
print(f"{'Filtre':<18s}{'taille':>8s}{'somme':>8s}{'σ_eff':>8s}{'poids central':>16s}{'Σh² (gain bruit)':>20s}")
for ax, (nom, h) in zip(axs, filtres.items()):
    rep = conv2d_fast(impulsion, h)
    ax.imshow(rep[c - 6:c + 7, c - 6:c + 7], cmap="magma")
    ax.set_title(nom)
    ax.axis("off")
    print(f"{nom:<18s}{h.shape[0]:>6d}x{h.shape[0]:<2d}{h.sum():>8.3f}{kernel_std(h):>8.2f}"
          f"{h[h.shape[0] // 2, h.shape[0] // 2]:>16.4f}{(h**2).sum():>20.4f}")
    axs[-1].plot(np.arange(h.shape[0]) - h.shape[0] // 2, h[h.shape[0] // 2], "o-", label=nom)

axs[-1].set_title("Profil central des noyaux")
axs[-1].set_xlabel("position par rapport au centre (pixels)")
axs[-1].legend(fontsize=8)
axs[-1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "A02_reponses_impulsionnelles.png", dpi=150)
plt.close(fig)
print("\nFigures enregistrées dans", OUT)