"""
Partie A - Étape 6 : quelle taille de fenêtre pour un noyau gaussien ?

On échantillonne une gaussienne continue sur une fenêtre finie. La règle usuelle
retient environ 6σ+1 pixels. On la teste : pour σ donné, on compare le filtrage
avec une fenêtre de taille n à un filtrage de référence quasi idéal (±5σ), puis
on cherche la plus petite fenêtre dont l'écart reste invisible.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from utils import img, gaussian_kernel, conv2d_fast, psnr

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

SEUIL_DB = 50          # au-delà de 50 dB, l écart est négligeable
sigmas = (1.0, 2.0, 3.0, 4.0)

fig, ax = plt.subplots(figsize=(8, 5))
print(f"{'σ':>4s}{'taille ref':>12s}{'n minimal (≥ 50 dB)':>22s}{'6σ+1':>8s}{'masse perdue à n min':>24s}")
for s in sigmas:
    taille_ref = 2 * int(np.ceil(5 * s)) + 1
    k_ref = gaussian_kernel(s, size=taille_ref)
    ref = conv2d_fast(img, k_ref, "replicate")
    m = taille_ref // 2
    tailles = list(range(3, taille_ref - 1, 2))
    p = []
    for n in tailles:
        out = conv2d_fast(img, gaussian_kernel(s, size=n), "replicate")
        p.append(psnr(out[m:-m, m:-m], ref[m:-m, m:-m]))
    ax.plot([(n - 1) / 2 / s for n in tailles], p, "o-", label=f"σ = {s:g}")

    n_min = next((n for n, v in zip(tailles, p) if v >= SEUIL_DB), None)
    if n_min is not None:
        c0 = taille_ref // 2
        r = n_min // 2
        masse = 1 - k_ref[c0 - r:c0 + r + 1, c0 - r:c0 + r + 1].sum()
        print(f"{s:>4g}{taille_ref:>9d}x{taille_ref:<2d}{n_min:>16d}x{n_min:<2d}{6 * s + 1:>8.0f}{masse * 100:>22.2f} %")
    else:
        print(f"{s:>4g}{taille_ref:>9d}x{taille_ref:<2d}{'aucun':>22s}{6 * s + 1:>8.0f}")

ax.axhline(SEUIL_DB, color="gray", ls=":", label=f"seuil {SEUIL_DB} dB")
ax.axvline(3, color="red", ls="--", lw=1, label="règle 6σ+1 (rayon = 3σ)")
ax.set_xlabel("rayon de la fenêtre / σ")
ax.set_ylabel("PSNR vs référence (dB)")
ax.set_title("Erreur due à la troncature du noyau gaussien")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "A06_troncature_gaussien.png", dpi=150)
plt.close(fig)
print("\nFigure enregistrée dans", OUT)