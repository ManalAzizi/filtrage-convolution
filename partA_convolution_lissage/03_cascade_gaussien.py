"""
Partie A - Étape 3 : cascade de moyenneurs et convergence vers un gaussien.

Question : que se passe-t-il si l'on applique k fois de suite un moyenneur 3x3 ?
Chaque passage ajoute sa variance (propriété de la convolution), donc après k
passages le noyau équivalent a pour écart-type sqrt(k) * σ0. Son profil tend
vers une gaussienne (théorème central limite). On le vérifie sur le noyau
et sur l'image.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import convolve2d
from utils import img, box_kernel, gaussian_kernel, conv2d_fast, kernel_std, psnr

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

h0 = box_kernel(3)
sigma0 = kernel_std(h0)
print(f"σ du moyenneur 3x3 : {sigma0:.3f}  (théorie : sqrt(2/3) = {np.sqrt(2/3):.3f})\n")

ks = range(1, 11)
h = h0.copy()
a = img.copy()
dist_l1, psnrs, marginales = [], [], {}

print(f"{'k':>3s}{'taille':>9s}{'σ mesuré':>11s}{'σ prévu':>10s}{'dist. L1':>10s}{'PSNR (dB)':>11s}")
for k in ks:
    if k > 1:
        h = convolve2d(h, h0, mode="full")        # noyau équivalent à k passages
    a = conv2d_fast(a, h0, "replicate")           # k passages réels sur l'image

    s = kernel_std(h)
    g = gaussian_kernel(s, size=h.shape[0])       # gaussien de même écart-type et même taille
    r = h.shape[0] // 2

    d = np.abs(h - g).sum()                       # distance L1 entre les deux noyaux (0 à 2)
    p = psnr(a[r:-r, r:-r], conv2d_fast(img, g, "replicate")[r:-r, r:-r])
    dist_l1.append(d)
    psnrs.append(p)
    marginales[k] = (h.sum(axis=0), g.sum(axis=0))
    print(f"{k:>3d}{h.shape[0]:>6d}x{h.shape[0]:<2d}{s:>11.3f}{np.sqrt(k) * sigma0:>10.3f}{d:>10.4f}{p:>11.1f}")

fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
for k in (1, 2, 4, 10):
    hm, gm = marginales[k]
    x = np.arange(len(hm)) - len(hm) // 2
    axs[0].plot(x, hm, "o-", label=f"{k} passage(s) de moyenneur 3x3")
    axs[0].plot(x, gm, "k--", lw=0.8)
axs[0].plot([], [], "k--", lw=0.8, label="gaussien de même σ")
axs[0].set_title("Profil du noyau équivalent")
axs[0].set_xlabel("position (pixels)")
axs[0].legend(fontsize=8)
axs[0].grid(alpha=0.3)

axs[1].plot(list(ks), dist_l1, "o-", color="tab:red")
axs[1].set_xlabel("nombre de passages k")
axs[1].set_ylabel("distance L1 au gaussien", color="tab:red")
axs[1].grid(alpha=0.3)
ax2 = axs[1].twinx()
ax2.plot(list(ks), psnrs, "s-", color="tab:blue")
ax2.set_ylabel("PSNR image vs gaussien (dB)", color="tab:blue")
axs[1].set_title("Convergence vers le filtre gaussien")
fig.tight_layout()
fig.savefig(OUT / "A03_cascade_vers_gaussien.png", dpi=150)
plt.close(fig)
print("\nFigure enregistrée dans", OUT)