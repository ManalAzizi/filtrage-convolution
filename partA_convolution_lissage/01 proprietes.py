"""
Partie A - Étape 1 : validation de conv2d par ses PROPRIÉTÉS mathématiques.

Au lieu de comparer à quelques exemples calculés à la main, on vérifie que
notre fonction se comporte comme une vraie convolution sur des données
aléatoires : comparaison avec des bibliothèques, linéarité, invariance par
translation, associativité, commutativité, conservation de la moyenne.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # pour trouver utils.py

import numpy as np
import cv2
from scipy.signal import convolve2d
from utils import conv2d, conv2d_fast, box_kernel

rng = np.random.default_rng(2026)
I = rng.uniform(0, 255, (48, 48))
J = rng.uniform(0, 255, (48, 48))
h = rng.normal(size=(5, 5))      # noyau asymétrique quelconque
g = rng.normal(size=(3, 3))
MODES = ("zero", "replicate", "mirror", "periodic")

resultats = []


def test(nom, ecart, tol=1e-8):
    ok = ecart < tol
    resultats.append(ok)
    print(f"{'OK ' if ok else 'ERR'}  {nom:<66s} écart max = {ecart:.1e}")


print("=== Comparaison avec des références ===")
ref = convolve2d(I, h, mode="same", boundary="fill", fillvalue=0)
test("conv2d == scipy.signal.convolve2d (bords à zéro)",
     np.abs(conv2d(I, h) - ref).max())

test("conv2d_fast == conv2d (pour les 4 modes de bord)",
     max(np.abs(conv2d_fast(I, h, m) - conv2d(I, h, m)).max() for m in MODES))

# cv2.filter2D calcule une CORRÉLATION : il ne retourne pas le noyau
corr = cv2.filter2D(I, -1, h, borderType=cv2.BORDER_CONSTANT)
test("cv2.filter2D == conv2d avec le noyau retourné (corrélation)",
     np.abs(corr - conv2d(I, h[::-1, ::-1])).max())
print(f"      sans retourner le noyau, l'écart serait de "
      f"{np.abs(corr - conv2d(I, h)).max():.1f} niveaux de gris : "
      f"convolution et corrélation sont bien différentes pour un noyau asymétrique")

print("\n=== Propriétés d'un système linéaire invariant (bords périodiques) ===")
a, b = 2.5, -0.7
test("Linéarité : conv(aI + bJ) = a conv(I) + b conv(J)",
     np.abs(conv2d_fast(a * I + b * J, h, "periodic")
            - (a * conv2d_fast(I, h, "periodic") + b * conv2d_fast(J, h, "periodic"))).max())

dec = (5, 7)
test("Invariance par translation : filtrer puis décaler = décaler puis filtrer",
     np.abs(np.roll(conv2d_fast(I, h, "periodic"), dec, axis=(0, 1))
            - conv2d_fast(np.roll(I, dec, axis=(0, 1)), h, "periodic")).max())

h_g = convolve2d(h, g, mode="full")          # noyau 7x7 = h * g
test("Associativité : conv(conv(I, h), g) = conv(I, h*g)",
     np.abs(conv2d_fast(conv2d_fast(I, h, "periodic"), g, "periodic")
            - conv2d_fast(I, h_g, "periodic")).max())

test("Commutativité : l'ordre des deux filtres n'a pas d'importance",
     np.abs(conv2d_fast(conv2d_fast(I, h, "periodic"), g, "periodic")
            - conv2d_fast(conv2d_fast(I, g, "periodic"), h, "periodic")).max())

delta = np.zeros((5, 5))
delta[2, 2] = 1.0
test("Élément neutre : le noyau impulsion (delta) laisse l'image inchangée",
     np.abs(conv2d_fast(I, delta, "zero") - I).max())

print("\n=== Conservation de la luminosité moyenne (noyau de somme 1) ===")
m = box_kernel(7)
test("Bords périodiques : moyenne de l'image conservée",
     abs(conv2d_fast(I, m, "periodic").mean() - I.mean()))
derive = abs(conv2d_fast(I, m, "zero").mean() - I.mean())
print(f"      avec des bords à zéro la moyenne dérive de {derive:.2f} niveaux de gris "
      f"(les zéros ajoutés assombrissent les bords)")

print(f"\n{sum(resultats)}/{len(resultats)} propriétés vérifiées")