"""
Application du Laplacien 4 et 8-connexité + rehaussement
"""
import numpy as np
import sys
sys.path.append("../..")
import matplotlib.pyplot as plt
from utils import img, conv2d

h_lap4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
h_lap8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])

# Laplaciens (convolution vraie = retourne noyau, mais Laplacien symétrique)
lap4 = conv2d(img, h_lap4, pad="zero")
lap8 = conv2d(img, h_lap8, pad="zero")

# Rehaussement : I - k * Laplacien (k positif car Laplacien négatif au centre)
k_values = [0.5, 1.0, 1.5, 2.0]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

# Row 0: 4-connexité
axes[0, 0].imshow(img, cmap='gray')
axes[0, 0].set_title("Original")
axes[0, 0].axis('off')

axes[0, 1].imshow(lap4, cmap='gray')
axes[0, 1].set_title("Laplacien 4-connexité")
axes[0, 1].axis('off')

for idx, k in enumerate([1.0, 2.0]):
    sharp = np.clip(img - k * lap4, 0, 255)
    axes[0, 2 + idx].imshow(sharp, cmap='gray')
    axes[0, 2 + idx].set_title(f"Rehaussé k={k}")
    axes[0, 2 + idx].axis('off')

# Row 1: 8-connexité
axes[1, 0].imshow(img, cmap='gray')
axes[1, 0].set_title("Original")
axes[1, 0].axis('off')

axes[1, 1].imshow(lap8, cmap='gray')
axes[1, 1].set_title("Laplacien 8-connexité")
axes[1, 1].axis('off')

for idx, k in enumerate([1.0, 2.0]):
    sharp = np.clip(img - k * lap8, 0, 255)
    axes[1, 2 + idx].imshow(sharp, cmap='gray')
    axes[1, 2 + idx].set_title(f"Rehaussé k={k}")
    axes[1, 2 + idx].axis('off')

plt.tight_layout()
plt.savefig("../figures/B_laplacien_rehaussement.png")
plt.close()

# Figures individuelles pour chaque k (optionnel)
for k in k_values:
    sharp4 = np.clip(img - k * lap4, 0, 255)
    sharp8 = np.clip(img - k * lap8, 0, 255)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Original")
    axes[0].axis('off')
    axes[1].imshow(sharp4, cmap='gray')
    axes[1].set_title(f"Rehaussé 4-connexité k={k}")
    axes[1].axis('off')
    axes[2].imshow(sharp8, cmap='gray')
    axes[2].set_title(f"Rehaussé 8-connexité k={k}")
    axes[2].axis('off')
    plt.tight_layout()
    plt.savefig(f"../figures/B_rehaussement_k{k:.1f}.png")
    plt.close()