"""
Spectres : moyenneur, gaussien, laplacien 4 et 8-connexité
"""
import numpy as np
import sys
sys.path.append("../..")
import matplotlib.pyplot as plt
from utils import img


def gaussian_kernel(sigma, size=3):
    ax = np.arange(-size//2 + 1, size//2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def show_spectrum(h, title, filename):
    H = np.fft.fft2(h, s=(256, 256))
    H_shift = np.fft.fftshift(np.abs(H))
    plt.figure()
    plt.imshow(np.log1p(H_shift), cmap='gray')
    plt.title(title)
    plt.colorbar()
    plt.savefig(f"../figures/{filename}.png")
    plt.close()


# Noyaux
h_moy = np.ones((3, 3)) / 9
h_gauss = gaussian_kernel(0.8, 3)
h_lap4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
h_lap8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])

show_spectrum(h_moy, "Spectre moyenneur 3x3", "B_spectre_moyenneur")
show_spectrum(h_gauss, "Spectre gaussien σ=0.8", "B_spectre_gaussien")
show_spectrum(h_lap4, "Spectre Laplacien 4-connexité", "B_spectre_laplacien4")
show_spectrum(h_lap8, "Spectre Laplacien 8-connexité", "B_spectre_laplacien8")