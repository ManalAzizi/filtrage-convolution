import numpy as np
import cv2
from skimage import data

# Même image de test pour tout le monde (256x256 pour que les boucles restent rapides)
img = cv2.resize(data.camera(), (256, 256)).astype(np.float64)


def conv2d(I, h, pad="zero"):
    """Vraie convolution 2D, avec choix du traitement des bords.
    Attention : noyau CARRÉ uniquement (k = h.shape[0] // 2 sert pour les deux axes)."""
    h = np.flipud(np.fliplr(h))  # on retourne le noyau
    k = h.shape[0] // 2
    mode = {
        "zero": "constant",
        "replicate": "edge",
        "mirror": "reflect",
        "periodic": "wrap",
    }[pad]
    P = np.pad(I, k, mode=mode)
    out = np.zeros_like(I)
    for i in range(I.shape[0]):
        for j in range(I.shape[1]):
            out[i, j] = np.sum(P[i : i + 2 * k + 1, j : j + 2 * k + 1] * h)
    return out


def mse(a, b):
    return np.mean((a - b) ** 2)


def psnr(a, b):
    return 10 * np.log10(255**2 / mse(a, b))
