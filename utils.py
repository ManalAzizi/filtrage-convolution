
import numpy as np
import cv2
from skimage import data

# Image commune : Cameraman en niveaux de gris, 256x256
img = cv2.resize(
    data.camera(),
    (256, 256)
).astype(np.float64)


def conv2d(I, h, pad="zero"):
    """
    Convolution 2D avec gestion des bords.

    Parameters:
        I : image d'entrée
        h : noyau de convolution (carré et impair)
        pad : zero, replicate, mirror ou periodic

    Returns:
        Image filtrée
    """

    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError("Le noyau doit être carré.")

    if h.shape[0] % 2 == 0:
        raise ValueError("La taille du noyau doit être impaire.")

    modes = {
        "zero": "constant",
        "replicate": "edge",
        "mirror": "reflect",
        "periodic": "wrap"
    }

    if pad not in modes:
        raise ValueError("Mode de padding invalide.")

    # Retourner le noyau de 180 degrés
    h = np.flipud(np.fliplr(h))

    k = h.shape[0] // 2

    # Ajouter le padding
    P = np.pad(I, k, mode=modes[pad])

    # Image de sortie
    out = np.zeros_like(I, dtype=np.float64)

    # Convolution
    for i in range(I.shape[0]):
        for j in range(I.shape[1]):
            window = P[i:i + 2*k + 1, j:j + 2*k + 1]
            out[i, j] = np.sum(window * h)

    return out


def mse(a, b):
    """Erreur quadratique moyenne."""
    return np.mean((a - b) ** 2)


def psnr(a, b):
    """Rapport signal sur bruit de crête (PSNR)."""
    error = mse(a, b)

    if error == 0:
        return float("inf")

    return 10 * np.log10(255 ** 2 / error)
