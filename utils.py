import numpy as np
import cv2
from skimage import data
from numpy.lib.stride_tricks import sliding_window_view

# Image commune : Cameraman en niveaux de gris, 256x256
img = cv2.resize(
    data.camera(),
    (256, 256)
).astype(np.float64)

# Correspondance entre nos modes de bord et ceux de NumPy
MODES = {
    "zero": "constant",
    "replicate": "edge",
    "mirror": "reflect",
    "periodic": "wrap"
}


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

    if pad not in MODES:
        raise ValueError("Mode de padding invalide.")

    # Retourner le noyau de 180 degrés
    h = np.flipud(np.fliplr(h))

    k = h.shape[0] // 2

    # Ajouter le padding
    P = np.pad(I, k, mode=MODES[pad])

    # Image de sortie
    out = np.zeros_like(I, dtype=np.float64)

    # Convolution
    for i in range(I.shape[0]):
        for j in range(I.shape[1]):
            window = P[i:i + 2*k + 1, j:j + 2*k + 1]
            out[i, j] = np.sum(window * h)

    return out


def conv2d_fast(I, h, pad="zero"):
    """
    Même résultat que conv2d, mais vectorisé (beaucoup plus rapide).
    Sert aux expériences qui filtrent de nombreuses fois.
    """

    if h.ndim != 2 or h.shape[0] != h.shape[1] or h.shape[0] % 2 == 0:
        raise ValueError("Le noyau doit être carré et de taille impaire.")

    if pad not in MODES:
        raise ValueError("Mode de padding invalide.")

    h = np.flipud(np.fliplr(h))
    k = h.shape[0] // 2
    P = np.pad(I, k, mode=MODES[pad])
    fenetres = sliding_window_view(P, h.shape)      # (H, W, n, n), sans copie
    return np.einsum("ijkl,kl->ij", fenetres, h)


def box_kernel(n):
    """Noyau moyenneur n x n (somme = 1)."""
    return np.ones((n, n)) / n**2


def gaussian_kernel(sigma, size=None):
    """
    Noyau gaussien normalisé (somme = 1).
    Par défaut la fenêtre couvre +/- 3 sigma, soit environ 6*sigma + 1.
    """
    if size is None:
        size = 2 * int(np.ceil(3 * sigma)) + 1
    ax = np.arange(size) - size // 2
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return g / g.sum()


def kernel_std(h):
    """Écart-type du noyau selon un axe : mesure son étendue spatiale."""
    k = h.shape[0] // 2
    ax = np.arange(-k, k + 1)
    xx, _ = np.meshgrid(ax, ax)
    return np.sqrt(np.sum(h * xx**2) / np.sum(h))


def mse(a, b):
    """Erreur quadratique moyenne."""
    return np.mean((a - b) ** 2)


def psnr(a, b):
    """Rapport signal sur bruit de crête (PSNR)."""
    error = mse(a, b)

    if error == 0:
        return float("inf")

    return 10 * np.log10(255 ** 2 / error)