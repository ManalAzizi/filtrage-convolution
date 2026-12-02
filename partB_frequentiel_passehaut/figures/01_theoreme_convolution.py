"""
Vérification : conv2d(I, h) ≈ ifft2(fft2(I) * fft2(h, s=I.shape))
"""
import numpy as np
import sys
sys.path.append("../..")
from utils import img, conv2d


def gaussian_kernel(sigma, size=5):
    ax = np.arange(-size//2 + 1, size//2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
    return kernel / kernel.sum()


h = gaussian_kernel(1.0, 5)

# Convolution spatiale
spatial = conv2d(img, h, pad="zero")

# Convolution fréquentielle
H = np.fft.fft2(h, s=img.shape)
I_fft = np.fft.fft2(img)
freq = np.real(np.fft.ifft2(I_fft * H))

# Comparer (différence due aux bords)
diff = np.abs(spatial - freq).max()
print(f"Max difference: {diff}")