"""
Filtres passe-bas et passe-haut idéaux (masque circulaire)
"""
import numpy as np
import sys
sys.path.append("../..")
import matplotlib.pyplot as plt
from utils import img


def ideal_filter(shape, cutoff, filter_type="low"):
    """Masque circulaire centré."""
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    mask = (x - ccol)**2 + (y - crow)**2 <= cutoff**2
    return mask if filter_type == "low" else (1 - mask)


# FFT de l'image
I_fft = np.fft.fft2(img)
I_shift = np.fft.fftshift(I_fft)

# Passe-bas (cutoff=30)
mask_lp = ideal_filter(img.shape, 30, "low")
filtered_lp = np.fft.ifftshift(I_shift * mask_lp)
img_lp = np.real(np.fft.ifft2(filtered_lp))

# Passe-haut (cutoff=30)
mask_hp = ideal_filter(img.shape, 30, "high")
filtered_hp = np.fft.ifftshift(I_shift * mask_hp)
img_hp = np.real(np.fft.ifft2(filtered_hp))


# Figures : image, spectre, spectre filtré, image reconstruite
def save_four_panel(original, spectrum, filtered_spectrum, result, name):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(original, cmap='gray')
    axes[0].set_title("Original")
    axes[0].axis('off')
    axes[1].imshow(np.log1p(np.abs(spectrum)), cmap='gray')
    axes[1].set_title("Spectre")
    axes[1].axis('off')
    axes[2].imshow(np.log1p(np.abs(filtered_spectrum)), cmap='gray')
    axes[2].set_title("Spectre filtré")
    axes[2].axis('off')
    axes[3].imshow(result, cmap='gray')
    axes[3].set_title("Résultat")
    axes[3].axis('off')
    plt.tight_layout()
    plt.savefig(f"../figures/{name}.png")
    plt.close()


save_four_panel(img, I_shift, I_shift * mask_lp, img_lp, "B_passe_bas_ideal")
save_four_panel(img, I_shift, I_shift * mask_hp, img_hp, "B_passe_haut_ideal")