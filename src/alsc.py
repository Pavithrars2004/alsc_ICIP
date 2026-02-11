import numpy as np
from scipy.fftpack import dct

def dct2(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def alsc_transform(image, patch_size=8, lam=0.4, tau=0.15, gamma=2.0, eps=1e-6):
    H, W = image.shape
    output = np.zeros_like(image)

    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            patch = image[i:i+patch_size, j:j+patch_size]
            if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
                continue

            coeff = dct2(patch)

            low = coeff[:patch_size//2, :patch_size//2]
            high = coeff[patch_size//2:, patch_size//2:]

            E_low = np.sum(low ** 2)
            E_high = np.sum(high ** 2)

            C = (E_high - E_low) / (E_high + E_low + eps)
            C_hat = np.tanh(gamma * C)

            if abs(C) > tau:
                alpha = 1 + lam * C_hat
            else:
                alpha = 1.0

            alsc_patch = alpha * patch
            output[i:i+patch_size, j:j+patch_size] = patch + 0.2 * (alsc_patch - patch)

    return np.clip(output, 0, 1)
