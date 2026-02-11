import torch
import torch.nn as nn

class SpectralContrastGate(nn.Module):
    def __init__(self, alpha=2.0, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        fft = torch.fft.rfft2(x, dim=(-2, -1))
        mag = torch.abs(fft)

        h = mag.shape[-2]
        low = mag[..., :h//4, :].mean(dim=(-2, -1))
        high = mag[..., h//4:, :].mean(dim=(-2, -1))

        C = (high - low) / (high + low + self.eps)
        gate = torch.sigmoid(self.alpha * C).unsqueeze(-1).unsqueeze(-1)

        return x * gate
