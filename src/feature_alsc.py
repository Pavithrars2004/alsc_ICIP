import torch
import torch.nn as nn
import torch.fft

class FeatureALSC(nn.Module):
    def __init__(self, beta=0.2, eps=1e-6):
        super().__init__()
        self.beta = beta
        self.eps = eps

    def forward(self, x):
        # x: (B, C, H, W)
        fft = torch.fft.fft2(x, dim=(-2, -1))
        mag = torch.abs(fft)

        h, w = mag.shape[-2], mag.shape[-1]
        low = mag[..., :h//2, :w//2].mean(dim=(-2, -1))
        high = mag[..., h//2:, w//2:].mean(dim=(-2, -1))

        C = (high - low) / (high + low + self.eps)
        C = torch.tanh(C).unsqueeze(-1).unsqueeze(-1)

        return x + self.beta * C * x
