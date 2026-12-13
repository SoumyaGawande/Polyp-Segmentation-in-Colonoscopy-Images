"""Tiny U-Net used ONLY to test the pipeline on Dec 6-7 (real models arrive Dec 8-10).
Follows the model contract: (B,3,H,W) -> logits (B,1,H,W), BatchNorm + nn.Dropout2d modules."""
import torch
import torch.nn as nn


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class TinyUNet(nn.Module):
    def __init__(self, base: int = 8, p_bottleneck: float = 0.2, p_decoder: float = 0.1):
        super().__init__()
        self.e1, self.e2 = _block(3, base), _block(base, base * 2)
        self.pool = nn.MaxPool2d(2)
        self.bott = nn.Sequential(_block(base * 2, base * 4), nn.Dropout2d(p_bottleneck))
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = nn.Sequential(_block(base * 4, base * 2), nn.Dropout2d(p_decoder))
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = nn.Sequential(_block(base * 2, base), nn.Dropout2d(p_decoder))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        b = self.bott(self.pool(e2))
        d2 = self.d2(torch.cat([self.up2(b), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)
