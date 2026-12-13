"""U-Net with a ResNet encoder: encoder -> bottleneck dropout -> decoder with skip connections.

Contract: (B,3,H,W) -> logits (B,1,H,W). H, W divisible by 32.
Dropout (configs/dropout.yaml): Dropout2d(p_bottleneck) after the deepest encoder stage +
Dropout2d(p_decoder) after each of the 4 decoder stages => exactly 5 dropout layers; none in the
pretrained encoder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._backbones import load_resnet


def conv_bn_relu(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class DecoderStage(nn.Module):
    """upsample x2 -> concat skip -> 2 x (conv3x3-BN-ReLU) -> Dropout2d."""

    def __init__(self, in_ch, skip_ch, out_ch, p):
        super().__init__()
        self.conv = nn.Sequential(conv_bn_relu(in_ch + skip_ch, out_ch), conv_bn_relu(out_ch, out_ch))
        self.drop = nn.Dropout2d(p)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.drop(self.conv(torch.cat([x, skip], 1)))


class UNet(nn.Module):
    def __init__(self, encoder: str = "resnet34", pretrained: bool = True,
                 p_bottleneck: float = 0.2, p_decoder: float = 0.1,
                 decoder_channels=(256, 128, 64, 32)):
        super().__init__()
        r = load_resnet(encoder, pretrained)
        enc_ch = [64, 64, 128, 256, 512] if encoder == "resnet34" else [64, 256, 512, 1024, 2048]
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)      # /2
        self.pool = r.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.bottleneck_drop = nn.Dropout2d(p_bottleneck)       # dropout #1
        c4, c3, c2, c1 = decoder_channels
        self.dec4 = DecoderStage(enc_ch[4], enc_ch[3], c4, p_decoder)   # /32 -> /16
        self.dec3 = DecoderStage(c4, enc_ch[2], c3, p_decoder)          # -> /8
        self.dec2 = DecoderStage(c3, enc_ch[1], c2, p_decoder)          # -> /4
        self.dec1 = DecoderStage(c2, enc_ch[0], c1, p_decoder)          # -> /2
        self.final = conv_bn_relu(c1, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.bottleneck_drop(self.layer4(s3))
        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return self.head(self.final(d))
