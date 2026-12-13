"""DeepLabV3+: dilated ResNet encoder (output stride 16) -> ASPP -> decoder with low-level skip.

Contract: (B,3,H,W) -> logits (B,1,H,W).
Dropout (configs/dropout.yaml): Dropout2d(p_aspp) after the ASPP projection and
Dropout2d(p_decoder) before the final classifier => exactly 2 dropout layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._backbones import load_resnet


def conv_bn_relu(i, o, k=3, d=1):
    p = 0 if k == 1 else d
    return nn.Sequential(nn.Conv2d(i, o, k, padding=p, dilation=d, bias=False),
                         nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch=256, rates=(6, 12, 18), p=0.2):
        super().__init__()
        self.branches = nn.ModuleList(
            [conv_bn_relu(in_ch, out_ch, 1)] + [conv_bn_relu(in_ch, out_ch, 3, r) for r in rates])
        # image-level pooling branch: NO BatchNorm (a 1x1 map with batch size 1 breaks BN in train mode)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False),
                                  nn.ReLU(inplace=True))
        self.project = conv_bn_relu(out_ch * (len(rates) + 2), out_ch, 1)
        self.drop = nn.Dropout2d(p)                              # dropout #1

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        g = F.interpolate(self.pool(x), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.drop(self.project(torch.cat(outs + [g], 1)))


class DeepLabV3Plus(nn.Module):
    def __init__(self, encoder: str = "resnet50", pretrained: bool = True,
                 p_aspp: float = 0.2, p_decoder: float = 0.1, aspp_channels: int = 256,
                 low_level_channels: int = 48):
        super().__init__()
        r = load_resnet(encoder, pretrained, replace_stride_with_dilation=[False, False, True])
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)   # /4
        self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.aspp = ASPP(2048, aspp_channels, p=p_aspp)
        self.low = conv_bn_relu(256, low_level_channels, 1)
        self.decoder = nn.Sequential(conv_bn_relu(aspp_channels + low_level_channels, 256),
                                     conv_bn_relu(256, 256),
                                     nn.Dropout2d(p_decoder))            # dropout #2
        self.classifier = nn.Conv2d(256, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        low = self.layer1(self.stem(x))                                  # /4, 256 ch
        high = self.aspp(self.layer4(self.layer3(self.layer2(low))))     # /16
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        y = self.decoder(torch.cat([high, self.low(low)], 1))
        return F.interpolate(self.classifier(y), size=(h, w), mode="bilinear", align_corners=False)
