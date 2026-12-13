"""SegFormer: hierarchical Mix-Transformer (MiT) encoder + all-MLP decoder.

Encoder = Hugging Face `SegformerModel` (overlapping patch embeddings, efficient self-attention,
Mix-FFN; 4 stages at strides 4/8/16/32). Pretrained ImageNet MiT weights (nvidia/mit-b0..b2) are
downloaded when `pretrained=True`; otherwise it is randomly initialised (offline tests).
Decoder = our own all-MLP head: per-stage 1x1 projection -> upsample to 1/4 -> concat -> fuse ->
Dropout2d(p_decode_head) -> classifier -> upsample to input size.

Contract: (B,3,H,W) -> logits (B,1,H,W).
Dropout (configs/dropout.yaml): exactly ONE dropout layer (decode head). All encoder
hidden/attention/drop-path probabilities are 0 and the resulting p=0 modules are removed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerModel

from .dropout_utils import strip_zero_dropout

PRESETS = {  # MiT-B0 / B1 / B2
    "mit-b0": dict(hidden_sizes=[32, 64, 160, 256], depths=[2, 2, 2, 2], num_attention_heads=[1, 2, 5, 8]),
    "mit-b1": dict(hidden_sizes=[64, 128, 320, 512], depths=[2, 2, 2, 2], num_attention_heads=[1, 2, 5, 8]),
    "mit-b2": dict(hidden_sizes=[64, 128, 320, 512], depths=[3, 4, 6, 3], num_attention_heads=[1, 2, 5, 8]),
}
_NO_DROP = dict(hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, drop_path_rate=0.0,
                classifier_dropout_prob=0.0)


class SegFormer(nn.Module):
    def __init__(self, encoder: str = "mit-b1", pretrained: bool = True,
                 p_decode_head: float = 0.1, decoder_channels: int = 256):
        super().__init__()
        if encoder not in PRESETS:
            raise ValueError(f"unknown SegFormer encoder '{encoder}' ({list(PRESETS)})")
        if pretrained:
            try:
                self.encoder = SegformerModel.from_pretrained(f"nvidia/{encoder}", **_NO_DROP)
            except Exception as e:
                raise RuntimeError(
                    f"Could not download nvidia/{encoder} ({type(e).__name__}: {e}). Check internet "
                    f"access or train with --no-pretrained.") from e
        else:
            self.encoder = SegformerModel(SegformerConfig(**PRESETS[encoder], **_NO_DROP))
        strip_zero_dropout(self.encoder)
        sizes = self.encoder.config.hidden_sizes
        self.proj = nn.ModuleList([nn.Conv2d(c, decoder_channels, 1) for c in sizes])
        self.fuse = nn.Sequential(nn.Conv2d(decoder_channels * 4, decoder_channels, 1, bias=False),
                                  nn.BatchNorm2d(decoder_channels), nn.ReLU(inplace=True))
        self.drop = nn.Dropout2d(p_decode_head)                          # the single dropout layer
        self.classifier = nn.Conv2d(decoder_channels, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        feats = self.encoder(pixel_values=x, output_hidden_states=True).hidden_states  # 4 x (B,C,h,w)
        tgt = feats[0].shape[-2:]
        ys = [F.interpolate(p(f), size=tgt, mode="bilinear", align_corners=False)
              for p, f in zip(self.proj, feats)]
        y = self.classifier(self.drop(self.fuse(torch.cat(ys[::-1], 1))))
        return F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
