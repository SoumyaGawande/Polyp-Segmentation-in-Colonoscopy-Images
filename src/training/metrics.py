"""Dice, IoU, precision, recall - computed PER IMAGE then averaged (standard in polyp papers).

Convention (eps smoothing): if both prediction and ground truth are empty -> all metrics = 1.
Per-image values are kept so Dec 11 can run statistical tests / failure analysis.
"""
import numpy as np
import pandas as pd
import torch

EPS = 1e-7


@torch.no_grad()
def confusion_counts(pred_bin: torch.Tensor, target: torch.Tensor):
    p = pred_bin.flatten(1).float()
    t = (target.flatten(1) > 0.5).float()
    tp = (p * t).sum(1)
    fp = (p * (1 - t)).sum(1)
    fn = ((1 - p) * t).sum(1)
    return tp, fp, fn


@torch.no_grad()
def batch_metrics(probs: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> dict:
    """probs (B,1,H,W) in [0,1] -> dict of per-image tensors (B,)."""
    tp, fp, fn = confusion_counts((probs > threshold).float(), target)
    return {
        "dice": (2 * tp + EPS) / (2 * tp + fp + fn + EPS),
        "iou": (tp + EPS) / (tp + fp + fn + EPS),
        "precision": (tp + EPS) / (tp + fp + EPS),
        "recall": (tp + EPS) / (tp + fn + EPS),
    }


class MetricAccumulator:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.rows = []

    @torch.no_grad()
    def update(self, probs: torch.Tensor, target: torch.Tensor, ids=None):
        m = {k: v.cpu().numpy() for k, v in batch_metrics(probs, target, self.threshold).items()}
        n = len(m["dice"])
        ids = list(ids) if ids is not None else [None] * n
        for i in range(n):
            self.rows.append({"id": ids[i], **{k: float(v[i]) for k, v in m.items()}})

    def per_image(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def compute(self) -> dict:
        df = self.per_image()
        return {k: float(df[k].mean()) for k in ("dice", "iou", "precision", "recall")}
