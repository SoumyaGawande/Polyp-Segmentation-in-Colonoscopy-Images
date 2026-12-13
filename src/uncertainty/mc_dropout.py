"""Monte-Carlo Dropout: dropout ON, BatchNorm/LayerNorm in eval mode, N stochastic forward passes.

For every pixel: mean probability, predictive variance across passes (the uncertainty map) and
the predictive entropy of the mean.  Statistics are accumulated with Welford's algorithm, so
memory does not grow with the number of passes.
"""
from contextlib import contextmanager

import torch

from ..models.dropout_utils import assert_mc_dropout_mode, set_mc_dropout_mode
from ..training.trainer import autocast_ctx


@contextmanager
def mc_dropout_mode(model):
    """Dropout active, all normalisation layers in eval(); restores plain eval() on exit."""
    set_mc_dropout_mode(model)
    assert_mc_dropout_mode(model)
    try:
        yield model
    finally:
        model.eval()


def binary_entropy(p: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = p.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log())


class RunningStats:
    """Welford running mean / variance over a stack of equally-shaped tensors."""

    def __init__(self):
        self.n, self.mean, self.m2 = 0, None, None

    def update(self, x: torch.Tensor):
        self.n += 1
        if self.mean is None:
            self.mean, self.m2 = x.clone(), torch.zeros_like(x)
            return
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def var(self) -> torch.Tensor:
        return self.m2 / self.n            # population variance across the passes


@torch.no_grad()
def mc_dropout_predict(model, images: torch.Tensor, device, n_passes: int = 20,
                       amp_cfg: dict = None, seed: int = None) -> dict:
    """images (B,3,H,W) -> {'mean','var','entropy'} each (B,1,H,W) on CPU, float32."""
    if seed is not None:
        torch.manual_seed(seed)
    x = images.to(device)
    stats = RunningStats()
    with mc_dropout_mode(model):
        for _ in range(n_passes):
            with autocast_ctx(device, amp_cfg or {"enabled": False}):
                logits = model(x)
            stats.update(torch.sigmoid(logits.float()))
    mean = stats.mean
    return {"mean": mean.cpu(), "var": stats.var.cpu(), "entropy": binary_entropy(mean).cpu()}
