
"""Configurable binary segmentation losses. Model outputs are logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    p = torch.sigmoid(logits.float()).flatten(1)
    t = targets.float().flatten(1)

    inter = (p * t).sum(1)
    dice = (2 * inter + smooth) / (
        p.sum(1) + t.sum(1) + smooth
    )

    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.last = {}

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits, targets)
        dice = soft_dice_loss(logits, targets)

        self.last = {
            "bce": bce.detach(),
            "dice": dice.detach(),
        }

        return self.bce_weight * bce + self.dice_weight * dice


class FocalDiceLoss(nn.Module):
    def __init__(
        self,
        focal_weight=0.5,
        dice_weight=0.5,
        alpha=0.75,
        gamma=2.0,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
        )

        p_t = torch.exp(-bce)
        alpha_t = (
            self.alpha * targets
            + (1.0 - self.alpha) * (1.0 - targets)
        )

        focal = (
            alpha_t
            * (1.0 - p_t).pow(self.gamma)
            * bce
        ).mean()

        dice = soft_dice_loss(logits, targets)

        return (
            self.focal_weight * focal
            + self.dice_weight * dice
        )


class TverskyLoss(nn.Module):
    def __init__(
        self,
        bce_weight=0.5,
        tversky_weight=0.5,
        alpha=0.3,
        beta=0.7,
        smooth=1.0,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.tversky_weight = tversky_weight
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()

        bce = F.binary_cross_entropy_with_logits(logits, targets)

        p = torch.sigmoid(logits).flatten(1)
        t = targets.flatten(1)

        tp = (p * t).sum(1)
        fp = (p * (1.0 - t)).sum(1)
        fn = ((1.0 - p) * t).sum(1)

        score = (
            tp + self.smooth
        ) / (
            tp
            + self.alpha * fp
            + self.beta * fn
            + self.smooth
        )

        tversky = 1.0 - score.mean()

        return (
            self.bce_weight * bce
            + self.tversky_weight * tversky
        )


def build_loss(cfg: dict):
    name = cfg.get("name", "bce_dice")

    if name == "bce_dice":
        return BCEDiceLoss(
            cfg.get("bce_weight", 0.5),
            cfg.get("dice_weight", 0.5),
        )

    if name == "focal_dice":
        return FocalDiceLoss(
            cfg.get("focal_weight", 0.5),
            cfg.get("dice_weight", 0.5),
            cfg.get("focal_alpha", 0.75),
            cfg.get("focal_gamma", 2.0),
        )

    if name == "tversky":
        return TverskyLoss(
            cfg.get("bce_weight", 0.5),
            cfg.get("tversky_weight", 0.5),
            cfg.get("tversky_alpha", 0.3),
            cfg.get("tversky_beta", 0.7),
        )

    raise ValueError(f"Unknown loss: {name}")
