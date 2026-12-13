import math
import torch


def build_optimizer(model, train_cfg: dict):
    o = train_cfg["optimizer"]
    params = [p for p in model.parameters() if p.requires_grad]
    if o["name"].lower() == "adamw":
        return torch.optim.AdamW(params, lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"].lower() == "adam":
        return torch.optim.Adam(params, lr=o["lr"], weight_decay=o["weight_decay"])
    if o["name"].lower() == "sgd":
        return torch.optim.SGD(params, lr=o["lr"], momentum=0.9, weight_decay=o["weight_decay"])
    raise ValueError(f"unknown optimizer {o['name']}")


def build_scheduler(optimizer, train_cfg: dict, epochs: int):
    """Linear warm-up for `warmup_epochs`, then cosine decay to min_lr. Step once per epoch."""
    s = train_cfg["scheduler"]
    base_lr = train_cfg["optimizer"]["lr"]
    warm, min_ratio = s["warmup_epochs"], s["min_lr"] / base_lr

    def factor(epoch: int) -> float:
        if epoch < warm:
            return (epoch + 1) / warm
        t = (epoch - warm) / max(1, epochs - warm)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)
