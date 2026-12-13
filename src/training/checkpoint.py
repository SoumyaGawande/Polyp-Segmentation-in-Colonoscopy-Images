
import os
from pathlib import Path
import torch


def save_checkpoint(path, model, optimizer=None, scheduler=None, epoch: int = 0,
                    best_metric: float = None, config: dict = None,
                    history: list = None, early_stopping: dict = None):
    """Atomically save a checkpoint, including early-stopping state."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "best_metric": None if best_metric is None else float(best_metric),
        "config": config,
        "history": history,
        "early_stopping": early_stopping,
    }

    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model=None, optimizer=None, scheduler=None,
                    map_location="cpu") -> dict:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)

    if model is not None:
        model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    return ckpt
