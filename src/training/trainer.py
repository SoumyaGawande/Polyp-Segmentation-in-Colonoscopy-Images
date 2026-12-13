
"""Reusable train / validate / fit. Works for any model that maps (B,3,H,W) -> logits (B,1,H,W)."""
import csv
import time
from pathlib import Path

import torch

from ..utils.io import ensure_dir
from .checkpoint import load_checkpoint, save_checkpoint
from .early_stopping import EarlyStopping
from .losses import build_loss
from .metrics import MetricAccumulator
from .scheduler import build_optimizer, build_scheduler


def autocast_ctx(device: torch.device, amp_cfg: dict):
    on = bool(amp_cfg.get("enabled", False)) and device.type == "cuda"
    dtype = torch.bfloat16 if amp_cfg.get("dtype", "bfloat16") == "bfloat16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=on)


def _to_dev(t: torch.Tensor, device, channels_last: bool = False) -> torch.Tensor:
    t = t.to(device, non_blocking=True)
    return t.contiguous(memory_format=torch.channels_last) if (channels_last and t.ndim == 4) else t


def train_one_epoch(model, loader, criterion, optimizer, device, amp_cfg, grad_clip=None,
                    channels_last: bool = False) -> dict:
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        x = _to_dev(batch["image"], device, channels_last)
        y = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(device, amp_cfg):
            logits = model(x)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss - check lr / data")
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return {"loss": total / max(n, 1)}


@torch.no_grad()
def validate(model, loader, criterion, device, amp_cfg, threshold: float = 0.5,
             channels_last: bool = False) -> dict:
    model.eval()
    acc, total, n = MetricAccumulator(threshold), 0.0, 0
    for batch in loader:
        x = _to_dev(batch["image"], device, channels_last)
        y = batch["mask"].to(device, non_blocking=True)
        with autocast_ctx(device, amp_cfg):
            logits = model(x)
        total += criterion(logits, y).item() * x.size(0)
        n += x.size(0)
        acc.update(torch.sigmoid(logits.float()), y, batch["id"])
    return {"loss": total / max(n, 1), **acc.compute()}


def fit(model, loaders: dict, train_cfg: dict, device, out_dir, epochs: int = None,
        resume: bool = False, config_snapshot: dict = None, verbose: bool = True) -> dict:
    """Train with warm-up+cosine LR, early stopping on val Dice, best/last checkpoints, CSV log."""
    out_dir = ensure_dir(out_dir)
    epochs = epochs or train_cfg["epochs"]
    model.to(device)
    cl = bool(train_cfg.get("hardware", {}).get("channels_last", False)) and device.type == "cuda"
    if cl:
        model = model.to(memory_format=torch.channels_last)

    t_start, cuda = time.time(), device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)

    criterion = build_loss(train_cfg["loss"])
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg, epochs)

    es_cfg = train_cfg["early_stopping"]
    stopper = EarlyStopping(es_cfg["patience"], es_cfg["min_delta"], es_cfg["mode"])
    history, start_epoch = [], 0

    last_path = out_dir / "last.pt"
    best_path = out_dir / "best.pt"

    if resume and last_path.exists():
        ck = load_checkpoint(last_path, model, optimizer, scheduler, map_location=device)
        start_epoch, history = ck["epoch"] + 1, ck.get("history") or []
        stopper.best = ck.get("best_metric")

        es_state = ck.get("early_stopping") or {}
        stopper.bad_epochs = int(es_state.get("bad_epochs", 0))
        stopper.should_stop = bool(es_state.get("should_stop", False))

        if verbose:
            print(
                f"Resumed from epoch {ck['epoch']} "
                f"(best {stopper.best}, bad epochs {stopper.bad_epochs})"
            )

    log_path = out_dir / "history.csv"

    if stopper.should_stop:
        if verbose:
            print("Early stopping was already triggered in the saved checkpoint.")
        return {
            "history": history,
            "best_metric": stopper.best,
            "best_path": str(best_path),
            "last_path": str(last_path),
            "best_epoch": int(max(history, key=lambda r: r["val_dice"])["epoch"]) if history else -1,
            "epochs_run": len(history),
            "train_seconds": time.time() - t_start,
            "peak_gpu_mem_MB": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else float("nan"),
        }

    for epoch in range(start_epoch, epochs):
        t0 = time.time()

        tr = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device,
            train_cfg["amp"], train_cfg.get("grad_clip"), cl
        )
        va = validate(
            model, loaders["val"], criterion, device,
            train_cfg["amp"], train_cfg["threshold"], cl
        )

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": tr["loss"],
            "val_loss": va["loss"],
            "val_dice": va["dice"],
            "val_iou": va["iou"],
            "val_precision": va["precision"],
            "val_recall": va["recall"],
            "seconds": time.time() - t0,
        }
        history.append(row)

        improved = stopper.step(row[es_cfg["monitor"]])

        early_stopping_state = {
            "bad_epochs": stopper.bad_epochs,
            "should_stop": stopper.should_stop,
        }

        if improved:
            save_checkpoint(
                best_path, model, optimizer, scheduler, epoch, stopper.best,
                config_snapshot, history,
                early_stopping=early_stopping_state,
            )

        save_checkpoint(
            last_path, model, optimizer, scheduler, epoch, stopper.best,
            config_snapshot, history,
            early_stopping=early_stopping_state,
        )

        with open(log_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(history)

        if verbose:
            print(
                f"ep {epoch:3d} | lr {lr:.2e} | train {row['train_loss']:.4f} "
                f"| val {row['val_loss']:.4f} | dice {row['val_dice']:.4f} "
                f"iou {row['val_iou']:.4f} "
                f"| {'*best*' if improved else f'no-improve {stopper.bad_epochs}'} "
                f"| {row['seconds']:.1f}s"
            )

        if stopper.should_stop:
            if verbose:
                print(f"Early stopping at epoch {epoch}")
            break

    best_epoch = int(max(history, key=lambda r: r["val_dice"])["epoch"]) if history else -1

    return {
        "history": history,
        "best_metric": stopper.best,
        "best_path": str(best_path),
        "last_path": str(last_path),
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_seconds": time.time() - t_start,
        "peak_gpu_mem_MB": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else float("nan"),
    }
