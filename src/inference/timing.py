"""Inference time, throughput, GPU memory, parameter count and FLOPs."""
import time

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from ..training.trainer import autocast_ctx


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def time_callable(fn, device, n_warmup: int = 3, n_iter: int = 10) -> float:
    """Mean seconds per call, with warm-up and CUDA synchronisation."""
    for _ in range(n_warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / n_iter


@torch.no_grad()
def measure_model(model, device, image_size: int = 352, big_batch: int = 16, amp_cfg: dict = None,
                  n_warmup: int = 3, n_iter: int = 10) -> dict:
    """Standard (single deterministic pass) cost of a model."""
    device = torch.device(device)
    model = model.to(device).eval()
    amp = amp_cfg or {"enabled": False}
    x1 = torch.randn(1, 3, image_size, image_size, device=device)
    xb = torch.randn(big_batch, 3, image_size, image_size, device=device)

    def run(x):
        with autocast_ctx(device, amp):
            return model(x)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t1 = time_callable(lambda: run(x1), device, n_warmup, n_iter)
    tb = time_callable(lambda: run(xb), device, n_warmup, max(2, n_iter // 2))
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else float("nan")
    with FlopCounterMode(display=False) as fc:
        run(x1)
    return {"device": device.type, "image_size": image_size,
            "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
            "gflops_per_image": fc.get_total_flops() / 1e9,
            "ms_per_image_bs1": t1 * 1000, "images_per_s_bs%d" % big_batch: big_batch / tb,
            "peak_gpu_mem_MB": peak}


def upsert_rows(csv_path, rows: list, keys=("model", "setting")) -> pd.DataFrame:
    """Add/replace rows in a results CSV (so re-running a script never duplicates rows)."""
    from pathlib import Path
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        key_new = new[list(keys)].astype(str).agg("|".join, axis=1)
        key_old = old[list(keys)].astype(str).agg("|".join, axis=1)
        old = old[~key_old.isin(set(key_new))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(csv_path, index=False)
    return new
