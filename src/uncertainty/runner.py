
"""Run MC Dropout or TTA uncertainty over a split and save all required outputs.

Per image:
outputs/evaluation/resolution_352/uncertainty_maps/<method>/<model>/<split>/<id>.npz

Saved arrays:
mean    - mean probability
var     - uncertainty variance
entropy - predictive entropy
pred    - standard deterministic probability

Also saves per-image summary CSV, heatmaps and inference timing.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ..evaluation.evaluate import _m, image_rgb, iter_predictions
from ..inference.predict import predict_proba
from ..inference.timing import time_callable, upsert_rows
from ..utils.io import ensure_dir
from ..utils.paths import get_project_root
from .heatmaps import save_uncertainty_panel
from .mc_dropout import mc_dropout_predict
from .tta import tta_predict


def make_method_fn(method: str, model, device, ucfg: dict,
                   amp_cfg: dict = None, seed: int = 42):
    """Returns an uncertainty prediction function."""

    if method == "mc_dropout":
        n = ucfg["mc_dropout"]["n_passes"]

        return (
            lambda x, s=None: mc_dropout_predict(
                model, x, device, n, amp_cfg, seed=s
            ),
            f"mc_dropout_N{n}",
        )

    if method == "tta":
        names = ucfg["tta"]["transforms"]

        predict_fn = lambda z: predict_proba(
            model, z, device, amp_cfg
        )

        return (
            lambda x, s=None: tta_predict(
                predict_fn, x, names, return_stack=False
            ),
            f"tta_{len(names)}",
        )

    raise ValueError(method)


def run_uncertainty(
    method: str,
    model_name: str,
    model,
    split: str,
    cfg: dict,
    ucfg: dict,
    device,
    amp_cfg: dict = None,
    batch_size: int = 8,
    num_workers: int = 0,
    limit: int = None,
    n_figures: int = 8,
    out_root=None,
    seed: int = 42,
    measure_overhead: bool = True,
):
    root = (
        Path(out_root)
        if out_root
        else get_project_root() / "outputs" / "evaluation" / f"resolution_{int(cfg['image_size'])}" / "uncertainty_maps"
    )

    out = ensure_dir(root / method / model_name / split)

    fig_dir = ensure_dir(
        get_project_root()
        / "results"
        / f"resolution_{int(cfg['image_size'])}"
        / "figures"
        / "uncertainty"
        / method
        / model_name
        / split
    )

    fn, setting = make_method_fn(
        method, model, device, ucfg, amp_cfg, seed
    )

    model.eval()

    rows = []
    n_fig = 0

    # Holds predictions for the CURRENT batch only.
    batch_outputs = None
    batch_index = 0

    def predict_fn(x):
        nonlocal batch_outputs, batch_index

        result = fn(x, seed + batch_index)

        det = predict_proba(
            model, x, device, amp_cfg
        ).cpu()

        # Replaces the previous batch instead of accumulating all batches.
        batch_outputs = {
            "mean": result["mean"],
            "var": result["var"],
            "entropy": result["entropy"],
            "det": det,
        }

        batch_index += 1

        # iter_predictions expects a probability tensor.
        return result["mean"]

    iterator = iter_predictions(
        model,
        split,
        cfg,
        device,
        amp_cfg,
        batch_size,
        num_workers,
        limit,
        predict_fn=predict_fn,
    )

    for i, sample in enumerate(iterator):
        if batch_outputs is None:
            raise RuntimeError(
                "Uncertainty predictions were not populated for this batch."
            )

        # iter_predictions yields every image in a batch before
        # requesting predictions for the next batch.
        k = i % batch_size

        var = batch_outputs["var"][k, 0].numpy()
        ent = batch_outputs["entropy"][k, 0].numpy()
        det = batch_outputs["det"][k, 0].numpy()

        mean = sample["prob352"]

        np.savez_compressed(
            out / f"{sample['id']}.npz",
            mean=mean.astype(np.float16),
            var=var.astype(np.float16),
            entropy=ent.astype(np.float16),
            pred=det.astype(np.float16),
        )

        mean_metrics = _m(
            sample["prob"], sample["gt"], 0.5
        )

        det_full = cv2.resize(
            det,
            (sample["orig_size"][1], sample["orig_size"][0]),
            interpolation=cv2.INTER_LINEAR,
        )

        det_metrics = _m(
            det_full, sample["gt"], 0.5
        )

        foreground = mean > 0.5

        rows.append({
            "id": sample["id"],
            "dice_standard": det_metrics["dice"],
            "dice_mean_pred": mean_metrics["dice"],
            "mean_var": float(var.mean()),
            "max_var": float(var.max()),
            "mean_var_pred_fg": (
                float(var[foreground].mean())
                if foreground.any()
                else float("nan")
            ),
            "mean_entropy": float(ent.mean()),
            "pred_fg_ratio": float(foreground.mean()),
        })

        if n_fig < n_figures:
            rgb = image_rgb(split, sample["id"])

            save_uncertainty_panel(
                rgb,
                sample["gt"],
                sample["prob"],
                _upsample(var, sample["orig_size"]),
                fig_dir / f"{sample['id']}.png",
                f"{model_name} | {method} | {sample['id']}",
                vmax=None,
            )

            n_fig += 1

    # Release the final batch after processing the split.
    batch_outputs = None

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)

    cost = {}

    if measure_overhead:
        cost = measure_overhead_row(
            method,
            model_name,
            model,
            device,
            cfg,
            fn,
            setting,
            amp_cfg,
            batch_size,
        )

    return df, cost


def _upsample(a: np.ndarray, size) -> np.ndarray:
    return cv2.resize(
        a.astype(np.float32),
        (size[1], size[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def measure_overhead_row(
    method,
    model_name,
    model,
    device,
    cfg,
    fn,
    setting,
    amp_cfg,
    batch_size,
):
    """Measure uncertainty inference time and GPU memory overhead."""

    sz = cfg["image_size"]
    x = torch.randn(batch_size, 3, sz, sz)

    pf = lambda: predict_proba(model, x, device, amp_cfg)
    uf = lambda: fn(x, 0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_std = (
        time_callable(pf, device, 1, 3) / batch_size * 1000
    )

    mem_std = (
        torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else float("nan")
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_unc = (
        time_callable(uf, device, 1, 3) / batch_size * 1000
    )

    mem_unc = (
        torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else float("nan")
    )

    row = {
        "model": model_name,
        "setting": setting,
        "device": device.type,
        "batch_size": batch_size,
        "ms_per_image": t_unc,
        "standard_ms_per_image": t_std,
        "overhead_x": t_unc / t_std,
        "extra_ms_per_image": t_unc - t_std,
        "peak_gpu_mem_MB": mem_unc,
        "standard_peak_gpu_mem_MB": mem_std,
    }

    upsert_rows(
        get_project_root() / "results" / f"resolution_{int(cfg['image_size'])}" / "inference_performance" / "inference_timing_and_memory.csv",
        [row],
    )

    return row
