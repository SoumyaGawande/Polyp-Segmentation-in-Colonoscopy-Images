"""Shared driver for Dec 11 (internal) and Dec 12 (external) evaluation of the three models."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..inference.load import load_trained_model
from ..inference.timing import measure_model, upsert_rows
from ..utils.io import ensure_dir, file_sha256, save_json
from ..utils.paths import get_project_root
from ..visualization.overlays import save_prediction_panel
from .compare_models import pairwise_tests, summary_table, to_markdown
from .evaluate import evaluate_model, image_rgb, iter_predictions

ROOT_FN = get_project_root


def evaluate_models_on_split(model_names, split: str, tag: str, cfg: dict, device, amp_fn,
                             batch_size=16, num_workers=0, limit=None, n_figures=6, n_failure_figs=4,
                             frozen=False, measure_timing=True):
    """tag = 'kvasir_test' | 'cvc_external'. Writes tables, predictions, figures and failure cases.
    Returns ({model: summary}, {model: per-image df})."""
    root = ROOT_FN()
    size = int(cfg["image_size"])
    results_root = root / "results" / f"resolution_{size}"
    eval_root = root / "outputs" / "evaluation" / f"resolution_{size}"
    tables = ensure_dir(results_root / "tables")
    figs = ensure_dir(results_root / "figures" / "evaluation" / tag)
    summaries, per_image = {}, {}
    for name in model_names:
        ckpt = None if frozen and size == 352 else (
            root / "outputs" / "training" / f"resolution_{size}" / "runs" /
            f"{name}_baseline_seed-42_size-{size}" / "best.pt" if size != 352 else None
        )
        model, ck = load_trained_model(name, ckpt, device, frozen=frozen and size == 352)
        amp = amp_fn(name)
        pred_dir = eval_root / "predictions" / split / name
        summ, df = evaluate_model(model, split, cfg, device, amp, batch_size, num_workers, limit, pred_dir=pred_dir)
        summ["checkpoint_epoch"], summ["checkpoint_val_dice"] = ck["epoch"], ck["best_metric"]
        summaries[name], per_image[name] = summ, df
        df.to_csv(tables / f"{tag}_{name}_per_image.csv", index=False)
        print(f"[{tag}] {name:14s} " + " ".join(f"{k} {summ[k]:.4f}" for k in ("dice", "iou", "precision", "recall")))
        if measure_timing:
            t = measure_model(model, device, cfg["image_size"], amp_cfg=amp)
            upsert_rows(results_root / "inference_performance" / "inference_timing_and_memory.csv", [{"model": name, "setting": "standard", **t}])
        # figures: best / median / worst by Dice + failure cases
        order = df.sort_values("dice")
        pick = list(dict.fromkeys(list(order.id.head(n_figures // 2)) + list(order.id.tail(n_figures - n_figures // 2))))
        _panels(model, name, split, pick, df, cfg, device, amp, ensure_dir(figs / name))
        for ftype in ("missed", "false_positive", "partial_miss", "boundary_error"):
            ids = list(df[df.failure_type == ftype].sort_values("dice").id.head(n_failure_figs))
            if ids:
                _panels(model, name, split, ids, df, cfg, device, amp,
                        ensure_dir(results_root / "failure_analysis" / "cases" / f"{tag}_{name}" / ftype))
        del model

    # comparison tables
    summ_df = summary_table(per_image)
    summ_df.to_csv(tables / f"{tag}_summary.csv", index=False)
    (tables / f"{tag}_summary.md").write_text(to_markdown(summ_df[["model", "n", "dice", "iou", "precision", "recall"]]))
    if len(per_image) > 1:
        pairwise_tests(per_image).to_csv(tables / f"{tag}_pairwise_dice_tests.csv", index=False)
    fail = pd.DataFrame({n: d.failure_type.value_counts() for n, d in per_image.items()}).fillna(0).astype(int)
    fail.index.name = "failure_type"
    fail.to_csv(tables / f"{tag}_failure_summary.csv")
    from ..visualization.plots import metric_bar_chart
    metric_bar_chart(summ_df, figs / f"{tag}_comparison.png", f"{tag.capitalize()} evaluation ({split})")
    save_json(summaries, tables / f"{tag}_summary.json")
    return summaries, per_image


def _panels(model, name, split, ids, df, cfg, device, amp, out_dir):
    for s in iter_predictions(model, split, cfg, device, amp, batch_size=len(ids), ids=ids):
        row = df[df.id.astype(str) == s["id"]].iloc[0]
        save_prediction_panel(image_rgb(split, s["id"]), s["gt"], (s["prob"] > 0.5).astype(np.uint8),
                              out_dir / f"{s['id']}.png", f"{name} {s['id']}",
                              {"Dice": row.dice, "IoU": row.iou})


def freeze_checkpoints(model_names, metrics: dict = None, image_size: int = 352):
    """Copy the selected resolution's seed-42 baseline checkpoints into the demo folder."""
    root = ROOT_FN()
    manifest = {}
    for name in model_names:
        src = (root / "outputs" / "training" / "resolution_352" / "checkpoints" / name / "best.pt"
               if image_size == 352 else root / "outputs" / "training" / "resolution_448" / "runs" /
               f"{name}_baseline_seed-42_size-448" / "best.pt")
        frozen_root = root / "outputs" / "demo" / "frozen_checkpoints"
        if image_size != 352:
            frozen_root = frozen_root / f"resolution_{image_size}"
        dst = ensure_dir(frozen_root / name) / "best.pt"
        shutil.copy2(src, dst)
        manifest[name] = {"sha256": file_sha256(dst), "bytes": dst.stat().st_size,
                          **({"internal_test": {k: metrics[name][k] for k in ("dice", "iou", "precision", "recall")}}
                             if metrics and name in metrics else {})}
    save_json(manifest, frozen_root / "MANIFEST.json")
    return manifest
