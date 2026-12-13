"""Cross-model error analysis (workflow section 10)."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..visualization.overlays import overlay_masks


def wide_dice(per: pd.DataFrame) -> pd.DataFrame:
    """long per-image table (model, split, id, dice) -> one row per (split, id), one dice column per model."""
    w = per.pivot_table(index=["split", "id"], columns="model", values="dice").dropna()
    return w


def all_models_poor(per: pd.DataFrame, poor: float) -> pd.DataFrame:
    w = wide_dice(per)
    out = w[(w < poor).all(axis=1)].copy()
    out["mean_dice"] = out.mean(axis=1)
    return out.sort_values("mean_dice").reset_index()


def one_model_better(per: pd.DataFrame, margin: float) -> pd.DataFrame:
    """Images where one model beats EVERY other model by `margin` Dice."""
    w = wide_dice(per)
    rows = []
    for (split, id_), r in w.iterrows():
        best = r.idxmax()
        second = r.drop(best).max()
        if r[best] - second >= margin:
            rows.append({"split": split, "id": id_, "winner": best, "winner_dice": r[best],
                         "runner_up_dice": second, "margin": r[best] - second, **{f"dice_{m}": r[m] for m in w.columns}})
    return pd.DataFrame(rows).sort_values("margin", ascending=False) if rows else pd.DataFrame()


def failure_patterns(per: pd.DataFrame) -> pd.DataFrame:
    """failure_type x model x split counts + mean Dice of each category."""
    g = per.groupby(["split", "model", "failure_type"])["dice"].agg(["count", "mean"]).reset_index()
    g.columns = ["split", "model", "failure_type", "n_images", "mean_dice"]
    g["share_%"] = 100 * g["n_images"] / g.groupby(["split", "model"])["n_images"].transform("sum")
    return g


def error_region_stats(per: pd.DataFrame) -> pd.DataFrame:
    """False-positive regions and missed polyps per model/split."""
    g = per.groupby(["split", "model"])
    return pd.DataFrame({
        "images_with_fp": g["n_fp_regions"].apply(lambda s: int((s > 0).sum())),
        "mean_fp_area_frac": g["fp_area_frac"].mean(),
        "images_with_missed_polyp": g["n_missed_polyps"].apply(lambda s: int((s > 0).sum())),
        "mean_boundary_f1": g["boundary_f1"].mean(),
        "n": g.size()}).reset_index()


def _png(path):
    if path is None or not path.exists():
        return None
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return None if m is None else (m > 127).astype(np.uint8)


def comparison_panel(rgb, gt, preds: dict, path, title="", extras: dict = None):
    """Row: original | ground truth | one overlay per model (green = GT, yellow = prediction) | optional extras
    (name -> RGB image, e.g. refined prediction or uncertainty heatmap)."""
    extras = extras or {}
    n = 2 + len(preds) + len(extras)
    fig, ax = plt.subplots(1, n, figsize=(3.2 * n, 3.4))
    ax[0].imshow(rgb); ax[0].set_title("Original", fontsize=9)
    ax[1].imshow(gt, cmap="gray", vmin=0, vmax=1); ax[1].set_title("Ground truth", fontsize=9)
    for k, (name, p) in enumerate(preds.items(), start=2):
        h, w = gt.shape
        p = p if p.shape == gt.shape else cv2.resize(p, (w, h), interpolation=cv2.INTER_NEAREST)
        d = (2 * (p & gt).sum() + 1e-7) / (p.sum() + gt.sum() + 1e-7)
        ax[k].imshow(overlay_masks(rgb, gt, p)); ax[k].set_title(f"{name}  Dice {d:.2f}", fontsize=9)
    for k, (name, img) in enumerate(extras.items(), start=2 + len(preds)):
        ax[k].imshow(img); ax[k].set_title(name, fontsize=9)
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
