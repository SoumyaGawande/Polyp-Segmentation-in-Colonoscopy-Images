"""Does uncertainty point at real segmentation errors? (Dec 13)

Pixel level : uncertainty vs error map  -> Pearson / Spearman correlation, AUROC, AUPRC
Image level : image-level uncertainty vs Dice -> Spearman, AUROC for 'poor segmentation', risk-coverage curve
Error map   : (mean prediction > 0.5) != ground truth, at model resolution (352x352).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.dataset import build_dataset
from .scoring import image_score
from ..utils.paths import get_project_root


def load_uncertainty_samples(method: str, model_name: str, split: str, cfg: dict, root=None, limit: int = None) -> list:
    """Read uncertainty maps (+ ground truth) at cfg['image_size']."""
    root = Path(root) if root else get_project_root() / "outputs" / "evaluation" / f"resolution_{int(cfg['image_size'])}" / "uncertainty_maps"
    folder = root / method / model_name / split
    files = sorted(folder.glob("*.npz"))
    if limit:
        files = files[:limit]
    if not files:
        raise FileNotFoundError(f"no uncertainty maps in {folder} - run the matching MC Dropout/TTA scripts first")
    ds = build_dataset(split, cfg, train=False)
    index = {str(i): k for k, i in enumerate(ds.df.id)}
    out = []
    for f in files:
        z = np.load(f)
        out.append({"id": f.stem, "prob": z["mean"].astype(np.float32), "unc": z["var"].astype(np.float32),
                    "entropy": z["entropy"].astype(np.float32), "gt": ds[index[f.stem]]["mask"][0].numpy()})
    return out


def dice_of(prob, gt, thr=0.5) -> float:
    p, g = prob > thr, gt > 0.5
    return float((2 * (p & g).sum() + 1e-7) / (p.sum() + g.sum() + 1e-7))


def pixel_reliability(samples: list, key: str = "unc", n_per_image: int = 4000, seed: int = 42) -> dict:
    """Pooled (sub-sampled) pixel-level statistics of uncertainty as an error detector."""
    rng = np.random.default_rng(seed)
    u, e = [], []
    for s in samples:
        err = ((s["prob"] > 0.5) != (s["gt"] > 0.5)).ravel()
        un = s[key].ravel()
        idx = rng.choice(un.size, size=min(n_per_image, un.size), replace=False)
        u.append(un[idx]); e.append(err[idx])
    u, e = np.concatenate(u), np.concatenate(e).astype(int)
    out = {"n_pixels": len(u), "error_rate": float(e.mean())}
    if e.min() == e.max():                       # no errors (or all errors): metrics undefined
        return {**out, "pearson": np.nan, "spearman": np.nan, "auroc": np.nan, "auprc": np.nan,
                "mean_unc_error": np.nan, "mean_unc_correct": np.nan}
    out.update(pearson=float(sps.pearsonr(u, e)[0]), spearman=float(sps.spearmanr(u, e)[0]),
               auroc=float(roc_auc_score(e, u)), auprc=float(average_precision_score(e, u)),
               mean_unc_error=float(u[e == 1].mean()), mean_unc_correct=float(u[e == 0].mean()))
    return out


def image_reliability(samples: list, topk: float = 0.05, poor_dice=(0.7, 0.8, 0.9), key: str = "unc") -> tuple:
    """-> (per-image DataFrame, summary dict). Image uncertainty = mean of the top-k % pixels (and the plain mean)."""
    rows = [{"id": s["id"], "dice": dice_of(s["prob"], s["gt"]), "score_topk": image_score(s[key], topk),
             "score_mean": float(s[key].mean())} for s in samples]
    df = pd.DataFrame(rows)
    out = {"n_images": len(df)}
    for sc in ("score_topk", "score_mean"):
        out[f"spearman_{sc}_vs_1-dice"] = float(sps.spearmanr(df[sc], 1 - df["dice"])[0])
        for t in poor_dice:
            poor = (df["dice"] < t).astype(int)
            out[f"auroc_{sc}_poor<{t}"] = float(roc_auc_score(poor, df[sc])) if 0 < poor.sum() < len(poor) else np.nan
            out[f"n_poor<{t}"] = int(poor.sum())
    return df, out


def risk_coverage(df: pd.DataFrame, score: str = "score_topk") -> pd.DataFrame:
    """Selective prediction: keep the most certain x % of images and report their mean Dice.
    A useful uncertainty makes mean Dice of the retained set FALL as coverage grows."""
    d = df.sort_values(score)
    cov = np.arange(1, len(d) + 1) / len(d)
    return pd.DataFrame({"coverage": cov, "mean_dice_retained": np.cumsum(d["dice"].values) / np.arange(1, len(d) + 1)})


def selective_table(df: pd.DataFrame, score: str = "score_topk", coverages=(1.0, 0.9, 0.8, 0.7, 0.5)) -> pd.DataFrame:
    """Selective prediction: reject the most uncertain (1-coverage) images and report the Dice of the rest.
    oracle = reject the images with the truly lowest Dice (upper bound); random = no information (= overall mean).
    aurc = area under the risk-coverage curve (risk = 1 - Dice of the kept set; LOWER is better)."""
    d = df.sort_values(score)
    dice_sorted = d["dice"].values
    n = len(d)
    oracle = np.sort(df["dice"].values)[::-1]
    rc = np.cumsum(dice_sorted) / np.arange(1, n + 1)
    rc_oracle = np.cumsum(oracle) / np.arange(1, n + 1)
    aurc, aurc_oracle = float(np.mean(1 - rc)), float(np.mean(1 - rc_oracle))
    rows = []
    for c in coverages:
        k = max(1, int(round(c * n)))
        rows.append({"coverage": c, "n_kept": k, "dice_kept": float(rc[k - 1]), "dice_oracle": float(rc_oracle[k - 1]),
                     "dice_random": float(df["dice"].mean()), "aurc": aurc, "aurc_oracle": aurc_oracle})
    return pd.DataFrame(rows)
