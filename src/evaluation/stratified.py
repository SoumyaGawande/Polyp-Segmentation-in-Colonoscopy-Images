"""Stratified performance analysis (workflow sections 4, 5, 10).

* polyp descriptors   : size (foreground fraction), irregularity (1 - solidity), #components
* image descriptors   : illumination (mean grey level), contrast (std of grey), sharpness (variance of the
                        Laplacian = image quality / blur), polyp-vs-background contrast, saturation
* size strata         : small / medium / large polyps  (thresholds in configs/project_defaults.yaml -> analysis)
* irregular polyps    : solidity below a threshold
* factor analysis     : Spearman(descriptor, Dice) and low/mid/high tertile tables - tertile edges are computed on the
                        POOLED Kvasir+CVC descriptors so the bins mean the same thing in both datasets
* dataset shift       : how the descriptors differ between Kvasir-SEG test and CVC-ClinicDB
"""
import cv2
import numpy as np
import pandas as pd
from scipy import stats as sps

FACTORS = ("brightness", "contrast", "sharpness", "polyp_contrast", "saturation", "fg_ratio", "irregularity")
METRIC_COLS = ("dice", "iou", "precision", "recall", "boundary_iou", "hd95")


def polyp_descriptors(gt: np.ndarray) -> dict:
    g = (gt > 0).astype(np.uint8)
    area = int(g.sum())
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
    if area == 0:
        return {"fg_ratio": 0.0, "solidity": 1.0, "irregularity": 0.0, "n_components": 0}
    cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = np.concatenate(cnts)
    hull = cv2.contourArea(cv2.convexHull(pts))
    sol = float(min(1.0, area / hull)) if hull > 0 else 1.0
    return {"fg_ratio": area / g.size, "solidity": sol, "irregularity": 1.0 - sol, "n_components": int(n_cc - 1)}


def image_descriptors(rgb: np.ndarray, gt: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    g = gt > 0
    # ignore the black endoscope border when measuring illumination / contrast
    valid = gray > 15
    gv = gray[valid] if valid.sum() > 100 else gray.ravel()
    inside, outside = gray[g & valid], gray[~g & valid]
    pc = abs(float(inside.mean()) - float(outside.mean())) if inside.size and outside.size else float("nan")
    return {"brightness": float(gv.mean()), "contrast": float(gv.std()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_32F).var()), "polyp_contrast": pc,
            "saturation": float(hsv[..., 1][valid].mean()) if valid.any() else float(hsv[..., 1].mean())}


def size_class(fg_ratio: float, small_max: float, large_min: float) -> str:
    return "small" if fg_ratio < small_max else ("large" if fg_ratio >= large_min else "medium")


def add_strata(df: pd.DataFrame, small_max: float = 0.05, large_min: float = 0.20, irregular_below: float = 0.85) -> pd.DataFrame:
    df = df.copy()
    df["size_class"] = [size_class(v, small_max, large_min) for v in df["fg_ratio"]]
    df["shape_class"] = np.where(df["solidity"] < irregular_below, "irregular", "regular")
    return df


def stratum_table(per_image: pd.DataFrame, by: str, metrics=METRIC_COLS) -> pd.DataFrame:
    """per_image: columns model, split, <by>, metrics... -> mean (+std, n) per model / split / stratum."""
    cols = [m for m in metrics if m in per_image]
    g = per_image.groupby(["model", "split", by])
    out = g[cols].mean().add_suffix("_mean")
    out["dice_std"] = g["dice"].std(ddof=1)
    out["n"] = g.size()
    return out.reset_index()


def dataset_shift_factor_correlationss(per_image: pd.DataFrame, factors=FACTORS) -> pd.DataFrame:
    rows = []
    for (model, split), g in per_image.groupby(["model", "split"]):
        for f in factors:
            ok = g[[f, "dice"]].dropna()
            if len(ok) > 5 and ok[f].nunique() > 1:
                rho, p = sps.spearmanr(ok[f], ok["dice"])
                rows.append({"model": model, "split": split, "factor": f, "spearman_rho_vs_dice": float(rho),
                             "p_value": float(p), "n": len(ok)})
    return pd.DataFrame(rows)


def tertile_table(per_image: pd.DataFrame, factors=FACTORS) -> pd.DataFrame:
    """Dice in the low / mid / high third of every factor. Edges from the pooled datasets (comparable bins)."""
    rows = []
    for f in factors:
        pool = per_image.drop_duplicates(["split", "id"])[f].dropna()
        if pool.nunique() < 3:
            continue
        lo, hi = np.quantile(pool, [1 / 3, 2 / 3])
        b = pd.cut(per_image[f], [-np.inf, lo, hi, np.inf], labels=["low", "mid", "high"])
        t = per_image.assign(_bin=b).groupby(["model", "split", "_bin"], observed=True)["dice"].agg(["mean", "count"]).reset_index()
        t.insert(2, "factor", f)
        t["edge_lo"], t["edge_hi"] = lo, hi
        rows.append(t.rename(columns={"_bin": "bin", "mean": "dice_mean", "count": "n"}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def dataset_shift_table(desc: pd.DataFrame, a: str = "kvasir_test", b: str = "cvc_external", factors=FACTORS) -> pd.DataFrame:
    """Mean of every descriptor in dataset a vs b + Mann-Whitney U test (is the external set really different?)."""
    rows = []
    A, B = desc[desc.split == a], desc[desc.split == b]
    for f in factors:
        x, y = A[f].dropna(), B[f].dropna()
        if len(x) and len(y):
            p = float(sps.mannwhitneyu(x, y).pvalue) if (x.nunique() + y.nunique()) > 2 else float("nan")
            rows.append({"factor": f, f"{a}_mean": float(x.mean()), f"{b}_mean": float(y.mean()),
                         "difference": float(y.mean() - x.mean()), "mannwhitney_p": p})
    return pd.DataFrame(rows)
