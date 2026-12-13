"""Model comparison tables: mean +/- std, bootstrap CIs, paired Wilcoxon (Holm-corrected)."""
import itertools

import pandas as pd

from .stats import bootstrap_ci, holm_correction, paired_wilcoxon

METRICS = ("dice", "iou", "precision", "recall")
EXTRA = ("boundary_iou", "boundary_f1", "hd95")        # boundary-quality metrics (hd95: lower is better)


def summary_table(per_image: dict) -> pd.DataFrame:
    """per_image: {model: per-image DataFrame} -> one row per model, 'mean [lo, hi]' CIs."""
    rows = []
    for name, df in per_image.items():
        r = {"model": name, "n": len(df)}
        for k in METRICS:
            mean, lo, hi = bootstrap_ci(df[k].values)
            r[k] = mean
            r[k + "_ci_lo"], r[k + "_ci_hi"] = lo, hi
            r[k + "_std"] = float(df[k].std(ddof=1))
        for k in EXTRA:
            if k in df:
                mean, lo, hi = bootstrap_ci(df[k].values)
                r[k], r[k + "_ci_lo"], r[k + "_ci_hi"], r[k + "_std"] = mean, lo, hi, float(df[k].std(ddof=1))
        rows.append(r)
    return pd.DataFrame(rows)


def pairwise_tests(per_image: dict, metric: str = "dice") -> pd.DataFrame:
    """Paired Wilcoxon on per-image scores for every model pair (rows aligned by image id)."""
    rows = []
    for a, b in itertools.combinations(per_image, 2):
        m = per_image[a][["id", metric]].merge(per_image[b][["id", metric]], on="id", suffixes=("_a", "_b"))
        t = paired_wilcoxon(m[metric + "_a"], m[metric + "_b"])
        rows.append({"model_a": a, "model_b": b, "metric": metric, **t})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm_correction(df["p_value"].values)
    return df


def to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)
