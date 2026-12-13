"""Statistics for the paper: bootstrap confidence intervals and paired tests on per-image scores."""
import numpy as np
from scipy import stats as sps


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap CI of the MEAN. Returns (mean, lo, hi)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_wilcoxon(a, b) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired per-image scores (a vs b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"mean_diff": 0.0, "p_value": 1.0, "n": len(a)}
    return {"mean_diff": float(d.mean()), "p_value": float(sps.wilcoxon(a, b).pvalue), "n": len(a)}


def holm_correction(p_values) -> list:
    """Holm-Bonferroni adjusted p-values (for the 3 pairwise model comparisons)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()
