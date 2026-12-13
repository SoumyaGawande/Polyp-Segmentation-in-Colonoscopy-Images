"""Resolution-independent summaries of pixel-level uncertainty maps."""
import numpy as np


def image_score(uncertainty: np.ndarray, topk: float = 0.05) -> float:
    """Return the mean uncertainty among the highest-uncertainty pixel fraction."""
    values = uncertainty.ravel()
    count = max(1, int(round(topk * values.size)))
    return float(np.partition(values, -count)[-count:].mean())
