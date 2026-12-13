"""Comparison methods for Dec 15: random ROIs, boundary-based ROIs, full-image second pass."""
import cv2
import numpy as np

from .roi_selection import ROI, rois_from_mask


def random_rois(reference: list, H: int, W: int, rng: np.random.Generator) -> list:
    """Same number and sizes as the uncertainty-guided ROIs, uniformly random positions (equal compute)."""
    out = []
    for r in reference:
        w, h = min(r.w, W), min(r.h, H)
        x0, y0 = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        out.append(ROI(x0, y0, x0 + w, y0 + h, 0.0))
    return out


def boundary_rois(prob0: np.ndarray, roi_cfg: dict, band_frac: float = 0.02, thr: float = 0.5) -> list:
    """ROIs around the predicted object boundary (the classic 'refine the edges' heuristic).
    The band is `band_frac * max(H,W)` wide; the same size filters / margins / max_rois as the uncertainty ROIs."""
    H, W = prob0.shape
    m = (prob0 > thr).astype(np.uint8)
    if m.sum() == 0:
        return []
    k = max(1, int(round(band_frac * max(H, W))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    band = cv2.dilate(m, ker) - cv2.erode(m, ker)
    return rois_from_mask(band, band.astype(np.float32), roi_cfg)


def full_image_second_pass(predictor_hi, rgb: np.ndarray, prob0: np.ndarray) -> np.ndarray:
    """Second inference over the WHOLE image at a higher input resolution, averaged with the first pass."""
    return 0.5 * (prob0 + predictor_hi(rgb))
