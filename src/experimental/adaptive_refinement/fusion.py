"""Blend refined crop predictions into the full-image prediction.

weighted : feathered window (1 in the middle, ramping to 0 at the crop edge) * alpha  -> smooth seams;
           pixels outside every ROI keep the ORIGINAL prediction exactly.
replace  : direct crop replacement (hard paste) - the ablation baseline.
"""
import numpy as np


def feather_window(h: int, w: int, feather_frac: float) -> np.ndarray:
    """(h,w) in (0,1]; plateau 1, linear ramp over feather_frac * min(h,w) at the border."""
    f = max(1, int(round(feather_frac * min(h, w))))
    ry = np.minimum(np.arange(h) + 1, np.arange(h)[::-1] + 1) / f
    rx = np.minimum(np.arange(w) + 1, np.arange(w)[::-1] + 1) / f
    return np.clip(np.minimum.outer(ry, rx), 0.0, 1.0).astype(np.float32)


def fuse(prob0: np.ndarray, rois: list, crop_probs: list, mode: str = "weighted",
         alpha: float = 0.85, feather_frac: float = 0.25) -> np.ndarray:
    """prob0 (H,W) original-resolution probability; crop_probs[i] has the shape of rois[i]."""
    if not rois:
        return prob0.copy()
    H, W = prob0.shape
    if mode == "replace":
        out = prob0.copy()
        for r, p in zip(rois, crop_probs):
            out[r.y0:r.y1, r.x0:r.x1] = p
        return out
    if mode != "weighted":
        raise ValueError(mode)
    wsum, psum = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    for r, p in zip(rois, crop_probs):
        w = feather_window(r.h, r.w, feather_frac) * alpha
        wsum[r.y0:r.y1, r.x0:r.x1] += w
        psum[r.y0:r.y1, r.x0:r.x1] += w * p
    cover = np.clip(wsum, 0, 1)
    refined = psum / np.maximum(wsum, 1e-8)
    return (1 - cover) * prob0 + cover * refined          # cover == 0 -> prob0 untouched
