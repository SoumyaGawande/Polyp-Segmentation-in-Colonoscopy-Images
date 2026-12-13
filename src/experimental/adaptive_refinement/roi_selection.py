"""Uncertain-region -> ROI boxes.

threshold -> connected components -> remove insignificant blobs -> merge nearby blobs -> context margin
-> (optional) square crop -> merge overlapping boxes -> keep the max_rois most uncertain.
All sizes in the config are fractions of the image, boxes are in pixel coordinates (x0, y0, x1, y1), x1/y1 exclusive.
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass
class ROI:
    x0: int
    y0: int
    x1: int
    y1: int
    score: float = 0.0          # uncertainty mass inside the region (used for ranking)

    @property
    def w(self): return self.x1 - self.x0

    @property
    def h(self): return self.y1 - self.y0

    @property
    def area(self): return self.w * self.h

    def as_dict(self): return asdict(self)


def threshold_uncertainty(unc: np.ndarray, thr: float) -> np.ndarray:
    return (unc > thr).astype(np.uint8)


def _clamp_box(x0, y0, x1, y1, W, H):
    return max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))


def _make_square(x0, y0, x1, y1, W, H, min_side):
    side = min(max(x1 - x0, y1 - y0, min_side), max(W, H))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = min(side, W), min(side, H)           # cannot exceed the image
    nx0 = int(round(min(max(cx - bw / 2, 0), W - bw)))
    ny0 = int(round(min(max(cy - bh / 2, 0), H - bh)))
    return nx0, ny0, nx0 + int(bw), ny0 + int(bh)


def merge_overlapping(rois: list) -> list:
    """Union of any two boxes that overlap (repeat until stable)."""
    rois = list(rois)
    changed = True
    while changed:
        changed = False
        for i in range(len(rois)):
            for j in range(i + 1, len(rois)):
                a, b = rois[i], rois[j]
                if a.x0 < b.x1 and b.x0 < a.x1 and a.y0 < b.y1 and b.y0 < a.y1:
                    rois[i] = ROI(min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1), a.score + b.score)
                    del rois[j]
                    changed = True
                    break
            if changed:
                break
    return rois


def rois_from_mask(mask: np.ndarray, score_map: np.ndarray, roi_cfg: dict) -> list:
    """mask: binary HxW 'needs attention' map. Returns ROIs sorted by score (best first), at most max_rois."""
    H, W = mask.shape
    c = roi_cfg
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros_like(mask, dtype=bool)
    for k in range(1, n):                                           # remove insignificant regions
        if stats[k, cv2.CC_STAT_AREA] >= c["min_area_frac"] * H * W:
            keep |= lab == k
    if not keep.any():
        return []
    d = max(1, int(round(c["merge_dist_frac"] * max(H, W))))        # merge nearby regions
    dil = cv2.dilate(keep.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)))
    ng, glab, _, _ = cv2.connectedComponentsWithStats(dil, connectivity=8)
    rois = []
    min_side = c["min_side_frac"] * min(H, W)
    for g in range(1, ng):
        reg = keep & (glab == g)
        if not reg.any():
            continue
        ys, xs = np.where(reg)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        m = max(c["min_margin_frac"] * min(H, W), c["margin_frac"] * max(x1 - x0, y1 - y0))   # context margin
        x0, y0, x1, y1 = _clamp_box(x0 - m, y0 - m, x1 + m, y1 + m, W, H)
        if c.get("square", True):
            x0, y0, x1, y1 = _make_square(x0, y0, x1, y1, W, H, min_side)
        elif min(x1 - x0, y1 - y0) < min_side:
            x0, y0, x1, y1 = _make_square(x0, y0, x1, y1, W, H, min_side)
        rois.append(ROI(x0, y0, x1, y1, float(score_map[reg].sum())))
    rois = merge_overlapping(rois)
    rois.sort(key=lambda r: -r.score)
    return rois[: c["max_rois"]]


def select_rois(unc: np.ndarray, thr: float, roi_cfg: dict) -> list:
    """Uncertainty-guided ROI selection."""
    return rois_from_mask(threshold_uncertainty(unc, thr), unc, roi_cfg)


def processed_area_fraction(rois: list, H: int, W: int) -> float:
    m = np.zeros((H, W), bool)
    for r in rois:
        m[r.y0:r.y1, r.x0:r.x1] = True
    return float(m.mean())
