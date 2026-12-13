"""Failure analysis on a (prediction, ground truth) pair: missed polyps, false positives and
inaccurate boundaries. All inputs are binary uint8 HxW masks at ORIGINAL resolution.

Definitions (documented so the paper can quote them):
  missed polyp      : a GT connected component of which < 10 % is covered by the prediction
  false-positive    : a predicted connected component with ZERO overlap with the GT whose area is
                      >= 0.1 % of the image
  boundary quality  : boundary F1 with a tolerance of max(2, 1 % of the image diagonal) pixels
  boundary_error    : the polyp is found (Dice >= 0.5) but boundary F1 < 0.6
"""
import cv2
import numpy as np

MISS_COVER_THR = 0.10
FP_MIN_AREA_FRAC = 0.001
BOUNDARY_F1_THR = 0.60


def _boundary(m: np.ndarray) -> np.ndarray:
    er = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=1)
    return (m.astype(bool) & ~er.astype(bool)).astype(np.uint8)


def _erode_padded(m: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Erode with the image border counted as background, so a mask touching the border still has a contour there."""
    r = max(k.shape) // 2 + 1
    p = cv2.copyMakeBorder(m.astype(np.uint8), r, r, r, r, cv2.BORDER_CONSTANT, value=0)
    return cv2.erode(p, k)[r:-r, r:-r]


def _contour(m: np.ndarray) -> np.ndarray:
    m = (m > 0).astype(np.uint8)
    return (m.astype(bool) & ~_erode_padded(m, np.ones((3, 3), np.uint8)).astype(bool)).astype(np.uint8)


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tol: int = None) -> float:
    if pred.sum() == 0 or gt.sum() == 0:
        return 1.0 if pred.sum() == gt.sum() else 0.0
    h, w = gt.shape
    tol = tol or max(2, int(round(0.01 * np.hypot(h, w))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    pb, gb = _boundary(pred), _boundary(gt)
    prec = (pb.astype(bool) & cv2.dilate(gb, k).astype(bool)).sum() / max(pb.sum(), 1)
    rec = (gb.astype(bool) & cv2.dilate(pb, k).astype(bool)).sum() / max(gb.sum(), 1)
    return float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _surface_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance (pixels) from every boundary pixel of `a` to the nearest boundary pixel of `b`."""
    ba, bb = _contour(a), _contour(b)
    dist_to_b = cv2.distanceTransform((1 - bb).astype(np.uint8), cv2.DIST_L2, 3)
    return dist_to_b[ba.astype(bool)]


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """Symmetric 95th-percentile Hausdorff distance in pixels (lower = better).
    Convention: both empty -> 0; exactly one empty -> the image diagonal (worst-case penalty)."""
    pred, gt = (pred > 0).astype(np.uint8), (gt > 0).astype(np.uint8)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float(np.hypot(*gt.shape))
    d = np.concatenate([_surface_distances(pred, gt), _surface_distances(gt, pred)])
    return float(np.percentile(d, 95))


def boundary_iou(pred: np.ndarray, gt: np.ndarray, d: int = None) -> float:
    """Boundary IoU (Cheng et al. 2021): IoU of the two masks restricted to a band of width d pixels
    inside their contours (d = 2 % of the image diagonal by default). both empty -> 1."""
    pred, gt = (pred > 0).astype(np.uint8), (gt > 0).astype(np.uint8)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    d = d or max(1, int(round(0.02 * np.hypot(*gt.shape))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))

    def band(m):
        return (m.astype(bool) & ~_erode_padded(m, k).astype(bool))
    bp, bg = band(pred), band(gt)
    inter, union = (bp & bg).sum(), (bp | bg).sum()
    return float(inter / union) if union else 1.0


def analyze(pred: np.ndarray, gt: np.ndarray) -> dict:
    pred, gt = (pred > 0).astype(np.uint8), (gt > 0).astype(np.uint8)
    area = pred.size
    n_gt, gt_lab = cv2.connectedComponents(gt)
    n_pr, pr_lab = cv2.connectedComponents(pred)
    n_missed = 0
    for k in range(1, n_gt):
        comp = gt_lab == k
        if (pred[comp] > 0).mean() < MISS_COVER_THR:
            n_missed += 1
    fp_regions, fp_area = 0, 0
    for k in range(1, n_pr):
        comp = pr_lab == k
        if gt[comp].sum() == 0 and comp.sum() >= FP_MIN_AREA_FRAC * area:
            fp_regions += 1
            fp_area += int(comp.sum())
    inter = float((pred & gt).sum())
    dice = (2 * inter + 1e-7) / (pred.sum() + gt.sum() + 1e-7)
    bf1 = boundary_f1(pred, gt)
    missed_image = (pred.sum() == 0 and gt.sum() > 0) or dice < 0.1
    if missed_image:
        cat = "missed"
    elif fp_regions > 0:
        cat = "false_positive"
    elif n_missed > 0:
        cat = "partial_miss"
    elif dice >= 0.5 and bf1 < BOUNDARY_F1_THR:
        cat = "boundary_error"
    else:
        cat = "ok"
    return {"n_gt_polyps": n_gt - 1, "n_missed_polyps": n_missed, "n_fp_regions": fp_regions,
            "fp_area_frac": fp_area / area, "boundary_f1": bf1, "hd95": hd95(pred, gt),
            "boundary_iou": boundary_iou(pred, gt), "failure_type": cat}
