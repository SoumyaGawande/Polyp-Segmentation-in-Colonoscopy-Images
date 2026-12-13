"""ROI boxes, before/after comparisons, Accept/Refine/Flag colours."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ...visualization.overlays import overlay_masks

OUTCOME_COLORS = {"accept": "#2ECC71", "refine": "#F5A623", "flag": "#E74C3C"}
ROI_COLORS = ["#00E5FF", "#FF4081", "#FFEA00", "#76FF03"]


def draw_rois(rgb: np.ndarray, rois: list, thickness: int = 3) -> np.ndarray:
    out = rgb.copy()
    for i, r in enumerate(rois):
        c = tuple(int(ROI_COLORS[i % len(ROI_COLORS)][k:k + 2], 16) for k in (1, 3, 5))
        cv2.rectangle(out, (r.x0, r.y0), (r.x1 - 1, r.y1 - 1), c, thickness)
        cv2.putText(out, str(i + 1), (r.x0 + 6, r.y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
    return out


def change_map(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """RGB map: green = pixels ADDED by refinement, red = pixels REMOVED, grey = unchanged foreground."""
    b, a = before > 0, after > 0
    out = np.zeros(b.shape + (3,), np.uint8)
    out[b & a] = (120, 120, 120)
    out[a & ~b] = (46, 204, 113)
    out[b & ~a] = (231, 76, 60)
    return out


def save_refinement_panel(rgb, gt, prob0, prob, unc, rois, outcome, path, title="", metrics=None):
    from ..uncertainty.heatmaps import blend_heatmap
    p0, p1 = (prob0 > .5).astype(np.uint8), (prob > .5).astype(np.uint8)
    fig, ax = plt.subplots(1, 5, figsize=(19, 3.9))
    ax[0].imshow(draw_rois(blend_heatmap(rgb, unc), rois)); ax[0].set_title("Uncertainty + selected ROIs")
    ax[1].imshow(overlay_masks(rgb, gt, p0)); ax[1].set_title("Initial (green GT, yellow pred)")
    ax[2].imshow(draw_rois(overlay_masks(rgb, gt, p1), rois)); ax[2].set_title("Refined")
    ax[3].imshow(change_map(p0, p1)); ax[3].set_title("Change (green +, red -)")
    ax[4].imshow(gt, cmap="gray"); ax[4].set_title("Ground truth")
    for a in ax:
        a.axis("off")
    sup = f"{title}  |  outcome: {outcome.upper()}"
    if metrics:
        sup += "  |  " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items())
    fig.suptitle(sup, fontsize=11, color=OUTCOME_COLORS.get(outcome, "black"))
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
