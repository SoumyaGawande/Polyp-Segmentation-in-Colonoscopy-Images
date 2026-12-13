"""Image / ground truth / prediction / overlay panels and uncertainty heatmap panels."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def overlay_masks(rgb, gt=None, pred=None, alpha: float = 0.35):
    """Pred = red fill, GT outline = green, pred outline = yellow-red. Returns uint8 RGB."""
    out = rgb.copy().astype(np.float32)
    if pred is not None:
        red = np.zeros_like(out); red[..., 0] = 255
        m = (pred > 0)[..., None]
        out = np.where(m, (1 - alpha) * out + alpha * red, out)
    out = out.astype(np.uint8)
    for mask, color in ((gt, (0, 255, 0)), (pred, (255, 255, 0))):
        if mask is not None:
            cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, color, 2)
    return out


def save_prediction_panel(rgb, gt, pred, path, title: str = "", metrics: dict = None):
    """4 panels: original | ground truth | predicted mask | overlay (green = GT, yellow = pred)."""
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    ax[0].imshow(rgb); ax[0].set_title("Original")
    ax[1].imshow(gt, cmap="gray", vmin=0, vmax=1); ax[1].set_title("Ground truth")
    ax[2].imshow(pred, cmap="gray", vmin=0, vmax=1); ax[2].set_title("Prediction")
    ax[3].imshow(overlay_masks(rgb, gt, pred)); ax[3].set_title("Overlay (green GT, yellow pred)")
    for a in ax:
        a.axis("off")
    sup = title
    if metrics:
        sup += "  |  " + "  ".join(f"{k} {v:.3f}" for k, v in metrics.items())
    fig.suptitle(sup, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_grid(items, path, ncols: int = 2, title: str = ""):
    """items: list of dicts(rgb, gt, pred, title) -> one figure with a 4-panel row per item (2 per row)."""
    n = len(items)
    rows = int(np.ceil(n / ncols))
    fig, ax = plt.subplots(rows, ncols * 3, figsize=(ncols * 9, rows * 3), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for k, it in enumerate(items):
        r, c = divmod(k, ncols)
        ax[r, c * 3].imshow(it["rgb"]); ax[r, c * 3].set_title(it.get("title", ""), fontsize=8)
        ax[r, c * 3 + 1].imshow(it["gt"], cmap="gray", vmin=0, vmax=1)
        ax[r, c * 3 + 2].imshow(overlay_masks(it["rgb"], it["gt"], it["pred"]))
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
