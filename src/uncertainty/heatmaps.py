"""Uncertainty heatmap generation."""
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

from ..visualization.overlays import overlay_masks

MAX_BERNOULLI_VAR = 0.25      # a probability can have at most variance 0.25


def normalize_uncertainty(u: np.ndarray, vmax: float = None) -> np.ndarray:
    """-> [0,1]. vmax=None: scale by the image's own maximum (shows WHERE); a fixed vmax
    (e.g. 0.25 for variances) keeps maps comparable across images (shows HOW MUCH)."""
    vmax = float(u.max()) if vmax is None else vmax
    return np.clip(u / vmax, 0, 1) if vmax > 0 else np.zeros_like(u)


def uncertainty_to_rgb(u: np.ndarray, vmax: float = None) -> np.ndarray:
    return (cm.inferno(normalize_uncertainty(u, vmax))[..., :3] * 255).astype(np.uint8)


def blend_heatmap(rgb: np.ndarray, u: np.ndarray, vmax: float = None, alpha: float = 0.55) -> np.ndarray:
    h, w = rgb.shape[:2]
    u = cv2.resize(u.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    heat = uncertainty_to_rgb(u, vmax)
    a = alpha * normalize_uncertainty(u, vmax)[..., None] ** 0.5     # transparent where certain
    return (rgb * (1 - a) + heat * a).astype(np.uint8)


def save_uncertainty_panel(rgb, gt, mean_prob, unc, path, title: str = "", vmax: float = None, thr: float = 0.5):
    """original+GT | mean prediction | uncertainty heatmap | heatmap over image."""
    h, w = rgb.shape[:2]
    mp = cv2.resize(mean_prob.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    un = cv2.resize(unc.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8))
    ax[0].imshow(overlay_masks(rgb, gt, (mp > thr).astype(np.uint8))); ax[0].set_title("Image (green GT, yellow pred)")
    ax[1].imshow(mp, cmap="gray", vmin=0, vmax=1); ax[1].set_title("Mean probability")
    im = ax[2].imshow(un, cmap="inferno", vmin=0, vmax=vmax if vmax else max(float(un.max()), 1e-8))
    ax[2].set_title("Uncertainty"); fig.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].imshow(blend_heatmap(rgb, un, vmax)); ax[3].set_title("Uncertainty overlay")
    for a in ax:
        a.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
