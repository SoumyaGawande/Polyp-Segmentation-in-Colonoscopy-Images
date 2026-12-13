"""Small image and result-table helpers used by the Streamlit demo."""
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

from src.utils.paths import get_project_root

ROOT = get_project_root()


def mask_overlay(rgb: np.ndarray, mask: np.ndarray, opacity: float = 0.45) -> np.ndarray:
    binary = mask.astype(bool)
    out = rgb.astype(np.float32).copy()
    tint = np.array([255, 64, 129], dtype=np.float32)
    out[binary] = (1 - opacity) * out[binary] + opacity * tint
    out = np.clip(out, 0, 255).astype(np.uint8)
    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 1)
    return out


def uncertainty_overlay(rgb: np.ndarray, uncertainty: np.ndarray, vmax: float | None = None) -> np.ndarray:
    h, w = rgb.shape[:2]
    values = cv2.resize(uncertainty.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    scale = float(vmax) if vmax is not None else float(np.percentile(values, 99))
    if scale <= 1e-8:
        scale = float(values.max())
    if scale <= 1e-8:
        return rgb.copy()
    normalized = np.clip(values / scale, 0, 1)
    heat = (matplotlib.colormaps["inferno"](normalized)[..., :3] * 255).astype(np.uint8)
    alpha = (0.62 * np.sqrt(normalized))[..., None]
    return np.clip(rgb * (1 - alpha) + heat * alpha, 0, 255).astype(np.uint8)


def read_result_csv(relative_path: str) -> pd.DataFrame | None:
    path = ROOT / Path(relative_path)
    return pd.read_csv(path) if path.is_file() else None


def segmentation_comparison() -> pd.DataFrame | None:
    tables = []
    metrics = ("dice", "iou", "precision", "recall")
    for image_size in (352, 448):
        summary = read_result_csv(
            f"results/resolution_{image_size}/tables/multi_seed_metrics_summary.csv"
        )
        if summary is None:
            return None
        columns = ["model", "split", "n_seeds", *[f"{name}_mean" for name in metrics]]
        summary = summary[columns].copy()
        summary = summary.rename(
            columns={
                "n_seeds": f"n_seeds_{image_size}",
                **{f"{name}_mean": f"{name}_{image_size}_mean" for name in metrics},
            }
        )
        tables.append(summary)

    return tables[0].merge(tables[1], on=["model", "split"], how="inner")


def uncertainty_comparison() -> pd.DataFrame | None:
    tables = []
    for image_size in (352, 448):
        pixel = read_result_csv(f"results/resolution_{image_size}/tables/reliability_pixel.csv")
        image = read_result_csv(f"results/resolution_{image_size}/tables/reliability_image.csv")
        if pixel is None or image is None:
            return None
        image_metric = "spearman_score_topk_vs_1-dice"
        reliability = pixel.merge(
            image[["model", "split", "method", image_metric]],
            on=["model", "split", "method"],
            how="left",
            validate="one_to_one",
        )
        reliability["image_size"] = image_size
        tables.append(reliability)

    return pd.concat(tables, ignore_index=True)
