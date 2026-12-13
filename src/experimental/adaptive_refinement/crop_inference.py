"""Extract ROI crops from the ORIGINAL-resolution image, resize to the model input size, run the SAME
trained model, and map the probability map back to the crop's original coordinates."""
import cv2
import numpy as np
import torch

from ...data.preprocessing import normalize_image
from ...inference.predict import predict_proba


def make_predictor(model, size: int, device, mean, std, amp_cfg: dict = None):
    """Returns f(rgb uint8 HxWx3) -> prob float32 HxW (same HxW as the input). Deterministic."""
    def predict(rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        interp = cv2.INTER_AREA if h * w > size * size else cv2.INTER_CUBIC
        x = normalize_image(cv2.resize(rgb, (size, size), interpolation=interp), mean, std)
        x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float()
        p = predict_proba(model, x, device, amp_cfg)[0, 0].cpu().numpy()
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
    return predict


def extract_crop(rgb: np.ndarray, roi) -> np.ndarray:
    return rgb[roi.y0:roi.y1, roi.x0:roi.x1]


def infer_crops(predictor, rgb: np.ndarray, rois: list) -> list:
    """One probability map per ROI, each with the ROI's own (h, w): this IS the map back to original coordinates
    once placed at (x0, y0)."""
    return [predictor(extract_crop(rgb, r)) for r in rois]
