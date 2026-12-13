"""Model loading and one-image inference for the Streamlit demo."""
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src.data.preprocessing import normalize_image, resize_image
from src.inference.load import load_trained_model
from src.inference.predict import predict_proba
from src.models.factory import MODEL_NAMES
from src.uncertainty.mc_dropout import mc_dropout_predict
from src.uncertainty.scoring import image_score
from src.uncertainty.tta import tta_predict
from src.utils.config import load_config, load_train_config
from src.utils.paths import get_project_root

ROOT = get_project_root()
MODEL_LABELS = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer"}


def available_checkpoints() -> dict[int, dict[str, Path]]:
    """Find the seed-42 baseline checkpoint for each model and input size."""
    root = ROOT / "outputs" / "training"
    candidates = {
        352: {name: root / "resolution_352" / "checkpoints" / name / "best.pt" for name in MODEL_NAMES},
        448: {
            name: root / "resolution_448" / "runs" / f"{name}_baseline_seed-42_size-448" / "best.pt"
            for name in MODEL_NAMES
        },
    }
    return {size: {name: path for name, path in models.items() if path.is_file()}
            for size, models in candidates.items()}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PolypEngine:
    """Run a trained model at its matching input resolution."""

    def __init__(self, model_name: str, checkpoint: Path, image_size: int):
        self.model_name = model_name
        self.checkpoint = Path(checkpoint)
        self.image_size = int(image_size)
        self.device = get_device()
        self.cfg = load_config()
        self.cfg["image_size"] = self.image_size
        self.amp = load_train_config(model_name).get("amp", {"enabled": False})
        self.ucfg = load_config(ROOT / "configs" / "uncertainty.yaml")
        self.model, _ = load_trained_model(model_name, self.checkpoint, self.device)

    def _input_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        resized = resize_image(rgb, self.image_size)
        normalized = normalize_image(resized, self.cfg["normalize"]["mean"], self.cfg["normalize"]["std"])
        return torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0).float()

    def predict(self, rgb: np.ndarray, method: str = "Standard", mc_passes: int = 20,
                tta_names: list[str] | None = None) -> dict:
        """Return original-size probabilities and optional uncertainty variance."""
        x = self._input_tensor(rgb)
        start = time.perf_counter()
        uncertainty = None

        if method == "MC Dropout":
            stats = mc_dropout_predict(self.model, x, self.device, n_passes=int(mc_passes), amp_cfg=self.amp)
            probability = stats["mean"][0, 0].numpy()
            uncertainty = stats["var"][0, 0].numpy()
        elif method == "TTA":
            transforms = tta_names or self.ucfg["tta"]["transforms"]
            predict_fn = lambda batch: predict_proba(self.model, batch, self.device, self.amp)
            stats = tta_predict(predict_fn, x.to(self.device), transforms, return_stack=False)
            probability = stats["mean"][0, 0].numpy()
            uncertainty = stats["var"][0, 0].numpy()
        else:
            probability = predict_proba(self.model, x, self.device, self.amp)[0, 0].cpu().numpy()

        elapsed = time.perf_counter() - start
        height, width = rgb.shape[:2]
        probability = cv2.resize(probability.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        if uncertainty is not None:
            uncertainty = cv2.resize(uncertainty.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        return {
            "probability": probability,
            "uncertainty": uncertainty,
            "uncertainty_score": image_score(uncertainty, 0.05) if uncertainty is not None else None,
            "elapsed_seconds": elapsed,
        }
