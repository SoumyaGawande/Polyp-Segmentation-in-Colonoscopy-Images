"""Load a TRAINED model from a checkpoint (no internet needed: weights come from the checkpoint)."""
from pathlib import Path

import torch

from ..models.factory import get_model, model_kwargs
from ..training.checkpoint import load_checkpoint
from ..utils.paths import get_project_root


def checkpoint_path(model_name: str, which: str = "best", frozen: bool = False, image_size: int = 352) -> Path:
    if image_size == 448 and not frozen:
        return get_project_root() / "outputs" / "training" / "resolution_448" / "runs" / f"{model_name}_baseline_seed-42_size-448" / f"{which}.pt"
    sub = "demo/frozen_checkpoints" if frozen else "training/resolution_352/checkpoints"
    return get_project_root() / "outputs" / sub / model_name / f"{which}.pt"


def load_trained_model(model_name: str, ckpt_path=None, device="cpu", frozen: bool = False, image_size: int = 352):
    """Rebuild the architecture with the kwargs stored in the checkpoint, load weights, eval()."""
    ckpt_path = Path(ckpt_path) if ckpt_path else checkpoint_path(model_name, "best", frozen, image_size)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = raw.get("config") or {}
    kw = dict(cfg.get("model_kwargs") or model_kwargs(model_name))
    if model_name != "dummy":
        kw["pretrained"] = False                 # weights come from the checkpoint
    model = get_model(model_name, **kw)
    model.load_state_dict(raw["model"])
    return model.to(device).eval(), raw
