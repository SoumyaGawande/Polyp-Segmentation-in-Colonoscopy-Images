"""Common prediction interface. ALL models (and later MC Dropout / TTA / refinement) go
through here and return PROBABILITY maps (sigmoid applied), shape (B,1,H,W)."""
import cv2
import numpy as np
import torch

from ..data.preprocessing import load_image_rgb, normalize_image, resize_image
from ..training.trainer import autocast_ctx


@torch.no_grad()
def predict_proba(model, images: torch.Tensor, device, amp_cfg: dict = None) -> torch.Tensor:
    model.eval()
    with autocast_ctx(device, amp_cfg or {"enabled": False}):
        logits = model(images.to(device))
    return torch.sigmoid(logits.float())


@torch.no_grad()
def predict_loader(model, loader, device, amp_cfg: dict = None) -> dict:
    """Run a whole loader. Returns CPU tensors: ids, probs (N,1,H,W), masks (N,1,H,W), orig_size (N,2)."""
    ids, probs, masks, sizes = [], [], [], []
    for b in loader:
        probs.append(predict_proba(model, b["image"], device, amp_cfg).cpu())
        masks.append(b["mask"])
        sizes.append(b["orig_size"])
        ids += list(b["id"])
    return {"ids": ids, "probs": torch.cat(probs), "masks": torch.cat(masks),
            "orig_size": torch.cat(sizes)}


def binarize(probs: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    return (probs > threshold).float()


@torch.no_grad()
def predict_image(model, image_path, cfg: dict, device, amp_cfg: dict = None):
    """Single raw image file -> (rgb uint8 original, prob map float32 at ORIGINAL resolution)."""
    rgb = load_image_rgb(image_path)
    h, w = rgb.shape[:2]
    x = normalize_image(resize_image(rgb, cfg["image_size"]), cfg["normalize"]["mean"],
                        cfg["normalize"]["std"])
    x = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float()
    p = predict_proba(model, x, device, amp_cfg)[0, 0].cpu().numpy()
    return rgb, cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
