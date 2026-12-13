"""Image / mask preprocessing: RGB conversion, resizing, normalization, binary masks."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image_rgb(path) -> np.ndarray:
    """Any format/mode (RGB, RGBA, gray, palette, TIF) -> uint8 HxWx3 RGB."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_mask_binary(path, threshold: int = 127) -> np.ndarray:
    """Mask file -> uint8 HxW with values {0, 1}.

    Kvasir masks are JPEG (noisy values 0-255) and CVC masks have anti-aliased edges,
    so we convert to grayscale and threshold instead of trusting raw values.
    """
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.uint8)
    return (gray > threshold).astype(np.uint8)


def binarize_mask(mask: np.ndarray, threshold: int = 127) -> np.ndarray:
    """In-memory version. Accepts HxW or HxWxC, 0/1 or 0/255 or noisy values."""
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    if mask.max() <= 1:           # already 0/1
        return (mask > 0).astype(np.uint8)
    return (mask > threshold).astype(np.uint8)


def align_mask_to_image(mask: np.ndarray, image: np.ndarray) -> np.ndarray:
    """If a mask's size differs from its image, resize with nearest-neighbour."""
    if mask.shape[:2] == image.shape[:2]:
        return mask
    h, w = image.shape[:2]
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def resize_image(image: np.ndarray, size: int) -> np.ndarray:
    h, w = image.shape[:2]
    interp = cv2.INTER_AREA if (h * w) > size * size else cv2.INTER_LINEAR
    return cv2.resize(image, (size, size), interpolation=interp)


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour keeps the mask strictly binary."""
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def normalize_image(image: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """uint8 HxWx3 -> float32 HxWx3, (x/255 - mean)/std."""
    x = image.astype(np.float32) / 255.0
    return (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)


def denormalize_image(x: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """Inverse of normalize_image -> uint8 (for visualization)."""
    img = x * np.asarray(std, np.float32) + np.asarray(mean, np.float32)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def preprocess_pair(image_path, mask_path, size: int, threshold: int = 127,
                    mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Full deterministic preprocessing (used for val/test/inference)."""
    img = load_image_rgb(image_path)
    msk = align_mask_to_image(load_mask_binary(mask_path, threshold), img)
    img = normalize_image(resize_image(img, size), mean, std)
    msk = resize_mask(msk, size)
    return img, msk
