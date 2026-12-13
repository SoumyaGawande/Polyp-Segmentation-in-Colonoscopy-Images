
"""Albumentations pipelines for training and deterministic evaluation."""
import cv2
import albumentations as A


def build_train_transform(cfg: dict) -> A.Compose:
    size = cfg["image_size"]
    a = cfg["augmentation"]
    n = cfg["normalize"]
    profile = cfg.get("augmentation_profile", "baseline")

    if profile not in {"baseline", "domain_generalization"}:
        raise ValueError(f"Unknown augmentation profile: {profile}")

    transforms = [
        A.Resize(size, size, interpolation=cv2.INTER_LINEAR),

        A.HorizontalFlip(p=a["hflip_p"]),
        A.VerticalFlip(p=a["vflip_p"]),
        A.RandomRotate90(p=a["rot90_p"]),

        A.Affine(
            scale=(1 - a["scale_limit"], 1 + a["scale_limit"]),
            rotate=(-a["rotate_deg"], a["rotate_deg"]),
            translate_percent=(-a["translate_frac"], a["translate_frac"]),
            border_mode=cv2.BORDER_REFLECT_101,
            p=a["affine_p"],
        ),

        A.RandomBrightnessContrast(
            brightness_limit=a["brightness_limit"],
            contrast_limit=a["contrast_limit"],
            p=a["brightness_contrast_p"],
        ),

        A.HueSaturationValue(
            hue_shift_limit=5,
            sat_shift_limit=15,
            val_shift_limit=0,
            p=a["color_p"],
        ),
    ]

    if profile == "domain_generalization":
        transforms.extend([
            A.RandomGamma(
                gamma_limit=(85, 115),
                p=0.25,
            ),
            A.GaussianBlur(
                blur_limit=(3, 5),
                sigma_limit=(0.1, 1.0),
                p=0.15,
            ),
            A.GaussNoise(
                std_range=(0.01, 0.04),
                mean_range=(0.0, 0.0),
                p=0.15,
            ),
        ])

    transforms.append(
        A.Normalize(
            mean=n["mean"],
            std=n["std"],
            max_pixel_value=255.0,
        )
    )

    return A.Compose(transforms)


def build_eval_transform(cfg: dict) -> A.Compose:
    size = cfg["image_size"]
    n = cfg["normalize"]

    return A.Compose([
        A.Resize(size, size, interpolation=cv2.INTER_LINEAR),
        A.Normalize(
            mean=n["mean"],
            std=n["std"],
            max_pixel_value=255.0,
        ),
    ])
