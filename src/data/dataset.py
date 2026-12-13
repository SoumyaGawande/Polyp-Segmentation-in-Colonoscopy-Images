
"""PyTorch Dataset and DataLoader builders."""
import numpy as np
import torch
from torch.utils.data import (
    DataLoader,
    Dataset,
    WeightedRandomSampler,
    get_worker_info,
)

from ..utils.paths import resolve
from .augmentations import build_eval_transform, build_train_transform
from .preprocessing import (
    align_mask_to_image,
    load_image_rgb,
    load_mask_binary,
)
from .splits import load_split


class PolypDataset(Dataset):
    def __init__(
        self,
        split_name: str,
        transform,
        mask_threshold: int = 127,
        limit: int = None,
    ):
        self.df = load_split(split_name)

        if limit:
            self.df = self.df.head(limit)

        self.df = self.df.reset_index(drop=True)
        self.transform = transform
        self.mask_threshold = mask_threshold
        self.split_name = split_name

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]

        img = load_image_rgb(resolve(r.image_path))
        msk = align_mask_to_image(
            load_mask_binary(resolve(r.mask_path), self.mask_threshold),
            img,
        )

        h, w = img.shape[:2]
        out = self.transform(image=img, mask=msk)

        return {
            "image": torch.from_numpy(
                np.ascontiguousarray(out["image"].transpose(2, 0, 1))
            ).float(),
            "mask": torch.from_numpy(
                np.ascontiguousarray(out["mask"])
            ).float().unsqueeze(0),
            "id": str(r.id),
            "orig_size": torch.tensor([h, w], dtype=torch.long),
        }


def _worker_init_fn(worker_id: int):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)

    info = get_worker_info()

    if info is not None and hasattr(info.dataset, "transform"):
        info.dataset.transform.set_random_seed(seed)


def _build_small_polyp_sampler(ds, cfg, seed):
    sampling_cfg = cfg.get("sampling", {})
    small_cfg = sampling_cfg.get("small_polyp", {})

    if not small_cfg.get("enabled", False):
        return None

    if ds.split_name != "kvasir_train":
        raise ValueError(
            "Small-polyp sampling is allowed only on kvasir_train."
        )

    max_fg = float(small_cfg.get("max_fg", 0.05))
    small_weight = float(small_cfg.get("weight", 2.0))

    if not 0.0 < max_fg < 1.0:
        raise ValueError("small-polyp max_fg must be between 0 and 1.")

    if small_weight < 1.0:
        raise ValueError("small-polyp weight must be >= 1.")

    weights = []

    for mask_path in ds.df.mask_path:
        mask = load_mask_binary(
            resolve(mask_path),
            ds.mask_threshold,
        )
        fg_ratio = float(mask.mean())

        weights.append(
            small_weight if fg_ratio < max_fg else 1.0
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(ds),
        replacement=True,
        generator=generator,
    )


def build_dataset(
    split_name: str,
    cfg: dict,
    train: bool,
    limit: int = None,
) -> PolypDataset:
    tf = (
        build_train_transform(cfg)
        if train
        else build_eval_transform(cfg)
    )

    return PolypDataset(
        split_name,
        tf,
        cfg["mask_threshold"],
        limit,
    )


def build_dataloader(
    split_name: str,
    cfg: dict,
    train_cfg: dict,
    train: bool,
    limit: int = None,
    batch_size: int = None,
    num_workers: int = None,
):
    ds = build_dataset(split_name, cfg, train, limit)

    g = torch.Generator()
    g.manual_seed(cfg["seed"])

    nw = (
        train_cfg["num_workers"]
        if num_workers is None
        else num_workers
    )

    bs = batch_size or train_cfg["batch_size"]

    sampler = (
        _build_small_polyp_sampler(ds, train_cfg, cfg["seed"])
        if train
        else None
    )

    return DataLoader(
        ds,
        batch_size=bs,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        drop_last=train and len(ds) >= bs,
        worker_init_fn=_worker_init_fn if nw > 0 else None,
        generator=g,
        persistent_workers=nw > 0 and train,
    )


def build_loaders(
    cfg: dict,
    train_cfg: dict,
    limit: int = None,
    num_workers: int = None,
):
    """CVC is deliberately excluded from all training loaders."""
    return {
        "train": build_dataloader(
            "kvasir_train",
            cfg,
            train_cfg,
            True,
            limit,
            num_workers=num_workers,
        ),
        "val": build_dataloader(
            "kvasir_val",
            cfg,
            train_cfg,
            False,
            limit,
            num_workers=num_workers,
        ),
        "test": build_dataloader(
            "kvasir_test",
            cfg,
            train_cfg,
            False,
            limit,
            num_workers=num_workers,
        ),
    }
