"""Internal (Kvasir test) and external (CVC-ClinicDB) evaluation.

Metrics (Dice, IoU, precision, recall) are computed PER IMAGE at the ORIGINAL image resolution
(probability map bilinearly upsampled from the 352x352 model output, threshold 0.5, compared with
the original binary ground-truth mask) and then averaged. `*_352` columns hold the same metrics at
model resolution for comparison with validation numbers.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..data.dataset import build_dataset
from ..data.preprocessing import load_image_rgb, load_mask_binary
from ..data.splits import load_split
from ..inference.predict import predict_proba
from ..training.metrics import batch_metrics
from ..utils.paths import resolve
from .failure_analysis import analyze

METRICS = ("dice", "iou", "precision", "recall")


def load_gt_original(row, h: int, w: int, threshold: int = 127) -> np.ndarray:
    m = load_mask_binary(resolve(row.mask_path), threshold)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m


def image_rgb(split_name: str, id_) -> np.ndarray:
    """Original-resolution RGB image of one sample (for figures)."""
    df = load_split(split_name)
    return load_image_rgb(resolve(df.loc[df.id.astype(str) == str(id_), "image_path"].iloc[0]))


def iter_predictions(model, split_name: str, cfg: dict, device, amp_cfg: dict = None,
                     batch_size: int = 8, num_workers: int = 0, limit: int = None,
                     ids: list = None, predict_fn=None):
    """Yield one dict per image: id, prob352 (H,W), prob (original-res float32), gt (original-res
    uint8), gt352, orig_size. `predict_fn(x)->(B,1,H,W) probs` lets MC-Dropout/TTA/refinement reuse
    this loop; default = standard deterministic prediction."""
    ds = build_dataset(split_name, cfg, train=False, limit=limit)
    if ids is not None:
        want = set(map(str, ids))
        keep = [i for i, r in enumerate(ds.df.id) if str(r) in want]
        ds = torch.utils.data.Subset(ds, keep)
        df = ds.dataset.df
    else:
        df = ds.df
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    fn = predict_fn or (lambda x: predict_proba(model, x, device, amp_cfg))
    rows = {str(r.id): r for r in df.itertuples()}
    for b in dl:
        probs = fn(b["image"]).cpu()
        for k in range(len(b["id"])):
            h, w = (int(v) for v in b["orig_size"][k])
            p352 = probs[k, 0].numpy()
            gt = load_gt_original(rows[b["id"][k]], h, w, cfg["mask_threshold"])
            yield {"id": b["id"][k], "prob352": p352,
                   "prob": cv2.resize(p352, (w, h), interpolation=cv2.INTER_LINEAR),
                   "gt": gt, "gt352": b["mask"][k, 0].numpy(), "orig_size": (h, w)}


def metrics_np(prob, gt, thr: float = 0.5) -> dict:
    return _m(prob, gt, thr)


def _m(prob: np.ndarray, gt: np.ndarray, thr: float) -> dict:
    out = batch_metrics(torch.from_numpy(prob)[None, None], torch.from_numpy(gt.astype(np.float32))[None, None], thr)
    return {k: float(v[0]) for k, v in out.items()}


def evaluate_model(model, split_name: str, cfg: dict, device, amp_cfg: dict = None,
                   batch_size: int = 8, num_workers: int = 0, limit: int = None,
                   threshold: float = 0.5, pred_dir=None, failure: bool = True, predict_fn=None):
    """Returns (summary dict of mean metrics, per-image DataFrame). Optionally writes binary
    prediction PNGs (original resolution, 0/255) to `pred_dir`."""
    rows = []
    if pred_dir:
        Path(pred_dir).mkdir(parents=True, exist_ok=True)
    for s in iter_predictions(model, split_name, cfg, device, amp_cfg, batch_size, num_workers, limit,
                              predict_fn=predict_fn):
        m = _m(s["prob"], s["gt"], threshold)
        m352 = _m(s["prob352"], s["gt352"], threshold)
        row = {"id": s["id"], **m, **{f"{k}_352": v for k, v in m352.items() if k in ("dice", "iou")},
               "fg_ratio": float(s["gt"].mean()), "height": s["orig_size"][0], "width": s["orig_size"][1]}
        pred_bin = (s["prob"] > threshold).astype(np.uint8)
        if failure:
            row.update(analyze(pred_bin, s["gt"]))
        if pred_dir:
            cv2.imwrite(str(Path(pred_dir) / f"{s['id']}.png"), pred_bin * 255)
        rows.append(row)
    df = pd.DataFrame(rows)
    summary = {k: float(df[k].mean()) for k in METRICS}
    for k in ("boundary_iou", "boundary_f1", "hd95"):
        if k in df:
            summary[k] = float(df[k].mean())
    summary.update({k + "_std": float(df[k].std(ddof=1)) for k in METRICS})
    summary["n_images"] = len(df)
    return summary, df


def iter_samples(split_name: str, limit: int = None, ids=None, mask_threshold: int = 127):
    """Yield (id, original RGB uint8, original-resolution GT mask uint8) - used by refinement code."""
    df = load_split(split_name)
    if ids is not None:
        df = df[df.id.astype(str).isin(set(map(str, ids)))]
    if limit:
        df = df.head(limit)
    for r in df.itertuples():
        rgb = load_image_rgb(resolve(r.image_path))
        h, w = rgb.shape[:2]
        yield str(r.id), rgb, load_gt_original(r, h, w, mask_threshold)
