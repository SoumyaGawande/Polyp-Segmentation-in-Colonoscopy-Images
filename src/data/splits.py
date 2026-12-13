"""Reproducible, leakage-aware splits.

Kvasir-SEG  -> train / val / internal test   (stratified by polyp size, near-duplicates kept together)
CVC-ClinicDB -> external evaluation ONLY
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from ..utils.io import file_sha256, save_json
from ..utils.paths import splits_dir, resolve

KEEP_COLS = ["id", "image_path", "mask_path", "split", "width", "height", "fg_ratio", "size_bin"]


def make_kvasir_splits(df: pd.DataFrame, seed: int, val_frac: float, test_frac: float,
                       n_bins: int) -> pd.DataFrame:
    df = df[df["usable"]].copy().reset_index(drop=True)
    n_splits = int(round(1.0 / test_frac))
    n_val_folds = int(round(val_frac * n_splits))
    assert abs(n_splits * test_frac - 1.0) < 1e-6 and n_val_folds >= 1, \
        "use fractions like 0.1 / 0.1 (1/test_frac must be an integer)"

    df["size_bin"] = pd.qcut(df["fg_ratio"].rank(method="first"), n_bins, labels=False)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, idx) in enumerate(sgkf.split(df, df["size_bin"], groups=df["near_dup_group"])):
        fold[idx] = k
    df["split"] = "train"
    df.loc[fold == 0, "split"] = "test"
    df.loc[(fold >= 1) & (fold <= n_val_folds), "split"] = "val"
    return df


def make_cvc_external(df: pd.DataFrame, meta_csv=None) -> pd.DataFrame:
    df = df[df["usable"]].copy().reset_index(drop=True)
    df["split"] = "external"
    df["size_bin"] = -1
    if meta_csv is not None and meta_csv.exists():  # keep video-sequence id for later analysis
        meta = pd.read_csv(meta_csv)[["frame_id", "sequence_id"]].astype({"frame_id": str})
        df = df.merge(meta, left_on="id", right_on="frame_id", how="left").drop(columns="frame_id")
    return df


def verify_splits(kv: pd.DataFrame, cvc: pd.DataFrame) -> dict:
    tr, va, te = (set(kv[kv.split == s].id) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te), "split overlap!"
    g = kv.groupby("near_dup_group")["split"].nunique()
    assert (g == 1).all(), "near-duplicate group straddles splits!"
    assert set(cvc.split) == {"external"}
    assert len(tr | va | te) == len(kv)
    return {"train": len(tr), "val": len(va), "test": len(te), "external": len(cvc),
            "near_dup_groups_split_across": int((g > 1).sum())}


def save_splits(kv: pd.DataFrame, cvc: pd.DataFrame, meta: dict) -> dict:
    out = splits_dir()
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in ("train", "val", "test"):
        f = out / f"kvasir_{name}.csv"
        kv[kv.split == name][KEEP_COLS].to_csv(f, index=False)
        files[f.name] = file_sha256(f)
    f = out / "cvc_external.csv"
    cols = KEEP_COLS + (["sequence_id"] if "sequence_id" in cvc.columns else [])
    cvc[cols].to_csv(f, index=False)
    files[f.name] = file_sha256(f)

    stats = {s: {"n": int((kv.split == s).sum()),
                 "fg_ratio_mean": float(kv[kv.split == s].fg_ratio.mean()),
                 "fg_ratio_median": float(kv[kv.split == s].fg_ratio.median())}
             for s in ("train", "val", "test")}
    meta = {**meta, "sha256": files, "split_stats": stats}
    save_json(meta, out / "split_info.json")
    return meta


def load_split(name: str) -> pd.DataFrame:
    """name in {kvasir_train, kvasir_val, kvasir_test, cvc_external}"""
    return pd.read_csv(splits_dir() / f"{name}.csv")
