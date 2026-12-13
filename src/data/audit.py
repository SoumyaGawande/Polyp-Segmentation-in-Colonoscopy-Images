"""Dataset audit: pairing, corruption, size/format stats, mask quality, duplicates."""
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image

from ..utils.io import file_md5
from ..utils.paths import raw_dir, resolve, rel_to_data
from .preprocessing import load_image_rgb, load_mask_binary

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


# ----------------------------------------------------------------- pairing
def _stem_map(folder: Path) -> dict:
    return {p.stem: p for p in sorted(folder.iterdir())
            if p.is_file() and p.suffix.lower() in IMG_EXT}


def collect_pairs(ds_cfg: dict):
    """Match images to masks by filename stem. Returns (pairs_df, missing_masks, missing_images)."""
    base = raw_dir(ds_cfg["name"])
    imgs = _stem_map(base / ds_cfg["image_dir"])
    msks = _stem_map(base / ds_cfg["mask_dir"])
    common = sorted(set(imgs) & set(msks), key=lambda s: (len(s), s))
    df = pd.DataFrame({
        "id": common,
        "image_path": [rel_to_data(imgs[s]) for s in common],
        "mask_path": [rel_to_data(msks[s]) for s in common],
    })
    return df, sorted(set(imgs) - set(msks)), sorted(set(msks) - set(imgs))


# ----------------------------------------------------------------- per-sample
HASH_SIZE = 16  # 16x16 difference hash -> 256 bits


def dhash_hex(rgb: np.ndarray, hash_size: int = HASH_SIZE) -> str:
    """256-bit difference hash of the CENTRAL region (60% x 60%).

    The black endoscope vignette / text overlays are shared by almost every frame and make
    whole-image hashes collide, so we hash only the central crop. Robust to resizing and
    JPEG compression. Returned as a hex string so it can be stored in CSV.
    """
    h, w = rgb.shape[:2]
    crop = rgb[int(0.2 * h):int(0.8 * h), int(0.2 * w):int(0.8 * w)]
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def hex_to_bits(hex_list) -> np.ndarray:
    """list of hex strings -> (n, 256) float32 matrix of 0/1."""
    arr = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(h), dtype=np.uint8)) for h in hex_list])
    return arr.astype(np.float32)


def hamming_matrix(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    return (a_bits @ (1 - b_bits).T + (1 - a_bits) @ b_bits.T).round().astype(np.int32)


def inspect_sample(row, mask_threshold: int = 127) -> dict:
    out = {"id": row["id"], "readable": True, "error": "", "size_match": True}
    try:
        ip, mp = resolve(row["image_path"]), resolve(row["mask_path"])
        with Image.open(ip) as im:
            im.verify()
        with Image.open(mp) as im:
            im.verify()
        with Image.open(ip) as im:
            out.update(img_format=im.format, img_mode=im.mode, width=im.size[0], height=im.size[1])
        with Image.open(mp) as im:
            out.update(mask_format=im.format, mask_mode=im.mode,
                       mask_width=im.size[0], mask_height=im.size[1])
        out["size_match"] = (out["width"], out["height"]) == (out["mask_width"], out["mask_height"])
        img = load_image_rgb(ip)
        msk_raw = np.asarray(Image.open(mp).convert("L"))
        msk = (msk_raw > mask_threshold).astype(np.uint8)
        out["md5"] = file_md5(ip)
        out["dhash"] = dhash_hex(img)
        out["fg_ratio"] = float(msk.mean())
        out["mask_empty"] = bool(msk.sum() == 0)
        # fraction of mask pixels that are not pure 0/255 -> compression noise
        out["mask_noise_ratio"] = float(((msk_raw > 0) & (msk_raw < 255)).mean())
        n_cc, _ = cv2.connectedComponents(msk)
        out["n_components"] = int(n_cc - 1)
    except Exception as e:  # corrupted / unreadable
        out["readable"] = False
        out["error"] = f"{type(e).__name__}: {e}"
    return out


# ----------------------------------------------------------------- duplicates
def find_near_duplicates(hex_hashes, thr: int):
    """Returns (pairs [(i, j, dist)], group_id array via union-find)."""
    bits = hex_to_bits(hex_hashes)
    n = len(bits)
    d = hamming_matrix(bits, bits)
    iu, ju = np.where(np.triu(d <= thr, k=1))
    pairs = [(int(i), int(j), int(d[i, j])) for i, j in zip(iu, ju)]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j, _ in pairs:
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(n)])
    _, groups = np.unique(roots, return_inverse=True)
    return pairs, groups


def cross_dataset_overlap(df_a, df_b, thr: int):
    d = hamming_matrix(hex_to_bits(df_a["dhash"].tolist()), hex_to_bits(df_b["dhash"].tolist()))
    ia, ib = np.where(d <= thr)
    return [(df_a.iloc[i]["id"], df_b.iloc[j]["id"], int(d[i, j])) for i, j in zip(ia, ib)]


# ----------------------------------------------------------------- full audit
def audit_dataset(ds_cfg: dict, audit_cfg: dict, mask_threshold: int = 127):
    pairs, miss_mask, miss_img = collect_pairs(ds_cfg)
    rows = []
    for k, (_, r) in enumerate(pairs.iterrows()):
        rows.append(inspect_sample(r, mask_threshold))
        if (k + 1) % 250 == 0:
            print(f"  [{ds_cfg['name']}] inspected {k + 1}/{len(pairs)}")
    df = pairs.merge(pd.DataFrame(rows), on="id")

    ok = df["readable"]
    # exact duplicates (same image bytes): keep first, exclude the rest
    df["exact_dup_of"] = ""
    first = {}
    for i, r in df[ok].iterrows():
        if r["md5"] in first:
            df.at[i, "exact_dup_of"] = first[r["md5"]]
        else:
            first[r["md5"]] = r["id"]

    # near duplicates (reported + grouped, not removed)
    df["near_dup_group"] = -1
    near_pairs = []
    good = df[ok].index.to_numpy()
    if len(good) > 1:
        h = df.loc[good, "dhash"].tolist()
        pr, groups = find_near_duplicates(h, audit_cfg["near_dup_hamming"])
        df.loc[good, "near_dup_group"] = groups
        ids = df.loc[good, "id"].tolist()
        near_pairs = [(ids[i], ids[j], d) for i, j, d in pr]
    df.loc[~ok, "near_dup_group"] = np.arange(10_000, 10_000 + (~ok).sum())

    # size-mismatched pairs stay usable: the mask is realigned to the image at load time
    df["usable"] = ok & (df["exact_dup_of"] == "")
    df["tiny_mask"] = df["fg_ratio"] < audit_cfg["tiny_mask_ratio"]

    r = df[ok]
    report = {
        "dataset": ds_cfg["name"],
        "n_pairs": int(len(df)),
        "images_without_mask": miss_mask,
        "masks_without_image": miss_img,
        "n_corrupted": int((~ok).sum()),
        "corrupted_ids": df.loc[~ok, "id"].tolist(),
        "n_size_mismatch": int((~r["size_match"]).sum()),
        "n_exact_duplicates": int((df["exact_dup_of"] != "").sum()),
        "exact_duplicate_ids": df.loc[df["exact_dup_of"] != "", "id"].tolist(),
        "n_near_duplicate_pairs": len(near_pairs),
        "near_duplicate_pairs": near_pairs[:200],
        "n_near_duplicate_groups_gt1": int((df.groupby("near_dup_group").size() > 1).sum()),
        "n_usable": int(df["usable"].sum()),
        "image_formats": r["img_format"].value_counts().to_dict(),
        "image_modes": r["img_mode"].value_counts().to_dict(),
        "mask_formats": r["mask_format"].value_counts().to_dict(),
        "mask_modes": r["mask_mode"].value_counts().to_dict(),
        "n_unique_image_sizes": int(r.groupby(["width", "height"]).ngroups),
        "most_common_image_sizes": {f"{w}x{h}": int(c) for (w, h), c in
                                    r.groupby(["width", "height"]).size()
                                    .sort_values(ascending=False).head(5).items()},
        "width_min_med_max": [int(r.width.min()), float(r.width.median()), int(r.width.max())],
        "height_min_med_max": [int(r.height.min()), float(r.height.median()), int(r.height.max())],
        "n_empty_masks": int(r["mask_empty"].sum()),
        "n_tiny_masks": int(r["tiny_mask"].sum()),
        "fg_ratio_quantiles": {str(q): float(r["fg_ratio"].quantile(q))
                               for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
        "mean_mask_noise_ratio": float(r["mask_noise_ratio"].mean()),
        "masks_with_multiple_polyps": int((r["n_components"] > 1).sum()),
        "dataset_size_mb": round(sum(resolve(p).stat().st_size for p in df["image_path"]) / 1e6
                                 + sum(resolve(p).stat().st_size for p in df["mask_path"]) / 1e6, 1),
    }
    return df, report
