"""Locate the Kvasir-SEG / CVC-ClinicDB IMAGES wherever they came from (Kaggle download, zip, any folder), copy them
into data/raw/<dataset>/images under the exact names the split manifests expect, and verify everything.

The repository already ships the MASKS (+ Kvasir bounding boxes) and the fixed split manifests, so only the images
need to be supplied. The finder does not rely on one folder layout: it looks at every directory under the source and
picks the image folder whose file stems best match the manifest ids (mask-like folders are excluded).
"""
import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

from ..utils.io import file_md5
from ..utils.paths import get_data_root, raw_dir, splits_dir

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
MASKISH = ("mask", "ground", "gt", "label", "annot", "bbox", "segment")
KAGGLE = {"kvasir_seg": "debeshjha1/kvasirseg", "cvc_clinicdb": "balraj98/cvcclinicdb"}
MANIFESTS = {"kvasir_seg": ("kvasir_train", "kvasir_val", "kvasir_test"), "cvc_clinicdb": ("cvc_external",)}
AUDIT = {"kvasir_seg": "audit_kvasir_seg.csv", "cvc_clinicdb": "audit_cvc_clinicdb.csv"}


def manifest(ds: str) -> pd.DataFrame:
    sd = splits_dir()
    return pd.concat([pd.read_csv(sd / f"{m}.csv", dtype={"id": str}) for m in MANIFESTS[ds]], ignore_index=True)


def _is_maskish(p: Path) -> bool:
    return any(k in part.lower() for part in p.parts[-3:] for k in MASKISH)


def find_image_dir(root: Path, ids: set, exclude: Path = None):
    """-> (best directory, {stem: file}, coverage fraction). Chooses the non-mask folder with the most matching stems;
    ties prefer .png/.jpg over .tif."""
    best, best_key = (None, {}, 0.0), (0, 0)
    dirs = {p.parent for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT}
    for d in sorted(dirs):
        if _is_maskish(d.relative_to(root)) or (exclude and d.resolve() == exclude.resolve()):
            continue
        files = {p.stem: p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT}
        hits = len(ids & set(files))
        pref = sum(f.suffix.lower() in (".png", ".jpg", ".jpeg") for f in files.values())
        if hits and (hits, pref) > best_key:
            best, best_key = (d, files, hits / len(ids)), (hits, pref)
    return best


def extract_zip(z: Path) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="polypguard_zip_"))
    with zipfile.ZipFile(z) as f:
        f.extractall(tmp)
    return tmp


def kaggle_download(ds: str) -> Path:
    try:
        import kagglehub
    except ImportError as e:
        raise RuntimeError("kagglehub is not installed (pip install kagglehub) - or pass --<dataset>-dir / --<dataset>-zip") from e
    return Path(kagglehub.dataset_download(KAGGLE[ds]))


def locate_source(ds: str, src_dir=None, src_zip=None, allow_download=True) -> tuple:
    """-> (root folder with the raw dataset, cleanup callable)."""
    if src_dir:
        return Path(src_dir), lambda: None
    if src_zip:
        r = extract_zip(Path(src_zip))
        return r, lambda: shutil.rmtree(r, ignore_errors=True)
    zips = sorted((get_data_root() / "dataset_archives").glob("*.zip")) if (get_data_root() / "dataset_archives").exists() else []
    key = "kvasir" if ds == "kvasir_seg" else "cvc"
    for z in zips:
        if key in z.name.lower() and "mask" not in z.name.lower() and "bbox" not in z.name.lower():
            r = extract_zip(z)
            return r, lambda r=r: shutil.rmtree(r, ignore_errors=True)
    if not allow_download:
        raise FileNotFoundError(f"no source for {ds}")
    return kaggle_download(ds), lambda: None


def copy_images(ds: str, found: dict, ids_to_path: dict) -> tuple:
    """Copy / convert into the manifest paths. Returns (n_copied, n_converted)."""
    n_copy = n_conv = 0
    for id_, rel in ids_to_path.items():
        dst = get_data_root() / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = found[id_]
        if src.suffix.lower() == dst.suffix.lower():
            shutil.copy2(src, dst)
            n_copy += 1
        else:                                     # e.g. TIF -> PNG (lossless)
            with Image.open(src) as im:
                im.convert("RGB").save(dst)
            n_conv += 1
    return n_copy, n_conv


def prepare_dataset(ds: str, src_dir=None, src_zip=None, allow_download=True, force=False, log=print) -> dict:
    man = manifest(ds)
    ids_to_path = dict(zip(man.id, man.image_path))
    have = sum((get_data_root() / p).exists() for p in ids_to_path.values())
    if have == len(ids_to_path) and not force:
        log(f"[{ds}] all {have} images already present - nothing to copy (use --force to redo)")
        return {"dataset": ds, "copied": 0, "present": have}
    root, cleanup = locate_source(ds, src_dir, src_zip, allow_download)
    try:
        log(f"[{ds}] searching for images under {root}")
        d, found, cov = find_image_dir(root, set(ids_to_path), exclude=raw_dir(ds) / "masks")
        if d is None or cov < 0.99:
            raise RuntimeError(f"[{ds}] only {cov:.0%} of the {len(ids_to_path)} expected image names were found under "
                               f"{root} (best folder: {d}). Is this the right dataset?")
        log(f"[{ds}] image folder: {d}  ({len(found)} files, {cov:.1%} of the manifest)")
        n_copy, n_conv = copy_images(ds, found, ids_to_path)
        log(f"[{ds}] copied {n_copy}, converted {n_conv} -> {raw_dir(ds) / 'images'}")
    finally:
        cleanup()
    return {"dataset": ds, "copied": n_copy, "converted": n_conv}


def verify_dataset(ds: str, check_md5: bool = True, log=print) -> dict:
    """Every manifest image + mask exists, is readable, has matching size; Kvasir images are also compared by MD5 with
    the audit made when the splits were created (proves the images are the SAME files)."""
    man = manifest(ds)
    audit = pd.read_csv(splits_dir() / AUDIT[ds], dtype={"id": str}).set_index("id") if (splits_dir() / AUDIT[ds]).exists() else None
    bad, md5_bad, n = [], 0, 0
    for r in man.itertuples():
        ip, mp = get_data_root() / r.image_path, get_data_root() / r.mask_path
        n += 1
        if not ip.exists() or not mp.exists():
            bad.append((r.id, "missing")); continue
        try:
            with Image.open(ip) as im, Image.open(mp) as mk:
                if im.size != mk.size:
                    bad.append((r.id, f"size image {im.size} != mask {mk.size}")); continue
                if (r.width, r.height) != im.size:
                    bad.append((r.id, f"size {im.size} != manifest {(r.width, r.height)}")); continue
        except Exception as e:  # corrupted
            bad.append((r.id, f"unreadable: {e}")); continue
        if check_md5 and audit is not None and r.id in audit.index and ip.suffix.lower() == ".jpg":
            if file_md5(ip) != audit.loc[r.id, "md5"]:
                md5_bad += 1
    rep = {"dataset": ds, "n": n, "problems": bad[:20], "n_problems": len(bad), "md5_mismatch": md5_bad}
    log(f"[{ds}] verified {n - len(bad)}/{n} samples" + (f" | md5 differs from audit for {md5_bad}" if md5_bad else
         (" | md5 identical to the audited files" if check_md5 and audit is not None and ds == "kvasir_seg" else "")))
    for b in bad[:10]:
        log("   PROBLEM:", b)
    return rep
