"""Environment-aware paths. The only thing that differs between Colab, Drive and the DGX.

Override with environment variables:
    POLYPGUARD_ROOT  -> project root (code, configs, results)
    POLYPGUARD_DATA  -> data root (put this on fast local disk on the DGX)
"""
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


def in_colab() -> bool:
    return "google.colab" in sys.modules or "COLAB_GPU" in os.environ


def get_project_root() -> Path:
    env = os.environ.get("POLYPGUARD_ROOT")
    if env:
        return Path(env)
    drive_root = Path("/content/drive/MyDrive/PolypGuard")
    if in_colab() and drive_root.exists():
        return drive_root
    return _REPO_ROOT


def get_data_root() -> Path:
    env = os.environ.get("POLYPGUARD_DATA")
    return Path(env) if env else get_project_root() / "data"


def raw_dir(dataset_name: str) -> Path:
    return get_data_root() / "raw" / dataset_name


def processed_dir(dataset_name: str) -> Path:
    return get_data_root() / "processed" / dataset_name


def splits_dir() -> Path:
    return get_data_root() / "splits"


def resolve(rel_path: str) -> Path:
    """Manifest paths are stored relative to the data root, so they work on any machine."""
    return get_data_root() / rel_path


def rel_to_data(path: Path) -> str:
    return Path(path).resolve().relative_to(get_data_root().resolve()).as_posix()
