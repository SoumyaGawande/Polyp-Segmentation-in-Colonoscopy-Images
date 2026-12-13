import os
from copy import deepcopy
from pathlib import Path
import yaml
from .paths import get_project_root


def load_config(path=None) -> dict:
    """YAML -> dict. POLYPGUARD_IMAGE_SIZE (smoke tests only) overrides image_size of configs/project_defaults.yaml."""
    path = Path(path) if path else get_project_root() / "configs" / "project_defaults.yaml"
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if path.name == "project_defaults.yaml" and os.environ.get("POLYPGUARD_IMAGE_SIZE"):
        cfg["image_size"] = int(os.environ["POLYPGUARD_IMAGE_SIZE"])
    return cfg


def deep_update(base: dict, over: dict) -> dict:
    """Recursive dict merge (returns a new dict)."""
    out = deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_model_config(name: str) -> dict:
    """configs/<name>.yaml -> {'model': {...kwargs...}, 'train': {...overrides...}}.
    Missing file (e.g. the 'dummy' test model) -> empty sections."""
    p = get_project_root() / "configs" / f"{name}.yaml"
    if not p.exists():
        return {"model": {}, "train": {}}
    c = load_config(p)
    return {"model": c.get("model", {}), "train": c.get("train", {})}


def load_train_config(model_name: str = None) -> dict:
    """configs/training.yaml with the per-model 'train:' overrides merged in."""
    base = load_config(get_project_root() / "configs" / "training.yaml")
    if model_name:
        base = deep_update(base, load_model_config(model_name)["train"])
    return base
