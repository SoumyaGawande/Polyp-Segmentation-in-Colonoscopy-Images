"""One entry point for every architecture.

get_model(name, **kwargs)            -> nn.Module (logits out), explicit kwargs
build_model(name, pretrained=None)   -> same, kwargs taken from configs/<name>.yaml
"""
from ..utils.config import load_model_config
from .dummy import TinyUNet

MODEL_NAMES = ("unet", "deeplabv3plus", "segformer")


def get_model(name: str, **kwargs):
    name = name.lower()
    if name == "dummy":
        return TinyUNet(**kwargs)
    if name == "unet":
        from .unet import UNet
        return UNet(**kwargs)
    if name == "deeplabv3plus":
        from .deeplabv3plus import DeepLabV3Plus
        return DeepLabV3Plus(**kwargs)
    if name == "segformer":
        from .segformer import SegFormer
        return SegFormer(**kwargs)
    raise ValueError(f"unknown model '{name}' (choose from dummy, {', '.join(MODEL_NAMES)})")


def model_kwargs(name: str, pretrained: bool = None) -> dict:
    kw = dict(load_model_config(name)["model"])
    kw.pop("name", None)
    if pretrained is not None and name != "dummy":
        kw["pretrained"] = pretrained
    return kw


def build_model(name: str, pretrained: bool = None):
    return get_model(name, **model_kwargs(name, pretrained))
