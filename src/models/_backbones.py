"""ResNet loader shared by U-Net and DeepLabV3+ (torchvision, ImageNet weights optional)."""
import torchvision.models as tvm

_WEIGHTS = {"resnet34": "ResNet34_Weights", "resnet50": "ResNet50_Weights",
            "resnet101": "ResNet101_Weights"}


def load_resnet(name: str, pretrained: bool, **kwargs):
    if name not in _WEIGHTS:
        raise ValueError(f"unsupported encoder '{name}' (use one of {list(_WEIGHTS)})")
    fn = getattr(tvm, name)
    if not pretrained:
        return fn(weights=None, **kwargs)
    weights = getattr(tvm, _WEIGHTS[name]).IMAGENET1K_V1
    try:
        return fn(weights=weights, **kwargs)
    except Exception as e:  # no internet / blocked download
        raise RuntimeError(
            f"Could not download ImageNet weights for {name} ({type(e).__name__}: {e}). "
            f"Check internet access on this machine or train with --no-pretrained "
            f"(pretrained weights are strongly recommended for the final results).") from e
