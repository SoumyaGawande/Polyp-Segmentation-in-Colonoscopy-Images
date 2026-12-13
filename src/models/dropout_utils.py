"""Find, count and switch on dropout layers (foundation for MC Dropout)."""
import torch.nn as nn

DROPOUT_TYPES = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)
NORM_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm,
              nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm2d)


def list_dropout_layers(model) -> list:
    return [(n, type(m).__name__, m.p) for n, m in model.named_modules() if isinstance(m, DROPOUT_TYPES)]


def count_dropout_layers(model) -> int:
    return len(list_dropout_layers(model))


def strip_zero_dropout(model) -> int:
    """Replace every dropout module with p == 0 by nn.Identity (pretrained transformer encoders
    ship dozens of p=0 Dropout modules; they do nothing but would confuse the MC-Dropout
    checks). Returns the number removed."""
    removed = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, DROPOUT_TYPES) and child.p == 0:
                setattr(parent, name, nn.Identity())
                removed += 1
    return removed


def set_mc_dropout_mode(model) -> None:
    """Whole model eval() (BatchNorm uses running stats), then ONLY dropout back to train()."""
    model.eval()
    for m in model.modules():
        if isinstance(m, DROPOUT_TYPES):
            m.train()


def assert_mc_dropout_mode(model) -> None:
    layers = [m for m in model.modules() if isinstance(m, DROPOUT_TYPES)]
    assert layers, "model has no nn.Dropout modules - MC Dropout would be deterministic"
    assert all(m.training for m in layers), "a dropout layer is not active"
    assert all(not m.training for m in model.modules() if isinstance(m, NORM_TYPES)), \
        "a normalisation layer is in train mode - BN statistics would be corrupted"
    assert all(m.p > 0 for m in layers), "a dropout layer has p=0"
