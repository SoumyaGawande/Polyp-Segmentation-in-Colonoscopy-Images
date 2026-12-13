
"""Lossless TTA transforms (dihedral group) with EXACT inverses.

x is a tensor (B,C,H,W). Rotations need square inputs (our 352x352).
Arbitrary-angle rotation is deliberately excluded because it requires
interpolation, so the inverse would not be exact.
"""

import torch

_H, _W = 2, 3

TRANSFORMS = {
    "identity": (lambda x: x, lambda x: x),
    "hflip": (lambda x: x.flip(_W), lambda x: x.flip(_W)),
    "vflip": (lambda x: x.flip(_H), lambda x: x.flip(_H)),
    "hvflip": (lambda x: x.flip(_H, _W), lambda x: x.flip(_H, _W)),
    "rot90": (
        lambda x: torch.rot90(x, 1, (_H, _W)),
        lambda x: torch.rot90(x, -1, (_H, _W)),
    ),
    "rot180": (
        lambda x: torch.rot90(x, 2, (_H, _W)),
        lambda x: torch.rot90(x, -2, (_H, _W)),
    ),
    "rot270": (
        lambda x: torch.rot90(x, 3, (_H, _W)),
        lambda x: torch.rot90(x, -3, (_H, _W)),
    ),
}


def apply_tta(x: torch.Tensor, name: str) -> torch.Tensor:
    if name.startswith("rot") and name != "rot180" and x.shape[-1] != x.shape[-2]:
        raise ValueError("90/270-degree rotation needs square input")

    return TRANSFORMS[name][0](x)


def invert_tta(y: torch.Tensor, name: str) -> torch.Tensor:
    return TRANSFORMS[name][1](y)


@torch.no_grad()
def tta_probs(predict_fn, x: torch.Tensor, names) -> torch.Tensor:
    """Return transformed predictions mapped back to original coordinates.

    Output shape: (T,B,1,H,W).
    """
    return torch.stack([
        invert_tta(predict_fn(apply_tta(x, name)), name)
        for name in names
    ])


@torch.no_grad()
def tta_predict(
    predict_fn,
    x: torch.Tensor,
    names,
    return_stack: bool = True,
) -> dict:
    """Calculate TTA mean probability, variance and entropy.

    Each transformed prediction is mapped back to original coordinates.

    Returns:
        mean:    (B,1,H,W)
        var:     (B,1,H,W), population variance across transformations
        entropy: (B,1,H,W)

    If return_stack=True, also returns:
        stack:   (T,B,1,H,W)

    Set return_stack=False to avoid retaining all transformed predictions.
    """

    from .mc_dropout import RunningStats, binary_entropy

    stats = RunningStats()
    stack = [] if return_stack else None

    for name in names:
        prediction = invert_tta(
            predict_fn(apply_tta(x, name)),
            name,
        ).float().cpu()

        stats.update(prediction)

        if return_stack:
            stack.append(prediction)

    result = {
        "mean": stats.mean,
        "var": stats.var,
        "entropy": binary_entropy(stats.mean),
    }

    if return_stack:
        result["stack"] = torch.stack(stack)

    return result
