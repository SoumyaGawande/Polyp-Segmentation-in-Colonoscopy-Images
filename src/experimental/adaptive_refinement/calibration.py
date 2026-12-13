
"""ROI / gate calibration - ONLY on Kvasir-SEG validation data (guarded).
Test and CVC data must never be used for calibration.

For every candidate ROI threshold (quantiles of pooled validation uncertainty),
the real ROI selection is evaluated using:
- error_coverage: fraction of wrongly predicted pixels inside selected ROIs
- processed_area_fraction: fraction of image area processed

Objective:
    error_coverage - area_penalty * processed_area_fraction
"""

import numpy as np

from .roi_selection import processed_area_fraction, select_rois


ALLOWED_SPLITS = ("kvasir_val",)


def assert_val_only(split: str):
    """Prevent calibration on training, test, or external datasets."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            f"ROI calibration may only use {ALLOWED_SPLITS}, got '{split}' "
            "(test / external data must never influence thresholds)"
        )


def error_coverage(prob: np.ndarray, gt: np.ndarray, rois: list) -> float:
    """Calculate the fraction of incorrectly predicted pixels covered by ROIs."""
    err = (prob > 0.5) != (gt > 0.5)

    if err.sum() == 0:
        return float("nan")

    mask = np.zeros_like(err)

    for roi in rois:
        mask[roi.y0:roi.y1, roi.x0:roi.x1] = True

    return float((err & mask).sum() / err.sum())


def calibrate_roi_threshold(
    samples: list,
    roi_cfg: dict,
    quantiles,
    area_penalty: float,
):
    """
    Calibrate the ROI uncertainty threshold using validation samples.

    Each sample must contain:
        prob: predicted probability map
        unc: uncertainty map
        gt: ground-truth mask

    All maps must have the same HxW dimensions.
    Returns:
        best_threshold, candidate_results
    """
    if not samples:
        raise ValueError("Cannot calibrate ROI threshold with no samples")

    if len(quantiles) == 0:
        raise ValueError("At least one ROI quantile is required")

    pooled = np.concatenate(
        [sample["unc"].ravel()[::7] for sample in samples]
    )

    if pooled.size == 0 or not np.all(np.isfinite(pooled)):
        raise ValueError("Validation uncertainty values must be non-empty and finite")

    rows = []

    for quantile in quantiles:
        threshold = float(np.quantile(pooled, quantile))

        coverage_values = []
        area_values = []
        roi_counts = []

        for sample in samples:
            rois = select_rois(sample["unc"], threshold, roi_cfg)

            coverage = error_coverage(
                sample["prob"],
                sample["gt"],
                rois,
            )

            if not np.isnan(coverage):
                coverage_values.append(coverage)

            area_values.append(
                processed_area_fraction(
                    rois,
                    *sample["unc"].shape,
                )
            )

            roi_counts.append(len(rois))

        mean_coverage = (
            float(np.mean(coverage_values))
            if coverage_values
            else 0.0
        )

        mean_area = float(np.mean(area_values))

        objective = mean_coverage - area_penalty * mean_area

        rows.append(
            {
                "quantile": float(quantile),
                "threshold": threshold,
                "error_coverage": mean_coverage,
                "area_frac": mean_area,
                "mean_rois": float(np.mean(roi_counts)),
                "objective": objective,
            }
        )

    best = max(rows, key=lambda row: row["objective"])

    return best["threshold"], rows


def calibrate_accept(
    scores,
    dices,
    target: float,
    min_accepted: int = 5,
):
    """
    Find the largest uncertainty threshold for which the complete accepted
    group has mean Dice >= target.

    The actual acceptance rule is:
        score <= threshold

    Every distinct score is evaluated as a candidate threshold. This ensures
    that tied scores are always included together, matching the actual
    inference-time acceptance rule.

    Returns:
        threshold, reachable
    """
    scores = np.asarray(scores, dtype=float)
    dices = np.asarray(dices, dtype=float)

    if scores.ndim != 1 or dices.ndim != 1:
        raise ValueError("scores and dices must be one-dimensional")

    if len(scores) != len(dices):
        raise ValueError("scores and dices must have equal lengths")

    if len(scores) == 0:
        raise ValueError("Cannot calibrate acceptance with no samples")

    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must contain only finite values")

    if not np.all(np.isfinite(dices)):
        raise ValueError("dices must contain only finite values")

    if not 0 <= target <= 1:
        raise ValueError("target must be between 0 and 1")

    if min_accepted < 1:
        raise ValueError("min_accepted must be at least 1")

    candidate_thresholds = np.unique(scores)

    valid_thresholds = []

    for threshold in candidate_thresholds:
        accepted = scores <= threshold
        accepted_count = int(accepted.sum())

        if accepted_count < min_accepted:
            continue

        accepted_mean_dice = float(dices[accepted].mean())

        if accepted_mean_dice >= target:
            valid_thresholds.append(float(threshold))

    if not valid_thresholds:
        # A threshold immediately below the smallest score accepts no images.
        return (
            float(np.nextafter(candidate_thresholds[0], -np.inf)),
            False,
        )

    return valid_thresholds[-1], True


def calibrate_flag(residual_scores, quantile: float) -> float:
    """Calibrate the Flag threshold from validation residual uncertainty."""
    residual_scores = np.asarray(residual_scores, dtype=float)

    if residual_scores.size == 0:
        raise ValueError("Cannot calibrate Flag threshold with no residual scores")

    if not np.all(np.isfinite(residual_scores)):
        raise ValueError("Residual scores must contain only finite values")

    if not 0 <= quantile <= 1:
        raise ValueError("quantile must be between 0 and 1")

    return float(np.quantile(residual_scores, quantile))


# ---------------------------------------------------------------------------
# Calibration persistence
# ---------------------------------------------------------------------------

def calibration_path(model_name: str, method: str):
    """Return the JSON path for a model/method calibration."""
    from ..utils.paths import get_project_root

    return (
        get_project_root()
        / "results"
        / "resolution_352"
        / "uncertainty"
        / "calibration"
        / f"{model_name}_{method}.json"
    )


def save_calibration(model_name: str, method: str, calib: dict):
    """Save calibration parameters."""
    from ..utils.io import save_json

    save_json(calib, calibration_path(model_name, method))


def load_calibration(model_name: str, method: str) -> dict:
    """Load previously calibrated parameters."""
    from ..utils.io import load_json

    path = calibration_path(model_name, method)

    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing - run scripts/09_adaptive_refinement/calibrate_refinement_thresholds.py "
            "(Kvasir validation only)"
        )

    return load_json(path)
