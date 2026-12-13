
"""End-to-end PolypGuard adaptive refinement:

 initial full-image segmentation -> uncertainty map (MC Dropout or TTA) -> image-level gate ->
 ROI selection -> crops from the ORIGINAL-resolution image, resized to the model input ->
 same trained model -> map back -> weighted fusion (original prediction kept outside ROIs) ->
 residual uncertainty -> Accept / Refine / Flag.

 ACCEPT: retain the original prediction.
 REFINE: use the refined prediction.
 FLAG: retain the original prediction and flag for review.

 Output masks always keep the original image size.
"""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from ...data.preprocessing import normalize_image
from ...inference.predict import predict_proba
from ...uncertainty.mc_dropout import mc_dropout_predict
from ...uncertainty.tta import tta_predict
from ...utils.config import deep_update
from . import baselines
from .crop_inference import infer_crops, make_predictor
from .decision import ACCEPT, FLAG, decide, image_score
from .fusion import fuse
from .roi_selection import processed_area_fraction, select_rois


@dataclass
class RefineResult:
    prob0: np.ndarray
    prob: np.ndarray
    unc: np.ndarray
    rois: list = field(default_factory=list)
    outcome: str = ACCEPT
    initial_score: float = 0.0
    residual_score: float = 0.0
    residual_unc: np.ndarray = None
    area_frac: float = 0.0
    seconds: dict = field(default_factory=dict)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class AdaptiveRefiner:
    def __init__(
        self,
        model,
        device,
        cfg: dict,
        rcfg: dict,
        ucfg: dict,
        amp_cfg: dict = None,
        calib: dict = None,
        model_name: str = None,
    ):
        self.model = model.eval()
        self.device = device
        self.cfg = cfg
        self.rcfg = rcfg
        self.ucfg = ucfg
        self.amp = amp_cfg
        self.calib = calib
        self.model_name = model_name

        self._scales = {}
        self.size = cfg["image_size"]
        self.mean = cfg["normalize"]["mean"]
        self.std = cfg["normalize"]["std"]

        self.predict = make_predictor(
            model, self.size, device, self.mean, self.std, amp_cfg
        )
        self._predict_hi = None

    # ------------------------------------------------------------------
    # Building blocks

    def initial(self, rgb: np.ndarray) -> np.ndarray:
        return self.predict(rgb)

    def scale(self, method: str) -> float:
        """Load the validation-calibrated uncertainty scale."""
        if method not in self._scales:
            from .calibration import load_calibration

            if not self.model_name:
                raise ValueError(
                    "combined uncertainty needs AdaptiveRefiner(model_name=...) "
                    "and calibration files"
                )

            self._scales[method] = float(
                load_calibration(self.model_name, method)["unc_scale"]
            )

        return self._scales[method]

    def combine(
        self,
        unc_mc: np.ndarray,
        unc_tta: np.ndarray,
    ) -> np.ndarray:
        """Combine scale-normalised MC-Dropout and TTA uncertainty."""
        return 0.5 * (
            unc_mc / max(self.scale("mc_dropout"), 1e-12)
            + unc_tta / max(self.scale("tta"), 1e-12)
        )

    def uncertainty(self, rgb: np.ndarray, method: str = None):
        """Return mean probability and uncertainty at the input resolution."""
        method = method or self.rcfg["method"]

        if method == "combined":
            m1, u1 = self.uncertainty(rgb, "mc_dropout")
            m2, u2 = self.uncertainty(rgb, "tta")
            return 0.5 * (m1 + m2), self.combine(u1, u2)

        h, w = rgb.shape[:2]

        interpolation = (
            cv2.INTER_AREA
            if h * w > self.size ** 2
            else cv2.INTER_CUBIC
        )

        resized = cv2.resize(
            rgb,
            (self.size, self.size),
            interpolation=interpolation,
        )

        x = normalize_image(resized, self.mean, self.std)
        x = torch.from_numpy(
            x.transpose(2, 0, 1)
        ).unsqueeze(0).float()

        if method == "mc_dropout":
            result = mc_dropout_predict(
                self.model,
                x,
                self.device,
                self.ucfg["mc_dropout"]["n_passes"],
                self.amp,
                seed=0,
            )

        elif method == "tta":
            result = tta_predict(
                lambda z: predict_proba(
                    self.model, z, self.device, self.amp
                ),
                x,
                self.ucfg["tta"]["transforms"],
            )

        else:
            raise ValueError(method)

        upsample = lambda a: cv2.resize(
            a[0, 0].numpy(),
            (w, h),
            interpolation=cv2.INTER_LINEAR,
        )

        return upsample(result["mean"]), upsample(result["var"])

    def predict_hi(self, rgb):
        if self._predict_hi is None:
            self._predict_hi = make_predictor(
                self.model,
                self.rcfg["experiments"]["second_pass_size"],
                self.device,
                self.mean,
                self.std,
                self.amp,
            )

        return self._predict_hi(rgb)

    # ------------------------------------------------------------------
    # Refinement

    def refine(
        self,
        rgb,
        prob0,
        unc,
        *,
        roi_mode: str = "uncertainty",
        rcfg: dict = None,
        roi_thr: float = None,
        rois: list = None,
        compute_residual: bool = True,
        method: str = None,
        rng=None,
    ) -> RefineResult:

        """Select ROIs, infer crops and fuse predictions. No gating here."""
        rc = deep_update(self.rcfg, rcfg) if rcfg else self.rcfg

        height, width = prob0.shape
        timings = {}

        t0 = time.perf_counter()

        if rois is None:
            if roi_mode == "uncertainty":
                threshold = (
                    roi_thr
                    if roi_thr is not None
                    else self.calib["roi_thr"]
                )

                rois = select_rois(
                    unc,
                    threshold,
                    rc["roi"],
                )

            elif roi_mode == "boundary":
                rois = baselines.boundary_rois(
                    prob0,
                    rc["roi"],
                )

            elif roi_mode == "random":
                threshold = (
                    roi_thr
                    if roi_thr is not None
                    else self.calib["roi_thr"]
                )

                reference_rois = select_rois(
                    unc,
                    threshold,
                    rc["roi"],
                )

                rois = baselines.random_rois(
                    reference_rois,
                    height,
                    width,
                    rng or np.random.default_rng(0),
                )

            else:
                raise ValueError(roi_mode)

        timings["roi_select"] = time.perf_counter() - t0

        t0 = time.perf_counter()

        crop_probs = infer_crops(
            self.predict,
            rgb,
            rois,
        )

        _sync(self.device)

        timings["crop_inference"] = time.perf_counter() - t0

        t0 = time.perf_counter()

        fusion_cfg = rc["fusion"]

        final = fuse(
            prob0,
            rois,
            crop_probs,
            fusion_cfg["mode"],
            fusion_cfg["alpha"],
            fusion_cfg["feather_frac"],
        )

        timings["fusion"] = time.perf_counter() - t0

        residual_unc = None
        residual_score = 0.0

        if compute_residual and rois:
            t0 = time.perf_counter()

            crop_unc = [
                self.uncertainty(
                    rgb[r.y0:r.y1, r.x0:r.x1],
                    method,
                )[1]
                for r in rois
            ]

            residual_unc = fuse(
                unc,
                rois,
                crop_unc,
                fusion_cfg["mode"],
                fusion_cfg["alpha"],
                fusion_cfg["feather_frac"],
            )

            residual_score = image_score(
                residual_unc,
                rc["gate"]["image_score_topk"],
            )

            _sync(self.device)

            timings["residual_unc"] = time.perf_counter() - t0

        return RefineResult(
            prob0=prob0,
            prob=final,
            unc=unc,
            rois=rois,
            outcome="refine" if rois else ACCEPT,
            residual_score=residual_score,
            residual_unc=residual_unc,
            area_frac=processed_area_fraction(
                rois,
                height,
                width,
            ),
            seconds=timings,
        )

    # ------------------------------------------------------------------
    # Full adaptive inference

    def run(self, rgb: np.ndarray, method: str = None) -> RefineResult:
        """Run calibrated Accept / Refine / Flag inference."""

        assert self.calib, (
            "Calibration missing - run scripts/09_adaptive_refinement/calibrate_refinement_thresholds.py "
            "(Kvasir validation only)"
        )

        # 1. Original full-image prediction.
        t0 = time.perf_counter()
        prob0 = self.initial(rgb)
        t_init = time.perf_counter() - t0

        # 2. Calculate uncertainty.
        t0 = time.perf_counter()
        _, unc = self.uncertainty(rgb, method)
        t_unc = time.perf_counter() - t0

        # 3. Image-level acceptance gate.
        score0 = image_score(
            unc,
            self.rcfg["gate"]["image_score_topk"],
        )

        if score0 <= self.calib["accept_thr"]:
            return RefineResult(
                prob0=prob0,
                prob=prob0.copy(),
                unc=unc,
                rois=[],
                outcome=ACCEPT,
                initial_score=score0,
                residual_score=score0,
                residual_unc=unc,
                area_frac=0.0,
                seconds={
                    "initial": t_init,
                    "uncertainty": t_unc,
                },
            )

        # 4. Attempt ROI refinement.
        result = self.refine(
            rgb,
            prob0,
            unc,
            method=method,
        )

        result.initial_score = score0

        # 5. Make the calibrated decision.
        result.outcome = decide(
            score0,
            len(result.rois),
            result.residual_score,
            self.calib["accept_thr"],
            self.calib["flag_thr"],
        )

        # 6. A flagged refinement must not replace the original prediction.
        if result.outcome == FLAG:
            result.prob = prob0.copy()

        result.seconds.update({
            "initial": t_init,
            "uncertainty": t_unc,
        })

        return result
