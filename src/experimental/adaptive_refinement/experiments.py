"""Dec 15 - refinement experiments, comparisons and ablations on ONE model and ONE split.

Main comparison (every image is refined; the gate is evaluated separately):
  standard | tta_guided | mc_guided | random_roi | boundary_roi | full_second_pass | tta_replace | tta_guided_gated
Ablations (all TTA-guided, weighted fusion unless stated): see ABLATIONS.
Uncertainty maps and the initial prediction are computed ONCE per image and shared by all variants.
"""
import time

import numpy as np
import pandas as pd
import torch

from ...evaluation.evaluate import metrics_np
from ...evaluation.failure_analysis import boundary_f1, boundary_iou, hd95
from ...evaluation.stats import bootstrap_ci, paired_wilcoxon
from .baselines import full_image_second_pass
from .decision import decide, image_score

ABLATIONS = {
    "abl_no_margin": {"roi": {"margin_frac": 0.0, "min_margin_frac": 0.0}},
    "abl_no_min_crop": {"roi": {"min_side_frac": 0.0}},
    "abl_no_merge": {"roi": {"merge_dist_frac": 0.0}},
    "abl_no_min_area": {"roi": {"min_area_frac": 0.0}},
    "abl_max_rois_1": {"roi": {"max_rois": 1}},
    "abl_alpha_1.0": {"fusion": {"alpha": 1.0}},
    "abl_alpha_0.5": {"fusion": {"alpha": 0.5}},
    "abl_no_feather": {"fusion": {"feather_frac": 0.0}},
}
MAIN = ["standard", "tta_guided", "tta_guided_gated", "mc_guided", "combined_guided", "random_roi", "boundary_roi",
        "full_second_pass", "tta_replace"]


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _row(id_, variant, group, prob, gt, secs, extra_secs, rois=0, area=0.0, outcome="", peak=float("nan")):
    m = metrics_np(prob, gt)
    pred = (prob > 0.5).astype(np.uint8)
    g = (gt > 0).astype(np.uint8)
    return {"id": id_, "variant": variant, "group": group, **m, "boundary_f1": boundary_f1(pred, g),
            "boundary_iou": boundary_iou(pred, g), "hd95": hd95(pred, g), "error_frac": float((pred != g).mean()), "n_rois": rois, "area_frac": area, "seconds": secs,
            "extra_seconds": extra_secs, "outcome": outcome, "peak_gpu_mem_MB": peak}


def run_variants(ref, calibs: dict, samples, seeds: int = 3, ablations: bool = True, use_mc: bool = True) -> pd.DataFrame:
    """ref: AdaptiveRefiner; calibs: {'tta': calib dict, 'mc_dropout': calib dict (optional)}; samples: iterable
    of (id, rgb, gt)."""
    rows = []
    dev = ref.device
    cuda = dev.type == "cuda"
    for id_, rgb, gt in samples:
        def peak():
            return torch.cuda.max_memory_allocated(dev) / 2**20 if cuda else float("nan")
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter(); prob0 = ref.initial(rgb); _sync(dev); t_init = time.perf_counter() - t0
        rows.append(_row(id_, "standard", "main", prob0, gt, t_init, 0.0, peak=peak()))

        t0 = time.perf_counter(); _, unc_t = ref.uncertainty(rgb, "tta"); _sync(dev); t_tta = time.perf_counter() - t0
        ct = calibs["tta"]
        thr_t = ct["roi_thr"]

        # ---- TTA-guided (every image refined) + its gated version
        if cuda: torch.cuda.reset_peak_memory_stats(dev)
        r = ref.refine(rgb, prob0, unc_t, roi_thr=thr_t, method="tta")
        t_ref = sum(r.seconds.values())
        rows.append(_row(id_, "tta_guided", "main", r.prob, gt, t_init + t_tta + t_ref, t_tta + t_ref,
                         len(r.rois), r.area_frac, peak=peak()))
        score0 = image_score(unc_t, ref.rcfg["gate"]["image_score_topk"])
        outcome = decide(score0, len(r.rois), r.residual_score, ct["accept_thr"], ct["flag_thr"])
        if outcome == "accept":
            rows.append(_row(id_, "tta_guided_gated", "main", prob0, gt, t_init + t_tta, t_tta, 0, 0.0, outcome))
        else:
            rows.append(_row(id_, "tta_guided_gated", "main", r.prob, gt, t_init + t_tta + t_ref, t_tta + t_ref,
                             len(r.rois), r.area_frac, outcome))

        # ---- MC-Dropout guided
        if use_mc and "mc_dropout" in calibs:
            if cuda: torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter(); _, unc_m = ref.uncertainty(rgb, "mc_dropout"); _sync(dev); t_mc = time.perf_counter() - t0
            rm = ref.refine(rgb, prob0, unc_m, roi_thr=calibs["mc_dropout"]["roi_thr"], method="mc_dropout")
            t_r = sum(rm.seconds.values())
            rows.append(_row(id_, "mc_guided", "main", rm.prob, gt, t_init + t_mc + t_r, t_mc + t_r, len(rm.rois), rm.area_frac, peak=peak()))
            # ---- both uncertainty methods combined (scale-normalised average) - does combining add anything?
            if "combined" in calibs:
                unc_c = ref.combine(unc_m, unc_t)
                rc_ = ref.refine(rgb, prob0, unc_c, roi_thr=calibs["combined"]["roi_thr"], method="combined")
                t_rc = sum(rc_.seconds.values())
                rows.append(_row(id_, "combined_guided", "main", rc_.prob, gt, t_init + t_tta + t_mc + t_rc,
                                 t_tta + t_mc + t_rc, len(rc_.rois), rc_.area_frac))

        # ---- random ROIs of identical count/size (compute-matched), averaged over seeds
        rr = []
        for sd in range(seeds):
            x = ref.refine(rgb, prob0, unc_t, roi_mode="random", roi_thr=thr_t, rng=np.random.default_rng(sd),
                           compute_residual=False)
            rr.append(_row(id_, "random_roi", "main", x.prob, gt, t_init + t_tta + sum(x.seconds.values()),
                           t_tta + sum(x.seconds.values()), len(x.rois), x.area_frac))
        rows.append({**rr[0], **{k: float(np.mean([q[k] for q in rr])) for k in
                                 ("dice", "iou", "precision", "recall", "boundary_f1", "boundary_iou", "hd95", "error_frac", "seconds", "extra_seconds", "area_frac")}})

        # ---- boundary-based ROIs (needs no uncertainty)
        b = ref.refine(rgb, prob0, unc_t, roi_mode="boundary", compute_residual=False)
        rows.append(_row(id_, "boundary_roi", "main", b.prob, gt, t_init + sum(b.seconds.values()),
                         sum(b.seconds.values()), len(b.rois), b.area_frac))

        # ---- full-image second pass at higher resolution
        if cuda: torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter(); p2 = full_image_second_pass(ref.predict_hi, rgb, prob0); _sync(dev)
        t_hi = time.perf_counter() - t0
        rows.append(_row(id_, "full_second_pass", "main", p2, gt, t_init + t_hi, t_hi, 1, 1.0, peak=peak()))

        # ---- direct crop replacement (fusion ablation, counted in the main table)
        d = ref.refine(rgb, prob0, unc_t, roi_thr=thr_t, rcfg={"fusion": {"mode": "replace"}}, compute_residual=False)
        rows.append(_row(id_, "tta_replace", "main", d.prob, gt, t_init + t_tta + sum(d.seconds.values()),
                         t_tta + sum(d.seconds.values()), len(d.rois), d.area_frac))

        # ---- ablations
        if ablations:
            for name, over in ABLATIONS.items():
                x = ref.refine(rgb, prob0, unc_t, roi_thr=thr_t, rcfg=over, compute_residual=False)
                rows.append(_row(id_, name, "ablation", x.prob, gt, t_init + t_tta + sum(x.seconds.values()),
                                 t_tta + sum(x.seconds.values()), len(x.rois), x.area_frac))
    return pd.DataFrame(rows)


def summarize(long: pd.DataFrame, eps: float = 0.005) -> pd.DataFrame:
    """One row per variant: means, paired delta vs standard (bootstrap CI + Wilcoxon), improved/unchanged/worsened."""
    base = long[long.variant == "standard"].set_index("id")
    out = []
    for v, g in long.groupby("variant", sort=False):
        g = g.set_index("id")
        common = g.index.intersection(base.index)
        d = (g.loc[common, "dice"] - base.loc[common, "dice"]).values
        row = {"variant": v, "group": g["group"].iloc[0], "n": len(g),
               **{k: float(g[k].mean()) for k in ("dice", "iou", "precision", "recall", "boundary_f1", "boundary_iou", "hd95", "error_frac")},
               "seconds": float(g.seconds.mean()), "extra_seconds": float(g.extra_seconds.mean()),
               "mean_rois": float(g.n_rois.mean()), "area_frac": float(g.area_frac.mean()),
               "peak_gpu_mem_MB": float(g.peak_gpu_mem_MB.mean()) if g.peak_gpu_mem_MB.notna().any() else float("nan")}
        if v != "standard" and len(d):
            m, lo, hi = bootstrap_ci(d)
            row.update(delta_dice=m, delta_dice_ci_lo=lo, delta_dice_ci_hi=hi,
                       p_wilcoxon=paired_wilcoxon(g.loc[common, "dice"], base.loc[common, "dice"])["p_value"],
                       n_improved=int((d > eps).sum()), n_unchanged=int((np.abs(d) <= eps).sum()), n_worsened=int((d < -eps).sum()),
                       error_reduction_pct=100 * (1 - g.error_frac.mean() / max(base.error_frac.mean(), 1e-12)))
        out.append(row)
    return pd.DataFrame(out)
