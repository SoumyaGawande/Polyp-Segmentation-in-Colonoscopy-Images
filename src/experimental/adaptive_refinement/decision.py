"""Accept / Refine / Flag reliability outcomes."""
from ...uncertainty.scoring import image_score

ACCEPT, REFINE, FLAG = "accept", "refine", "flag"


def decide(initial_score: float, n_rois: int, residual_score: float, accept_thr: float, flag_thr: float) -> str:
    """accept : the initial prediction is stable (score <= accept_thr) -> nothing is processed
    refine : uncertain, regions were found and re-processed, uncertainty is now acceptable
    flag   : significant uncertainty remains after refinement, or it is too diffuse to localise (no ROI)"""
    if initial_score <= accept_thr:
        return ACCEPT
    if n_rois == 0:
        return FLAG
    return FLAG if residual_score > flag_thr else REFINE
