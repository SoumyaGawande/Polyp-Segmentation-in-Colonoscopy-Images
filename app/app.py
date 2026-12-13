"""PolypGuard research application: inference, uncertainty, and study explorer."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from app.components import display as D
from app.components.theme import hero, inject_css, kpi
from src.data.preprocessing import load_image_rgb, load_mask_binary
from src.utils.paths import get_data_root

MODEL_LABELS = {"unet": "U-Net", "deeplabv3plus": "DeepLabV3+", "segformer": "SegFormer"}
INFERENCE_AVAILABLE = importlib.util.find_spec("torch") is not None
INFERENCE_IMPORT_ERROR = None
if INFERENCE_AVAILABLE:
    try:
        from app.components.engine import available_checkpoints
    except Exception as exc:
        INFERENCE_AVAILABLE = False
        INFERENCE_IMPORT_ERROR = exc


def available_checkpoints() -> dict[int, dict[str, Path]]:
    if not INFERENCE_AVAILABLE:
        return {}
    root = ROOT / "outputs" / "training"
    candidates = {
        352: {name: root / "resolution_352" / "checkpoints" / name / "best.pt" for name in MODEL_LABELS},
        448: {name: root / "resolution_448" / "runs" / f"{name}_baseline_seed-42_size-448" / "best.pt" for name in MODEL_LABELS},
    }
    return {size: {name: path for name, path in models.items() if path.is_file()}
            for size, models in candidates.items()}


def metrics_np(probability: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    prediction = np.asarray(probability) >= threshold
    truth = np.asarray(target).astype(bool)
    tp = int(np.logical_and(prediction, truth).sum())
    fp = int(np.logical_and(prediction, ~truth).sum())
    fn = int(np.logical_and(~prediction, truth).sum())
    eps = 1e-8
    return {
        "dice": (2 * tp) / (2 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
    }

st.set_page_config(page_title="PolypGuard | Research workspace", page_icon="◉", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()


@st.cache_resource(show_spinner="Loading selected model…")
def get_engine(model: str, checkpoint: str, size: int) -> PolypEngine:
    from app.components.engine import PolypEngine
    return PolypEngine(model, Path(checkpoint), size)


@st.cache_resource(show_spinner="Preparing adaptive refinement…")
def get_refiner(model: str, checkpoint: str, size: int, seed: int, method: str):
    import torch
    from src.experimental.adaptive_refinement.pipeline import AdaptiveRefiner
    from src.inference.load import load_trained_model
    from src.utils.config import load_config, load_train_config

    calib_path = ROOT / "outputs" / "adaptive_refinement_v1" / "calibration" / f"resolution_{size}" / model / f"seed-{seed}" / f"{method}.json"
    if not calib_path.is_file():
        raise FileNotFoundError(f"Calibration file missing: {calib_path.relative_to(ROOT)}")
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    expected = (model, size, seed, "kvasir_calibration")
    actual = (calib.get("model"), calib.get("image_size"), calib.get("seed"), calib.get("split_used"))
    if actual != expected:
        raise ValueError("Calibration metadata does not match the selected model and resolution.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, _ = load_trained_model(model, Path(checkpoint), device, image_size=size)
    cfg = load_config()
    cfg["image_size"] = size
    rcfg = load_config(ROOT / "configs" / "adaptive_refinement.yaml")
    ucfg = load_config(ROOT / "configs" / "uncertainty.yaml")
    return AdaptiveRefiner(net, device, cfg, rcfg, ucfg,
                           load_train_config(model).get("amp", {"enabled": False}),
                           calib=calib, model_name=model)


@st.cache_data(show_spinner=False)
def labeled_samples() -> dict:
    samples = {}
    data_root = get_data_root()
    for split, label in (("kvasir_test", "Kvasir-SEG · internal test"),
                         ("cvc_external", "CVC-ClinicDB · external test")):
        manifest = data_root / "splits" / f"{split}.csv"
        if not manifest.is_file():
            continue
        for index, row in enumerate(pd.read_csv(manifest, dtype={"id": str}).head(80).itertuples()):
            image, mask = data_root / row.image_path, data_root / row.mask_path
            if image.is_file() and mask.is_file():
                samples[f"{label} · Example {index + 1}"] = (image, mask)
    return samples


@st.cache_data(show_spinner=False)
def table(relative_path: str) -> pd.DataFrame | None:
    path = ROOT / relative_path
    return pd.read_csv(path) if path.is_file() else None


def adaptive_table(relative_path: str) -> pd.DataFrame | None:
    """Read the current authoritative adaptive-refinement result folder."""
    return table((Path("results/adaptive_refinement_v1") / relative_path).as_posix())


def segmentation_comparison() -> pd.DataFrame | None:
    frames = []
    for size in (352, 448):
        df = table(f"results/resolution_{size}/tables/multi_seed_metrics_summary.csv")
        if df is None:
            return None
        metrics = ("dice", "iou", "precision", "recall", "boundary_iou", "hd95")
        fields = ["model", "split", "n_seeds", *[column for name in metrics for column in (f"{name}_mean", f"{name}_std", f"{name}_ci_lo", f"{name}_ci_hi")]]
        frame = df[[c for c in fields if c in df]].copy()
        frame = frame.rename(columns={c: f"{c}_{size}" for c in frame if c not in ("model", "split")})
        frames.append(frame)
    return frames[0].merge(frames[1], on=["model", "split"], how="inner")


@st.cache_data(show_spinner=False)
def baseline_seed_scores() -> pd.DataFrame:
    frames = []
    for size in (352, 448):
        frame = table(f"results/resolution_{size}/tables/multi_seed_metrics_by_seed.csv")
        if frame is not None:
            frame = frame.copy()
            frame["resolution"] = size
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@st.cache_data(show_spinner=False)
def baseline_vs_adaptive_standard() -> pd.DataFrame:
    baseline = baseline_seed_scores()
    adaptive = table("results/adaptive_refinement_v1/per_seed_summary_all.csv")
    if baseline.empty or adaptive is None:
        return pd.DataFrame()
    standard = adaptive[adaptive.variant == "standard"].copy()
    standard["seed"] = standard.seed.astype(str).str.replace("seed-", "", regex=False).astype(int)
    baseline["seed"] = baseline.seed.astype(int)
    joined = baseline.merge(
        standard[["model", "image_size", "seed", "split", "dice"]],
        left_on=["model", "resolution", "seed", "split"],
        right_on=["model", "image_size", "seed", "split"],
        suffixes=("_baseline", "_adaptive"),
        validate="one_to_one",
    )
    joined["delta"] = joined["dice_adaptive"] - joined["dice_baseline"]
    rows = []
    for keys, group in joined.groupby(["resolution", "model", "split"], sort=True):
        resolution, model, split = keys
        deltas = group.sort_values("seed").delta.astype(float).to_numpy()
        rows.append({
            "resolution": resolution, "model": model, "split": split,
            "baseline_mean": group.dice_baseline.mean(),
            "baseline_sd": group.dice_baseline.std(ddof=1),
            "adaptive_mean": group.dice_adaptive.mean(),
            "adaptive_sd": group.dice_adaptive.std(ddof=1),
            "delta_mean": deltas.mean(),
            "delta_sd": deltas.std(ddof=1),
            "seed_deltas": " · ".join(f"{value:+.4f}" for value in deltas),
            "n_seeds": len(deltas),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def uncertainty_snapshot() -> pd.DataFrame:
    frames=[]
    for size in (352,448):
        frame=table(f"results/resolution_{size}/uncertainty/multiseed_analysis/summaries/pixel_reliability_across_seeds.csv")
        if frame is not None:
            frame=frame.copy(); frame["resolution"]=size; frames.append(frame)
    if not frames:
        return pd.DataFrame()
    reliability=pd.concat(frames,ignore_index=True)
    values=reliability.pivot(index=["resolution","model","split"],columns="method",values=["auroc_mean","auroc_sd","auprc_mean","auprc_sd"])
    rows=[]
    for (size,model,split),row in values.iterrows():
        mc_auroc=row[("auroc_mean","mc_dropout")]; mc_auroc_sd=row[("auroc_sd","mc_dropout")]
        tta_auroc=row[("auroc_mean","tta")]; tta_auroc_sd=row[("auroc_sd","tta")]
        mc_auprc=row[("auprc_mean","mc_dropout")]; mc_auprc_sd=row[("auprc_sd","mc_dropout")]
        tta_auprc=row[("auprc_mean","tta")]; tta_auprc_sd=row[("auprc_sd","tta")]
        rows.append({
            "Input":f"{size} px", "Architecture":display_model(model),
            "Evaluation": {"kvasir_test":"Kvasir-SEG · internal","cvc_external":"CVC-ClinicDB · external"}.get(split,split),
            "MC Dropout · AUROC":f"{mc_auroc:.3f} ± {mc_auroc_sd:.3f}",
            "TTA · AUROC":f"{tta_auroc:.3f} ± {tta_auroc_sd:.3f}",
            "MC Dropout · AUPRC":f"{mc_auprc:.3f} ± {mc_auprc_sd:.3f}",
            "TTA · AUPRC":f"{tta_auprc:.3f} ± {tta_auprc_sd:.3f}",
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def split_manifest_audit() -> dict:
    pairs = {"Internal test": "kvasir_test", "Validation": "kvasir_val", "External test": "cvc_external"}
    result = {}
    for label, name in pairs.items():
        baseline_path = ROOT / "data" / "splits" / f"{name}.csv"
        adaptive_path = ROOT / "data" / "adaptive_refinement_v1" / "splits" / f"{name}.csv"
        if not baseline_path.is_file() or not adaptive_path.is_file():
            result[label] = {"match": None, "count": None}
            continue
        base = pd.read_csv(baseline_path, dtype={"id": str})
        refined = pd.read_csv(adaptive_path, dtype={"id": str})
        a, b = set(base.id), set(refined.id)
        result[label] = {"match": a == b, "count": len(a) if a == b else None}
    baseline_train_path = ROOT / "data" / "splits" / "kvasir_train.csv"
    adaptive_train_path = ROOT / "data" / "adaptive_refinement_v1" / "splits" / "kvasir_train.csv"
    calibration_path = ROOT / "data" / "adaptive_refinement_v1" / "splits" / "kvasir_calibration.csv"
    if all(path.is_file() for path in (baseline_train_path, adaptive_train_path, calibration_path)):
        base_train = set(pd.read_csv(baseline_train_path, dtype={"id": str}).id)
        adapt_train = set(pd.read_csv(adaptive_train_path, dtype={"id": str}).id)
        calibration = set(pd.read_csv(calibration_path, dtype={"id": str}).id)
        result["Training/calibration partition"] = {
            "match": adapt_train.isdisjoint(calibration) and adapt_train | calibration == base_train,
            "count": len(adapt_train), "calibration_count": len(calibration),
        }
    else:
        result["Training/calibration partition"] = {"match": None, "count": None}
    return result


def display_model(name: str) -> str:
    return MODEL_LABELS.get(name, str(name).replace("_", " ").title())


ADAPTIVE_VARIANT_LABELS = {
    "standard": "Standard full-frame",
    "tta_guided": "TTA-guided, no gate",
    "tta_guided_gated": "TTA-guided, gated",
    "mc_guided": "MC Dropout-guided",
    "random_roi": "Random-region control",
    "boundary_roi": "Boundary-region control",
    "full_second_pass": "Full-frame second pass",
    "tta_replace": "TTA crop replacement",
}


def show_metric_cards(frame: pd.DataFrame | None, split: str, size: int) -> None:
    if frame is None or frame.empty:
        st.info("Saved model summaries are not available in this checkout.")
        return
    subset = frame[frame.split == split]
    cols = st.columns(3)
    for col, model in zip(cols, ("unet", "deeplabv3plus", "segformer")):
        item = subset[subset.model == model]
        if item.empty:
            col.metric(MODEL_LABELS[model], "—")
        else:
            row = item.iloc[0]
            col.metric(MODEL_LABELS[model], f"{row.get(f'dice_mean_{size}', np.nan):.3f} ± {row.get(f'dice_std_{size}', np.nan):.3f}",
                       f"Dice · {size} px · {int(row.get(f'n_seeds_{size}', 0))} seeds")


checkpoints = available_checkpoints()
all_sizes = sorted(size for size, available in checkpoints.items() if available)
with st.sidebar:
    st.markdown("<div class='brand-mark'>◉ <span>POLYPGUARD</span></div>", unsafe_allow_html=True)
    page = st.radio("Workspace", ["Study overview", "Image workspace", "Study results", "Adaptive refinement", "Methods & scope"],
                    label_visibility="collapsed", key="page")
    st.markdown("<div class='sidebar-rule'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sidebar-disclaimer'><b>Research prototype</b><br>"
        "Not a clinically validated diagnostic system. "
        "Outputs must not be used for medical decisions.</div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='sidebar-spacer'></div>", unsafe_allow_html=True)


if page == "Study overview":
    hero("PolypGuard study overview", "The datasets, experiments, and evidence behind the segmentation and adaptive-refinement results.")
    st.markdown("""
    <div class="welcome-band"><div>
    <h2>Research Workflow</h2>
    <p>Explore trained segmentation models, inspect uncertainty-aware predictions, and review the study evidence across image resolutions and datasets.</p></div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div class='section-kicker'>THE TWO EVALUATION DATASETS</div>", unsafe_allow_html=True)
    dataset_cols=st.columns(2)
    with dataset_cols[0]:
        st.markdown("<div class='study-card'><div class='eyebrow'>INTERNAL DATASET · Kvasir-SEG</div><h3>1,000 labeled images</h3><p>Original baseline: 800 train · 100 validation · 100 held-out internal test.</p><p>Adaptive study: 720 train · 80 separate calibration · the same 100 validation and 100 internal-test images.</p></div>",unsafe_allow_html=True)
    with dataset_cols[1]:
        st.markdown("<div class='study-card'><div class='eyebrow'>EXTERNAL DATASET · CVC-ClinicDB</div><h3>612 labeled images</h3><p>Reserved for external evaluation. It is not used for training, validation, or calibration.</p><p>The saved external test image IDs match between the baseline and adaptive runs.</p></div>",unsafe_allow_html=True)
    st.caption("This is a two-dataset transfer study. The CVC results describe performance on one external dataset and do not establish broad clinical generalization.")
    with st.expander("What differs between the datasets in the saved image descriptors"):
        descriptors=table("results/resolution_352/tables/dataset_shift_descriptors.csv")
        if descriptors is not None:
            descriptor_names={"brightness":"Brightness","contrast":"Contrast","sharpness":"Sharpness","polyp_contrast":"Polyp contrast","saturation":"Saturation","fg_ratio":"Reference-mask area fraction","irregularity":"Reference-mask irregularity"}
            descriptors=descriptors.copy(); descriptors["Image descriptor"]=descriptors.factor.map(descriptor_names).fillna(descriptors.factor)
            st.dataframe(descriptors[["Image descriptor","kvasir_test_mean","cvc_external_mean","difference","mannwhitney_p"]].rename(columns={
                "kvasir_test_mean":"Kvasir internal mean","cvc_external_mean":"CVC external mean","difference":"CVC − Kvasir","mannwhitney_p":"Mann–Whitney p"}),hide_index=True,use_container_width=True)
            st.caption("Image-descriptor comparisons are descriptive of these evaluated cohorts. They do not establish which dataset differences caused model-performance changes.")
    st.write("")
    cards = st.columns(4)
    for col, label, value, detail, color in zip(cards,
        ("MODEL FAMILIES", "INPUT RESOLUTIONS", "EVALUATION COHORTS", "INFERENCE APPROACHES"),
        ("3", "2", "2", "3"),
        ("U-Net · DeepLabV3+ · SegFormer", "352 × 352 · 448 × 448", "Internal · external", "Standard · uncertainty · refinement"),
        ("violet", "teal", "blue", "amber")):
        with col: kpi(label, value, detail, color)
    st.markdown("<div class='section-kicker'>GET STARTED</div>", unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        st.markdown("<div class='feature-card'><span class='feature-icon'>◌</span><h3>Inspect an image</h3><p>Upload a still frame or choose a labeled research example. Compare model predictions and uncertainty overlays.</p></div>", unsafe_allow_html=True)
        st.button("Open image workspace →", use_container_width=True, on_click=lambda: st.session_state.update(page="Image workspace"))
    with b:
        st.markdown("<div class='feature-card'><span class='feature-icon teal-icon'>▥</span><h3>Explore the evidence</h3><p>Review three-seed metrics, resolution comparisons, calibration summaries and reliability analyses.</p></div>", unsafe_allow_html=True)
        st.button("Explore study results →", use_container_width=True, on_click=lambda: st.session_state.update(page="Study results"))
    with c:
        st.markdown("<div class='feature-card'><span class='feature-icon amber-icon'>⌁</span><h3>Understand refinement</h3><p>See how uncertainty-guided regions trigger Accept, Refine or Flag and compare the saved experiment results.</p></div>", unsafe_allow_html=True)
        st.button("View adaptive study →", use_container_width=True, on_click=lambda: st.session_state.update(page="Adaptive refinement"))
    st.markdown("<div class='section-kicker'>LATEST STUDY SNAPSHOT · BOTH INPUT RESOLUTIONS</div>", unsafe_allow_html=True)
    snapshot_frame=segmentation_comparison()
    snapshot_split=st.radio("Snapshot cohort",["kvasir_test","cvc_external"],horizontal=True,key="home_split",
        format_func=lambda value:"Kvasir-SEG · internal test" if value=="kvasir_test" else "CVC-ClinicDB · external test")
    for snapshot_size in (352,448):
        st.markdown(f"**Segmentation Dice · three-seed mean · {snapshot_size} px**")
        show_metric_cards(snapshot_frame,snapshot_split,snapshot_size)
    st.markdown("#### Resolution comparison · 352 px versus 448 px")
    if snapshot_frame is not None and not snapshot_frame.empty:
        paired_dice=table("results/resolution_comparison/segmentation/metrics_by_seed/paired_resolution_summary.csv")
        paired_dice=paired_dice[paired_dice.metric=="dice"] if paired_dice is not None else pd.DataFrame()
        rows=[]
        for _,item in snapshot_frame.iterrows():
            if item.split not in ("kvasir_test","cvc_external"): continue
            if not paired_dice.empty:
                interval=paired_dice[(paired_dice.model==item.model)&(paired_dice.split==item.split)]
                paired_delta=float(interval.mean_delta_448_minus_352.iloc[0]) if not interval.empty else float("nan")
                paired_sd=float(interval.sd_delta.iloc[0]) if not interval.empty else float("nan")
            else: paired_delta=float(item.dice_mean_448-item.dice_mean_352); paired_sd=float("nan")
            rows.append({"Dataset":"Kvasir-SEG · internal" if item.split=="kvasir_test" else "CVC-ClinicDB · external",
                "Architecture":display_model(item.model),"352 px Dice":f"{item.dice_mean_352:.4f} ± {item.dice_std_352:.4f}",
                "448 px Dice":f"{item.dice_mean_448:.4f} ± {item.dice_std_448:.4f}",
                "Paired change · 448−352":f"{paired_delta:+.4f} ± {paired_sd:.4f}" if np.isfinite(paired_sd) else f"{paired_delta:+.4f}"})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.caption("Score columns are means ± SD across three seeds. The paired change is computed from matched seed scores; all saved Dice intervals include zero, so these data do not establish a general resolution advantage.")
    st.markdown("#### Uncertainty comparison · MC Dropout and TTA")
    uncertainty_view=uncertainty_snapshot()
    if not uncertainty_view.empty:
        st.dataframe(uncertainty_view,hide_index=True,use_container_width=True)
        st.caption("Pixel-level error-ranking means ± SD across three seeds, for both datasets and both resolutions. TTA AUROC is higher in all 12 model/resolution/cohort comparisons; AUPRC rankings vary.")
    else:
        st.info("Saved multi-seed MC Dropout/TTA summaries are not available.")
    st.markdown("#### Separate 800-image and 720-image training runs")
    overview_run_comparison=baseline_vs_adaptive_standard()
    if not overview_run_comparison.empty:
        overview_run_comparison=overview_run_comparison.copy()
        overview_run_comparison["Dataset"]=overview_run_comparison.split.map({"kvasir_test":"Kvasir-SEG · internal","cvc_external":"CVC-ClinicDB · external"})
        overview_run_comparison["Architecture"]=overview_run_comparison.model.map(display_model)
        overview_run_comparison["Input"]=overview_run_comparison.resolution.astype(str)+" px"
        run_display=overview_run_comparison[["Dataset","Input","Architecture","baseline_mean","adaptive_mean","delta_mean","n_seeds"]].rename(columns={
            "baseline_mean":"800-train baseline Dice","adaptive_mean":"720-train standard Dice","delta_mean":"Adaptive − baseline","n_seeds":"Seeds"})
        run_display["800-train baseline Dice"]=overview_run_comparison.apply(lambda row:f"{row.baseline_mean:.4f} ± {row.baseline_sd:.4f}",axis=1)
        run_display["720-train standard Dice"]=overview_run_comparison.apply(lambda row:f"{row.adaptive_mean:.4f} ± {row.adaptive_sd:.4f}",axis=1)
        run_display["Adaptive − baseline"]=overview_run_comparison.apply(lambda row:f"{row.delta_mean:+.4f} ± {row.delta_sd:.4f}",axis=1)
        st.dataframe(run_display,hide_index=True,use_container_width=True)
        st.caption("These are descriptive differences between separate training runs. Same-number seeds and matched evaluation IDs do not prove training-set size was the only changed factor.")
        with st.expander("Per-seed differences for the 800-versus-720 comparison"):
            st.dataframe(overview_run_comparison[["Dataset","Input","Architecture","baseline_sd","adaptive_sd","seed_deltas","n_seeds"]].rename(columns={
                "baseline_sd":"Baseline seed SD","adaptive_sd":"Adaptive-run seed SD","seed_deltas":"Per-seed differences · 42 / 43 / 44","n_seeds":"Seeds"}),hide_index=True,use_container_width=True)
    st.markdown("<div class='section-kicker'>TWO SEPARATE MODEL RUNS</div>", unsafe_allow_html=True)
    base_col, adaptive_col = st.columns(2)
    with base_col:
        st.markdown("<div class='feature-card'><span class='eyebrow'>ORIGINAL BASELINE STUDY</span><h3>800 training images</h3><p>100 validation · 100 internal test · 612 external CVC images</p><p>Three architectures · two resolutions · three seeds</p></div>", unsafe_allow_html=True)
    with adaptive_col:
        st.markdown("<div class='feature-card'><span class='eyebrow'>ADAPTIVE STUDY</span><h3>720 training + 80 calibration images</h3><p>100 validation · 100 internal test · 612 external CVC images</p><p>Separate trained checkpoints · eight inference variants</p></div>", unsafe_allow_html=True)
    audit = split_manifest_audit()
    if audit and all(info["match"] is True for info in audit.values()):
        st.caption("Split audit passed: adaptive training and calibration partition the original 800 training images; validation and both test cohorts have matching IDs. The two model runs remain separate experiments, so score differences cannot be attributed to training-set size alone.")
    st.markdown("<div class='insight-band'><b>What the study shows</b><span>SegFormer leads the reported mean Dice comparisons. Higher resolution has no consistent, statistically clear advantage. TTA ranks pixel errors better by AUROC across the saved multi-seed comparisons, while adaptive refinement mostly keeps the standard prediction and does not show a reliable overall gain.</span></div>", unsafe_allow_html=True)
    st.caption("All results are retrospective research measurements across two datasets. They are not clinical performance guarantees.")


elif page == "Image workspace":
    hero("Image workspace", "Run an interactive research prediction and inspect its spatial outputs.")
    st.markdown("Upload a single colonoscopy still frame or select a labeled example")
    if not INFERENCE_AVAILABLE:
        st.info("Saved study findings remain available without PyTorch. Live model inference needs the project’s PyTorch environment and installed model dependencies; set those up before using this workspace.")
    result_context = None
    with st.container(border=True):
        left, right = st.columns([1.0, 1.0], gap="large")
        with left:
            source = st.radio("Image source", ["Upload image", "Labeled example"], horizontal=True)
            rgb, gt, source_label = None, None, ""
            if source == "Upload image":
                upload = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "tif", "tiff"], help="One still frame, up to 50 MB.")
                if upload:
                    try:
                        rgb = np.asarray(Image.open(io.BytesIO(upload.getvalue())).convert("RGB"), dtype=np.uint8)
                        source_label = f"upload:{upload.name}"
                    except Exception as exc:
                        print(f"PolypGuard image-load error: {type(exc).__name__}: {exc}")
                        st.error("Unable to read this image. Choose a supported image file and try again.")
            else:
                samples = labeled_samples()
                if samples:
                    selected = st.selectbox("Research example", list(samples))
                    img_path, mask_path = samples[selected]
                    rgb, gt, source_label = load_image_rgb(img_path), load_mask_binary(mask_path), f"sample:{selected}"
                else: st.info("No labeled examples were found. Check dataset setup or upload an image.")
            if rgb is not None:
                st.image(rgb, caption=f"Input frame · {rgb.shape[1]} × {rgb.shape[0]} px", use_container_width=True)
        with right:
            size_options = [s for s in all_sizes if checkpoints.get(s)]
            if not size_options:
                st.warning("No trained baseline checkpoints were found.")
            else:
                size = st.selectbox("Model input", size_options, format_func=lambda x: f"{x} × {x} pixels")
                model = st.selectbox("Model family", list(checkpoints[size]), format_func=lambda x: MODEL_LABELS[x])
                method = st.selectbox("Prediction workflow", ["Standard prediction", "MC Dropout uncertainty", "TTA uncertainty", "Adaptive refinement"])
                threshold = st.slider("Mask display threshold", 0.05, 0.95, 0.50, 0.01)
                opacity = st.slider("Overlay opacity", 0.15, 0.85, 0.48, 0.01)
                mc_passes = st.slider("MC Dropout passes", 5, 50, 20, 5) if method == "MC Dropout uncertainty" else 20
                seed = st.selectbox("Adaptive model seed", [42, 43, 44]) if method == "Adaptive refinement" else 42
                adaptive_method = st.selectbox("Refinement uncertainty", ["tta", "mc_dropout"], format_func=lambda x: "Test-time augmentation" if x == "tta" else "Monte Carlo Dropout") if method == "Adaptive refinement" else "tta"
                cp = (ROOT / "outputs" / "adaptive_refinement_v1" / "training" / f"resolution_{size}" / model / f"seed-{seed}" / "best.pt") if method == "Adaptive refinement" else checkpoints[size][model]
                if method == "Adaptive refinement" and not cp.is_file(): st.warning(f"Adaptive inference artifacts are unavailable for {MODEL_LABELS[model]} at {size}px, seed {seed}.")
                can_run = rgb is not None and cp.is_file()
                run = st.button("Run analysis", type="primary", disabled=not can_run, use_container_width=True)
                ident = hashlib.sha256(rgb.tobytes()).hexdigest()[:20] if rgb is not None else ""
                key = (ident, str(cp), size, method, threshold, mc_passes, seed, adaptive_method)
                result_context = (rgb, gt, model, size, method, threshold, opacity, seed, key)
                if run:
                    try:
                        with st.spinner("Running model inference…"):
                            if method == "Adaptive refinement":
                                engine = get_refiner(model, str(cp), size, seed, adaptive_method)
                                out = engine.run(rgb, method=adaptive_method)
                                output = {"probability": out.prob, "uncertainty": out.unc, "elapsed_seconds": sum(out.seconds.values()),
                                          "outcome": out.outcome, "rois": out.rois, "prob0": out.prob0,
                                          "area_frac": out.area_frac, "initial_score": out.initial_score, "residual_score": out.residual_score}
                            else:
                                engine = get_engine(model, str(cp), size)
                                mode = "MC Dropout" if method.startswith("MC") else "TTA" if method.startswith("TTA") else "Standard"
                                output = engine.predict(rgb, method=mode, mc_passes=mc_passes)
                        st.session_state["image_result"] = {"key": key, "output": output, "model": model, "size": size, "source": source_label, "method": method}
                    except Exception as exc:
                        print(f"PolypGuard inference error: {type(exc).__name__}: {exc}")
                        st.error("Analysis could not be completed. Check the selected model environment and saved calibration artifacts, then retry.")
    if result_context:
        rgb, gt, model, size, method, threshold, opacity, seed, key = result_context
        result = st.session_state.get("image_result")
        if rgb is not None and result and result["key"] == key:
            output = result["output"]
            prediction = output["probability"] >= threshold
            st.subheader("Analysis output")
            panes = st.columns(3 if output["uncertainty"] is not None else 2)
            with panes[0]: st.image(rgb, caption="Input frame", use_container_width=True)
            with panes[1]: st.image(D.mask_overlay(rgb, prediction, opacity), caption="Predicted region", use_container_width=True)
            if output["uncertainty"] is not None:
                with panes[2]: st.image(D.uncertainty_overlay(rgb, output["uncertainty"]), caption="Prediction variance overlay", use_container_width=True)
            if output.get("rois"):
                from src.experimental.adaptive_refinement.roi_viz import draw_rois
                st.image(draw_rois(rgb.copy(), output["rois"]), caption="Selected refinement regions", use_container_width=True)
            metric_cols = st.columns(3)
            metric_cols[0].metric("Inference time", f"{output['elapsed_seconds']:.2f} s")
            metric_cols[1].metric("Model", MODEL_LABELS[model])
            if gt is not None:
                aligned_gt = cv2.resize(gt, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
                values = metrics_np(output["probability"], aligned_gt, threshold)
                metric_cols[2].metric("Labeled Dice", f"{values['dice']:.3f}")
                st.caption(f"Research-example metrics · IoU {values['iou']:.3f} · Precision {values['precision']:.3f} · Recall {values['recall']:.3f}")
            elif method == "Adaptive refinement":
                metric_cols[2].metric("Refinement decision", output["outcome"].upper())
                st.caption(f"Processed ROI area: {output['area_frac']:.1%} · calibrated Kvasir thresholding · seed {seed}")
            elif output["uncertainty"] is not None:
                score = float(np.mean(np.sort(output["uncertainty"].ravel())[-max(1, int(output["uncertainty"].size * .05)):]))
                metric_cols[2].metric("Top 5% variance", f"{score:.5f}")
            mask_buffer = io.BytesIO()
            Image.fromarray((prediction.astype(np.uint8) * 255)).save(mask_buffer, format="PNG")
            overlay_buffer = io.BytesIO()
            Image.fromarray(D.mask_overlay(rgb, prediction, opacity)).save(overlay_buffer, format="PNG")
            export_cols = st.columns(2)
            export_cols[0].download_button("Download binary mask", mask_buffer.getvalue(), file_name="polypguard_mask.png", mime="image/png")
            export_cols[1].download_button("Download overlay", overlay_buffer.getvalue(), file_name="polypguard_overlay.png", mime="image/png")
            st.warning("Model output is an unvalidated research prediction. It can miss lesions or produce false regions; do not use it for diagnosis or treatment.")
        elif result:
            st.caption("Input or analysis settings changed. Run analysis to refresh the displayed output.")


elif page == "Study results":
    hero("Study findings", "The complete evidence story: model performance, uncertainty, transfer and the separate refinement experiment.")
    seg = segmentation_comparison()
    t_main, t_sizes, t_unc, t_transfer, t_assets, t_detail = st.tabs(
        ["Baseline results", "Resolution & training runs", "Uncertainty", "Transfer & error patterns", "Efficiency & figures", "Additional analyses"]
    )
    with t_main:
        st.subheader("Segmentation performance across three seeds")
        if seg is None:
            st.info("Saved three-seed model summaries are not available.")
        else:
            cohort_view = st.radio("Evaluation cohorts", ["both", "kvasir_test", "cvc_external"], horizontal=True, key="baseline_split",
                format_func=lambda x: {"both":"Both datasets","kvasir_test":"Kvasir-SEG · internal test","cvc_external":"CVC-ClinicDB · external test"}[x])
            splits = ["kvasir_test","cvc_external"] if cohort_view == "both" else [cohort_view]
            metric = st.selectbox("Segmentation measure", ["dice", "iou", "precision", "recall", "boundary_iou", "hd95"], key="baseline_metric",
                format_func=lambda x: {"dice":"Dice","iou":"IoU","precision":"Precision","recall":"Recall","boundary_iou":"Boundary IoU","hd95":"HD95 · lower is better"}[x])
            summary_size=st.radio("Summary table input",[352,448],horizontal=True,key="baseline_summary_size",format_func=lambda value:f"{value} px")
            seed_scores = baseline_seed_scores()
            points = seed_scores[seed_scores.split.isin(splits)].copy()
            points["model_label"] = points.model.map(display_model)
            points["seed_label"] = points.seed.astype(str)
            points["Evaluation"] = points.split.map({"kvasir_test":"Kvasir-SEG · internal test","cvc_external":"CVC-ClinicDB · external test"})
            fig = px.line(points, x="resolution", y=metric, color="model_label", symbol="seed_label", facet_col="Evaluation",
                line_group=points.model.astype(str) + " · seed " + points.seed_label,
                markers=True, category_orders={"resolution":[352,448]},
                labels={"resolution":"Model input (pixels)", metric:metric.upper(), "model_label":"Architecture", "seed_label":"Seed"},
                title=f"Per-seed {metric.upper()} · same seed connected across resolutions")
            fig.update_layout(legend_title_text="Architecture · marker shape = seed")
            st.plotly_chart(fig, use_container_width=True)
            rows = seg[seg.split.isin(splits)].copy()
            rows["Architecture"] = rows.model.map(display_model)
            rows["Evaluation"] = rows.split.map({"kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"})
            summary_columns=["Architecture","Evaluation",f"n_seeds_{summary_size}",f"{metric}_mean_{summary_size}",f"{metric}_std_{summary_size}",f"{metric}_ci_lo_{summary_size}",f"{metric}_ci_hi_{summary_size}"]
            summary=rows[summary_columns].rename(columns={f"n_seeds_{summary_size}":"Seeds",f"{metric}_mean_{summary_size}":f"{metric.upper()} mean",f"{metric}_std_{summary_size}":"Seed SD",f"{metric}_ci_lo_{summary_size}":"95% interval low",f"{metric}_ci_hi_{summary_size}":"95% interval high"})
            st.dataframe(summary, hide_index=True, use_container_width=True)
            with st.expander("All baseline measures and seed intervals for the selected input"):
                full_columns=["Architecture","Evaluation"]
                full_rename={}
                for name,label in {"dice":"Dice","iou":"IoU","precision":"Precision","recall":"Recall","boundary_iou":"Boundary IoU","hd95":"HD95"}.items():
                    for suffix,text in (("mean","mean"),("std","seed SD"),("ci_lo","95% low"),("ci_hi","95% high")):
                        col_name=f"{name}_{suffix}_{summary_size}"
                        if col_name in rows.columns:
                            full_columns.append(col_name); full_rename[col_name]=f"{label} {text}"
                st.dataframe(rows[full_columns].rename(columns=full_rename),hide_index=True,use_container_width=True)
            with st.expander("All saved baseline scores by seed"):
                seed_table=seed_scores.copy()
                seed_table["Architecture"]=seed_table.model.map(display_model)
                seed_table["Evaluation"]=seed_table.split.map({"kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"})
                st.dataframe(seed_table[["resolution","Architecture","seed","Evaluation","dice","iou","precision","recall","boundary_iou","hd95"]].rename(columns={
                    "resolution":"Input (px)","seed":"Seed","dice":"Dice","iou":"IoU","precision":"Precision","recall":"Recall","boundary_iou":"Boundary IoU","hd95":"HD95"}),hide_index=True,use_container_width=True)
            st.caption("Means and SDs are across the three training seeds. Image-level and seed-level uncertainty are different; these summaries describe seed variation.")
            if metric == "dice":
                best = rows.loc[rows["dice_mean_448"].idxmax()]
                st.markdown(f"<div class='insight-band'><b>Highest 448 px Dice among displayed cohorts</b><span>{best['Architecture']} · {best['dice_mean_448']:.4f} ± {best['dice_std_448']:.4f}. This is a benchmark result, not a clinical recommendation.</span></div>", unsafe_allow_html=True)
    with t_sizes:
        st.subheader("Does 448 px consistently outperform 352 px?")
        paired = table("results/resolution_comparison/segmentation/metrics_by_seed/paired_resolution_summary.csv")
        if paired is not None:
            cohort = st.selectbox("Evaluation cohort", sorted(paired.split.unique()), key="paired_split",
                format_func=lambda x:"Kvasir-SEG · internal test" if x=="kvasir_test" else "CVC-ClinicDB · external test")
            paired_labels={"dice":"Dice","iou":"IoU","precision":"Precision","recall":"Recall","boundary_iou":"Boundary IoU","hd95":"HD95 · lower is better"}
            metric = st.selectbox("Paired measure", sorted(paired.metric.unique()), key="paired_metric",format_func=lambda value:paired_labels.get(value,value))
            rows = paired[(paired.split == cohort) & (paired.metric == metric)].copy()
            fig = go.Figure()
            for _, row in rows.iterrows():
                fig.add_trace(go.Scatter(x=[display_model(row.model)], y=[row.mean_delta_448_minus_352], mode="markers",
                    name=display_model(row.model), showlegend=False,
                    error_y={"type":"data", "symmetric":False,
                        "array":[max(0, row.ci95_seed_high-row.mean_delta_448_minus_352)],
                        "arrayminus":[max(0, row.mean_delta_448_minus_352-row.ci95_seed_low)], "thickness":1.5, "width":6}))
            fig.add_hline(y=0, line_dash="dash", line_color="#73817b")
            fig.update_layout(title=f"Paired seed difference · 448 minus 352 · {metric.upper()}",
                xaxis_title="Architecture", yaxis_title="Mean paired difference with 95% interval", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(rows.rename(columns={"model":"Architecture","mean_delta_448_minus_352":"Mean difference","ci95_seed_low":"95% interval low","ci95_seed_high":"95% interval high","n_paired_seeds":"Paired seeds"}), hide_index=True, use_container_width=True)
            with st.expander("All paired resolution summaries"):
                full_paired=paired.copy(); full_paired["Architecture"]=full_paired.model.map(display_model)
                full_paired["Evaluation"]=full_paired.split.map({"kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"})
                full_paired["Measure"]=full_paired.metric.map(paired_labels)
                st.dataframe(full_paired[["Architecture","Evaluation","Measure","mean_delta_448_minus_352","sd_delta","ci95_seed_low","ci95_seed_high","n_paired_seeds"]].rename(columns={
                    "mean_delta_448_minus_352":"Mean 448 − 352","sd_delta":"Seed SD","ci95_seed_low":"95% interval low","ci95_seed_high":"95% interval high","n_paired_seeds":"Paired seeds"}),hide_index=True,use_container_width=True)
            with st.expander("Per-seed 352-to-448 values and differences"):
                seed_pairs=table("results/resolution_comparison/segmentation/metrics_by_seed/paired_resolution_deltas_by_seed.csv")
                if seed_pairs is not None:
                    seed_pairs=seed_pairs.copy(); seed_pairs["Architecture"]=seed_pairs.model.map(display_model)
                    seed_pairs["Evaluation"]=seed_pairs.split.map({"kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"})
                    st.dataframe(seed_pairs.drop(columns=["model","split"]).rename(columns={"seed":"Seed","dice_352":"Dice · 352 px","dice_448":"Dice · 448 px","dice_delta_448_minus_352":"Dice difference · 448−352",
                        "iou_352":"IoU · 352 px","iou_448":"IoU · 448 px","iou_delta_448_minus_352":"IoU difference · 448−352",
                        "precision_352":"Precision · 352 px","precision_448":"Precision · 448 px","precision_delta_448_minus_352":"Precision difference · 448−352",
                        "recall_352":"Recall · 352 px","recall_448":"Recall · 448 px","recall_delta_448_minus_352":"Recall difference · 448−352",
                        "boundary_iou_352":"Boundary IoU · 352 px","boundary_iou_448":"Boundary IoU · 448 px","boundary_iou_delta_448_minus_352":"Boundary IoU difference · 448−352",
                        "hd95_352":"HD95 · 352 px","hd95_448":"HD95 · 448 px","hd95_delta_448_minus_352":"HD95 difference · 448−352"}),hide_index=True,use_container_width=True)
            if metric == "dice" and (rows.ci95_seed_low.le(0) & rows.ci95_seed_high.ge(0)).all():
                st.info("Every displayed three-seed interval includes zero. The study does not establish a consistent resolution advantage.")
            st.caption("Intervals are based on three paired seed-level scores. They are not patient-level or image-level confidence intervals.")
        st.divider()
        st.subheader("Original 800-image training run versus the separate 720-image run")
        comparison = baseline_vs_adaptive_standard()
        if comparison.empty:
            st.info("There are not enough saved standard-run scores to build this comparison.")
        else:
            rows = comparison.copy()
            rows["Architecture"] = rows.model.map(display_model)
            rows["Input"] = rows.resolution.astype(str) + " px"
            rows["Dataset"] = rows.split.map({"kvasir_test":"Kvasir-SEG · internal","cvc_external":"CVC-ClinicDB · external"})
            fig = px.bar(rows, x="Architecture", y="delta_mean", color="Input", facet_col="Dataset", barmode="group", error_y="delta_sd",
                color_discrete_sequence=["#6A64AF", "#317C79"], labels={"delta_mean":"Adaptive-run standard − original baseline Dice","delta_sd":"Seed SD"},
                title="All 12 comparisons · descriptive difference between separate training runs")
            fig.add_hline(y=0, line_dash="dash", line_color="#73817b")
            st.plotly_chart(fig, use_container_width=True)
            detail=rows[["Dataset","Input","Architecture","baseline_mean","baseline_sd","adaptive_mean","adaptive_sd","delta_mean","delta_sd","n_seeds"]].copy()
            detail["800-train baseline Dice · mean ± SD"]=detail.apply(lambda row:f"{row.baseline_mean:.4f} ± {row.baseline_sd:.4f}",axis=1)
            detail["720-train standard Dice · mean ± SD"]=detail.apply(lambda row:f"{row.adaptive_mean:.4f} ± {row.adaptive_sd:.4f}",axis=1)
            detail["Adaptive − baseline · mean ± SD"]=detail.apply(lambda row:f"{row.delta_mean:+.4f} ± {row.delta_sd:.4f}",axis=1)
            detail=detail[["Dataset","Input","Architecture","800-train baseline Dice · mean ± SD","720-train standard Dice · mean ± SD","Adaptive − baseline · mean ± SD","n_seeds"]].rename(columns={"n_seeds":"Seeds"})
            st.dataframe(detail, hide_index=True, use_container_width=True)
            with st.expander("Exact per-seed differences for all 36 comparisons"):
                st.dataframe(rows[["Dataset","Input","Architecture","seed_deltas","n_seeds"]].rename(columns={
                    "seed_deltas":"Adaptive standard − original baseline · seeds 42 / 43 / 44","n_seeds":"Seeds"}),hide_index=True,use_container_width=True)
            audit = split_manifest_audit()
            if all(item["match"] is True for item in audit.values()):
                st.success("All 36 seed/model/resolution/test-split pairs are present. Saved manifests confirm the same validation and test IDs; adaptive training and calibration are disjoint and exactly partition the original training set.")
            st.warning("This compares checkpoints from two training runs. Other differences in training code, environment, or model selection may contribute; the observed score changes cannot be attributed to training-set size alone.")
            st.caption("The adaptive standard rows are the unrefined predictions from the adaptive study’s own checkpoints. They are kept separate from the original baseline and from the gated-refinement effect.")
    with t_unc:
        st.subheader("Does uncertainty track segmentation errors?")
        pixel_frames, image_frames = [], []
        for size in (352, 448):
            pixel = table(f"results/resolution_{size}/uncertainty/multiseed_analysis/summaries/pixel_reliability_across_seeds.csv")
            image = table(f"results/resolution_{size}/uncertainty/multiseed_analysis/summaries/image_reliability_across_seeds.csv")
            if pixel is not None: pixel = pixel.copy(); pixel["resolution"] = size; pixel_frames.append(pixel)
            if image is not None: image = image.copy(); image["resolution"] = size; image_frames.append(image)
        if not pixel_frames:
            st.info("Three-seed uncertainty summaries are not available.")
        else:
            reliability = pd.concat(pixel_frames, ignore_index=True)
            cohort = st.selectbox("Evaluation cohort", ["kvasir_test","cvc_external"], key="unc_split",
                format_func=lambda x:"Kvasir-SEG · internal test" if x=="kvasir_test" else "CVC-ClinicDB · external test")
            measure = st.selectbox("Error-ranking measure", ["auroc_mean","auprc_mean","spearman_mean"], key="unc_measure",
                format_func=lambda x:{"auroc_mean":"Pixel AUROC","auprc_mean":"Pixel AUPRC","spearman_mean":"Pixel Spearman correlation"}[x])
            sd_column = measure.replace("_mean","_sd")
            rows = reliability[reliability.split == cohort].copy()
            rows["Architecture"] = rows.model.map(display_model)
            rows["Method"] = rows.method.map({"mc_dropout":"MC Dropout","tta":"Test-time augmentation"})
            rows["Input"] = rows.resolution.astype(str) + " px"
            fig = px.bar(rows, x="Architecture", y=measure, color="Method", facet_col="Input", barmode="group",
                error_y=sd_column, range_y=[0,1], color_discrete_map={"MC Dropout":"#6A64AF","Test-time augmentation":"#317C79"},
                labels={measure:measure.replace("_mean", "").upper()}, title="Pixel error ranking across three seeds")
            st.plotly_chart(fig, use_container_width=True)
            display = rows[["Input","Architecture","Method","error_rate_mean","auroc_mean","auroc_sd","auprc_mean","auprc_sd","spearman_mean","spearman_sd"]].rename(columns={
                "error_rate_mean":"Error prevalence","auroc_mean":"AUROC mean","auroc_sd":"AUROC seed SD","auprc_mean":"AUPRC mean","auprc_sd":"AUPRC seed SD","spearman_mean":"Spearman mean","spearman_sd":"Spearman seed SD"})
            st.dataframe(display, hide_index=True, use_container_width=True)
            if measure == "auroc_mean":
                grouped = rows.pivot_table(index=["resolution","model","split"],columns="method",values="auroc_mean")
                tta_wins = bool((grouped["tta"] > grouped["mc_dropout"]).all())
                st.markdown(f"<div class='insight-band'><b>Across-seed AUROC pattern</b><span>{'TTA is higher than MC Dropout in every saved model/resolution/cohort comparison.' if tta_wins else 'The method ranking varies across saved model/resolution/cohort comparisons.'} AUPRC rankings vary; AUPRC also depends on error prevalence.</span></div>", unsafe_allow_html=True)
            if image_frames:
                st.markdown("#### Image-level uncertainty")
                image_rel = pd.concat(image_frames, ignore_index=True)
                image_rel = image_rel[image_rel.split == cohort].copy()
                image_metric = st.selectbox("Image-level measure", ["spearman_score_topk_vs_1-dice_mean","auroc_score_topk_poor<0.8_mean"], key="img_rel_metric",
                    format_func=lambda x:"Correlation with 1 − Dice" if x.startswith("spearman") else "Detecting images with Dice below 0.8")
                image_rel["Architecture"] = image_rel.model.map(display_model)
                image_rel["Method"] = image_rel.method.map({"mc_dropout":"MC Dropout","tta":"Test-time augmentation"})
                image_rel["Input"] = image_rel.resolution.astype(str) + " px"
                sd_col = image_metric.replace("_mean","_sd")
                fig_i = px.bar(image_rel,x="Architecture",y=image_metric,color="Method",facet_col="Input",barmode="group",error_y=sd_col,
                    range_y=[0,1],color_discrete_map={"MC Dropout":"#6A64AF","Test-time augmentation":"#317C79"},
                    title="Image-level uncertainty · three-seed summary")
                st.plotly_chart(fig_i,use_container_width=True)
                with st.expander("All saved image-level uncertainty measures"):
                    image_cols=[c for c in image_rel.columns if c in {
                        "spearman_score_topk_vs_1-dice_mean","spearman_score_topk_vs_1-dice_sd",
                        "auroc_score_topk_poor<0.7_mean","auroc_score_topk_poor<0.7_sd",
                        "auroc_score_topk_poor<0.8_mean","auroc_score_topk_poor<0.8_sd",
                        "auroc_score_topk_poor<0.9_mean","auroc_score_topk_poor<0.9_sd",
                        "spearman_score_mean_vs_1-dice_mean","spearman_score_mean_vs_1-dice_sd",
                        "auroc_score_mean_poor<0.7_mean","auroc_score_mean_poor<0.7_sd",
                        "auroc_score_mean_poor<0.8_mean","auroc_score_mean_poor<0.8_sd",
                        "auroc_score_mean_poor<0.9_mean","auroc_score_mean_poor<0.9_sd"}]
                    detail=image_rel[["Input","Architecture","Method",*image_cols]].copy()
                    detail=detail.rename(columns={"spearman_score_topk_vs_1-dice_mean":"Top-k score · Spearman mean vs 1−Dice","spearman_score_topk_vs_1-dice_sd":"Top-k score · Spearman seed SD",
                        "spearman_score_mean_vs_1-dice_mean":"Mean score · Spearman mean vs 1−Dice","spearman_score_mean_vs_1-dice_sd":"Mean score · Spearman seed SD"})
                    st.dataframe(detail,hide_index=True,use_container_width=True)
            st.caption("These metrics test how uncertainty ranks observed segmentation errors. They are not calibrated probabilities that a new prediction is wrong.")
            st.info("The app uses the explicitly multi-seed reliability summaries here. Other saved reliability views use a different aggregation scope, so their values may differ; the scopes are kept separate.")
        with st.expander("Risk–coverage analysis"):
            risk_frames=[]
            for size in (352,448):
                risk=table(f"results/resolution_{size}/uncertainty/multiseed_analysis/per_seed/risk_coverage.csv")
                if risk is not None: risk=risk.copy(); risk["resolution"]=size; risk_frames.append(risk)
            if risk_frames:
                risk=pd.concat(risk_frames,ignore_index=True)
                r1,r2,r3=st.columns(3)
                size= r1.selectbox("Input",[352,448],key="risk_size")
                model=r2.selectbox("Architecture",["unet","deeplabv3plus","segformer"],key="risk_model",format_func=display_model)
                split=r3.selectbox("Cohort",["kvasir_test","cvc_external"],key="risk_split",format_func=lambda x:"Kvasir internal test" if x=="kvasir_test" else "CVC external test")
                risk=risk[(risk.resolution==size)&(risk.model==model)&(risk.split==split)]
                curve=(risk.groupby(["coverage","method"],as_index=False)
                       .agg(mean_dice_retained=("mean_dice_retained","mean"),
                            seed_sd=("mean_dice_retained","std")))
                curve["Method"]=curve.method.map({"mc_dropout":"MC Dropout","tta":"Test-time augmentation"})
                fig_r=px.line(curve,x="coverage",y="mean_dice_retained",color="Method",error_y="seed_sd",markers=True,
                    labels={"coverage":"Retained image coverage","mean_dice_retained":"Mean Dice among retained images"},title="Risk–coverage curve averaged across saved seeds")
                st.plotly_chart(fig_r,use_container_width=True)
                with st.expander("Risk–coverage values for each seed"):
                    seed_curve=risk.copy(); seed_curve["Method"]=seed_curve.method.map({"mc_dropout":"MC Dropout","tta":"Test-time augmentation"})
                    st.dataframe(seed_curve[["coverage","seed","Method","mean_dice_retained"]].rename(columns={"coverage":"Retained coverage","seed":"Seed","mean_dice_retained":"Mean Dice retained"}),hide_index=True,use_container_width=True)
                st.caption("Selective prediction assumes uncertain cases can be routed to a separate review process; it is not a diagnosis or safety guarantee.")
            else: st.info("Saved risk–coverage curves are unavailable.")
    with t_transfer:
        st.subheader("Transfer to the external dataset")
        if seg is not None:
            scores=seg[["model","split","dice_mean_352","dice_mean_448"]].melt(id_vars=["model","split"],var_name="Input",value_name="Dice")
            scores["Input"]=scores.Input.str.extract(r"(352|448)")[0]+" px"
            scores["Architecture"]=scores.model.map(display_model)
            scores["Cohort"]=scores.split.map({"kvasir_test":"Kvasir internal","cvc_external":"CVC external"})
            fig=px.line(scores,x="Cohort",y="Dice",color="Architecture",facet_col="Input",markers=True,
                category_orders={"Cohort":["Kvasir internal","CVC external"]},range_y=[.65,1],title="Mean Dice across the internal-to-external evaluation")
            st.plotly_chart(fig,use_container_width=True)
            pivot=seg.pivot(index="model",columns="split",values=["dice_mean_352","dice_mean_448"])
            gaps=[]
            for model in seg.model.unique():
                for size in (352,448):
                    internal=pivot.loc[model,(f"dice_mean_{size}","kvasir_test")]
                    external=pivot.loc[model,(f"dice_mean_{size}","cvc_external")]
                    gaps.append({"Architecture":display_model(model),"Input":f"{size} px","Kvasir Dice":internal,"CVC Dice":external,"Difference":internal-external})
            st.dataframe(pd.DataFrame(gaps),hide_index=True,use_container_width=True)
            st.markdown("<div class='insight-band'><b>Transfer gap</b><span>Mean Dice is lower on CVC-ClinicDB for each baseline model and resolution. This is evidence from one external dataset; it does not establish broad clinical generalization or identify the cause of the gap.</span></div>",unsafe_allow_html=True)
        st.divider()
        st.subheader("Measured dataset differences")
        descriptors=table("results/resolution_352/tables/dataset_shift_descriptors.csv")
        if descriptors is not None:
            st.dataframe(descriptors.rename(columns={"factor":"Image descriptor","kvasir_test_mean":"Kvasir mean","cvc_external_mean":"CVC mean","difference":"CVC − Kvasir"}),hide_index=True,use_container_width=True)
            st.caption("These measured descriptor differences are descriptive associations. They do not show which factors caused the observed performance gap.")
        with st.expander("Explore descriptor–Dice associations at both resolutions"):
            corr_frames=[]
            for size in (352,448):
                corr=table(f"results/resolution_{size}/tables/dataset_shift_factor_correlations.csv")
                if corr is not None:
                    corr=corr.copy(); corr["resolution"]=size; corr_frames.append(corr)
            if corr_frames:
                correlations=pd.concat(corr_frames,ignore_index=True)
                cohort=st.selectbox("Cohort",["both",*sorted(correlations.split.unique())],key="shift_corr_split",format_func=lambda x:{"both":"Both datasets","kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"}[x])
                corr=correlations if cohort=="both" else correlations[correlations.split==cohort]
                corr=corr.copy(); corr["Architecture"]=corr.model.map(display_model); corr["Evaluation"]=corr.split.map({"kvasir_test":"Kvasir internal","cvc_external":"CVC external"})
                st.dataframe(corr.rename(columns={"factor":"Descriptor","resolution":"Input (px)","spearman_rho_vs_dice":"Spearman correlation with Dice","p_value":"p value","n":"Images"}),hide_index=True,use_container_width=True)
                st.caption("Image-level descriptor associations are exploratory, may involve multiple comparisons, and should not be interpreted as causal.")
        st.divider()
        st.subheader("Exploratory lesion subgroups · 352 px and 448 px")
        sf1,sf2=st.columns(2)
        with sf1:
            sub_size=st.selectbox("Input for size groups",[352,448],key="subgroup_size_resolution",format_func=lambda x:f"{x} px")
            size_path="stratified_size.csv" if sub_size==352 else "performance_by_polyp_size.csv"
            size_df=table(f"results/resolution_{sub_size}/tables/{size_path}")
            if size_df is not None:
                cohort=st.selectbox("Dataset",["kvasir_test","cvc_external"],key="subgroup_split",format_func=lambda x:"Kvasir internal" if x=="kvasir_test" else "CVC external")
                sub=size_df[size_df.split==cohort].copy(); sub["Architecture"]=sub.model.map(display_model)
                fig_s=px.bar(sub,x="size_class",y="dice_mean",color="Architecture",barmode="group",error_y="dice_std",hover_data=["n"],range_y=[0,1],title="Dice by reference-mask area")
                st.plotly_chart(fig_s,use_container_width=True)
                st.dataframe(sub[["Architecture","size_class","n","dice_mean","dice_std"]],hide_index=True,use_container_width=True)
                st.caption("Small <5% · medium 5–<20% · large ≥20% of mask area.")
        with sf2:
            sub_shape=st.selectbox("Input for irregularity groups",[352,448],key="subgroup_shape_resolution",format_func=lambda x:f"{x} px")
            shape_path="stratified_irregular.csv" if sub_shape==352 else "performance_by_polyp_irregularity.csv"
            shape_df=table(f"results/resolution_{sub_shape}/tables/{shape_path}")
            if shape_df is not None:
                cohort=st.selectbox("Dataset",["kvasir_test","cvc_external"],key="shape_split",format_func=lambda x:"Kvasir internal" if x=="kvasir_test" else "CVC external")
                sub=shape_df[shape_df.split==cohort].copy(); sub["Architecture"]=sub.model.map(display_model)
                fig_sh=px.bar(sub,x="shape_class",y="dice_mean",color="Architecture",barmode="group",error_y="dice_std",hover_data=["n"],range_y=[0,1],title="Dice by reference-mask shape")
                st.plotly_chart(fig_sh,use_container_width=True)
                st.dataframe(sub[["Architecture","shape_class","n","dice_mean","dice_std"]],hide_index=True,use_container_width=True)
                st.caption("Shape groups use the saved irregularity rule. The available subgroup summaries are exploratory, not three-seed comparisons.")
        st.divider()
        st.subheader("False-positive and missed-polyp patterns")
        error_frames=[]
        for size in (352,448):
            errors=table(f"results/resolution_{size}/tables/false_positive_and_missed_region_summary.csv")
            if errors is not None: errors=errors.copy(); errors["resolution"]=size; error_frames.append(errors)
        if error_frames:
            err=pd.concat(error_frames,ignore_index=True)
            cohort=st.selectbox("Error-analysis cohort",["kvasir_test","cvc_external"],key="error_split",format_func=lambda x:"Kvasir internal test" if x=="kvasir_test" else "CVC external test")
            err=err[err.split==cohort].copy(); err["Architecture"]=err.model.map(display_model); err["Input"]=err.resolution.astype(str)+" px"
            err_long=err.melt(id_vars=["Architecture","Input","n"],value_vars=["images_with_fp","images_with_missed_polyp"],var_name="Pattern",value_name="Images")
            err_long["Pattern"]=err_long.Pattern.map({"images_with_fp":"Any false-positive region","images_with_missed_polyp":"Missed polyp"})
            st.plotly_chart(px.bar(err_long,x="Architecture",y="Images",color="Pattern",facet_col="Input",barmode="group",hover_data=["n"],title="Descriptive image-level error counts"),use_container_width=True)
            st.caption("Counts describe the saved analysis cohort and its evaluated checkpoint. They are not multi-seed statistical tests.")
    with t_assets:
        st.subheader("Measured inference cost")
        timing_frames=[]
        for size in (352,448):
            timing=table(f"results/resolution_{size}/inference_performance/inference_timing_and_memory.csv")
            if timing is not None:
                timing=timing.copy(); timing["resolution"]=size; timing_frames.append(timing)
        if timing_frames:
            timing=pd.concat(timing_frames,ignore_index=True)
            selected_size=st.selectbox("Measured model input",[352,448],key="timing_size",format_func=lambda value:f"{value} × {value} px")
            view=timing[timing.resolution==selected_size].copy()
            view["Architecture"]=view.model.map(display_model)
            view["Workflow"]=view.setting.map({"standard":"Standard","mc_dropout_N20":"MC Dropout · 20 passes","tta_7":"TTA · 7 transforms"})
            view["Latency (ms/image)"]=view.apply(lambda row: row.ms_per_image_bs1 if row.setting=="standard" else row.ms_per_image,axis=1)
            view["Measurement batch size"]=view.apply(lambda row: 1 if row.setting=="standard" else row.batch_size,axis=1)
            st.plotly_chart(px.bar(view,x="Architecture",y="Latency (ms/image)",color="Workflow",barmode="group",
                labels={"Latency (ms/image)":"Measured milliseconds per image"},title=f"Inference latency · {selected_size} px"),use_container_width=True)
            shown=view[["Architecture","Workflow","Latency (ms/image)","Measurement batch size","peak_gpu_mem_MB","overhead_x"]].rename(columns={
                "peak_gpu_mem_MB":"Peak GPU memory (MB)","overhead_x":"Benchmark-relative overhead (×)"})
            st.dataframe(shown,hide_index=True,use_container_width=True)
            st.caption("Hardware benchmark measurements from the saved GPU runs. Standard latency is batch size 1; uncertainty latency uses each workflow’s recorded batch size (8 at 352 px and 1 at 448 px). The reported relative-overhead factor uses the benchmark’s own standard reference, which may use a different batch size than the chart. These are not expected response times for your computer. Adaptive-refinement timing is omitted because evaluator versions differed.")
        else:
            st.info("Saved inference timing summaries are not available.")
        st.divider()
        st.subheader("Saved study figures")
        st.markdown("The figures below were generated from the project’s study outputs and are shown here as visual summaries.")
        figure_sets=[
            ("Model performance · 352 px",ROOT/"docs"/"paper"/"figures"/"publication"/"fig1_multiseed_dice.png"),
            ("Model performance · 448 px",ROOT/"docs"/"paper"/"figures"/"publication_448"/"fig1_multiseed_dice.png"),
            ("Pixel error ranking · 352 px",ROOT/"docs"/"paper"/"figures"/"publication"/"fig2_pixel_reliability.png"),
            ("Pixel error ranking · 448 px",ROOT/"docs"/"paper"/"figures"/"publication_448"/"fig2_pixel_reliability.png"),
            ("Image-level uncertainty · 352 px",ROOT/"docs"/"paper"/"figures"/"publication"/"fig3_image_reliability.png"),
            ("Image-level uncertainty · 448 px",ROOT/"docs"/"paper"/"figures"/"publication_448"/"fig3_image_reliability.png"),
            ("Paired uncertainty methods · 352 px",ROOT/"docs"/"paper"/"figures"/"publication"/"fig4_paired_bootstrap.png"),
            ("Paired method comparison · 448 px",ROOT/"docs"/"paper"/"figures"/"publication_448"/"fig4_paired_bootstrap.png"),
            ("Selective prediction · 352 px",ROOT/"docs"/"paper"/"figures"/"publication"/"fig5_risk_coverage.png"),
            ("Selective prediction · 448 px",ROOT/"docs"/"paper"/"figures"/"publication_448"/"fig5_risk_coverage.png"),
            ("Cross-dataset performance · 352 px",ROOT/"docs"/"paper"/"figures"/"report"/"cross_dataset_generalization_gap.png"),
            ("Cross-dataset performance · 448 px",ROOT/"docs"/"paper"/"figures"/"report_448"/"cross_dataset_generalization_gap.png"),
            ("Kvasir internal performance · 352 px",ROOT/"docs"/"paper"/"figures"/"report"/"kvasir_test_comparison.png"),
            ("CVC external performance · 352 px",ROOT/"docs"/"paper"/"figures"/"report"/"cvc_external_comparison.png"),
            ("Kvasir internal performance · 448 px",ROOT/"docs"/"paper"/"figures"/"report_448"/"kvasir_test_comparison.png"),
            ("CVC external performance · 448 px",ROOT/"docs"/"paper"/"figures"/"report_448"/"cvc_external_comparison.png"),
            ("Training curves · 352 px",ROOT/"docs"/"paper"/"figures"/"report"/"training_curves.png"),
            ("Training curves · 448 px",ROOT/"docs"/"paper"/"figures"/"report_448"/"training_curves.png"),
        ]
        visible=[(label,path) for label,path in figure_sets if path.is_file()]
        for start in range(0,len(visible),2):
            cols=st.columns(2)
            for col,(label,path) in zip(cols,visible[start:start+2]):
                with col:
                    st.markdown(f"**{label}**")
                    st.image(str(path),use_container_width=True)
    with t_detail:
        st.subheader("Additional saved study analyses")
        st.markdown("Explore the other summary tables generated for the two input resolutions. Labels describe the analysis; internal filenames and folder paths are kept out of the application.")
        detail_size=st.selectbox("Model input for saved analyses",[352,448],key="detail_size",format_func=lambda value:f"{value} × {value} px")
        detail_labels={
            "Multi-seed architecture comparisons":"model_comparison",
            "Internal-set pairwise Dice tests":"kvasir_pairwise",
            "External-set pairwise Dice tests":"cvc_pairwise",
            "Kvasir cohort failure summary":"kvasir_failures",
            "CVC cohort failure summary":"cvc_failures",
            "Failure patterns by architecture":"failure_patterns",
            "Low-scoring cases across all architectures":"low_case_summary",
            "Cases with one architecture leading":"leading_case_summary",
            "Polyp-size subgroup results":"size_groups",
            "Polyp-irregularity subgroup results":"shape_groups",
            "Image-descriptor tertile analysis":"shift_tertiles",
            "Cross-dataset performance gaps":"generalization_gap",
            "Uncertainty-method summary · single checkpoint":"uncertainty_methods",
            "Calibration thresholds · single checkpoint":"calibration",
            "Selective-prediction summary · single checkpoint":"selective",
            "Uncertainty shift between datasets · single checkpoint":"uncertainty_shift",
            "Cohort metric summary · single checkpoint":"cohort_summary",
            "Pixel reliability summary · single checkpoint":"pixel_reliability_single",
            "Image reliability summary · single checkpoint":"image_reliability_single",
            "MC Dropout versus TTA reliability · single checkpoint":"mc_tta_single",
            "Risk–coverage summary · single checkpoint":"risk_single",
            "Pixel reliability by seed":"pixel_by_seed",
            "Image reliability by seed":"image_by_seed",
            "Selective prediction by seed":"selective_by_seed",
            "Uncertainty domain shift by seed":"domain_shift_by_seed",
            "Paired TTA versus MC · seed bootstrap":"paired_uncertainty",
        }
        detail_choice=st.selectbox("Analysis",list(detail_labels),key="detail_choice")
        code=detail_labels[detail_choice]
        table_path={
            "model_comparison":"multi_seed_model_comparisons.csv",
            "kvasir_pairwise":"kvasir_test_pairwise_dice_tests.csv",
            "cvc_pairwise":"cvc_external_pairwise_dice_tests.csv",
            "kvasir_failures":"kvasir_test_failure_summary.csv",
            "cvc_failures":"cvc_external_failure_summary.csv",
            "failure_patterns":"image_failure_patterns_by_model.csv",
            "cohort_summary":"",
            "pixel_reliability_single":"reliability_pixel.csv",
            "image_reliability_single":"reliability_image.csv",
            "mc_tta_single":"reliability_mc_vs_tta.csv",
            "risk_single":"reliability_risk_coverage.csv",
            "size_groups":"stratified_size.csv" if detail_size==352 else "performance_by_polyp_size.csv",
            "shape_groups":"stratified_irregular.csv" if detail_size==352 else "performance_by_polyp_irregularity.csv",
            "shift_tertiles":"performance_by_dataset_shift_tertile.csv",
            "generalization_gap":"cross_dataset_generalization_gap.csv",
            "uncertainty_methods":"uncertainty_method_summary.csv",
            "selective":"reliability_selective_prediction.csv",
            "uncertainty_shift":"uncertainty_domain_shift.csv",
        }
        if code in {"low_case_summary","leading_case_summary"}:
            case_name="images_with_low_dice_across_all_models.csv" if code=="low_case_summary" else "images_with_one_model_leading.csv"
            cases=table(f"results/resolution_{detail_size}/tables/{case_name}")
            if cases is None:
                detailed=None
            elif code=="low_case_summary":
                detailed=cases.groupby("split",as_index=False).agg(
                    cases=("id","count"),mean_group_dice=("mean_dice","mean"),mean_mask_area_fraction=("fg_ratio","mean"),
                    mean_polyp_contrast=("polyp_contrast","mean"))
            else:
                detailed=cases.groupby(["split","winner"],as_index=False).agg(
                    cases=("id","count"),mean_winner_dice=("winner_dice","mean"),mean_margin=("margin","mean"))
        elif code=="cohort_summary":
            cohort=st.selectbox("Evaluation cohort",["kvasir_test","cvc_external"],key="detail_cohort_summary",format_func=lambda value:"Kvasir-SEG internal test" if value=="kvasir_test" else "CVC-ClinicDB external test")
            summary_name="kvasir_test_summary.csv" if cohort=="kvasir_test" else "cvc_external_summary.csv"
            detailed=table(f"results/resolution_{detail_size}/tables/{summary_name}")
        elif code=="calibration":
            calibration_frames=[]
            for model_key in MODEL_LABELS:
                for method_key in ("combined","mc_dropout","tta"):
                    calibration=table(f"results/resolution_{detail_size}/tables/calibration_{model_key}_{method_key}.csv")
                    if calibration is not None:
                        calibration=calibration.copy(); calibration["model"]=model_key; calibration["method"]=method_key; calibration["resolution"]=detail_size
                        calibration_frames.append(calibration)
            detailed=pd.concat(calibration_frames,ignore_index=True) if calibration_frames else None
        elif code in {"pixel_by_seed","image_by_seed","selective_by_seed","domain_shift_by_seed"}:
            detail_name={"pixel_by_seed":"pixel_reliability","image_by_seed":"image_reliability","selective_by_seed":"selective_prediction","domain_shift_by_seed":"domain_shift"}[code]
            detailed=table(f"results/resolution_{detail_size}/uncertainty/multiseed_analysis/per_seed/{detail_name}.csv")
        elif code=="paired_uncertainty":
            detailed=table(f"results/resolution_{detail_size}/uncertainty/multiseed_analysis/bootstrap/paired_method_comparisons.csv")
        else:
            detailed=table(f"results/resolution_{detail_size}/tables/{table_path[code]}")
        if detailed is None:
            st.info("This analysis table is not available for the selected model input.")
        else:
            detailed=detailed.copy()
            if "split" in detailed.columns:
                detailed["Evaluation cohort"]=detailed.split.map({"kvasir_test":"Kvasir-SEG internal test","cvc_external":"CVC-ClinicDB external test"}).fillna(detailed.split)
                detailed=detailed.drop(columns=["split"])
            if code in {"paired_uncertainty","pixel_by_seed","image_by_seed","selective_by_seed","domain_shift_by_seed"}:
                for column in ("model","model_a","model_b"):
                    if column in detailed.columns:
                        detailed[column]=detailed[column].map(display_model)
                if "method" in detailed.columns:
                    detailed["method"]=detailed.method.map({"mc_dropout":"MC Dropout","tta":"Test-time augmentation","combined":"Combined"}).fillna(detailed.method)
                if code=="paired_uncertainty":
                    detailed["Difference direction"]="TTA minus MC Dropout"
                    display_cols=[c for c in ["model","seed","Evaluation cohort","level","metric","Difference direction","difference_tta_minus_mc","ci_low","ci_high","valid_bootstraps","n_images"] if c in detailed.columns]
                else:
                    detailed=detailed.rename(columns={"model":"Architecture","seed":"Seed","method":"Method","n_images":"Images","n_pixels":"Pixels","error_rate":"Error prevalence","auroc":"Pixel AUROC","auprc":"Pixel AUPRC","spearman":"Pixel Spearman","pearson":"Pixel Pearson","dice_kept":"Dice retained","dice_oracle":"Oracle Dice","dice_random":"Random-retention Dice","n_kept":"Images retained","aurc":"Area under risk–coverage curve","kvasir_mean_score_topk":"Kvasir uncertainty score","cvc_mean_score_topk":"CVC uncertainty score","cvc_over_kvasir_score_topk":"CVC/Kvasir score ratio","kvasir_mean_dice":"Kvasir mean Dice","cvc_mean_dice":"CVC mean Dice"})
                    display_cols=list(detailed.columns)
                detailed=detailed[display_cols]
            else:
                for column in ("model","model_a","model_b"):
                    if column in detailed.columns:
                        detailed[column]=detailed[column].map(display_model)
                if "winner" in detailed.columns:
                    detailed["winner"]=detailed.winner.map(display_model)
                if "method" in detailed.columns:
                    detailed["method"]=detailed.method.map({"mc_dropout":"MC Dropout","tta":"Test-time augmentation","combined":"Combined"}).fillna(detailed.method)
                if "resolution" in detailed.columns:
                    detailed=detailed.drop(columns=["resolution"])
                detailed=detailed.rename(columns={"model":"Architecture","model_a":"Architecture A","model_b":"Architecture B","winner":"Leading architecture","method":"Method","size_class":"Polyp-size group","shape_class":"Polyp-shape group","failure_type":"Failure pattern","n_images":"Images","mean_diff":"Mean paired difference","paired_t_p":"Paired t p value","wilcoxon_p_seed_averaged_per_image":"Wilcoxon p value","p_holm":"Holm-adjusted p value","p_value":"p value","mannwhitney_p":"Mann–Whitney p value","dice_mean":"Mean Dice","dice_std":"Dice SD","n":"Images","mean_group_dice":"Mean Dice across architectures","mean_mask_area_fraction":"Mean reference-mask area fraction","mean_polyp_contrast":"Mean polyp contrast","mean_winner_dice":"Mean leading Dice","mean_margin":"Mean margin over runner-up","cases":"Cases"})
            st.dataframe(detailed,hide_index=True,use_container_width=True)
            if code in {"uncertainty_methods","selective","uncertainty_shift","cohort_summary","pixel_reliability_single","image_reliability_single","mc_tta_single","risk_single"}:
                st.caption("This saved summary comes from the single-checkpoint analysis and has a different aggregation scope from the explicit three-seed uncertainty results shown in the Uncertainty tab.")
            elif code in {"kvasir_pairwise","cvc_pairwise"}:
                st.caption("These pairwise tests use image-level scores from the saved cohort analysis; they are distinct from the three-seed architecture comparison above.")
            elif code=="paired_uncertainty":
                st.caption("Bootstrap intervals summarize paired image-level TTA-minus-MC differences within each seed. They do not represent variation across new patients or sites.")
            elif code in {"pixel_by_seed","image_by_seed","selective_by_seed","domain_shift_by_seed"}:
                st.caption("These are per-seed results from the multi-seed uncertainty analysis. Seed variability is descriptive and is not a patient-level interval.")
            elif code=="calibration":
                st.caption("Calibration thresholds were estimated on the saved calibration/validation records for that configuration. They are not clinical confidence thresholds.")
            else:
                st.caption("These saved tables provide secondary descriptive analyses and should be interpreted within their recorded cohort and aggregation scope.")


elif page == "Adaptive refinement":
    hero("Adaptive refinement", "Uncertainty-guided local inference with calibrated Accept · Refine · Flag decisions.")
    st.markdown("The refinement workflow starts with a full-frame prediction, identifies uncertain regions, reprocesses selected crops at higher effective resolution, and retains the original output when the calibrated gate flags a case.")
    c1, c2, c3 = st.columns(3)
    with c1: kpi("Model families", "03", "U-Net · DeepLabV3+ · SegFormer", "violet")
    with c2: kpi("Model inputs", "352 / 448", "separate trained refiners", "teal")
    with c3: kpi("Evaluation seeds", "42 · 43 · 44", "saved multi-seed experiment", "blue")
    st.markdown("#### Gate behavior")
    flow = st.columns(3)
    for col, word, text, css in zip(flow, ("ACCEPT", "REFINE", "FLAG"),
        ("Keep the standard prediction when the calibrated initial uncertainty is low.", "Select uncertain regions, run crop inference and blend local predictions.", "Keep the standard mask and mark the case for review when residual uncertainty exceeds its calibrated threshold."),
        ("gate-accept", "gate-refine", "gate-flag")):
        with col: st.markdown(f"<div class='gate-card {css}'><b>{word}</b><p>{text}</p></div>", unsafe_allow_html=True)
    gate = adaptive_table("reports/gate_outcomes_pooled.csv")
    if gate is not None:
        counts = gate.groupby("outcome", as_index=False).images.sum()
        total = int(counts.images.sum())
        counts["share"] = counts.images / max(total, 1)
        label_map = {"accept":"Accept · standard retained", "refine":"Refine · local output used", "flag":"Flag · standard retained for review"}
        counts["Outcome"] = counts.outcome.map(label_map)
        mc = st.columns(4)
        mc[0].metric("Evaluated predictions", f"{total:,}")
        for col, outcome in zip(mc[1:], ["accept", "refine", "flag"]):
            row = counts[counts.outcome == outcome]
            if not row.empty:
                col.metric(label_map[outcome].split(" · ")[0], f"{int(row.images.iloc[0]):,}", f"{row.share.iloc[0]:.2%} of evaluations")
        st.plotly_chart(px.bar(counts, x="Outcome", y="images", color="outcome", text=counts.share.map(lambda x:f"{x:.1%}"),
            color_discrete_map={"accept":"#317C79","refine":"#B78D4D","flag":"#AE5F64"}, title="The gate accepted most evaluated predictions"),use_container_width=True)
        gate_by_split = gate.groupby(["split","outcome"],as_index=False).images.sum()
        gate_by_split["Cohort"] = gate_by_split.split.map({"kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"})
        gate_by_split["Outcome"] = gate_by_split.outcome.map(label_map)
        st.plotly_chart(px.bar(gate_by_split,x="Cohort",y="images",color="Outcome",barmode="group",
            color_discrete_map={label_map["accept"]:"#317C79",label_map["refine"]:"#B78D4D",label_map["flag"]:"#AE5F64"},
            title="Gate outcomes by evaluation cohort"),use_container_width=True)
        st.caption("Counts pool model, resolution, seed, and image evaluations. Accept and Flag preserve the original prediction; only Refine replaces it with the refined output.")
        with st.expander("Gate outcomes by model, resolution, cohort, and seed"):
            gate_seed=adaptive_table("reports/gate_outcomes_by_seed.csv")
            if gate_seed is not None:
                gate_seed=gate_seed.copy(); gate_seed["Architecture"]=gate_seed.model.map(display_model)
                gate_seed["Cohort"]=gate_seed.split.map({"kvasir_test":"Kvasir internal test","cvc_external":"CVC external test"})
                st.dataframe(gate_seed[["image_size","Architecture","seed","Cohort","outcome","images","mean_dice_change","mean_area_processed"]].rename(columns={
                    "image_size":"Input","seed":"Seed","outcome":"Gate outcome","images":"Images","mean_dice_change":"Mean Dice change","mean_area_processed":"Mean area processed"}),hide_index=True,use_container_width=True)
    st.markdown("#### Saved three-seed evaluation")
    refinement = adaptive_table("across_seed_summary.csv")
    if refinement is None: st.info("Adaptive refinement summary is not present.")
    else:
        r1, r2, r3, r4 = st.columns(4)
        with r1: size_filter = st.selectbox("Model input", sorted(refinement.image_size.unique()), key="adaptive_size", format_func=lambda x: f"{x} × {x} px")
        with r2: split_filter = st.selectbox("Evaluation cohort", sorted(refinement.split.unique()), key="adaptive_split", format_func=lambda x: "Kvasir-SEG internal test" if x == "kvasir_test" else "CVC-ClinicDB external test")
        with r3: model_filter = st.selectbox("Architecture", sorted(refinement.model.unique()), key="adaptive_model", format_func=display_model)
        with r4: metric = st.selectbox("Measure", ["dice_mean_across_seeds", "delta_dice_mean_across_seeds", "area_frac_mean_across_seeds", "mean_rois_mean_across_seeds"], key="adaptive_metric", format_func=lambda x: {"dice_mean_across_seeds": "Mean Dice", "delta_dice_mean_across_seeds": "Dice change vs standard", "area_frac_mean_across_seeds": "Image area processed", "mean_rois_mean_across_seeds": "Mean selected regions"}[x])
        rows = refinement[(refinement.image_size == size_filter) & (refinement.split == split_filter) & (refinement.model == model_filter)].copy()
        if "variant" in rows:
            rows["Architecture"] = rows.model.map(display_model)
            rows["Variant"] = rows.variant.map(ADAPTIVE_VARIANT_LABELS)
            spread = metric.replace("_mean_across_seeds", "_sd_across_seeds")
            fig = px.bar(rows, x="Variant", y=metric, color="Variant",
                         error_y=spread if spread in rows.columns else None,
                         title=f"{display_model(model_filter)} · all eight variants · mean and seed variation",
                         color_discrete_sequence=["#6A64AF", "#317C79", "#B67838", "#85B6A8", "#CF8D84", "#5E83A1", "#54886D", "#7B8792"])
            st.plotly_chart(fig, use_container_width=True)
            core = rows[["Architecture","Variant",metric,*([spread] if spread in rows.columns else [])]].rename(columns={metric:"Mean across seeds", spread:"Seed SD"})
            st.dataframe(core, hide_index=True, use_container_width=True)
            with st.expander("All saved adaptive metrics for these variants"):
                metric_cols=[("dice","Dice"),("iou","IoU"),("precision","Precision"),("recall","Recall"),
                    ("boundary_f1","Boundary F1"),("boundary_iou","Boundary IoU"),("hd95","HD95"),
                    ("delta_dice","Dice change vs standard"),("area_frac","Image area processed"),("mean_rois","Mean selected regions")]
                selected_cols=["Variant"]
                rename_cols={}
                for key,label in metric_cols:
                    mean_col=f"{key}_mean_across_seeds"; sd_col=f"{key}_sd_across_seeds"
                    if mean_col in rows.columns:
                        selected_cols.append(mean_col); rename_cols[mean_col]=f"{label} mean"
                    if sd_col in rows.columns:
                        selected_cols.append(sd_col); rename_cols[sd_col]=f"{label} seed SD"
                    for bound, suffix in (("low","ci_low"),("high","ci_high")):
                        ci_col=f"{key}_seed_t_ci_{suffix}"
                        if ci_col in rows.columns:
                            selected_cols.append(ci_col); rename_cols[ci_col]=f"{label} 95% seed interval {bound}"
                st.dataframe(rows[selected_cols].rename(columns=rename_cols),hide_index=True,use_container_width=True)
    st.divider()
    st.subheader("Did the calibrated gate improve Dice reliably?")
    if refinement is not None:
        gated = refinement[(refinement.image_size == size_filter) & (refinement.split == split_filter) & (refinement.model == model_filter) & (refinement.variant == "tta_guided_gated")].copy()
        if not gated.empty:
            gated["Architecture"] = gated.model.map(display_model)
            fig_g = go.Figure()
            fig_g.add_trace(go.Scatter(x=gated.Architecture,y=gated.delta_dice_mean_across_seeds,mode="markers",marker={"size":11,"color":"#317C79"},
                error_y={"type":"data","symmetric":False,"array":(gated.delta_dice_seed_t_ci_high-gated.delta_dice_mean_across_seeds).clip(lower=0),
                    "arrayminus":(gated.delta_dice_mean_across_seeds-gated.delta_dice_seed_t_ci_low).clip(lower=0),"width":7},name="Gated − standard"))
            fig_g.add_hline(y=0,line_dash="dash",line_color="#73817b")
            fig_g.update_layout(title=f"Paired gated Dice change · {size_filter} px",xaxis_title="Architecture",yaxis_title="Mean Dice change · 95% seed interval")
            st.plotly_chart(fig_g,use_container_width=True)
            intervals_cross_zero=bool((gated.delta_dice_seed_t_ci_low.le(0)&gated.delta_dice_seed_t_ci_high.ge(0)).all())
            if intervals_cross_zero: st.info("Every displayed 95% interval includes zero. These three-seed results do not demonstrate a reliable Dice improvement or equivalence.")
            detail=gated[["Architecture","dice_mean_across_seeds","dice_sd_across_seeds","delta_dice_mean_across_seeds","delta_dice_sd_across_seeds","delta_dice_seed_t_ci_low","delta_dice_seed_t_ci_high"]].rename(columns={
                "dice_mean_across_seeds":"Gated Dice mean","dice_sd_across_seeds":"Gated seed SD","delta_dice_mean_across_seeds":"Gated − standard","delta_dice_sd_across_seeds":"Difference seed SD","delta_dice_seed_t_ci_low":"95% interval low","delta_dice_seed_t_ci_high":"95% interval high"})
            st.dataframe(detail,hide_index=True,use_container_width=True)
    if gate is not None:
        refined = gate[gate.outcome == "refine"].copy()
        with st.expander("What happened among the cases selected for refinement"):
            refined["Architecture"] = refined.model.map(display_model)
            refined["Cohort"] = refined.split.map({"kvasir_test":"Kvasir internal","cvc_external":"CVC external"})
            st.dataframe(refined[["image_size","Architecture","Cohort","images","mean_dice_change","mean_area_processed"]].rename(columns={
                "image_size":"Input","images":"Refined images","mean_dice_change":"Mean Dice change within selected cases","mean_area_processed":"Mean image area processed"}),hide_index=True,use_container_width=True)
            st.caption("These are conditional, often small selected groups. They are descriptive and should not be read as overall treatment effects.")
    per_seed=adaptive_table("per_seed_summary_all.csv")
    if per_seed is not None and refinement is not None:
        with st.expander("Inspect adaptive results for each seed"):
            detail=per_seed[(per_seed.image_size==size_filter)&(per_seed.split==split_filter)&(per_seed.model==model_filter)].copy()
            detail["Variant"]=detail.variant.map(ADAPTIVE_VARIANT_LABELS)
            st.dataframe(detail[["seed","Variant","n","dice","iou","precision","recall","boundary_f1","boundary_iou","hd95","delta_dice","area_frac","mean_rois"]].rename(columns={
                "seed":"Seed","n":"Images","dice":"Dice","iou":"IoU","precision":"Precision","recall":"Recall","boundary_f1":"Boundary F1","boundary_iou":"Boundary IoU","hd95":"HD95","delta_dice":"Dice change vs standard","area_frac":"Area processed","mean_rois":"Regions"}),hide_index=True,use_container_width=True)
    with st.expander("Flag policy and saved correction"):
        st.write("Flagged cases retain their matching standard prediction, as defined by the gate. The current adaptive result tables include the saved correction (124 flagged metric cells); no model inference or training was rerun to apply it. Timing is omitted from across-seed comparisons because evaluation versions differed.")
    st.warning("This experiment used its own trained checkpoints and an 80-image calibration subset. Several logged calibration configurations accepted every calibration example or had effectively unbounded flag thresholds. A high test-set acceptance rate does not establish a calibrated or clinically useful gate.")
    st.info("Adaptive results are exploratory. CVC-ClinicDB and Kvasir test data were not used to select calibration thresholds. Timing is omitted from this comparison because evaluator versions differed.")


else:
    hero("Methods & study scope", "A clear guide to how the experiments fit together and what the results can support.")
    st.subheader("Two experiments, one research program")
    left,right=st.columns(2)
    with left:
        st.markdown("<div class='study-card'><div class='eyebrow'>ORIGINAL BASELINE</div><h3>Kvasir-SEG</h3><p><b>800</b> training · <b>100</b> validation · <b>100</b> internal test</p><p>Three models × two input resolutions × three seeds</p><p>CVC-ClinicDB: <b>612</b> external test images</p></div>",unsafe_allow_html=True)
    with right:
        st.markdown("<div class='study-card'><div class='eyebrow'>ADAPTIVE REFINEMENT</div><h3>Kvasir-SEG</h3><p><b>720</b> training · <b>80</b> calibration · <b>100</b> validation · <b>100</b> internal test</p><p>Separate trained checkpoints · same three architectures and seeds</p><p>CVC-ClinicDB: <b>612</b> external test images</p></div>",unsafe_allow_html=True)
    audit=split_manifest_audit()
    if audit and all(item["match"] is True for item in audit.values()):
        st.success("Saved validation, Kvasir internal-test and CVC external-test manifests have matching image IDs across the two studies. The adaptive training set is the 720-image remainder after reserving calibration cases.")
    st.subheader("Models and training")
    model_info=pd.DataFrame([
        {"Architecture":"U-Net","Encoder":"ResNet34","Approx. parameters":24.43},
        {"Architecture":"DeepLabV3+","Encoder":"ResNet50 + ASPP","Approx. parameters":40.35},
        {"Architecture":"SegFormer","Encoder":"MiT-B1","Approx. parameters":13.68},
    ])
    st.dataframe(model_info,hide_index=True,use_container_width=True)
    st.markdown("The baseline uses three seeds (42, 43, 44), validation-Dice checkpoint selection, AdamW, a BCE + soft Dice objective, cosine learning-rate scheduling, early stopping, and training augmentation. CUDA runs use BF16/TF32 settings. SegFormer uses model-specific optimizer settings.")
    st.subheader("Image handling and metrics")
    st.markdown("Images are converted to RGB, resized to a square 352 × 352 or 448 × 448 model input, and normalized with ImageNet statistics. Reference masks are converted to grayscale, thresholded, aligned if needed, and resized with nearest-neighbor interpolation. Square resizing changes aspect ratio. Results include Dice, IoU, precision, recall, boundary metrics and HD95; metric conventions and coordinate units should be checked before clinical interpretation.")
    st.subheader("Uncertainty and refinement")
    u1,u2=st.columns(2)
    with u1:
        st.markdown("<div class='feature-card'><h3>MC Dropout</h3><p>Repeated predictions with dropout enabled. Variation across 20 passes estimates prediction variability.</p></div>",unsafe_allow_html=True)
    with u2:
        st.markdown("<div class='feature-card'><h3>Test-time augmentation</h3><p>Seven transformed predictions are mapped back to image coordinates. Their disagreement estimates prediction variability.</p></div>",unsafe_allow_html=True)
    st.markdown("Uncertainty is not the probability that a model is wrong. Adaptive refinement uses a separate calibration set to select uncertain regions and apply Accept, Refine, or Flag decisions.")
    st.subheader("How to interpret the evidence")
    st.markdown("- The original baseline and adaptive standard rows come from separate checkpoints and training partitions. Their difference is descriptive and does not isolate a causal training-size effect.\n- Three seed-level scores provide limited information about training variability; seed intervals are not patient-level confidence intervals.\n- External evaluation uses one dataset. Patient/video independence is not established in the saved analysis.\n- TTA error ranking does not prove that acting on uncertainty improves segmentation.\n- Adaptive refinement was rarely selected; its overall benefit was not consistently demonstrated.\n- Size and irregularity analyses are exploratory summaries, not the main three-seed comparison.\n- The project has no prospective reader study, clinical workflow evaluation, or patient-outcome evidence.")
    st.warning("PolypGuard is a research prototype, not a clinically validated diagnostic system or medical device. Do not use its outputs for diagnosis or treatment.")
    with st.expander("Local use and image handling"):
        st.markdown("Uploaded images are processed in the local Streamlit session. There is no cloud upload or patient-record feature. Avoid uploading identifiable patient information to shared or remotely hosted instances.")
