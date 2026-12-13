"""Bar charts and curves for the paper."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ("dice", "iou", "precision", "recall")


def metric_bar_chart(summary: pd.DataFrame, path, title: str = ""):
    """summary: one row per model with metric columns (+ optional <metric>_ci_lo / _ci_hi)."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    w = 0.8 / len(summary)
    for i, (_, r) in enumerate(summary.iterrows()):
        vals = [r[m] for m in METRICS]
        err = None
        if all(f"{m}_ci_lo" in r for m in METRICS):
            err = [[r[m] - r[m + "_ci_lo"] for m in METRICS], [r[m + "_ci_hi"] - r[m] for m in METRICS]]
        ax.bar(np.arange(4) + i * w, vals, w, yerr=err, capsize=2, label=r["model"])
    ax.set_xticks(np.arange(4) + w * (len(summary) - 1) / 2)
    ax.set_xticklabels([m.capitalize() for m in METRICS])
    ax.set_ylim(0.5, 1.0); ax.set_ylabel("score"); ax.set_title(title); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def gap_bar_chart(gap: pd.DataFrame, path, metric: str = "dice"):
    g = gap[gap.metric == metric]
    fig, ax = plt.subplots(figsize=(5.5, 4))
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["kvasir_test"], 0.4, label="Kvasir-SEG test")
    ax.bar(x + 0.2, g["cvc_external"], 0.4, label="CVC-ClinicDB (external)")
    ax.set_xticks(x); ax.set_xticklabels(g["model"]); ax.set_ylabel(metric.capitalize())
    ax.set_ylim(0.4, 1.0); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title(f"Cross-dataset generalisation ({metric})")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def training_curves(history_csvs: dict, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, f in history_csvs.items():
        h = pd.read_csv(f)
        ax[0].plot(h["epoch"], h["train_loss"], label=f"{name} train"); ax[0].plot(h["epoch"], h["val_loss"], "--", label=f"{name} val")
        ax[1].plot(h["epoch"], h["val_dice"], label=name)
    ax[0].set_title("Loss (BCE+Dice)"); ax[1].set_title("Validation Dice")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(fontsize=7); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def reliability_plots(pix: pd.DataFrame, rc: pd.DataFrame, per_img: dict, out_dir):
    """Pixel AUROC/AUPRC bars (MC vs TTA), risk-coverage curves, image-score-vs-Dice scatter."""
    from pathlib import Path
    out_dir = Path(out_dir)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for a, metric in zip(ax, ("auroc", "auprc")):
        piv = pix.pivot_table(index=["model", "split"], columns="method", values=metric)
        piv.plot.bar(ax=a, rot=30, color={"mc_dropout": "#7C4DFF", "tta": "#00B8A9"})
        a.set_title(f"Pixel-level {metric.upper()} (uncertainty as error detector)"); a.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "pixel_auroc_auprc.png", dpi=130); plt.close(fig)
    for (model, split), g in rc.groupby(["model", "split"]):
        fig, a = plt.subplots(figsize=(4.6, 3.6))
        for method, gg in g.groupby("method"):
            a.plot(gg["coverage"], gg["mean_dice_retained"], label=method)
        a.set_xlabel("coverage (most certain images kept)"); a.set_ylabel("mean Dice of kept images")
        a.set_title(f"{model} | {split}", fontsize=9); a.legend(); a.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out_dir / f"risk_coverage_{model}_{split}.png", dpi=120); plt.close(fig)
    for (model, split, method), df in per_img.items():
        fig, a = plt.subplots(figsize=(4.4, 3.6))
        a.scatter(df["score_topk"], df["dice"], s=14, alpha=.7)
        a.set_xlabel("image uncertainty (top-5% mean)"); a.set_ylabel("Dice"); a.grid(alpha=.3)
        a.set_title(f"{model} | {split} | {method}", fontsize=9)
        fig.tight_layout(); fig.savefig(out_dir / f"score_vs_dice_{model}_{split}_{method}.png", dpi=110); plt.close(fig)


def refinement_plots(summary: pd.DataFrame, long: pd.DataFrame, out_dir, tag: str = ""):
    from pathlib import Path
    out_dir = Path(out_dir)
    main = summary[summary.group == "main"].reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.Set2(np.linspace(0, 1, len(main)))
    ax[0].barh(main["variant"], main["dice"], color=colors)
    ax[0].set_xlim(max(0, main["dice"].min() - 0.05), min(1, main["dice"].max() + 0.03)); ax[0].invert_yaxis()
    ax[0].set_title("Mean Dice per method"); ax[0].grid(axis="x", alpha=.3)
    ax[1].scatter(main["seconds"], main["dice"], s=60 + 600 * main["area_frac"], c=colors, edgecolor="k")
    for _, r in main.iterrows():
        ax[1].annotate(r["variant"], (r["seconds"], r["dice"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax[1].set_xlabel("seconds / image"); ax[1].set_ylabel("Dice"); ax[1].set_title("Accuracy vs computation (bubble = processed area)")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / f"refinement_main{tag}.png", dpi=130); plt.close(fig)

    ab = summary[summary.group == "ablation"]
    if len(ab):
        fig, a = plt.subplots(figsize=(6.5, 3.8))
        a.barh(ab["variant"], ab["delta_dice"], color="#7C4DFF"); a.axvline(0, color="k", lw=.8); a.invert_yaxis()
        a.set_title("Ablations: change in Dice vs standard"); a.grid(axis="x", alpha=.3)
        fig.tight_layout(); fig.savefig(out_dir / f"refinement_ablation{tag}.png", dpi=130); plt.close(fig)

    base = long[long.variant == "standard"].set_index("id")["dice"]
    fig, a = plt.subplots(figsize=(6, 3.8))
    for v, c in (("tta_guided", "#00B8A9"), ("random_roi", "#F5A623"), ("boundary_roi", "#7C4DFF")):
        g = long[long.variant == v].set_index("id")["dice"]
        if len(g):
            a.hist((g - base.reindex(g.index)).dropna(), bins=30, alpha=.55, label=v, color=c)
    a.axvline(0, color="k", lw=.8); a.set_xlabel("Dice change per image"); a.legend(); a.set_title("Where refinement helps / hurts")
    fig.tight_layout(); fig.savefig(out_dir / f"refinement_delta_hist{tag}.png", dpi=130); plt.close(fig)
