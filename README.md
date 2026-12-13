# PolypGuard

**Automated Colorectal Polyp Segmentation, Uncertainty Estimation, and Reliability Analysis**

PolypGuard is a research prototype for evaluating deep-learning-based colorectal polyp segmentation, uncertainty estimation, and model reliability under dataset shift.

The project compares three segmentation architectures, two uncertainty-estimation approaches, and an experimental adaptive-refinement workflow using Kvasir-SEG and CVC-ClinicDB.

<badge color="warning">Research prototype · Not clinically validated</badge>

> **Important:** PolypGuard is not a clinically validated diagnostic tool or medical device. Its segmentation outputs, uncertainty estimates, and reliability analyses are research results and must not be used to make clinical decisions.

## Research Overview

| Component | Methods |
|---|---|
| Segmentation models | U-Net, DeepLabV3+, SegFormer |
| U-Net encoder | ResNet34 |
| DeepLabV3+ encoder | ResNet50 with ASPP |
| SegFormer encoder | MiT-B1 |
| Uncertainty estimation | Monte Carlo Dropout, Test-Time Augmentation |
| Adaptive refinement | Separate calibrated experimental workflow |
| Input resolutions | 352×352 and 448×448 |
| Training seeds | 42, 43, 44 |
| Target environment | NVIDIA DGX B200 |

The project investigates segmentation accuracy, generalization to an external dataset, uncertainty-error relationships, selective prediction, and whether uncertainty-guided refinement can improve segmentation reliability.

## Datasets

The study uses two datasets with a fixed evaluation design.

| Dataset | Purpose | Images |
|---|---|---:|
| Kvasir-SEG | Training, validation, internal testing | 1,000 |
| CVC-ClinicDB | External evaluation only | 612 |

### Kvasir-SEG

| Split | Images |
|---|---:|
| Training | 800 |
| Validation | 100 |
| Internal test | 100 |

The fixed Kvasir-SEG split uses seed 42.

### CVC-ClinicDB

CVC-ClinicDB is reserved exclusively for external evaluation.

It is not used for training, validation, calibration, threshold selection, hyperparameter tuning, or model selection.

Dataset manifests, hashes, and audit reports are maintained under `data/splits/`.

## Research Workflow

1. **Dataset preparation**
   - Image-mask verification
   - Duplicate and missing-file checks
   - Fixed dataset splits
   - Training-only augmentation

2. **Model training**
   - Three segmentation architectures
   - Binary Cross-Entropy and Dice loss
   - AdamW optimizer
   - BF16 autocast and TF32
   - Validation-Dice-based early stopping
   - Three random seeds

3. **Internal and external evaluation**
   - Kvasir-SEG internal test
   - CVC-ClinicDB external evaluation
   - Segmentation performance and generalization gap
   - Polyp-size and irregularity stratification
   - Failure-pattern analysis

4. **Uncertainty estimation**
   - Monte Carlo Dropout
   - Test-Time Augmentation
   - Pixel-level uncertainty-error analysis
   - Image-level reliability and selective prediction

5. **Adaptive refinement**
   - Separate checkpoints and calibration artifacts
   - Uncertainty-guided region refinement
   - Gated, ungated, and control variants
   - Per-seed and pooled evaluation

6. **Resolution and statistical analysis**
   - 352×352 versus 448×448 comparison
   - Three-seed summaries
   - Paired model comparisons
   - Cross-model failure analysis

## Results and Reports

PolypGuard includes generated reports and evaluation tables for its completed experiments.

| Study | Results location |
|---|---|
| Primary 352×352 results | `results/resolution_352/tables/` |
| 352×352 study report | `results/shared/study_summary/final_results_report.md` |
| 448×448 results | `results/resolution_448/tables/` |
| 448×448 study report | `results/resolution_448/study_summary/final_results_report.md` |
| Resolution comparison | `results/resolution_comparison/segmentation/metrics_by_seed/` |
| Adaptive refinement | `results/adaptive_refinement_v1/` |
| Paper figures | `docs/paper/figures/` |

The project also includes uncertainty reliability tables, inference-cost summaries, dataset-shift analysis, stratified metrics, and failure-pattern results.

Results should be interpreted in the context of the limited number of seeds, image-level dependence, dataset differences, and the research-only status of the prototype.

## Adaptive Refinement

Adaptive refinement is implemented as a separate experimental workflow.

It uses:
- 720 training images
- 80 reserved calibration images
- Separate refinement checkpoints
- Calibration-based gate settings
- Internal and external evaluation without test-set threshold selection

The calibration subset is drawn from the original Kvasir-SEG training split. Kvasir internal test data and CVC-ClinicDB are not used to set refinement thresholds.

The experiment evaluates whether uncertainty-guided refinement improves segmentation beyond standard inference, alongside ungated and control variants.

**Documentation:** [`scripts/09_adaptive_refinement/README.md`](scripts/09_adaptive_refinement/README.md)

## Interactive Research Dashboard

PolypGuard includes a Streamlit application for exploring study results and running research inference.

The dashboard supports:
- Image upload and labeled Kvasir/CVC examples
- Available model checkpoints at 352×352 and 448×448
- Standard segmentation, MC Dropout, TTA, and adaptive-refinement inference
- Segmentation, uncertainty, and selected-region overlays
- Labeled-example metrics
- Saved segmentation and uncertainty-reliability summaries
- Resolution, dataset-shift, inference-cost, and failure-analysis results
- Adaptive-refinement variants, gate outcomes, and calibration limitations
- Study-design and methods documentation

### Launch the dashboard

```bash
streamlit run app/app.py
```

See [`app/README.md`](app/README.md) for dashboard details and checkpoint behavior.

## Installation and Environment

**Target environment:** NVIDIA DGX B200 with CUDA 12.8-compatible PyTorch.

The project uses a Python virtual environment and supports BF16 autocast, TF32, and channels-last memory format.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Python commands through the project environment:

```bash
.venv/bin/python
```

For complete environment setup, dataset preparation, training, evaluation, and adaptive-refinement execution, see the [DGX Runbook](docs/runbook.md).

## Quick Checks

Run the test suite:

```bash
.venv/bin/python -m pytest -q
```

Compile the Streamlit application:

```bash
.venv/bin/python -m py_compile app/app.py
```

## Repository Structure

```text
PolypGuard/
├── configs/          Experiment and model configurations
├── data/
│   ├── raw/          Dataset files
│   ├── splits/       Fixed splits, hashes, and audit reports
│   └── zips/         Optional dataset archives
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── inference/
│   ├── uncertainty/
│   ├── evaluation/
│   ├── visualization/
│   ├── utils/
│   └── experimental/
│       └── adaptive_refinement/
├── scripts/           CLI entry points and experiment workflows
├── app/               Streamlit research dashboard
├── tests/             Unit, integration, and application tests
├── notebooks/          Exploration notebooks
├── docs/               Runbooks, workflow documentation, and paper materials
├── outputs/            Checkpoints, logs, predictions, and uncertainty maps
└── results/            Evaluation, comparison, and refinement results
```

## Documentation

- [DGX Runbook](docs/runbook.md) — Environment setup and execution procedure
- [Project Workflow](docs/project_workflow.md) — Workflow-to-script mapping
- [Script Inventory](scripts/README.md) — CLI entry points and script descriptions
- [Adaptive Refinement](scripts/09_adaptive_refinement/README.md) — Refinement workflow and experiment details
- [Dashboard Documentation](app/README.md) — Application pages and capabilities

## Research Scope and Limitations

PolypGuard is intended for research into segmentation performance, uncertainty estimation, and reliability analysis.

Its evaluation is limited to the datasets, splits, model configurations, resolutions, and experimental conditions documented in this repository.

- Results do not establish clinical safety or diagnostic performance.
- External dataset evaluation does not establish generalization to clinical populations.
- Uncertainty estimates are not guaranteed to identify every segmentation error.
- Adaptive refinement is experimental and is not guaranteed to improve segmentation.
- Statistical findings must be interpreted in view of the limited number of random seeds and image-level dependence.

## Citation and License

If you use PolypGuard in academic work, cite the associated publication or research report when available.

A repository license should be added once the project's intended license has been selected.
