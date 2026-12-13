# Results guide

`results/` contains derived study tables, figures, and reports. Model checkpoints, training logs, predictions, and raw uncertainty arrays are stored under `outputs/`.

## Baseline results

- `resolution_352/` contains the primary 352×352 evaluation, three-seed summaries, uncertainty reliability tables, calibration files, failure analysis, and figures.
- `resolution_448/` contains the corresponding 448×448 results and its generated report.
- `resolution_comparison/segmentation/metrics_by_seed/` contains the paired 352×352 versus 448×448 metric summaries and per-seed tables. The current paired summary is `paired_resolution_summary.csv`.
- `shared/` contains the primary generated report, environment record, dataset preparation figures, and model verification evidence.

The paired comparison folder currently contains segmentation comparisons. Reliability summaries are kept in the tables under each resolution. Raw 448×448 uncertainty arrays are in `outputs/evaluation/resolution_448/uncertainty_comparison/`.

## Adaptive refinement

`adaptive_refinement_v1/` contains per-seed variant predictions, aggregate summaries, and the gate audit for the current refinement experiment. Checkpoints, calibration JSON, and training logs are in `outputs/adaptive_refinement_v1/`. Use `scripts/09_adaptive_refinement/build_refinement_report.py` to create the detailed refinement report from saved results.

The experiment uses an isolated Kvasir calibration split and three training seeds. Its intervals are descriptive; CVC-ClinicDB observations are image-level and do not account for patient clustering. A Kvasir-calibrated acceptance cutoff does not guarantee quality on CVC.

## Reports and interpretation

- Primary report: `shared/study_summary/final_results_report.md`.
- 448×448 report: `resolution_448/study_summary/final_results_report.md`.
- Detailed refinement report: generated under `adaptive_refinement_v1/reports/` by the refinement report script.

Only three seeds are available for the main model comparison, so variability estimates are descriptive rather than strong statistical evidence. Review calibration tables before interpreting any automated flagging behavior; some historical calibration rows contain non-finite thresholds.
