# PolypGuard - results report

_Research prototype; numbers come from the experiment scripts._

_Primary internal, external, and boundary results use seeds 42, 43, and 44. Cross-dataset gaps are calculated from the corresponding three-seed means. With only three seeds, variability estimates are descriptive and do not establish strong statistical certainty._


## Internal evaluation (Kvasir-SEG test; three-seed results)

| model | n_seeds | seeds | dice_mean | dice_std | iou_mean | iou_std | precision_mean | recall_mean |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | 3 | 42,43,44 | 0.8981 | 0.0052 | 0.8434 | 0.0074 | 0.9221 | 0.9071 |
| segformer | 3 | 42,43,44 | 0.9029 | 0.0015 | 0.8449 | 0.0017 | 0.9259 | 0.9086 |
| unet | 3 | 42,43,44 | 0.9003 | 0.0035 | 0.8450 | 0.0044 | 0.9021 | 0.9348 |


## External evaluation (CVC-ClinicDB; three-seed results)

| model | n_seeds | seeds | dice_mean | dice_std | iou_mean | iou_std | precision_mean | recall_mean |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | 3 | 42,43,44 | 0.8289 | 0.0105 | 0.7562 | 0.0096 | 0.8997 | 0.8392 |
| segformer | 3 | 42,43,44 | 0.8553 | 0.0007 | 0.7750 | 0.0022 | 0.8780 | 0.8786 |
| unet | 3 | 42,43,44 | 0.8300 | 0.0058 | 0.7493 | 0.0069 | 0.8540 | 0.8779 |


## Cross-dataset generalisation gap (three-seed means)

| model | metric | kvasir_test_mean | cvc_external_mean | gap_abs | gap_rel_% |
|---|---|---|---|---|---|
| deeplabv3plus | dice | 0.8981 | 0.8289 | 0.0692 | 7.7023 |
| deeplabv3plus | iou | 0.8434 | 0.7562 | 0.0872 | 10.3381 |
| deeplabv3plus | precision | 0.9221 | 0.8997 | 0.0225 | 2.4375 |
| deeplabv3plus | recall | 0.9071 | 0.8392 | 0.0679 | 7.4812 |
| segformer | dice | 0.9029 | 0.8553 | 0.0476 | 5.2693 |
| segformer | iou | 0.8449 | 0.7750 | 0.0699 | 8.2768 |
| segformer | precision | 0.9259 | 0.8780 | 0.0478 | 5.1655 |
| segformer | recall | 0.9086 | 0.8786 | 0.0300 | 3.3060 |
| unet | dice | 0.9003 | 0.8300 | 0.0703 | 7.8053 |
| unet | iou | 0.8450 | 0.7493 | 0.0958 | 11.3330 |
| unet | precision | 0.9021 | 0.8540 | 0.0482 | 5.3384 |
| unet | recall | 0.9348 | 0.8779 | 0.0568 | 6.0791 |


## Uncertainty reliability - pixel level

| model | split | method | pearson | spearman | auroc | auprc |
|---|---|---|---|---|---|---|
| unet | kvasir_test | mc_dropout | 0.1787 | 0.1177 | 0.7012 | 0.1217 |
| unet | kvasir_test | tta | 0.4004 | 0.1968 | 0.8342 | 0.3132 |
| unet | cvc_external | mc_dropout | 0.1298 | 0.1087 | 0.6969 | 0.0783 |
| unet | cvc_external | tta | 0.3062 | 0.1675 | 0.7957 | 0.2160 |
| deeplabv3plus | kvasir_test | mc_dropout | 0.2966 | 0.2755 | 0.9113 | 0.3188 |
| deeplabv3plus | kvasir_test | tta | 0.4637 | 0.3035 | 0.9515 | 0.3919 |
| deeplabv3plus | cvc_external | mc_dropout | 0.2556 | 0.2749 | 0.8541 | 0.2764 |
| deeplabv3plus | cvc_external | tta | 0.3511 | 0.2875 | 0.8800 | 0.2707 |
| segformer | kvasir_test | mc_dropout | 0.2836 | 0.2086 | 0.8641 | 0.2841 |
| segformer | kvasir_test | tta | 0.3772 | 0.2349 | 0.9019 | 0.3296 |
| segformer | cvc_external | mc_dropout | 0.2723 | 0.1886 | 0.8299 | 0.2619 |
| segformer | cvc_external | tta | 0.2981 | 0.2125 | 0.8792 | 0.2402 |


## MC Dropout vs TTA

| model | split | auprc_mc_dropout | auprc_tta | auroc_mc_dropout | auroc_tta | spearman_mc_dropout | spearman_tta | more_reliable_pixel_auroc |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | 0.2764 | 0.2707 | 0.8541 | 0.8800 | 0.2749 | 0.2875 | tta |
| deeplabv3plus | kvasir_test | 0.3188 | 0.3919 | 0.9113 | 0.9515 | 0.2755 | 0.3035 | tta |
| segformer | cvc_external | 0.2619 | 0.2402 | 0.8299 | 0.8792 | 0.1886 | 0.2125 | tta |
| segformer | kvasir_test | 0.2841 | 0.3296 | 0.8641 | 0.9019 | 0.2086 | 0.2349 | tta |
| unet | cvc_external | 0.0783 | 0.2160 | 0.6969 | 0.7957 | 0.1087 | 0.1675 | tta |
| unet | kvasir_test | 0.1217 | 0.3132 | 0.7012 | 0.8342 | 0.1177 | 0.1968 | tta |


## Boundary quality (three-seed results; HD95 lower is better)

| model | split | n_seeds | boundary_iou_mean | boundary_iou_std | hd95_mean | hd95_std |
|---|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | 3 | 0.5234 | 0.0093 | 44.8483 | 4.9125 |
| deeplabv3plus | kvasir_test | 3 | 0.5767 | 0.0137 | 46.7996 | 2.6699 |
| segformer | cvc_external | 3 | 0.5104 | 0.0076 | 31.3348 | 0.8887 |
| segformer | kvasir_test | 3 | 0.5605 | 0.0072 | 43.7775 | 2.8929 |
| unet | cvc_external | 3 | 0.4902 | 0.0112 | 42.1187 | 1.3679 |
| unet | kvasir_test | 3 | 0.5803 | 0.0038 | 43.9985 | 3.6729 |


## Multi-seed robustness (mean and SD over seeds)

| model | split | n_seeds | seeds | dice_mean | dice_std | iou_mean | iou_std | precision_mean | precision_std | recall_mean | recall_std | boundary_iou_mean | boundary_iou_std | hd95_mean | hd95_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | 3 | 42,43,44 | 0.8289 | 0.0105 | 0.7562 | 0.0096 | 0.8997 | 0.0073 | 0.8392 | 0.0102 | 0.5234 | 0.0093 | 44.8483 | 4.9125 |
| deeplabv3plus | kvasir_test | 3 | 42,43,44 | 0.8981 | 0.0052 | 0.8434 | 0.0074 | 0.9221 | 0.0010 | 0.9071 | 0.0035 | 0.5767 | 0.0137 | 46.7996 | 2.6699 |
| segformer | cvc_external | 3 | 42,43,44 | 0.8553 | 0.0007 | 0.7750 | 0.0022 | 0.8780 | 0.0104 | 0.8786 | 0.0084 | 0.5104 | 0.0076 | 31.3348 | 0.8887 |
| segformer | kvasir_test | 3 | 42,43,44 | 0.9029 | 0.0015 | 0.8449 | 0.0017 | 0.9259 | 0.0050 | 0.9086 | 0.0053 | 0.5605 | 0.0072 | 43.7775 | 2.8929 |
| unet | cvc_external | 3 | 42,43,44 | 0.8300 | 0.0058 | 0.7493 | 0.0069 | 0.8540 | 0.0094 | 0.8779 | 0.0035 | 0.4902 | 0.0112 | 42.1187 | 1.3679 |
| unet | kvasir_test | 3 | 42,43,44 | 0.9003 | 0.0035 | 0.8450 | 0.0044 | 0.9021 | 0.0062 | 0.9348 | 0.0120 | 0.5803 | 0.0038 | 43.9985 | 3.6729 |


## Multi-seed paired model comparison

| split | model_a | model_b | n_seeds | mean_diff | paired_t_p | wilcoxon_p_seed_averaged_per_image |
|---|---|---|---|---|---|---|
| kvasir_test | unet | deeplabv3plus | 3 | 0.0022 | 0.3524 | 0.4598 |
| kvasir_test | unet | segformer | 3 | -0.0026 | 0.2968 | 0.4073 |
| kvasir_test | deeplabv3plus | segformer | 3 | -0.0048 | 0.2837 | 0.6951 |
| cvc_external | unet | deeplabv3plus | 3 | 0.0011 | 0.8785 | 5.74e-07 |
| cvc_external | unet | segformer | 3 | -0.0253 | 0.0183 | 7.82e-07 |
| cvc_external | deeplabv3plus | segformer | 3 | -0.0264 | 0.0437 | 0.7457 |

_The paired t-test compares Dice scores across three matched training seeds. The Wilcoxon signed-rank test compares per-image Dice scores averaged across those seeds. These tests operate at different levels of aggregation; the per-image test does not measure between-seed variability. Results are exploratory._


## Dice by polyp size (small / medium / large)

_not generated yet_


## Dice for regular vs irregular polyps

_not generated yet_


## Effect of illumination / quality / contrast on Dice

| model | split | factor | spearman_rho_vs_dice | p_value | n |
|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | brightness | -0.0396 | 0.3283 | 612 |
| deeplabv3plus | cvc_external | contrast | 0.2330 | 0.0000 | 612 |
| deeplabv3plus | cvc_external | sharpness | -0.0476 | 0.2396 | 612 |
| deeplabv3plus | cvc_external | polyp_contrast | 0.3045 | 0.0000 | 612 |
| deeplabv3plus | cvc_external | saturation | -0.4033 | 0.0000 | 612 |
| deeplabv3plus | cvc_external | fg_ratio | 0.0512 | 0.2055 | 612 |
| deeplabv3plus | cvc_external | irregularity | -0.3593 | 0.0000 | 612 |
| deeplabv3plus | kvasir_test | brightness | -0.1713 | 0.0883 | 100 |
| deeplabv3plus | kvasir_test | contrast | -0.0503 | 0.6195 | 100 |
| deeplabv3plus | kvasir_test | sharpness | 0.1840 | 0.0668 | 100 |
| deeplabv3plus | kvasir_test | polyp_contrast | 0.1021 | 0.3123 | 100 |
| deeplabv3plus | kvasir_test | saturation | 0.0521 | 0.6065 | 100 |
| deeplabv3plus | kvasir_test | fg_ratio | 0.0085 | 0.9332 | 100 |
| deeplabv3plus | kvasir_test | irregularity | -0.3505 | 0.0004 | 100 |
| segformer | cvc_external | brightness | -0.0949 | 0.0189 | 612 |
| segformer | cvc_external | contrast | 0.2073 | 0.0000 | 612 |
| segformer | cvc_external | sharpness | -0.0930 | 0.0214 | 612 |
| segformer | cvc_external | polyp_contrast | 0.2874 | 0.0000 | 612 |
| segformer | cvc_external | saturation | -0.4839 | 0.0000 | 612 |
| segformer | cvc_external | fg_ratio | 0.1183 | 0.0034 | 612 |
| segformer | cvc_external | irregularity | -0.3809 | 0.0000 | 612 |
| segformer | kvasir_test | brightness | -0.2073 | 0.0385 | 100 |
| segformer | kvasir_test | contrast | 0.0106 | 0.9168 | 100 |
| segformer | kvasir_test | sharpness | 0.1315 | 0.1921 | 100 |
| segformer | kvasir_test | polyp_contrast | 0.0540 | 0.5937 | 100 |
| segformer | kvasir_test | saturation | 0.0763 | 0.4503 | 100 |
| segformer | kvasir_test | fg_ratio | 0.0900 | 0.3733 | 100 |
| segformer | kvasir_test | irregularity | -0.2725 | 0.0061 | 100 |
| unet | cvc_external | brightness | -0.0584 | 0.1492 | 612 |
| unet | cvc_external | contrast | 0.1666 | 0.0000 | 612 |
| unet | cvc_external | sharpness | -0.0528 | 0.1924 | 612 |
| unet | cvc_external | polyp_contrast | 0.2102 | 0.0000 | 612 |
| unet | cvc_external | saturation | -0.3921 | 0.0000 | 612 |
| unet | cvc_external | fg_ratio | 0.2473 | 0.0000 | 612 |
| unet | cvc_external | irregularity | -0.2558 | 0.0000 | 612 |
| unet | kvasir_test | brightness | -0.2232 | 0.0256 | 100 |
| unet | kvasir_test | contrast | -0.1358 | 0.1781 | 100 |
| unet | kvasir_test | sharpness | 0.1330 | 0.1871 | 100 |
| unet | kvasir_test | polyp_contrast | -0.0002 | 0.9986 | 100 |
| unet | kvasir_test | saturation | 0.0913 | 0.3662 | 100 |
| unet | kvasir_test | fg_ratio | 0.0970 | 0.3368 | 100 |
| unet | kvasir_test | irregularity | -0.3060 | 0.0020 | 100 |


## Kvasir-SEG vs CVC-ClinicDB image statistics

| factor | kvasir_test_mean | cvc_external_mean | difference | mannwhitney_p |
|---|---|---|---|---|
| brightness | 116.4656 | 92.3436 | -24.1220 | 0.0000 |
| contrast | 46.3129 | 46.8343 | 0.5213 | 0.6042 |
| sharpness | 300.7625 | 257.1207 | -43.6418 | 0.0000 |
| polyp_contrast | 36.7899 | 46.0818 | 9.2919 | 0.0029 |
| saturation | 150.7798 | 129.9927 | -20.7871 | 0.0000 |
| fg_ratio | 0.1612 | 0.0917 | -0.0696 | 0.0000 |
| irregularity | 0.1240 | 0.0661 | -0.0579 | 0.0000 |


## Selective prediction (reject most uncertain images)

| coverage | n_kept | dice_kept | dice_oracle | dice_random | aurc | aurc_oracle | model | split | method |
|---|---|---|---|---|---|---|---|---|---|
| 1.0000 | 100 | 0.8979 | 0.8979 | 0.8979 | 0.0689 | 0.0349 | unet | kvasir_test | mc_dropout |
| 0.9000 | 90 | 0.9202 | 0.9434 | 0.8979 | 0.0689 | 0.0349 | unet | kvasir_test | mc_dropout |
| 0.8000 | 80 | 0.9196 | 0.9563 | 0.8979 | 0.0689 | 0.0349 | unet | kvasir_test | mc_dropout |
| 0.7000 | 70 | 0.9287 | 0.9626 | 0.8979 | 0.0689 | 0.0349 | unet | kvasir_test | mc_dropout |
| 0.5000 | 50 | 0.9268 | 0.9703 | 0.8979 | 0.0689 | 0.0349 | unet | kvasir_test | mc_dropout |
| 1.0000 | 100 | 0.9003 | 0.9003 | 0.9003 | 0.0580 | 0.0327 | unet | kvasir_test | tta |
| 0.9000 | 90 | 0.9274 | 0.9443 | 0.9003 | 0.0580 | 0.0327 | unet | kvasir_test | tta |
| 0.8000 | 80 | 0.9262 | 0.9597 | 0.9003 | 0.0580 | 0.0327 | unet | kvasir_test | tta |
| 0.7000 | 70 | 0.9321 | 0.9667 | 0.9003 | 0.0580 | 0.0327 | unet | kvasir_test | tta |
| 0.5000 | 50 | 0.9417 | 0.9725 | 0.9003 | 0.0580 | 0.0327 | unet | kvasir_test | tta |
| 1.0000 | 612 | 0.8324 | 0.8324 | 0.8324 | 0.1056 | 0.0593 | unet | cvc_external | mc_dropout |
| 0.9000 | 551 | 0.8451 | 0.8904 | 0.8324 | 0.1056 | 0.0593 | unet | cvc_external | mc_dropout |
| 0.8000 | 490 | 0.8568 | 0.9160 | 0.8324 | 0.1056 | 0.0593 | unet | cvc_external | mc_dropout |
| 0.7000 | 428 | 0.8750 | 0.9307 | 0.8324 | 0.1056 | 0.0593 | unet | cvc_external | mc_dropout |
| 0.5000 | 306 | 0.9117 | 0.9486 | 0.8324 | 0.1056 | 0.0593 | unet | cvc_external | mc_dropout |
| 1.0000 | 612 | 0.8353 | 0.8353 | 0.8353 | 0.1115 | 0.0609 | unet | cvc_external | tta |
| 0.9000 | 551 | 0.8433 | 0.8867 | 0.8353 | 0.1115 | 0.0609 | unet | cvc_external | tta |
| 0.8000 | 490 | 0.8571 | 0.9126 | 0.8353 | 0.1115 | 0.0609 | unet | cvc_external | tta |
| 0.7000 | 428 | 0.8678 | 0.9290 | 0.8353 | 0.1115 | 0.0609 | unet | cvc_external | tta |
| 0.5000 | 306 | 0.8902 | 0.9474 | 0.8353 | 0.1115 | 0.0609 | unet | cvc_external | tta |
| 1.0000 | 100 | 0.8918 | 0.8918 | 0.8918 | 0.0960 | 0.0343 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.9000 | 90 | 0.9242 | 0.9445 | 0.8918 | 0.0960 | 0.0343 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.8000 | 80 | 0.9345 | 0.9549 | 0.8918 | 0.0960 | 0.0343 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.7000 | 70 | 0.9359 | 0.9612 | 0.8918 | 0.0960 | 0.0343 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.5000 | 50 | 0.9266 | 0.9715 | 0.8918 | 0.0960 | 0.0343 | deeplabv3plus | kvasir_test | mc_dropout |
| 1.0000 | 100 | 0.9010 | 0.9010 | 0.9010 | 0.0479 | 0.0309 | deeplabv3plus | kvasir_test | tta |
| 0.9000 | 90 | 0.9257 | 0.9527 | 0.9010 | 0.0479 | 0.0309 | deeplabv3plus | kvasir_test | tta |
| 0.8000 | 80 | 0.9268 | 0.9610 | 0.9010 | 0.0479 | 0.0309 | deeplabv3plus | kvasir_test | tta |
| 0.7000 | 70 | 0.9435 | 0.9657 | 0.9010 | 0.0479 | 0.0309 | deeplabv3plus | kvasir_test | tta |
| 0.5000 | 50 | 0.9606 | 0.9734 | 0.9010 | 0.0479 | 0.0309 | deeplabv3plus | kvasir_test | tta |
| 1.0000 | 612 | 0.8209 | 0.8209 | 0.8209 | 0.2271 | 0.0570 | deeplabv3plus | cvc_external | mc_dropout |
| 0.9000 | 551 | 0.8395 | 0.8917 | 0.8209 | 0.2271 | 0.0570 | deeplabv3plus | cvc_external | mc_dropout |
| 0.8000 | 490 | 0.8524 | 0.9220 | 0.8209 | 0.2271 | 0.0570 | deeplabv3plus | cvc_external | mc_dropout |
| 0.7000 | 428 | 0.8599 | 0.9371 | 0.8209 | 0.2271 | 0.0570 | deeplabv3plus | cvc_external | mc_dropout |
| 0.5000 | 306 | 0.8555 | 0.9535 | 0.8209 | 0.2271 | 0.0570 | deeplabv3plus | cvc_external | mc_dropout |
| 1.0000 | 612 | 0.8259 | 0.8259 | 0.8259 | 0.1711 | 0.0529 | deeplabv3plus | cvc_external | tta |
| 0.9000 | 551 | 0.8434 | 0.8987 | 0.8259 | 0.1711 | 0.0529 | deeplabv3plus | cvc_external | tta |
| 0.8000 | 490 | 0.8577 | 0.9280 | 0.8259 | 0.1711 | 0.0529 | deeplabv3plus | cvc_external | tta |
| 0.7000 | 428 | 0.8703 | 0.9421 | 0.8259 | 0.1711 | 0.0529 | deeplabv3plus | cvc_external | tta |
| 0.5000 | 306 | 0.8828 | 0.9577 | 0.8259 | 0.1711 | 0.0529 | deeplabv3plus | cvc_external | tta |
| 1.0000 | 100 | 0.9034 | 0.9034 | 0.9034 | 0.0714 | 0.0370 | segformer | kvasir_test | mc_dropout |
| 0.9000 | 90 | 0.9099 | 0.9416 | 0.9034 | 0.0714 | 0.0370 | segformer | kvasir_test | mc_dropout |
| 0.8000 | 80 | 0.9174 | 0.9521 | 0.9034 | 0.0714 | 0.0370 | segformer | kvasir_test | mc_dropout |
| 0.7000 | 70 | 0.9282 | 0.9587 | 0.9034 | 0.0714 | 0.0370 | segformer | kvasir_test | mc_dropout |
| 0.5000 | 50 | 0.9237 | 0.9662 | 0.9034 | 0.0714 | 0.0370 | segformer | kvasir_test | mc_dropout |
| 1.0000 | 100 | 0.9025 | 0.9025 | 0.9025 | 0.0848 | 0.0348 | segformer | kvasir_test | tta |
| 0.9000 | 90 | 0.9244 | 0.9460 | 0.9025 | 0.0848 | 0.0348 | segformer | kvasir_test | tta |
| 0.8000 | 80 | 0.9325 | 0.9559 | 0.9025 | 0.0848 | 0.0348 | segformer | kvasir_test | tta |
| 0.7000 | 70 | 0.9336 | 0.9620 | 0.9025 | 0.0848 | 0.0348 | segformer | kvasir_test | tta |
| 0.5000 | 50 | 0.9411 | 0.9692 | 0.9025 | 0.0848 | 0.0348 | segformer | kvasir_test | tta |
| 1.0000 | 612 | 0.8544 | 0.8544 | 0.8544 | 0.1144 | 0.0579 | segformer | cvc_external | mc_dropout |
| 0.9000 | 551 | 0.8748 | 0.8997 | 0.8544 | 0.1144 | 0.0579 | segformer | cvc_external | mc_dropout |
| 0.8000 | 490 | 0.8806 | 0.9212 | 0.8544 | 0.1144 | 0.0579 | segformer | cvc_external | mc_dropout |
| 0.7000 | 428 | 0.8857 | 0.9326 | 0.8544 | 0.1144 | 0.0579 | segformer | cvc_external | mc_dropout |
| 0.5000 | 306 | 0.9006 | 0.9481 | 0.8544 | 0.1144 | 0.0579 | segformer | cvc_external | mc_dropout |
| 1.0000 | 612 | 0.8599 | 0.8599 | 0.8599 | 0.0848 | 0.0555 | segformer | cvc_external | tta |
| 0.9000 | 551 | 0.8795 | 0.9029 | 0.8599 | 0.0848 | 0.0555 | segformer | cvc_external | tta |
| 0.8000 | 490 | 0.8957 | 0.9239 | 0.8599 | 0.0848 | 0.0555 | segformer | cvc_external | tta |
| 0.7000 | 428 | 0.9015 | 0.9356 | 0.8599 | 0.0848 | 0.0555 | segformer | cvc_external | tta |
| 0.5000 | 306 | 0.9212 | 0.9508 | 0.8599 | 0.0848 | 0.0555 | segformer | cvc_external | tta |


## Does uncertainty rise under domain shift?

| model | method | score | kvasir_test_mean | cvc_external_mean | ratio_cvc_over_kvasir | mannwhitney_p | dice_kvasir_test | dice_cvc_external | uncertainty_increases_under_shift |
|---|---|---|---|---|---|---|---|---|---|
| unet | mc_dropout | score_topk | 0.0055 | 0.0074 | 1.3310 | 0.0063 | 0.8979 | 0.8324 | True |
| unet | mc_dropout | score_mean | 0.0006 | 0.0009 | 1.5542 | 0.0094 | 0.8979 | 0.8324 | True |
| unet | tta | score_topk | 0.0225 | 0.0226 | 1.0054 | 0.2619 | 0.9003 | 0.8353 | True |
| unet | tta | score_mean | 0.0031 | 0.0037 | 1.1761 | 0.0194 | 0.9003 | 0.8353 | True |
| deeplabv3plus | mc_dropout | score_topk | 0.0033 | 0.0029 | 0.8965 | 0.1761 | 0.8918 | 0.8209 | False |
| deeplabv3plus | mc_dropout | score_mean | 0.0002 | 0.0002 | 0.7317 | 0.1463 | 0.8918 | 0.8209 | False |
| deeplabv3plus | tta | score_topk | 0.0500 | 0.0487 | 0.9735 | 0.6575 | 0.9010 | 0.8259 | False |
| deeplabv3plus | tta | score_mean | 0.0044 | 0.0033 | 0.7370 | 0.5046 | 0.9010 | 0.8259 | False |
| segformer | mc_dropout | score_topk | 0.0002 | 0.0002 | 1.0365 | 0.9263 | 0.9034 | 0.8544 | True |
| segformer | mc_dropout | score_mean | 0.0000 | 0.0000 | 0.9806 | 0.3873 | 0.9034 | 0.8544 | False |
| segformer | tta | score_topk | 0.0348 | 0.0372 | 1.0694 | 0.6488 | 0.9025 | 0.8599 | True |
| segformer | tta | score_mean | 0.0026 | 0.0024 | 0.9325 | 0.7604 | 0.9025 | 0.8599 | False |


## Error regions: false positives / missed polyps

| split | model | images_with_fp | mean_fp_area_frac | images_with_missed_polyp | mean_boundary_f1 | n |
|---|---|---|---|---|---|---|
| cvc_external | deeplabv3plus | 16 | 0.0004 | 61 | 0.7534 | 612 |
| cvc_external | segformer | 36 | 0.0011 | 30 | 0.7697 | 612 |
| cvc_external | unet | 40 | 0.0013 | 47 | 0.7657 | 612 |
| kvasir_test | deeplabv3plus | 4 | 0.0021 | 17 | 0.7984 | 100 |
| kvasir_test | segformer | 6 | 0.0014 | 18 | 0.7927 | 100 |
| kvasir_test | unet | 5 | 0.0026 | 18 | 0.8171 | 100 |


## Uncertainty method usefulness for region selection

| model | method | pixel_auroc | pixel_auprc | pixel_spearman | aurc | calib_roi_thr | calib_accept_thr | calib_flag_thr | calib_frac_accepted_on_val | calib_val_mean_dice |
|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | mc_dropout | 0.8827 | 0.2976 | 0.2752 | 0.1616 | 0.0016 | 0.0096 | 0.0174 | 0.9700 | 0.8936 |
| deeplabv3plus | tta | 0.9158 | 0.3313 | 0.2955 | 0.1095 | 0.0063 | 0.1640 | 0.2103 | 0.9600 | 0.8936 |
| segformer | mc_dropout | 0.8470 | 0.2730 | 0.1986 | 0.0929 | 0.0001 | 0.0006 | inf | 1.0000 | 0.9034 |
| segformer | tta | 0.8906 | 0.2849 | 0.2237 | 0.0848 | 0.0093 | 0.2029 | inf | 1.0000 | 0.9034 |
| unet | mc_dropout | 0.6991 | 0.1000 | 0.1132 | 0.0872 | 0.0031 | 0.0154 | inf | 1.0000 | 0.9001 |
| unet | tta | 0.8150 | 0.2646 | 0.1821 | 0.0848 | 0.0100 | 0.0970 | inf | 1.0000 | 0.9001 |
| deeplabv3plus | combined | nan | nan | nan | nan | 0.4034 | 1.6003 | 1.6546 | 0.9700 | 0.8936 |
| segformer | combined | nan | nan | nan | nan | 0.1739 | 1.4643 | inf | 1.0000 | 0.9034 |
| unet | combined | nan | nan | nan | nan | 0.1452 | 1.2695 | inf | 1.0000 | 0.9001 |
