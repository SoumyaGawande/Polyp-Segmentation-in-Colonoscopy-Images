# PolypGuard - results report

_Research prototype; numbers come from the experiment scripts._

_Primary internal, external, and boundary results use seeds 42, 43, and 44. Cross-dataset gaps are calculated from the corresponding three-seed means. With only three seeds, variability estimates are descriptive and do not establish strong statistical certainty._


## Internal evaluation (Kvasir-SEG test; three-seed results)

| model | n_seeds | seeds | dice_mean | dice_std | iou_mean | iou_std | precision_mean | recall_mean |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | 3 | 42,43,44 | 0.9003 | 0.0064 | 0.8468 | 0.0070 | 0.9293 | 0.9036 |
| segformer | 3 | 42,43,44 | 0.9046 | 0.0030 | 0.8489 | 0.0031 | 0.9286 | 0.9086 |
| unet | 3 | 42,43,44 | 0.9040 | 0.0037 | 0.8479 | 0.0039 | 0.9018 | 0.9356 |


## External evaluation (CVC-ClinicDB; three-seed results)

| model | n_seeds | seeds | dice_mean | dice_std | iou_mean | iou_std | precision_mean | recall_mean |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | 3 | 42,43,44 | 0.8264 | 0.0117 | 0.7517 | 0.0174 | 0.8886 | 0.8442 |
| segformer | 3 | 42,43,44 | 0.8592 | 0.0030 | 0.7806 | 0.0035 | 0.8910 | 0.8730 |
| unet | 3 | 42,43,44 | 0.8283 | 0.0055 | 0.7522 | 0.0050 | 0.8804 | 0.8579 |


## Cross-dataset generalisation gap (three-seed means)

| model | metric | kvasir_test_mean | cvc_external_mean | gap_abs | gap_rel_% |
|---|---|---|---|---|---|
| deeplabv3plus | dice | 0.9003 | 0.8264 | 0.0738 | 8.2027 |
| deeplabv3plus | iou | 0.8468 | 0.7517 | 0.0950 | 11.2214 |
| deeplabv3plus | precision | 0.9293 | 0.8886 | 0.0406 | 4.3725 |
| deeplabv3plus | recall | 0.9036 | 0.8442 | 0.0594 | 6.5684 |
| segformer | dice | 0.9046 | 0.8592 | 0.0455 | 5.0263 |
| segformer | iou | 0.8489 | 0.7806 | 0.0683 | 8.0430 |
| segformer | precision | 0.9286 | 0.8910 | 0.0377 | 4.0577 |
| segformer | recall | 0.9086 | 0.8730 | 0.0356 | 3.9177 |
| unet | dice | 0.9040 | 0.8283 | 0.0757 | 8.3722 |
| unet | iou | 0.8479 | 0.7522 | 0.0957 | 11.2845 |
| unet | precision | 0.9018 | 0.8804 | 0.0215 | 2.3788 |
| unet | recall | 0.9356 | 0.8579 | 0.0777 | 8.3014 |


## Uncertainty reliability - pixel level

| model | split | method | pearson | spearman | auroc | auprc |
|---|---|---|---|---|---|---|
| unet | kvasir_test | mc_dropout | 0.2715 | 0.1443 | 0.7423 | 0.1761 |
| unet | kvasir_test | tta | 0.4620 | 0.2315 | 0.8855 | 0.3492 |
| unet | cvc_external | mc_dropout | 0.2475 | 0.1436 | 0.7503 | 0.1621 |
| unet | cvc_external | tta | 0.3489 | 0.1823 | 0.8357 | 0.2354 |
| deeplabv3plus | kvasir_test | mc_dropout | 0.2797 | 0.2191 | 0.8714 | 0.2840 |
| deeplabv3plus | kvasir_test | tta | 0.3467 | 0.2379 | 0.9080 | 0.2618 |
| deeplabv3plus | cvc_external | mc_dropout | 0.2576 | 0.2110 | 0.8662 | 0.2535 |
| deeplabv3plus | cvc_external | tta | 0.3243 | 0.2170 | 0.8846 | 0.2385 |
| segformer | kvasir_test | mc_dropout | 0.2438 | 0.2131 | 0.8403 | 0.2658 |
| segformer | kvasir_test | tta | 0.3900 | 0.2765 | 0.9280 | 0.3580 |
| segformer | cvc_external | mc_dropout | 0.2620 | 0.1756 | 0.7904 | 0.2370 |
| segformer | cvc_external | tta | 0.3111 | 0.2217 | 0.8491 | 0.2447 |


## MC Dropout vs TTA

| model | split | auprc_mc_dropout | auprc_tta | auroc_mc_dropout | auroc_tta | spearman_mc_dropout | spearman_tta | more_reliable_pixel_auroc |
|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | 0.2535 | 0.2385 | 0.8662 | 0.8846 | 0.2110 | 0.2170 | tta |
| deeplabv3plus | kvasir_test | 0.2840 | 0.2618 | 0.8714 | 0.9080 | 0.2191 | 0.2379 | tta |
| segformer | cvc_external | 0.2370 | 0.2447 | 0.7904 | 0.8491 | 0.1756 | 0.2217 | tta |
| segformer | kvasir_test | 0.2658 | 0.3580 | 0.8403 | 0.9280 | 0.2131 | 0.2765 | tta |
| unet | cvc_external | 0.1621 | 0.2354 | 0.7503 | 0.8357 | 0.1436 | 0.1823 | tta |
| unet | kvasir_test | 0.1761 | 0.3492 | 0.7423 | 0.8855 | 0.1443 | 0.2315 | tta |


## Boundary quality (three-seed results; HD95 lower is better)

| model | split | n_seeds | boundary_iou_mean | boundary_iou_std | hd95_mean | hd95_std |
|---|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | 3 | 0.5148 | 0.0312 | 45.3062 | 3.0442 |
| deeplabv3plus | kvasir_test | 3 | 0.5823 | 0.0131 | 44.4892 | 7.2289 |
| segformer | cvc_external | 3 | 0.5233 | 0.0069 | 31.1535 | 0.8885 |
| segformer | kvasir_test | 3 | 0.5722 | 0.0042 | 43.5044 | 0.7814 |
| unet | cvc_external | 3 | 0.5011 | 0.0084 | 45.2160 | 1.1330 |
| unet | kvasir_test | 3 | 0.5870 | 0.0101 | 47.0163 | 2.2882 |


## Multi-seed robustness (mean and SD over seeds)

| model | split | n_seeds | seeds | dice_mean | dice_std | iou_mean | iou_std | precision_mean | precision_std | recall_mean | recall_std | boundary_iou_mean | boundary_iou_std | hd95_mean | hd95_std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | 3 | 42,43,44 | 0.8264 | 0.0117 | 0.7517 | 0.0174 | 0.8886 | 0.0186 | 0.8442 | 0.0090 | 0.5148 | 0.0312 | 45.3062 | 3.0442 |
| deeplabv3plus | kvasir_test | 3 | 42,43,44 | 0.9003 | 0.0064 | 0.8468 | 0.0070 | 0.9293 | 0.0015 | 0.9036 | 0.0030 | 0.5823 | 0.0131 | 44.4892 | 7.2289 |
| segformer | cvc_external | 3 | 42,43,44 | 0.8592 | 0.0030 | 0.7806 | 0.0035 | 0.8910 | 0.0032 | 0.8730 | 0.0048 | 0.5233 | 0.0069 | 31.1535 | 0.8885 |
| segformer | kvasir_test | 3 | 42,43,44 | 0.9046 | 0.0030 | 0.8489 | 0.0031 | 0.9286 | 0.0053 | 0.9086 | 0.0080 | 0.5722 | 0.0042 | 43.5044 | 0.7814 |
| unet | cvc_external | 3 | 42,43,44 | 0.8283 | 0.0055 | 0.7522 | 0.0050 | 0.8804 | 0.0037 | 0.8579 | 0.0069 | 0.5011 | 0.0084 | 45.2160 | 1.1330 |
| unet | kvasir_test | 3 | 42,43,44 | 0.9040 | 0.0037 | 0.8479 | 0.0039 | 0.9018 | 0.0062 | 0.9356 | 0.0039 | 0.5870 | 0.0101 | 47.0163 | 2.2882 |


## Multi-seed paired model comparison

| split | model_a | model_b | n_seeds | mean_diff | paired_t_p | wilcoxon_p_seed_averaged_per_image |
|---|---|---|---|---|---|---|
| kvasir_test | unet | deeplabv3plus | 3 | 0.0038 | 0.5383 | 0.7362 |
| kvasir_test | unet | segformer | 3 | -0.0006 | 0.8630 | 0.3426 |
| kvasir_test | deeplabv3plus | segformer | 3 | -0.0044 | 0.1642 | 0.5822 |
| cvc_external | unet | deeplabv3plus | 3 | 0.0019 | 0.6544 | 0.0382 |
| cvc_external | unet | segformer | 3 | -0.0308 | 0.0163 | 2.54e-08 |
| cvc_external | deeplabv3plus | segformer | 3 | -0.0328 | 0.0438 | 0.0005 |

_The paired t-test compares Dice scores across three matched training seeds. The Wilcoxon signed-rank test compares per-image Dice scores averaged across those seeds. These tests operate at different levels of aggregation; the per-image test does not measure between-seed variability. Results are exploratory._


## Dice by polyp size (small / medium / large)

| model | split | size_class | n | dice_mean | recall_mean |
|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | large | 62 | 0.7949 | 0.7142 |
| deeplabv3plus | cvc_external | medium | 321 | 0.8481 | 0.8499 |
| deeplabv3plus | cvc_external | small | 229 | 0.7687 | 0.8526 |
| deeplabv3plus | kvasir_test | large | 29 | 0.8847 | 0.8628 |
| deeplabv3plus | kvasir_test | medium | 53 | 0.9053 | 0.9123 |
| deeplabv3plus | kvasir_test | small | 18 | 0.8694 | 0.9254 |
| segformer | cvc_external | large | 62 | 0.8246 | 0.7687 |
| segformer | cvc_external | medium | 321 | 0.8729 | 0.8557 |
| segformer | cvc_external | small | 229 | 0.8513 | 0.9142 |
| segformer | kvasir_test | large | 29 | 0.8873 | 0.8519 |
| segformer | kvasir_test | medium | 53 | 0.9189 | 0.9177 |
| segformer | kvasir_test | small | 18 | 0.8718 | 0.9223 |
| unet | cvc_external | large | 62 | 0.7953 | 0.7338 |
| unet | cvc_external | medium | 321 | 0.8510 | 0.8496 |
| unet | cvc_external | small | 229 | 0.7885 | 0.8822 |
| unet | kvasir_test | large | 29 | 0.9098 | 0.8803 |
| unet | kvasir_test | medium | 53 | 0.9249 | 0.9531 |
| unet | kvasir_test | small | 18 | 0.8457 | 0.9717 |


## Dice for regular vs irregular polyps

| model | split | shape_class | n | dice_mean |
|---|---|---|---|---|
| deeplabv3plus | cvc_external | irregular | 81 | 0.6507 |
| deeplabv3plus | cvc_external | regular | 531 | 0.8378 |
| deeplabv3plus | kvasir_test | irregular | 26 | 0.8277 |
| deeplabv3plus | kvasir_test | regular | 74 | 0.9158 |
| segformer | cvc_external | irregular | 81 | 0.7081 |
| segformer | cvc_external | regular | 531 | 0.8831 |
| segformer | kvasir_test | irregular | 26 | 0.8465 |
| segformer | kvasir_test | regular | 74 | 0.9205 |
| unet | cvc_external | irregular | 81 | 0.6333 |
| unet | cvc_external | regular | 531 | 0.8508 |
| unet | kvasir_test | irregular | 26 | 0.8287 |
| unet | kvasir_test | regular | 74 | 0.9335 |


## Effect of illumination / quality / contrast on Dice

| model | split | factor | spearman_rho_vs_dice | p_value | n |
|---|---|---|---|---|---|
| deeplabv3plus | cvc_external | brightness | -0.0517 | 0.2019 | 612 |
| deeplabv3plus | cvc_external | contrast | 0.2092 | 0.0000 | 612 |
| deeplabv3plus | cvc_external | sharpness | -0.0863 | 0.0328 | 612 |
| deeplabv3plus | cvc_external | polyp_contrast | 0.2912 | 0.0000 | 612 |
| deeplabv3plus | cvc_external | saturation | -0.4056 | 0.0000 | 612 |
| deeplabv3plus | cvc_external | fg_ratio | 0.1111 | 0.0059 | 612 |
| deeplabv3plus | cvc_external | irregularity | -0.3200 | 0.0000 | 612 |
| deeplabv3plus | kvasir_test | brightness | -0.1058 | 0.2949 | 100 |
| deeplabv3plus | kvasir_test | contrast | -0.0809 | 0.4237 | 100 |
| deeplabv3plus | kvasir_test | sharpness | 0.1021 | 0.3120 | 100 |
| deeplabv3plus | kvasir_test | polyp_contrast | 0.0565 | 0.5769 | 100 |
| deeplabv3plus | kvasir_test | saturation | 0.1237 | 0.2202 | 100 |
| deeplabv3plus | kvasir_test | fg_ratio | -0.0375 | 0.7112 | 100 |
| deeplabv3plus | kvasir_test | irregularity | -0.3460 | 0.0004 | 100 |
| segformer | cvc_external | brightness | -0.0946 | 0.0192 | 612 |
| segformer | cvc_external | contrast | 0.2523 | 0.0000 | 612 |
| segformer | cvc_external | sharpness | -0.1240 | 0.0021 | 612 |
| segformer | cvc_external | polyp_contrast | 0.2883 | 0.0000 | 612 |
| segformer | cvc_external | saturation | -0.4496 | 0.0000 | 612 |
| segformer | cvc_external | fg_ratio | 0.0791 | 0.0504 | 612 |
| segformer | cvc_external | irregularity | -0.3716 | 0.0000 | 612 |
| segformer | kvasir_test | brightness | -0.1266 | 0.2096 | 100 |
| segformer | kvasir_test | contrast | 0.0079 | 0.9377 | 100 |
| segformer | kvasir_test | sharpness | 0.1604 | 0.1110 | 100 |
| segformer | kvasir_test | polyp_contrast | 0.1056 | 0.2958 | 100 |
| segformer | kvasir_test | saturation | 0.1408 | 0.1625 | 100 |
| segformer | kvasir_test | fg_ratio | 0.0566 | 0.5756 | 100 |
| segformer | kvasir_test | irregularity | -0.2929 | 0.0031 | 100 |
| unet | cvc_external | brightness | -0.0373 | 0.3565 | 612 |
| unet | cvc_external | contrast | 0.1944 | 0.0000 | 612 |
| unet | cvc_external | sharpness | -0.0301 | 0.4580 | 612 |
| unet | cvc_external | polyp_contrast | 0.2162 | 0.0000 | 612 |
| unet | cvc_external | saturation | -0.4117 | 0.0000 | 612 |
| unet | cvc_external | fg_ratio | 0.1201 | 0.0029 | 612 |
| unet | cvc_external | irregularity | -0.3502 | 0.0000 | 612 |
| unet | kvasir_test | brightness | -0.1727 | 0.0857 | 100 |
| unet | kvasir_test | contrast | -0.1133 | 0.2617 | 100 |
| unet | kvasir_test | sharpness | 0.1310 | 0.1938 | 100 |
| unet | kvasir_test | polyp_contrast | -0.0346 | 0.7324 | 100 |
| unet | kvasir_test | saturation | 0.0911 | 0.3674 | 100 |
| unet | kvasir_test | fg_ratio | 0.0334 | 0.7418 | 100 |
| unet | kvasir_test | irregularity | -0.3286 | 0.0008 | 100 |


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
| 1.0000 | 100 | 0.9023 | 0.9023 | 0.9023 | 0.0591 | 0.0329 | unet | kvasir_test | mc_dropout |
| 0.9000 | 90 | 0.9254 | 0.9434 | 0.9023 | 0.0591 | 0.0329 | unet | kvasir_test | mc_dropout |
| 0.8000 | 80 | 0.9338 | 0.9565 | 0.9023 | 0.0591 | 0.0329 | unet | kvasir_test | mc_dropout |
| 0.7000 | 70 | 0.9415 | 0.9643 | 0.9023 | 0.0591 | 0.0329 | unet | kvasir_test | mc_dropout |
| 0.5000 | 50 | 0.9566 | 0.9733 | 0.9023 | 0.0591 | 0.0329 | unet | kvasir_test | mc_dropout |
| 1.0000 | 100 | 0.8945 | 0.8945 | 0.8945 | 0.0509 | 0.0316 | unet | kvasir_test | tta |
| 0.9000 | 90 | 0.9265 | 0.9458 | 0.8945 | 0.0509 | 0.0316 | unet | kvasir_test | tta |
| 0.8000 | 80 | 0.9340 | 0.9585 | 0.8945 | 0.0509 | 0.0316 | unet | kvasir_test | tta |
| 0.7000 | 70 | 0.9472 | 0.9660 | 0.8945 | 0.0509 | 0.0316 | unet | kvasir_test | tta |
| 0.5000 | 50 | 0.9480 | 0.9747 | 0.8945 | 0.0509 | 0.0316 | unet | kvasir_test | tta |
| 1.0000 | 612 | 0.8219 | 0.8219 | 0.8219 | 0.1106 | 0.0582 | unet | cvc_external | mc_dropout |
| 0.9000 | 551 | 0.8391 | 0.8898 | 0.8219 | 0.1106 | 0.0582 | unet | cvc_external | mc_dropout |
| 0.8000 | 490 | 0.8511 | 0.9178 | 0.8219 | 0.1106 | 0.0582 | unet | cvc_external | mc_dropout |
| 0.7000 | 428 | 0.8575 | 0.9341 | 0.8219 | 0.1106 | 0.0582 | unet | cvc_external | mc_dropout |
| 0.5000 | 306 | 0.8760 | 0.9517 | 0.8219 | 0.1106 | 0.0582 | unet | cvc_external | mc_dropout |
| 1.0000 | 612 | 0.8440 | 0.8440 | 0.8440 | 0.1194 | 0.0542 | unet | cvc_external | tta |
| 0.9000 | 551 | 0.8536 | 0.9002 | 0.8440 | 0.1194 | 0.0542 | unet | cvc_external | tta |
| 0.8000 | 490 | 0.8653 | 0.9238 | 0.8440 | 0.1194 | 0.0542 | unet | cvc_external | tta |
| 0.7000 | 428 | 0.8746 | 0.9381 | 0.8440 | 0.1194 | 0.0542 | unet | cvc_external | tta |
| 0.5000 | 306 | 0.8830 | 0.9537 | 0.8440 | 0.1194 | 0.0542 | unet | cvc_external | tta |
| 1.0000 | 100 | 0.8927 | 0.8927 | 0.8927 | 0.0867 | 0.0357 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.9000 | 90 | 0.9136 | 0.9448 | 0.8927 | 0.0867 | 0.0357 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.8000 | 80 | 0.9110 | 0.9536 | 0.8927 | 0.0867 | 0.0357 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.7000 | 70 | 0.9181 | 0.9597 | 0.8927 | 0.0867 | 0.0357 | deeplabv3plus | kvasir_test | mc_dropout |
| 0.5000 | 50 | 0.9087 | 0.9686 | 0.8927 | 0.0867 | 0.0357 | deeplabv3plus | kvasir_test | mc_dropout |
| 1.0000 | 100 | 0.9042 | 0.9042 | 0.9042 | 0.0673 | 0.0326 | deeplabv3plus | kvasir_test | tta |
| 0.9000 | 90 | 0.9214 | 0.9475 | 0.9042 | 0.0673 | 0.0326 | deeplabv3plus | kvasir_test | tta |
| 0.8000 | 80 | 0.9369 | 0.9568 | 0.9042 | 0.0673 | 0.0326 | deeplabv3plus | kvasir_test | tta |
| 0.7000 | 70 | 0.9366 | 0.9635 | 0.9042 | 0.0673 | 0.0326 | deeplabv3plus | kvasir_test | tta |
| 0.5000 | 50 | 0.9450 | 0.9727 | 0.9042 | 0.0673 | 0.0326 | deeplabv3plus | kvasir_test | tta |
| 1.0000 | 612 | 0.8137 | 0.8137 | 0.8137 | 0.2085 | 0.0633 | deeplabv3plus | cvc_external | mc_dropout |
| 0.9000 | 551 | 0.8368 | 0.8799 | 0.8137 | 0.2085 | 0.0633 | deeplabv3plus | cvc_external | mc_dropout |
| 0.8000 | 490 | 0.8457 | 0.9087 | 0.8137 | 0.2085 | 0.0633 | deeplabv3plus | cvc_external | mc_dropout |
| 0.7000 | 428 | 0.8536 | 0.9274 | 0.8137 | 0.2085 | 0.0633 | deeplabv3plus | cvc_external | mc_dropout |
| 0.5000 | 306 | 0.8580 | 0.9476 | 0.8137 | 0.2085 | 0.0633 | deeplabv3plus | cvc_external | mc_dropout |
| 1.0000 | 612 | 0.8329 | 0.8329 | 0.8329 | 0.1666 | 0.0577 | deeplabv3plus | cvc_external | tta |
| 0.9000 | 551 | 0.8475 | 0.8941 | 0.8329 | 0.1666 | 0.0577 | deeplabv3plus | cvc_external | tta |
| 0.8000 | 490 | 0.8560 | 0.9183 | 0.8329 | 0.1666 | 0.0577 | deeplabv3plus | cvc_external | tta |
| 0.7000 | 428 | 0.8621 | 0.9336 | 0.8329 | 0.1666 | 0.0577 | deeplabv3plus | cvc_external | tta |
| 0.5000 | 306 | 0.8833 | 0.9512 | 0.8329 | 0.1666 | 0.0577 | deeplabv3plus | cvc_external | tta |
| 1.0000 | 100 | 0.9009 | 0.9009 | 0.9009 | 0.0968 | 0.0339 | segformer | kvasir_test | mc_dropout |
| 0.9000 | 90 | 0.9225 | 0.9455 | 0.9009 | 0.0968 | 0.0339 | segformer | kvasir_test | mc_dropout |
| 0.8000 | 80 | 0.9231 | 0.9561 | 0.9009 | 0.0968 | 0.0339 | segformer | kvasir_test | mc_dropout |
| 0.7000 | 70 | 0.9214 | 0.9618 | 0.9009 | 0.0968 | 0.0339 | segformer | kvasir_test | mc_dropout |
| 0.5000 | 50 | 0.9167 | 0.9701 | 0.9009 | 0.0968 | 0.0339 | segformer | kvasir_test | mc_dropout |
| 1.0000 | 100 | 0.9050 | 0.9050 | 0.9050 | 0.0586 | 0.0317 | segformer | kvasir_test | tta |
| 0.9000 | 90 | 0.9254 | 0.9504 | 0.9050 | 0.0586 | 0.0317 | segformer | kvasir_test | tta |
| 0.8000 | 80 | 0.9275 | 0.9600 | 0.9050 | 0.0586 | 0.0317 | segformer | kvasir_test | tta |
| 0.7000 | 70 | 0.9353 | 0.9653 | 0.9050 | 0.0586 | 0.0317 | segformer | kvasir_test | tta |
| 0.5000 | 50 | 0.9438 | 0.9725 | 0.9050 | 0.0586 | 0.0317 | segformer | kvasir_test | tta |
| 1.0000 | 612 | 0.8597 | 0.8597 | 0.8597 | 0.1068 | 0.0547 | segformer | cvc_external | mc_dropout |
| 0.9000 | 551 | 0.8752 | 0.9060 | 0.8597 | 0.1068 | 0.0547 | segformer | cvc_external | mc_dropout |
| 0.8000 | 490 | 0.8824 | 0.9247 | 0.8597 | 0.1068 | 0.0547 | segformer | cvc_external | mc_dropout |
| 0.7000 | 428 | 0.8882 | 0.9361 | 0.8597 | 0.1068 | 0.0547 | segformer | cvc_external | mc_dropout |
| 0.5000 | 306 | 0.9014 | 0.9515 | 0.8597 | 0.1068 | 0.0547 | segformer | cvc_external | mc_dropout |
| 1.0000 | 612 | 0.8684 | 0.8684 | 0.8684 | 0.0796 | 0.0506 | segformer | cvc_external | tta |
| 0.9000 | 551 | 0.8836 | 0.9128 | 0.8684 | 0.0796 | 0.0506 | segformer | cvc_external | tta |
| 0.8000 | 490 | 0.8920 | 0.9305 | 0.8684 | 0.0796 | 0.0506 | segformer | cvc_external | tta |
| 0.7000 | 428 | 0.9062 | 0.9412 | 0.8684 | 0.0796 | 0.0506 | segformer | cvc_external | tta |
| 0.5000 | 306 | 0.9286 | 0.9556 | 0.8684 | 0.0796 | 0.0506 | segformer | cvc_external | tta |


## Does uncertainty rise under domain shift?

| model | method | score | kvasir_test_mean | cvc_external_mean | ratio_cvc_over_kvasir | mannwhitney_p | dice_kvasir_test | dice_cvc_external | uncertainty_increases_under_shift |
|---|---|---|---|---|---|---|---|---|---|
| unet | mc_dropout | score_topk | 0.0039 | 0.0044 | 1.1297 | 0.0043 | 0.9023 | 0.8219 | True |
| unet | mc_dropout | score_mean | 0.0004 | 0.0006 | 1.4533 | 0.0000 | 0.9023 | 0.8219 | True |
| unet | tta | score_topk | 0.0279 | 0.0224 | 0.8038 | 0.4186 | 0.8945 | 0.8440 | False |
| unet | tta | score_mean | 0.0028 | 0.0025 | 0.8813 | 0.2152 | 0.8945 | 0.8440 | False |
| deeplabv3plus | mc_dropout | score_topk | 0.0022 | 0.0028 | 1.2571 | 0.4500 | 0.8927 | 0.8137 | True |
| deeplabv3plus | mc_dropout | score_mean | 0.0001 | 0.0002 | 1.1711 | 0.2834 | 0.8927 | 0.8137 | True |
| deeplabv3plus | tta | score_topk | 0.0476 | 0.0511 | 1.0724 | 0.3822 | 0.9042 | 0.8329 | True |
| deeplabv3plus | tta | score_mean | 0.0039 | 0.0034 | 0.8748 | 0.6204 | 0.9042 | 0.8329 | False |
| segformer | mc_dropout | score_topk | 0.0001 | 0.0001 | 1.0683 | 0.8760 | 0.9009 | 0.8597 | True |
| segformer | mc_dropout | score_mean | 0.0000 | 0.0000 | 1.0275 | 0.7473 | 0.9009 | 0.8597 | True |
| segformer | tta | score_topk | 0.0366 | 0.0353 | 0.9646 | 0.8080 | 0.9050 | 0.8684 | False |
| segformer | tta | score_mean | 0.0027 | 0.0022 | 0.8028 | 0.7247 | 0.9050 | 0.8684 | False |


## Error regions: false positives / missed polyps

| split | model | images_with_fp | mean_fp_area_frac | images_with_missed_polyp | mean_boundary_f1 | n |
|---|---|---|---|---|---|---|
| cvc_external | deeplabv3plus | 45 | 0.0014 | 55 | 0.7279 | 612 |
| cvc_external | segformer | 32 | 0.0008 | 39 | 0.7837 | 612 |
| cvc_external | unet | 32 | 0.0021 | 57 | 0.7614 | 612 |
| kvasir_test | deeplabv3plus | 8 | 0.0017 | 18 | 0.7897 | 100 |
| kvasir_test | segformer | 5 | 0.0013 | 17 | 0.7998 | 100 |
| kvasir_test | unet | 5 | 0.0017 | 17 | 0.8208 | 100 |


## Uncertainty method usefulness for region selection

| model | method | pixel_auroc | pixel_auprc | pixel_spearman | aurc |
|---|---|---|---|---|---|
| deeplabv3plus | mc_dropout | 0.8688 | 0.2688 | 0.2151 | 0.1476 |
| deeplabv3plus | tta | 0.8963 | 0.2502 | 0.2275 | 0.1169 |
| segformer | mc_dropout | 0.8154 | 0.2514 | 0.1944 | 0.1018 |
| segformer | tta | 0.8885 | 0.3014 | 0.2491 | 0.0691 |
| unet | mc_dropout | 0.7463 | 0.1691 | 0.1440 | 0.0849 |
| unet | tta | 0.8606 | 0.2923 | 0.2069 | 0.0851 |
