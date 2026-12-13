# Failure patterns (auto-generated)

Poor image = Dice < 0.6; 'one model better' = beats every other model by >= 0.1 Dice.


## kvasir_test (n=100)
- images where ALL models are poor: **3**
  - small polyps: 1, irregular: 3, low-contrast: 0
- images where one model is clearly better: unet 3, deeplabv3plus 1, segformer 1

| model         |   boundary_error |   false_positive |   missed |   ok |   partial_miss |
|:--------------|-----------------:|-----------------:|---------:|-----:|---------------:|
| deeplabv3plus |                7 |                8 |        1 |   68 |             16 |
| segformer     |                4 |                5 |        0 |   74 |             17 |
| unet          |                3 |                5 |        0 |   75 |             17 |

## cvc_external (n=612)
- images where ALL models are poor: **34**
  - small polyps: 10, irregular: 17, low-contrast: 22
- images where one model is clearly better: segformer 42, unet 16, deeplabv3plus 8

| model         |   boundary_error |   false_positive |   missed |   ok |   partial_miss |
|:--------------|-----------------:|-----------------:|---------:|-----:|---------------:|
| deeplabv3plus |               88 |               40 |       27 |  432 |             25 |
| segformer     |               66 |               31 |        7 |  480 |             28 |
| unet          |               57 |               30 |       27 |  470 |             28 |
