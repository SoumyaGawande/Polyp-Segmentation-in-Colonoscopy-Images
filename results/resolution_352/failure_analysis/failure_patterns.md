# Failure patterns (auto-generated)

Poor image = Dice < 0.6; 'one model better' = beats every other model by >= 0.1 Dice.


## kvasir_test (n=100)
- images where ALL models are poor: **4**
  - small polyps: 2, irregular: 2, low-contrast: 0
- images where one model is clearly better: segformer 2

| model         |   boundary_error |   false_positive |   ok |   partial_miss |
|:--------------|-----------------:|-----------------:|-----:|---------------:|
| deeplabv3plus |                7 |                4 |   72 |             17 |
| segformer     |                9 |                6 |   67 |             18 |
| unet          |                3 |                5 |   74 |             18 |

## cvc_external (n=612)
- images where ALL models are poor: **29**
  - small polyps: 10, irregular: 14, low-contrast: 15
- images where one model is clearly better: segformer 41, unet 17, deeplabv3plus 16

| model         |   boundary_error |   false_positive |   missed |   ok |   partial_miss |
|:--------------|-----------------:|-----------------:|---------:|-----:|---------------:|
| deeplabv3plus |               60 |               14 |       29 |  479 |             30 |
| segformer     |               83 |               33 |        5 |  465 |             26 |
| unet          |               63 |               35 |       20 |  468 |             26 |
