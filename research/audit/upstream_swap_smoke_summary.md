# Upstream swap of inputs 53 and 72 on channel 229: smoke

Discovery pairs: 21 from 1 images (validation untouched).
Checks: identity swap max change 0.00e+00; gate vs logged pre 2.25e-06; offsets vs real head 1.91e-06; features.0 reconstruction 3.81e-06.

Matched controls (projection-weight magnitude and mean window-difference magnitude):

- input 53 vs control 74: |w| 0.059 vs 0.032; window diff 0.696 vs 0.584
- input 72 vs control 40: |w| 0.052 vs 0.033; window diff 0.463 vs 0.555

## Effects (mean per image, 95% image-cluster bootstrap)

### into_inactive

| config | effects | images | d gate | d dw | d dh | gate crossed |
|---|---|---|---|---|---|---|
| 53 | 21 | 1 | +0.338 [+0.338, +0.338] | -1.086 [-1.086, -1.086] | -1.292 [-1.292, -1.292] | 0.29 |
| 72 | 21 | 1 | +0.062 [+0.062, +0.062] | -0.185 [-0.185, -0.185] | -0.205 [-0.205, -0.205] | 0.19 |
| 53+72 | 21 | 1 | +0.405 [+0.405, +0.405] | -1.331 [-1.331, -1.331] | -1.511 [-1.511, -1.511] | 0.29 |
| ctrl_74 | 21 | 1 | +0.065 [+0.065, +0.065] | -0.148 [-0.148, -0.148] | -0.441 [-0.441, -0.441] | 0.24 |
| ctrl_40 | 21 | 1 | -0.017 [-0.017, -0.017] | +0.092 [+0.092, +0.092] | +0.153 [+0.153, +0.153] | 0.05 |
| ctrl_74+40 | 21 | 1 | +0.049 [+0.049, +0.049] | -0.100 [-0.100, -0.100] | -0.359 [-0.359, -0.359] | 0.10 |

### into_active

| config | effects | images | d gate | d dw | d dh | gate crossed |
|---|---|---|---|---|---|---|
| 53 | 21 | 1 | -0.392 [-0.392, -0.392] | +1.291 [+1.291, +1.291] | +1.407 [+1.407, +1.407] | 0.29 |
| 72 | 21 | 1 | -0.110 [-0.110, -0.110] | +0.558 [+0.558, +0.558] | +0.636 [+0.636, +0.636] | 0.10 |
| 53+72 | 21 | 1 | -0.498 [-0.498, -0.498] | +1.904 [+1.904, +1.904] | +2.093 [+2.093, +2.093] | 0.43 |
| ctrl_74 | 21 | 1 | -0.110 [-0.110, -0.110] | +0.227 [+0.227, +0.227] | +0.824 [+0.824, +0.824] | 0.14 |
| ctrl_40 | 21 | 1 | -0.010 [-0.010, -0.010] | +0.120 [+0.120, +0.120] | +0.183 [+0.183, +0.183] | 0.10 |
| ctrl_74+40 | 21 | 1 | -0.118 [-0.118, -0.118] | +0.408 [+0.408, +0.408] | +1.055 [+1.055, +1.055] | 0.19 |

## Target minus control (paired)

- into_inactive:53_minus_ctrl: +0.273 [+0.273, +0.273] over 1 images, 21 pairs
- into_inactive:72_minus_ctrl: +0.080 [+0.080, +0.080] over 1 images, 21 pairs
- into_active:53_minus_ctrl: -0.282 [-0.282, -0.282] over 1 images, 21 pairs
- into_active:72_minus_ctrl: -0.100 [-0.100, -0.100] over 1 images, 21 pairs

Read: the expected sign is positive for into_inactive and negative for into_active. If the target effect is not larger than its matched control, the input is not specifically responsible.
