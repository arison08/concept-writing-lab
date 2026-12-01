# Frequency-tagging analysis: `research/audit/phase_runs/two_grating_phase_grid__discovery__unseen_v2`

Phase set `unseen`; execution cuda. Units excluded: {'clipped': 0, 'incomplete': 0}. Shard checks: pass (affine additivity input 1.8e-07, stem_bn 1.5e-05; hooks left 0). Prediction files re-hashed: all match.

I = R(A+B) − R(A) − R(B) + R(0). The engine prediction is the sealed `tap:b12` joint prediction, turned into an interaction with the measured isolated arms. Transmission = the measured interaction just before the activation times the activation's slope at the control.

## Frozen predictions

| id | prediction | observed | prediction held |
|---|---|---|---|
| P0 | every engine check passes; no unit excluded; shards cover exactly the frozen images | checks True, excluded {'clipped': 0, 'incomplete': 0}, units {'ori | 0.06': 184, 'ori | 0.12': 184, 'sf | 0.06': 184, 'sf | 0.12': 184} | yes |
| P1 | g229_post :: mixed (±1, ±1): second order: engine explained share has 95% lower bound > 0 and point estimate < 0.8 | -0.051062168989538304 [-0.0894160235196068, -0.020620750147489524] | no |
| P2 | f229_center :: mixed (±1, ±1): second order: transmission explains >= 0.8 and transmission - engine has 95% lower bound > 0 | transmission 0.9956230486745707, minus engine 0.99647772126689 [0.9932265433428595, 1.0002042671503784] | yes |
| P3 | z229_center :: mixed (±1, ±1): second order: engine RMS <= 1e-3 x measured RMS | engine 5.846238703756358e-09 vs measured 0.004487135356474307 | yes |
| P4 | z229_center and f229_center :: mixed (±1, ±1): second order: measured RMS ratio (0.06 / 0.12) within [0.15, 0.40] for each pair | {'ori z229_center': np.float64(0.6315985474173693), 'ori f229_center': np.float64(0.6284336194072312), 'sf z229_center': np.float64(0.679902339752717), 'sf f229_center': np.float64(0.6750368265538091)} | no |

## ori | 0.06: A: 5 settings from 13.5° every 72.0°; B: 5 settings from 13.5° every 72.0°; Cartesian

184 units in 46 images.

| family | support |
|---|---|
| mean | resolved; nearest alias order 5 |
| A first harmonic | resolved; nearest alias order 4 |
| B first harmonic | resolved; nearest alias order 4 |
| A second harmonic | resolved; nearest alias order 3 (adjacent) |
| B second harmonic | resolved; nearest alias order 3 (adjacent) |
| mixed (±1, ±1): second order | resolved; nearest alias order 5 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) |
| mixed (±1, ±2): third order | resolved; nearest alias order 4 (adjacent) |

## ori | 0.12: A: 5 settings from 13.5° every 72.0°; B: 5 settings from 13.5° every 72.0°; Cartesian

184 units in 46 images.

| family | support |
|---|---|
| mean | resolved; nearest alias order 5 |
| A first harmonic | resolved; nearest alias order 4 |
| B first harmonic | resolved; nearest alias order 4 |
| A second harmonic | resolved; nearest alias order 3 (adjacent) |
| B second harmonic | resolved; nearest alias order 3 (adjacent) |
| mixed (±1, ±1): second order | resolved; nearest alias order 5 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) |
| mixed (±1, ±2): third order | resolved; nearest alias order 4 (adjacent) |

## sf | 0.06: A: 5 settings from 13.5° every 72.0°; B: 5 settings from 27.0° every 72.0°; Cartesian

184 units in 46 images.

| family | support |
|---|---|
| mean | resolved; nearest alias order 5 |
| A first harmonic | resolved; nearest alias order 4 |
| B first harmonic | resolved; nearest alias order 4 |
| A second harmonic | resolved; nearest alias order 3 (adjacent) |
| B second harmonic | resolved; nearest alias order 3 (adjacent) |
| mixed (±1, ±1): second order | resolved; nearest alias order 5 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) |
| mixed (±1, ±2): third order | resolved; nearest alias order 4 (adjacent) |

## sf | 0.12: A: 5 settings from 13.5° every 72.0°; B: 5 settings from 27.0° every 72.0°; Cartesian

184 units in 46 images.

| family | support |
|---|---|
| mean | resolved; nearest alias order 5 |
| A first harmonic | resolved; nearest alias order 4 |
| B first harmonic | resolved; nearest alias order 4 |
| A second harmonic | resolved; nearest alias order 3 (adjacent) |
| B second harmonic | resolved; nearest alias order 3 (adjacent) |
| mixed (±1, ±1): second order | resolved; nearest alias order 5 |
| mixed (±2, ∓1), (±2, ±1): third order | resolved; nearest alias order 4 (adjacent) |
| mixed (±1, ±2): third order | resolved; nearest alias order 4 (adjacent) |

## Pooled over pairs and contrasts

| readout :: family | images | RMS measured | RMS engine | explained: engine | power-only | transmission |
|---|---:|---:|---:|---|---|---|
| z229_center :: mean | 46 | 0.0250 | 3.2371e-08 | 3.043e-08 [-0.000, 0.000] | -9.204e-09 [-0.000, 0.000] | – |
| z229_center :: A first harmonic | 46 | 0.0087 | 1.4189e-08 | -1.134e-07 [-0.000, 0.000] | -0.259 [-0.535, -0.043] | – |
| z229_center :: B first harmonic | 46 | 0.0052 | 1.3689e-08 | -1.036e-07 [-0.000, 0.000] | -3.066 [-4.380, -2.057] | – |
| z229_center :: A second harmonic | 46 | 0.0036 | 1.4325e-08 | -5.861e-07 [-0.000, -0.000] | 0.455 [0.368, 0.530] | – |
| z229_center :: B second harmonic | 46 | 0.0027 | 1.3703e-08 | -1.515e-07 [-0.000, 0.000] | -1.001 [-1.323, -0.712] | – |
| z229_center :: mixed (±1, ±1): second order | 46 | 0.0045 | 5.8462e-09 | -1.035e-07 [-0.000, 0.000] | 1.738e-04 [-0.000, 0.001] | – |
| z229_center :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0018 | 5.4951e-09 | -8.959e-08 [-0.000, 0.000] | -7.066e-08 [-0.000, 0.000] | – |
| z229_center :: mixed (±1, ±2): third order | 46 | 0.0020 | 5.3818e-09 | 5.198e-08 [-0.000, 0.000] | -2.352e-08 [-0.000, 0.000] | – |
| f229_center :: mean | 46 | 0.0111 | 0.0008 | -0.021 [-0.049, 0.007] | 9.967e-09 [-0.000, 0.000] | 0.998 [0.998, 0.999] |
| f229_center :: A first harmonic | 46 | 0.0037 | 0.0003 | -0.014 [-0.033, 0.005] | -0.212 [-0.441, -0.025] | 0.997 [0.995, 0.998] |
| f229_center :: B first harmonic | 46 | 0.0022 | 0.0002 | -0.038 [-0.060, -0.018] | -3.160 [-4.512, -2.084] | 0.994 [0.992, 0.996] |
| f229_center :: A second harmonic | 46 | 0.0016 | 7.7051e-05 | -0.013 [-0.031, 0.005] | 0.473 [0.389, 0.545] | 0.998 [0.997, 0.998] |
| f229_center :: B second harmonic | 46 | 0.0012 | 7.1906e-05 | -0.027 [-0.047, -0.008] | -0.990 [-1.289, -0.713] | 0.995 [0.994, 0.997] |
| f229_center :: mixed (±1, ±1): second order | 46 | 0.0019 | 6.7359e-05 | -8.547e-04 [-0.004, 0.002] | 1.743e-04 [-0.000, 0.001] | 0.996 [0.994, 0.997] |
| f229_center :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0008 | 1.8975e-05 | 0.001 [-0.001, 0.004] | -7.786e-08 [-0.000, 0.000] | 0.993 [0.989, 0.997] |
| f229_center :: mixed (±1, ±2): third order | 46 | 0.0009 | 2.6395e-05 | -0.002 [-0.005, 0.002] | -2.179e-08 [-0.000, 0.000] | 0.996 [0.995, 0.997] |
| f229_mean3 :: mean | 46 | 0.0065 | 0.0005 | -0.042 [-0.073, -0.010] | -2.043e-08 [-0.000, 0.000] | – |
| f229_mean3 :: A first harmonic | 46 | 0.0020 | 0.0001 | -0.020 [-0.035, -0.006] | -0.383 [-0.637, -0.165] | – |
| f229_mean3 :: B first harmonic | 46 | 0.0013 | 7.3657e-05 | -0.027 [-0.038, -0.016] | -2.886 [-4.009, -2.077] | – |
| f229_mean3 :: A second harmonic | 46 | 0.0009 | 4.0181e-05 | -0.010 [-0.024, 0.005] | 0.471 [0.395, 0.545] | – |
| f229_mean3 :: B second harmonic | 46 | 0.0007 | 3.3854e-05 | -0.026 [-0.035, -0.015] | -1.149 [-1.519, -0.811] | – |
| f229_mean3 :: mixed (±1, ±1): second order | 46 | 0.0011 | 2.7251e-05 | -0.002 [-0.004, 0.000] | -2.417e-04 [-0.001, 0.001] | – |
| f229_mean3 :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0005 | 8.6873e-06 | 8.678e-04 [-0.001, 0.003] | 1.992e-08 [-0.000, 0.000] | – |
| f229_mean3 :: mixed (±1, ±2): third order | 46 | 0.0005 | 1.2856e-05 | -0.002 [-0.005, 0.001] | 3.127e-08 [-0.000, 0.000] | – |
| g229_pre :: mean | 46 | 0.1980 | 0.0128 | -0.032 [-0.065, 0.001] | -9.689e-09 [-0.000, 0.000] | – |
| g229_pre :: A first harmonic | 46 | 0.0640 | 0.0039 | -0.017 [-0.035, -0.000] | -0.310 [-0.511, -0.135] | – |
| g229_pre :: B first harmonic | 46 | 0.0407 | 0.0026 | -0.028 [-0.045, -0.011] | -2.995 [-4.085, -2.172] | – |
| g229_pre :: A second harmonic | 46 | 0.0277 | 0.0013 | -0.005 [-0.021, 0.011] | 0.473 [0.400, 0.542] | – |
| g229_pre :: B second harmonic | 46 | 0.0215 | 0.0011 | -0.023 [-0.034, -0.010] | -1.148 [-1.454, -0.845] | – |
| g229_pre :: mixed (±1, ±1): second order | 46 | 0.0333 | 0.0010 | -0.005 [-0.008, -0.002] | -5.027e-04 [-0.001, 0.000] | – |
| g229_pre :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0149 | 0.0003 | 8.952e-04 [-0.001, 0.003] | -5.546e-08 [-0.000, 0.000] | – |
| g229_pre :: mixed (±1, ±2): third order | 46 | 0.0161 | 0.0004 | -0.003 [-0.006, 0.000] | 1.879e-08 [-0.000, 0.000] | – |
| g229_post :: mean | 46 | 0.1169 | 0.0759 | -0.014 [-0.305, 0.198] | -5.522e-09 [-0.000, 0.000] | 0.693 [0.457, 0.851] |
| g229_post :: A first harmonic | 46 | 0.0371 | 0.0239 | 0.081 [-0.128, 0.237] | -0.003 [-0.438, 0.344] | 0.639 [0.475, 0.776] |
| g229_post :: B first harmonic | 46 | 0.0221 | 0.0158 | -0.054 [-0.338, 0.201] | -2.542 [-4.151, -1.547] | 0.425 [-0.049, 0.722] |
| g229_post :: A second harmonic | 46 | 0.0191 | 0.0113 | 0.172 [-0.005, 0.305] | 0.641 [0.517, 0.755] | 0.729 [0.603, 0.838] |
| g229_post :: B second harmonic | 46 | 0.0117 | 0.0071 | -0.062 [-0.181, 0.055] | -0.852 [-1.382, -0.405] | 0.546 [0.284, 0.728] |
| g229_post :: mixed (±1, ±1): second order | 46 | 0.0178 | 0.0053 | -0.051 [-0.089, -0.021] | -2.812e-05 [-0.001, 0.001] | 0.678 [0.524, 0.789] |
| g229_post :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0081 | 0.0027 | -0.097 [-0.157, -0.049] | -6.911e-08 [-0.000, 0.000] | 0.655 [0.473, 0.785] |
| g229_post :: mixed (±1, ±2): third order | 46 | 0.0093 | 0.0037 | -0.103 [-0.161, -0.045] | 9.991e-09 [-0.000, 0.000] | 0.658 [0.528, 0.772] |
| route229_dw :: mean | 46 | 0.1362 | 0.0884 | -0.014 [-0.313, 0.189] | -2.792e-08 [-0.000, 0.000] | – |
| route229_dw :: A first harmonic | 46 | 0.0432 | 0.0278 | 0.081 [-0.131, 0.231] | -0.003 [-0.437, 0.333] | – |
| route229_dw :: B first harmonic | 46 | 0.0257 | 0.0184 | -0.054 [-0.337, 0.197] | -2.542 [-4.141, -1.532] | – |
| route229_dw :: A second harmonic | 46 | 0.0222 | 0.0132 | 0.172 [0.003, 0.310] | 0.641 [0.517, 0.753] | – |
| route229_dw :: B second harmonic | 46 | 0.0136 | 0.0083 | -0.062 [-0.184, 0.059] | -0.852 [-1.371, -0.410] | – |
| route229_dw :: mixed (±1, ±1): second order | 46 | 0.0207 | 0.0062 | -0.051 [-0.089, -0.021] | -2.812e-05 [-0.001, 0.001] | – |
| route229_dw :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0094 | 0.0031 | -0.097 [-0.161, -0.050] | -7.898e-08 [-0.000, 0.000] | – |
| route229_dw :: mixed (±1, ±2): third order | 46 | 0.0108 | 0.0044 | -0.103 [-0.164, -0.045] | 1.300e-08 [-0.000, 0.000] | – |
| x53 :: mean | 46 | 0.0780 | 3.5175e-08 | -2.221e-08 [-0.000, 0.000] | -1.762e-08 [-0.000, 0.000] | – |
| x53 :: A first harmonic | 46 | 0.0236 | 1.4346e-08 | 6.110e-08 [-0.000, 0.000] | -0.411 [-0.698, -0.147] | – |
| x53 :: B first harmonic | 46 | 0.0144 | 1.3715e-08 | 7.414e-08 [-0.000, 0.000] | -3.314 [-4.272, -2.563] | – |
| x53 :: A second harmonic | 46 | 0.0103 | 1.3806e-08 | -7.104e-08 [-0.000, 0.000] | 0.445 [0.369, 0.512] | – |
| x53 :: B second harmonic | 46 | 0.0082 | 1.4518e-08 | 1.687e-08 [-0.000, 0.000] | -0.886 [-1.186, -0.624] | – |
| x53 :: mixed (±1, ±1): second order | 46 | 0.0127 | 6.3954e-09 | 1.542e-08 [-0.000, 0.000] | -8.135e-04 [-0.002, 0.000] | – |
| x53 :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0062 | 6.3588e-09 | -4.327e-08 [-0.000, 0.000] | -5.540e-08 [-0.000, -0.000] | – |
| x53 :: mixed (±1, ±2): third order | 46 | 0.0059 | 6.3798e-09 | -3.396e-09 [-0.000, 0.000] | 2.142e-08 [-0.000, 0.000] | – |
| x72 :: mean | 46 | 0.0958 | 3.6354e-08 | -1.078e-08 [-0.000, 0.000] | -1.630e-08 [-0.000, 0.000] | – |
| x72 :: A first harmonic | 46 | 0.0223 | 1.6422e-08 | -6.693e-08 [-0.000, 0.000] | -0.257 [-0.486, -0.080] | – |
| x72 :: B first harmonic | 46 | 0.0139 | 1.6094e-08 | -1.544e-08 [-0.000, 0.000] | -2.778 [-4.021, -1.977] | – |
| x72 :: A second harmonic | 46 | 0.0108 | 1.6934e-08 | -1.432e-07 [-0.000, 0.000] | 0.470 [0.380, 0.553] | – |
| x72 :: B second harmonic | 46 | 0.0069 | 1.6041e-08 | 2.546e-08 [-0.000, 0.000] | -1.152 [-1.568, -0.803] | – |
| x72 :: mixed (±1, ±1): second order | 46 | 0.0117 | 6.8058e-09 | -2.120e-08 [-0.000, 0.000] | -1.218e-04 [-0.001, 0.001] | – |
| x72 :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0056 | 6.9426e-09 | 8.320e-08 [-0.000, 0.000] | 3.645e-08 [-0.000, 0.000] | – |
| x72 :: mixed (±1, ±2): third order | 46 | 0.0052 | 7.0576e-09 | 1.191e-07 [0.000, 0.000] | 1.648e-08 [-0.000, 0.000] | – |
| L0t5:dw :: mean | 46 | 0.5378 | 0.3199 | -0.032 [-0.345, 0.175] | -7.151e-08 [-0.000, -0.000] | – |
| L0t5:dw :: A first harmonic | 46 | 0.1584 | 0.0810 | 0.045 [-0.058, 0.135] | -0.145 [-0.364, 0.051] | – |
| L0t5:dw :: B first harmonic | 46 | 0.1026 | 0.0576 | -0.038 [-0.170, 0.075] | -2.190 [-3.080, -1.586] | – |
| L0t5:dw :: A second harmonic | 46 | 0.0691 | 0.0368 | -0.035 [-0.215, 0.097] | 0.457 [0.361, 0.539] | – |
| L0t5:dw :: B second harmonic | 46 | 0.0563 | 0.0267 | 0.060 [-0.031, 0.128] | -0.847 [-1.231, -0.515] | – |
| L0t5:dw :: mixed (±1, ±1): second order | 46 | 0.0794 | 0.0205 | -0.025 [-0.090, 0.023] | -1.235e-05 [-0.001, 0.001] | – |
| L0t5:dw :: mixed (±2, ∓1), (±2, ±1): third order | 46 | 0.0372 | 0.0084 | -0.014 [-0.029, 0.000] | 5.815e-08 [-0.000, 0.000] | – |
| L0t5:dw :: mixed (±1, ±2): third order | 46 | 0.0386 | 0.0102 | -0.055 [-0.083, -0.032] | 5.343e-08 [0.000, 0.000] | – |

## Mixed (±1, ±1) RMS before and after each activation

| group | activation | measured pre → post | engine pre → post |
|---|---|---|---|
| ori | 0.06 | Hardswish (projection filter 229) | 0.0028 → 0.0012 | 6.0341e-09 → 5.0667e-05 |
| ori | 0.06 | ReLU6 (regression gate 229) | 0.0222 → 0.0112 | 0.0008 → 0.0034 |
| ori | 0.12 | Hardswish (projection filter 229) | 0.0045 → 0.0019 | 5.5031e-09 → 8.7640e-05 |
| ori | 0.12 | ReLU6 (regression gate 229) | 0.0350 → 0.0171 | 0.0013 → 0.0066 |
| sf | 0.06 | Hardswish (projection filter 229) | 0.0041 → 0.0018 | 5.9738e-09 → 4.8301e-05 |
| sf | 0.06 | ReLU6 (regression gate 229) | 0.0302 → 0.0172 | 0.0007 → 0.0035 |
| sf | 0.12 | Hardswish (projection filter 229) | 0.0060 → 0.0026 | 5.8595e-09 → 7.4618e-05 |
| sf | 0.12 | ReLU6 (regression gate 229) | 0.0425 → 0.0235 | 0.0010 → 0.0067 |

## Amplitude scaling of mixed families (lower contrast / higher)

| pair | readout | family | measured [95%] | engine | 2nd-order | 3rd-order |
|---|---|---|---|---:|---:|---:|
| ori | z229_center | mixed (±1, ±1): second order | 0.632 [0.592, 0.677] | 1.096 | 0.250 | 0.125 |
| ori | z229_center | mixed (±2, ∓1), (±2, ±1): third order | 0.566 [0.524, 0.607] | 0.952 | 0.250 | 0.125 |
| ori | z229_center | mixed (±1, ±2): third order | 0.614 [0.561, 0.671] | 1.045 | 0.250 | 0.125 |
| ori | f229_center | mixed (±1, ±1): second order | 0.628 [0.589, 0.674] | 0.578 | 0.250 | 0.125 |
| ori | f229_center | mixed (±2, ∓1), (±2, ±1): third order | 0.565 [0.527, 0.606] | 0.491 | 0.250 | 0.125 |
| ori | f229_center | mixed (±1, ±2): third order | 0.604 [0.560, 0.652] | 0.490 | 0.250 | 0.125 |
| ori | f229_mean3 | mixed (±1, ±1): second order | 0.633 [0.593, 0.678] | 0.602 | 0.250 | 0.125 |
| ori | f229_mean3 | mixed (±2, ∓1), (±2, ±1): third order | 0.553 [0.516, 0.593] | 0.509 | 0.250 | 0.125 |
| ori | f229_mean3 | mixed (±1, ±2): third order | 0.576 [0.533, 0.630] | 0.517 | 0.250 | 0.125 |
| ori | g229_pre | mixed (±1, ±1): second order | 0.633 [0.592, 0.677] | 0.649 | 0.250 | 0.125 |
| ori | g229_pre | mixed (±2, ∓1), (±2, ±1): third order | 0.580 [0.541, 0.618] | 0.488 | 0.250 | 0.125 |
| ori | g229_pre | mixed (±1, ±2): third order | 0.591 [0.549, 0.640] | 0.511 | 0.250 | 0.125 |
| ori | g229_post | mixed (±1, ±1): second order | 0.656 [0.575, 0.757] | 0.515 | 0.250 | 0.125 |
| ori | g229_post | mixed (±2, ∓1), (±2, ±1): third order | 0.598 [0.530, 0.689] | 0.547 | 0.250 | 0.125 |
| ori | g229_post | mixed (±1, ±2): third order | 0.631 [0.533, 0.767] | 0.483 | 0.250 | 0.125 |
| ori | route229_dw | mixed (±1, ±1): second order | 0.656 [0.575, 0.760] | 0.515 | 0.250 | 0.125 |
| ori | route229_dw | mixed (±2, ∓1), (±2, ±1): third order | 0.598 [0.529, 0.691] | 0.547 | 0.250 | 0.125 |
| ori | route229_dw | mixed (±1, ±2): third order | 0.631 [0.537, 0.764] | 0.483 | 0.250 | 0.125 |
| ori | x53 | mixed (±1, ±1): second order | 0.646 [0.616, 0.677] | 1.082 | 0.250 | 0.125 |
| ori | x53 | mixed (±2, ∓1), (±2, ±1): third order | 0.571 [0.526, 0.617] | 1.010 | 0.250 | 0.125 |
| ori | x53 | mixed (±1, ±2): third order | 0.619 [0.573, 0.670] | 1.040 | 0.250 | 0.125 |
| ori | x72 | mixed (±1, ±1): second order | 0.603 [0.558, 0.653] | 0.908 | 0.250 | 0.125 |
| ori | x72 | mixed (±2, ∓1), (±2, ±1): third order | 0.579 [0.519, 0.637] | 1.037 | 0.250 | 0.125 |
| ori | x72 | mixed (±1, ±2): third order | 0.653 [0.601, 0.709] | 1.071 | 0.250 | 0.125 |
| ori | L0t5:dw | mixed (±1, ±1): second order | 0.606 [0.549, 0.663] | 0.537 | 0.250 | 0.125 |
| ori | L0t5:dw | mixed (±2, ∓1), (±2, ±1): third order | 0.599 [0.550, 0.657] | 0.639 | 0.250 | 0.125 |
| ori | L0t5:dw | mixed (±1, ±2): third order | 0.609 [0.556, 0.673] | 0.636 | 0.250 | 0.125 |
| sf | z229_center | mixed (±1, ±1): second order | 0.680 [0.619, 0.743] | 1.020 | 0.250 | 0.125 |
| sf | z229_center | mixed (±2, ∓1), (±2, ±1): third order | 0.481 [0.440, 0.529] | 0.956 | 0.250 | 0.125 |
| sf | z229_center | mixed (±1, ±2): third order | 0.724 [0.676, 0.773] | 0.983 | 0.250 | 0.125 |
| sf | f229_center | mixed (±1, ±1): second order | 0.675 [0.626, 0.728] | 0.647 | 0.250 | 0.125 |
| sf | f229_center | mixed (±2, ∓1), (±2, ±1): third order | 0.477 [0.438, 0.523] | 0.583 | 0.250 | 0.125 |
| sf | f229_center | mixed (±1, ±2): third order | 0.717 [0.673, 0.768] | 0.561 | 0.250 | 0.125 |
| sf | f229_mean3 | mixed (±1, ±1): second order | 0.692 [0.647, 0.749] | 0.716 | 0.250 | 0.125 |
| sf | f229_mean3 | mixed (±2, ∓1), (±2, ±1): third order | 0.494 [0.453, 0.542] | 0.623 | 0.250 | 0.125 |
| sf | f229_mean3 | mixed (±1, ±2): third order | 0.700 [0.660, 0.741] | 0.529 | 0.250 | 0.125 |
| sf | g229_pre | mixed (±1, ±1): second order | 0.710 [0.658, 0.769] | 0.726 | 0.250 | 0.125 |
| sf | g229_pre | mixed (±2, ∓1), (±2, ±1): third order | 0.496 [0.453, 0.544] | 0.624 | 0.250 | 0.125 |
| sf | g229_pre | mixed (±1, ±2): third order | 0.697 [0.661, 0.736] | 0.531 | 0.250 | 0.125 |
| sf | g229_post | mixed (±1, ±1): second order | 0.732 [0.651, 0.852] | 0.517 | 0.250 | 0.125 |
| sf | g229_post | mixed (±2, ∓1), (±2, ±1): third order | 0.483 [0.409, 0.578] | 0.499 | 0.250 | 0.125 |
| sf | g229_post | mixed (±1, ±2): third order | 0.696 [0.603, 0.791] | 0.443 | 0.250 | 0.125 |
| sf | route229_dw | mixed (±1, ±1): second order | 0.732 [0.653, 0.849] | 0.517 | 0.250 | 0.125 |
| sf | route229_dw | mixed (±2, ∓1), (±2, ±1): third order | 0.483 [0.407, 0.583] | 0.499 | 0.250 | 0.125 |
| sf | route229_dw | mixed (±1, ±2): third order | 0.696 [0.605, 0.793] | 0.443 | 0.250 | 0.125 |
| sf | x53 | mixed (±1, ±1): second order | 0.706 [0.651, 0.766] | 0.905 | 0.250 | 0.125 |
| sf | x53 | mixed (±2, ∓1), (±2, ±1): third order | 0.450 [0.408, 0.503] | 0.980 | 0.250 | 0.125 |
| sf | x53 | mixed (±1, ±2): third order | 0.735 [0.689, 0.783] | 1.053 | 0.250 | 0.125 |
| sf | x72 | mixed (±1, ±1): second order | 0.675 [0.638, 0.711] | 1.127 | 0.250 | 0.125 |
| sf | x72 | mixed (±2, ∓1), (±2, ±1): third order | 0.514 [0.464, 0.565] | 0.947 | 0.250 | 0.125 |
| sf | x72 | mixed (±1, ±2): third order | 0.696 [0.652, 0.742] | 0.981 | 0.250 | 0.125 |
| sf | L0t5:dw | mixed (±1, ±1): second order | 0.735 [0.679, 0.796] | 0.651 | 0.250 | 0.125 |
| sf | L0t5:dw | mixed (±2, ∓1), (±2, ±1): third order | 0.518 [0.454, 0.594] | 0.667 | 0.250 | 0.125 |
| sf | L0t5:dw | mixed (±1, ±2): third order | 0.704 [0.644, 0.765] | 0.612 | 0.250 | 0.125 |
