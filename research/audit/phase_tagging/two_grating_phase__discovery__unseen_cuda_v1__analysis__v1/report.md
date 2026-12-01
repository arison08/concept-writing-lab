# Frequency-tagging analysis: `research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v1`

Phase set `unseen`; execution cuda. Units excluded: {'clipped': 0, 'incomplete': 0}. Shard checks: pass (affine additivity input 1.8e-07, stem_bn 1.5e-05; hooks left 0). Prediction files re-hashed: all match.

I = R(A+B) − R(A) − R(B) + R(0). The engine prediction is the sealed `tap:b12` joint prediction, turned into an interaction with the measured isolated arms. Transmission = the measured interaction just before the activation times the activation's slope at the control.

## ori | 0.12: A: 2 settings from 0.0° every 180.0°; B: 4 settings from 45.0° every 90.0°; Cartesian

368 units in 46 images.

| family | support |
|---|---|
| mean | resolved; nearest alias order 2 |
| A first harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 3 |
| B first harmonic | resolved; nearest alias order 3 |
| A second harmonic | confounded with order-0 harmonics (same or lower order) |
| B second harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±1, ±1): second order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±2, ∓1), (±2, ±1): third order | confounded with order-1 harmonics (same or lower order) |
| mixed (±1, ±2): third order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 5 |

## sf | 0.12: A: 2 settings from 0.0° every 180.0°; B: 4 settings from 45.0° every 90.0°; Cartesian

368 units in 46 images.

| family | support |
|---|---|
| mean | resolved; nearest alias order 2 |
| A first harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 3 |
| B first harmonic | resolved; nearest alias order 3 |
| A second harmonic | confounded with order-0 harmonics (same or lower order) |
| B second harmonic | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±1, ±1): second order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 4 |
| mixed (±2, ∓1), (±2, ±1): third order | confounded with order-1 harmonics (same or lower order) |
| mixed (±1, ±2): third order | merged sign pairs: only their sum (cosine part) is visible; nearest alias order 5 |

## Pooled over pairs and contrasts

| readout :: family | images | RMS measured | RMS engine | explained: engine | power-only | transmission |
|---|---:|---:|---:|---|---|---|
| z229_center :: mean | 46 | 0.0329 | 3.4867e-08 | 2.673e-07 [0.000, 0.000] | 2.808e-08 [0.000, 0.000] | – |
| z229_center :: A first harmonic | 46 | 0.0151 | 2.1246e-08 | -8.958e-08 [-0.000, 0.000] | 0.169 [-0.057, 0.349] | – |
| z229_center :: B first harmonic | 46 | 0.0071 | 1.6591e-08 | 6.186e-08 [-0.000, 0.000] | -1.456 [-1.992, -1.062] | – |
| z229_center :: B second harmonic | 46 | 0.0047 | 1.8986e-08 | 1.991e-07 [-0.000, 0.000] | -0.512 [-0.740, -0.304] | – |
| z229_center :: mixed (±1, ±1): second order | 46 | 0.0075 | 9.7556e-09 | 2.254e-07 [0.000, 0.000] | -2.309e-04 [-0.001, 0.000] | – |
| z229_center :: mixed (±1, ±2): third order | 46 | 0.0039 | 9.9596e-09 | -4.440e-07 [-0.000, -0.000] | 5.708e-08 [-0.000, 0.000] | – |
| f229_center :: mean | 46 | 0.0144 | 0.0010 | -3.350e-04 [-0.024, 0.021] | 8.960e-09 [-0.000, 0.000] | 0.998 [0.998, 0.999] |
| f229_center :: A first harmonic | 46 | 0.0065 | 0.0004 | -0.014 [-0.029, 0.004] | 0.203 [-0.001, 0.364] | 0.998 [0.996, 0.998] |
| f229_center :: B first harmonic | 46 | 0.0030 | 0.0002 | -0.024 [-0.040, -0.010] | -1.443 [-1.963, -1.023] | 0.995 [0.993, 0.996] |
| f229_center :: B second harmonic | 46 | 0.0020 | 0.0001 | -0.022 [-0.033, -0.011] | -0.560 [-0.812, -0.340] | 0.994 [0.992, 0.996] |
| f229_center :: mixed (±1, ±1): second order | 46 | 0.0032 | 0.0001 | 6.569e-04 [-0.003, 0.004] | -2.622e-04 [-0.001, 0.000] | 0.995 [0.993, 0.997] |
| f229_center :: mixed (±1, ±2): third order | 46 | 0.0017 | 5.2485e-05 | 0.002 [-0.004, 0.007] | -5.190e-08 [-0.000, 0.000] | 0.994 [0.992, 0.996] |
| f229_mean3 :: mean | 46 | 0.0087 | 0.0006 | -0.030 [-0.058, -0.005] | 8.536e-09 [-0.000, 0.000] | – |
| f229_mean3 :: A first harmonic | 46 | 0.0035 | 0.0002 | -0.004 [-0.014, 0.007] | 0.118 [-0.113, 0.297] | – |
| f229_mean3 :: B first harmonic | 46 | 0.0017 | 8.9644e-05 | -0.020 [-0.029, -0.010] | -1.329 [-1.744, -0.973] | – |
| f229_mean3 :: B second harmonic | 46 | 0.0012 | 5.4066e-05 | -0.018 [-0.030, -0.007] | -0.732 [-1.009, -0.454] | – |
| f229_mean3 :: mixed (±1, ±1): second order | 46 | 0.0017 | 4.0633e-05 | -8.080e-04 [-0.004, 0.002] | 5.937e-05 [-0.000, 0.001] | – |
| f229_mean3 :: mixed (±1, ±2): third order | 46 | 0.0010 | 2.3930e-05 | 0.003 [-0.003, 0.009] | -8.950e-08 [-0.000, -0.000] | – |
| g229_pre :: mean | 46 | 0.2641 | 0.0190 | -0.018 [-0.048, 0.011] | 7.312e-09 [-0.000, 0.000] | – |
| g229_pre :: A first harmonic | 46 | 0.1109 | 0.0066 | -0.003 [-0.014, 0.009] | 0.152 [-0.126, 0.340] | – |
| g229_pre :: B first harmonic | 46 | 0.0579 | 0.0033 | -0.022 [-0.036, -0.007] | -1.174 [-1.659, -0.777] | – |
| g229_pre :: B second harmonic | 46 | 0.0365 | 0.0016 | -0.015 [-0.026, -0.005] | -0.728 [-0.993, -0.484] | – |
| g229_pre :: mixed (±1, ±1): second order | 46 | 0.0542 | 0.0016 | -0.002 [-0.006, 0.003] | -3.528e-05 [-0.001, 0.001] | – |
| g229_pre :: mixed (±1, ±2): third order | 46 | 0.0319 | 0.0008 | -1.186e-04 [-0.006, 0.005] | -3.720e-08 [-0.000, 0.000] | – |
| g229_post :: mean | 46 | 0.1618 | 0.0998 | 0.141 [-0.025, 0.286] | 2.716e-08 [0.000, 0.000] | 0.699 [0.546, 0.809] |
| g229_post :: A first harmonic | 46 | 0.0651 | 0.0393 | 0.115 [-0.017, 0.246] | 0.366 [0.158, 0.532] | 0.592 [0.403, 0.725] |
| g229_post :: B first harmonic | 46 | 0.0336 | 0.0220 | -0.133 [-0.352, 0.086] | -0.830 [-1.305, -0.452] | 0.483 [0.313, 0.618] |
| g229_post :: B second harmonic | 46 | 0.0213 | 0.0130 | -0.141 [-0.291, -0.036] | -0.526 [-0.925, -0.155] | 0.463 [0.181, 0.682] |
| g229_post :: mixed (±1, ±1): second order | 46 | 0.0297 | 0.0110 | -0.126 [-0.190, -0.075] | -1.088e-04 [-0.001, 0.001] | 0.642 [0.493, 0.750] |
| g229_post :: mixed (±1, ±2): third order | 46 | 0.0178 | 0.0067 | -0.089 [-0.194, 0.021] | -2.570e-08 [-0.000, 0.000] | 0.477 [0.206, 0.669] |
| route229_dw :: mean | 46 | 0.1885 | 0.1162 | 0.141 [-0.012, 0.288] | 1.051e-08 [-0.000, 0.000] | – |
| route229_dw :: A first harmonic | 46 | 0.0758 | 0.0458 | 0.115 [-0.027, 0.247] | 0.366 [0.144, 0.535] | – |
| route229_dw :: B first harmonic | 46 | 0.0391 | 0.0256 | -0.133 [-0.350, 0.085] | -0.830 [-1.313, -0.439] | – |
| route229_dw :: B second harmonic | 46 | 0.0248 | 0.0152 | -0.141 [-0.277, -0.028] | -0.526 [-0.920, -0.147] | – |
| route229_dw :: mixed (±1, ±1): second order | 46 | 0.0345 | 0.0128 | -0.126 [-0.194, -0.073] | -1.087e-04 [-0.001, 0.001] | – |
| route229_dw :: mixed (±1, ±2): third order | 46 | 0.0207 | 0.0078 | -0.089 [-0.194, 0.012] | -1.601e-08 [-0.000, 0.000] | – |
| x53 :: mean | 46 | 0.1078 | 4.0793e-08 | -8.806e-09 [-0.000, 0.000] | -7.903e-09 [-0.000, 0.000] | – |
| x53 :: A first harmonic | 46 | 0.0395 | 2.4353e-08 | -1.194e-08 [-0.000, 0.000] | 0.054 [-0.120, 0.195] | – |
| x53 :: B first harmonic | 46 | 0.0202 | 1.7384e-08 | -1.460e-08 [-0.000, 0.000] | -1.540 [-1.872, -1.247] | – |
| x53 :: B second harmonic | 46 | 0.0126 | 1.7945e-08 | 1.119e-07 [-0.000, 0.000] | -0.881 [-1.214, -0.604] | – |
| x53 :: mixed (±1, ±1): second order | 46 | 0.0208 | 1.1157e-08 | 4.070e-09 [-0.000, 0.000] | -9.703e-04 [-0.002, -0.000] | – |
| x53 :: mixed (±1, ±2): third order | 46 | 0.0117 | 1.1860e-08 | -1.716e-08 [-0.000, 0.000] | -9.847e-08 [-0.000, -0.000] | – |
| x72 :: mean | 46 | 0.1229 | 4.5457e-08 | 8.709e-08 [0.000, 0.000] | 3.825e-08 [0.000, 0.000] | – |
| x72 :: A first harmonic | 46 | 0.0374 | 2.6176e-08 | 1.167e-07 [-0.000, 0.000] | -0.043 [-0.235, 0.116] | – |
| x72 :: B first harmonic | 46 | 0.0193 | 2.1040e-08 | 4.649e-08 [-0.000, 0.000] | -1.446 [-1.865, -1.114] | – |
| x72 :: B second harmonic | 46 | 0.0126 | 2.0683e-08 | -1.348e-07 [-0.000, 0.000] | -0.602 [-0.866, -0.379] | – |
| x72 :: mixed (±1, ±1): second order | 46 | 0.0194 | 1.1968e-08 | 9.134e-08 [0.000, 0.000] | 3.686e-05 [-0.001, 0.001] | – |
| x72 :: mixed (±1, ±2): third order | 46 | 0.0109 | 1.2519e-08 | -4.651e-08 [-0.000, 0.000] | -5.404e-08 [-0.000, 0.000] | – |
| L0t5:dw :: mean | 46 | 0.6831 | 0.3687 | 0.044 [-0.173, 0.190] | -1.388e-08 [-0.000, 0.000] | – |
| L0t5:dw :: A first harmonic | 46 | 0.2600 | 0.1209 | 0.079 [0.008, 0.142] | 0.239 [0.094, 0.375] | – |
| L0t5:dw :: B first harmonic | 46 | 0.1366 | 0.0729 | 0.009 [-0.077, 0.079] | -1.005 [-1.403, -0.694] | – |
| L0t5:dw :: B second harmonic | 46 | 0.0923 | 0.0458 | 0.100 [0.030, 0.162] | -0.689 [-1.007, -0.403] | – |
| L0t5:dw :: mixed (±1, ±1): second order | 46 | 0.1256 | 0.0297 | -0.044 [-0.081, -0.011] | 2.356e-04 [-0.001, 0.002] | – |
| L0t5:dw :: mixed (±1, ±2): third order | 46 | 0.0708 | 0.0200 | -0.062 [-0.120, -0.006] | -9.394e-08 [-0.000, -0.000] | – |

## Mixed (±1, ±1) RMS before and after each activation

| group | activation | measured pre → post | engine pre → post |
|---|---|---|---|
| ori | 0.12 | Hardswish (projection filter 229) | 0.0064 → 0.0027 | 8.7400e-09 → 0.0001 |
| ori | 0.12 | ReLU6 (regression gate 229) | 0.0495 → 0.0267 | 0.0017 → 0.0118 |
| sf | 0.12 | Hardswish (projection filter 229) | 0.0085 → 0.0036 | 1.0675e-08 → 9.8170e-05 |
| sf | 0.12 | ReLU6 (regression gate 229) | 0.0586 → 0.0323 | 0.0015 → 0.0102 |
