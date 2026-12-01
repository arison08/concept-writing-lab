# Two-grating phase engine: unseen phases, `cuda_v1`

Run `research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v1`. 46 images, 5888 joint arms (0 with clipping in any of their arms). Relative phases (eighths) [1, 3, 5, 7], A phases [0, 4]. Engine = superposition at `b12` propagated through the saved detector. Errors are prediction minus the measured joint arm; image-weighted, image-bootstrap intervals (5000 reps).

Execution backend `cuda`.

Backend replay of `research/audit/phase_runs/two_grating_phase__frozen__v1.json`. The grid and endpoints follow the original freeze, and the earlier CPU run already measured part of this grid.

**Checks:** all passed. Pixel-affine additivity |J − (A + B − C)| on unclipped arms: input 1.79e-07, stem_bn 1.53e-05; on clipped arms (expected to fail): input –, stem_bn –. Input-tap propagation versus the real joint forward 2.77e-05; b12 versus proj_bn 1.24e-05; worst identity propagation 0.00e+00; hooks left 0; sentinel drift 0.00e+00.

## Frozen endpoints

| endpoint | readout | subset | engine − power MAE | pass |
|---|---|---|---|---|
| E1 | g229_post | gate_informative | -0.0208 [-0.0405, -0.0014] | yes |
| E2 | f229_mean3 | all | -0.0003 [-0.0004, -0.0001] | yes |

Phase-profile R² for `g229_pre`: +0.364 (bar 0.8; within-image +0.630, pooled +0.652): not met.

## Gate-informative joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 2959 | 0.1619 | +0.631 | +0.596 | +0.233 |
| g229_post | power | 2959 | 0.1827 | +0.585 | +0.556 | -0.000 |
| g229_post | additive | 2959 | 0.1854 | +0.590 | +0.564 | +0.309 |
| f229_mean3 | tap:b12 | 2959 | 0.0081 | +0.660 | +0.635 | +0.378 |
| f229_mean3 | power | 2959 | 0.0082 | +0.656 | +0.613 | -0.000 |
| f229_mean3 | additive | 2959 | 0.0080 | +0.670 | +0.642 | +0.385 |
| g229_pre | tap:b12 | 2959 | 0.2564 | +0.654 | +0.611 | +0.332 |
| g229_pre | power | 2959 | 0.2536 | +0.658 | +0.600 | -0.000 |
| g229_pre | additive | 2959 | 0.2536 | +0.662 | +0.617 | +0.341 |
| z229_center | tap:b12 | 2959 | 0.0304 | +0.615 | +0.581 | +0.353 |
| z229_center | power | 2959 | 0.0308 | +0.599 | +0.555 | -0.000 |
| z229_center | additive | 2959 | 0.0304 | +0.615 | +0.581 | +0.353 |
| route229_dw | tap:b12 | 2959 | 0.1886 | +0.631 | +0.596 | +0.233 |
| route229_dw | power | 2959 | 0.2128 | +0.585 | +0.556 | -0.000 |
| route229_dw | additive | 2959 | 0.2159 | +0.590 | +0.564 | +0.309 |
| x53 | tap:b12 | 2959 | 0.0978 | +0.730 | +0.730 | +0.421 |
| x53 | power | 2959 | 0.1013 | +0.708 | +0.699 | -0.000 |
| x53 | additive | 2959 | 0.0978 | +0.730 | +0.730 | +0.421 |
| x72 | tap:b12 | 2959 | 0.1048 | +0.575 | +0.563 | +0.390 |
| x72 | power | 2959 | 0.1091 | +0.551 | +0.528 | -0.000 |
| x72 | additive | 2959 | 0.1048 | +0.575 | +0.563 | +0.390 |
| L0t5:dw | tap:b12 | 2959 | 0.5908 | +0.662 | +0.602 | +0.375 |
| L0t5:dw | power | 2959 | 0.5891 | +0.686 | +0.622 | -0.000 |
| L0t5:dw | additive | 2959 | 0.5839 | +0.694 | +0.639 | +0.361 |
| L0t5:person_margin | tap:b12 | 2959 | 0.4486 | +0.430 | +0.478 | +0.275 |
| L0t5:person_margin | power | 2959 | 0.4610 | +0.410 | +0.400 | -0.000 |
| L0t5:person_margin | additive | 2959 | 0.4514 | +0.426 | +0.421 | +0.278 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.0208 [-0.0405, -0.0014] | -0.0235 [-0.0442, -0.0033] |
| f229_mean3 | -0.0001 [-0.0003, +0.0002] | +0.0001 [+0.0000, +0.0002] |
| g229_pre | +0.0028 [-0.0050, +0.0107] | +0.0028 [+0.0001, +0.0057] |
| z229_center | -0.0004 [-0.0012, +0.0003] | -0.0000 [-0.0000, +0.0000] |
| route229_dw | -0.0242 [-0.0472, -0.0016] | -0.0273 [-0.0515, -0.0038] |
| x53 | -0.0036 [-0.0061, -0.0005] | +0.0000 [-0.0000, +0.0000] |
| x72 | -0.0042 [-0.0064, -0.0023] | -0.0000 [-0.0000, -0.0000] |
| L0t5:dw | +0.0017 [-0.0493, +0.0725] | +0.0069 [-0.0434, +0.0760] |
| L0t5:person_margin | -0.0124 [-0.0371, +0.0097] | -0.0028 [-0.0266, +0.0192] |

## All unclipped joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 5888 | 0.0848 | +0.641 | +0.615 | +0.217 |
| g229_post | power | 5888 | 0.0992 | +0.594 | +0.574 | -0.000 |
| g229_post | additive | 5888 | 0.0982 | +0.601 | +0.582 | +0.306 |
| f229_mean3 | tap:b12 | 5888 | 0.0077 | +0.654 | +0.632 | +0.380 |
| f229_mean3 | power | 5888 | 0.0080 | +0.637 | +0.609 | +0.000 |
| f229_mean3 | additive | 5888 | 0.0077 | +0.662 | +0.640 | +0.387 |
| g229_pre | tap:b12 | 5888 | 0.2399 | +0.652 | +0.630 | +0.364 |
| g229_pre | power | 5888 | 0.2467 | +0.632 | +0.606 | -0.000 |
| g229_pre | additive | 5888 | 0.2389 | +0.657 | +0.635 | +0.372 |
| z229_center | tap:b12 | 5888 | 0.0304 | +0.624 | +0.610 | +0.387 |
| z229_center | power | 5888 | 0.0312 | +0.596 | +0.578 | -0.000 |
| z229_center | additive | 5888 | 0.0304 | +0.624 | +0.610 | +0.387 |
| route229_dw | tap:b12 | 5888 | 0.0988 | +0.641 | +0.615 | +0.217 |
| route229_dw | power | 5888 | 0.1155 | +0.594 | +0.574 | -0.000 |
| route229_dw | additive | 5888 | 0.1144 | +0.601 | +0.582 | +0.306 |
| x53 | tap:b12 | 5888 | 0.0948 | +0.725 | +0.726 | +0.414 |
| x53 | power | 5888 | 0.0994 | +0.702 | +0.699 | -0.000 |
| x53 | additive | 5888 | 0.0948 | +0.725 | +0.726 | +0.414 |
| x72 | tap:b12 | 5888 | 0.0991 | +0.618 | +0.604 | +0.398 |
| x72 | power | 5888 | 0.1040 | +0.592 | +0.571 | +0.000 |
| x72 | additive | 5888 | 0.0991 | +0.618 | +0.604 | +0.398 |
| L0t5:dw | tap:b12 | 5888 | 0.5469 | +0.670 | +0.607 | +0.341 |
| L0t5:dw | power | 5888 | 0.5951 | +0.641 | +0.584 | +0.000 |
| L0t5:dw | additive | 5888 | 0.5815 | +0.656 | +0.604 | +0.345 |
| L0t5:person_margin | tap:b12 | 5888 | 0.4449 | +0.506 | +0.510 | +0.360 |
| L0t5:person_margin | power | 5888 | 0.4564 | +0.482 | +0.437 | -0.000 |
| L0t5:person_margin | additive | 5888 | 0.4361 | +0.509 | +0.474 | +0.373 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.0144 [-0.0232, -0.0063] | -0.0134 [-0.0232, -0.0047] |
| f229_mean3 | -0.0003 [-0.0004, -0.0001] | +0.0001 [+0.0000, +0.0001] |
| g229_pre | -0.0069 [-0.0116, -0.0022] | +0.0010 [-0.0007, +0.0028] |
| z229_center | -0.0008 [-0.0013, -0.0003] | -0.0000 [-0.0000, +0.0000] |
| route229_dw | -0.0167 [-0.0270, -0.0073] | -0.0156 [-0.0271, -0.0055] |
| x53 | -0.0047 [-0.0059, -0.0035] | +0.0000 [-0.0000, +0.0000] |
| x72 | -0.0049 [-0.0063, -0.0036] | -0.0000 [-0.0000, -0.0000] |
| L0t5:dw | -0.0483 [-0.0756, -0.0210] | -0.0347 [-0.0610, -0.0092] |
| L0t5:person_margin | -0.0115 [-0.0320, +0.0076] | +0.0088 [-0.0103, +0.0274] |

## Interaction size (all unclipped)

| readout | mean abs interaction J − A − B + C | mean abs joint change J − C |
|---|---:|---:|
| g229_post | 0.0982 | 0.1489 |
| f229_mean3 | 0.0077 | 0.0134 |
| g229_pre | 0.2389 | 0.4090 |
| z229_center | 0.0304 | 0.0491 |
| route229_dw | 0.1144 | 0.1734 |
| x53 | 0.0948 | 0.1825 |
| x72 | 0.0991 | 0.1925 |
| L0t5:dw | 0.5815 | 1.0729 |
| L0t5:person_margin | 0.4361 | 0.6485 |

## By pair (all unclipped, MAE)

| pair | readout | engine | power | additive |
|---|---|---:|---:|---:|
| ori | g229_post | 0.0715 | 0.0954 | 0.0953 |
| ori | f229_mean3 | 0.0072 | 0.0077 | 0.0071 |
| sf | g229_post | 0.0981 | 0.1030 | 0.1012 |
| sf | f229_mean3 | 0.0083 | 0.0084 | 0.0082 |

## Phase profiles (image means of change from control)

| pair | contrast | A phase | rel | g229_post meas / eng / pow | f229_mean3 meas / eng / pow |
|---|---:|---:|---:|---|---|
| ori | 0.12 | 0 | 1 | -0.096 / -0.089 / -0.077 | -0.007 / -0.006 / -0.005 |
| ori | 0.12 | 0 | 3 | -0.091 / -0.077 / -0.077 | -0.007 / -0.006 / -0.005 |
| ori | 0.12 | 0 | 5 | -0.100 / -0.088 / -0.077 | -0.007 / -0.006 / -0.005 |
| ori | 0.12 | 0 | 7 | -0.098 / -0.096 / -0.077 | -0.006 / -0.006 / -0.005 |
| ori | 0.12 | 4 | 1 | -0.090 / -0.072 / -0.077 | -0.006 / -0.004 / -0.005 |
| ori | 0.12 | 4 | 3 | -0.087 / -0.080 / -0.077 | -0.005 / -0.004 / -0.005 |
| ori | 0.12 | 4 | 5 | -0.094 / -0.073 / -0.077 | -0.006 / -0.005 / -0.005 |
| ori | 0.12 | 4 | 7 | -0.084 / -0.061 / -0.077 | -0.006 / -0.005 / -0.005 |
| sf | 0.12 | 0 | 1 | -0.007 / +0.020 / -0.002 | +0.002 / +0.003 / +0.002 |
| sf | 0.12 | 0 | 3 | -0.019 / +0.019 / -0.002 | +0.002 / +0.002 / +0.002 |
| sf | 0.12 | 0 | 5 | -0.020 / +0.006 / -0.002 | +0.002 / +0.002 / +0.002 |
| sf | 0.12 | 0 | 7 | -0.002 / +0.020 / -0.002 | +0.002 / +0.002 / +0.002 |
| sf | 0.12 | 4 | 1 | -0.010 / +0.050 / -0.002 | +0.002 / +0.004 / +0.002 |
| sf | 0.12 | 4 | 3 | +0.004 / +0.047 / -0.002 | +0.003 / +0.004 / +0.002 |
| sf | 0.12 | 4 | 5 | +0.004 / +0.034 / -0.002 | +0.003 / +0.003 / +0.002 |
| sf | 0.12 | 4 | 7 | -0.015 / +0.049 / -0.002 | +0.001 / +0.003 / +0.002 |

## Superposition tap sweep (descriptive; all unclipped)

| tap | MAE g229_post | MAE f229_mean3 | MAE x53 | MAE g229_pre | median rel. residual at tap | max abs residual |
|---|---:|---:|---:|---:|---:|---:|
| input | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 1.79e-07 |
| stem_bn | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 1.53e-05 |
| b0 | 0.0117 | 0.0010 | 0.0158 | 0.0331 | +0.0939 | 9.09e-01 |
| b1 | 0.0192 | 0.0017 | 0.0310 | 0.0540 | +0.1761 | 1.64e+00 |
| b2 | 0.0411 | 0.0038 | 0.0502 | 0.1152 | +0.3223 | 1.95e+00 |
| b3 | 0.0529 | 0.0048 | 0.0639 | 0.1490 | +0.4101 | 3.85e+00 |
| b4 | 0.0622 | 0.0059 | 0.0776 | 0.1849 | +0.4790 | 2.51e+00 |
| b5 | 0.0652 | 0.0061 | 0.0856 | 0.1894 | +0.5507 | 3.07e+00 |
| b6 | 0.0725 | 0.0073 | 0.0900 | 0.2236 | +0.5840 | 4.15e+00 |
| b7 | 0.0756 | 0.0076 | 0.0912 | 0.2352 | +0.6067 | 2.34e+00 |
| b8 | 0.0756 | 0.0076 | 0.0951 | 0.2330 | +0.6138 | 2.82e+00 |
| b9 | 0.0783 | 0.0079 | 0.0944 | 0.2401 | +0.6163 | 3.02e+00 |
| b10 | 0.0833 | 0.0094 | 0.1058 | 0.2826 | +0.6180 | 3.16e+00 |
| b11 | 0.0808 | 0.0089 | 0.1000 | 0.2692 | +0.5885 | 1.18e+00 |
| b12 | 0.0848 | 0.0077 | 0.0948 | 0.2399 | +0.5894 | 2.32e+00 |
| proj_bn | 0.0848 | 0.0077 | 0.0948 | 0.2399 | +0.5829 | 3.41e+00 |

Taps `input` and `stem_bn` are affine in pixels, so their residuals measure float rounding unless an arm clipped. `proj_bn` is affine in `b12`, so their predictions agree.

## Pixel accounting (final fed image; min / median / max)

| pair, contrast | joints | clipped | power mismatch fraction | taper cross fraction | P(B)/P(A) isolated | power-baseline scale |
|---|---:|---:|---|---|---|---|
| ori, 0.12 | 2944 | 0 | -0.0003 / -0.0000 / +0.0003 | -0.0003 / -0.0000 / +0.0003 | +1.000 / +1.000 / +1.000 | +1.000 / +1.000 / +1.000 |
| sf, 0.12 | 2944 | 0 | -0.0007 / -0.0000 / +0.0007 | -0.0007 / -0.0000 / +0.0007 | +1.000 / +1.000 / +1.000 | +0.999 / +1.000 / +1.001 |

## Sensitivity: excluding the smoke images (gate-informative)

- g229_post: engine − power -0.0173 [-0.0365, +0.0023]
- f229_mean3: engine − power -0.0000 [-0.0003, +0.0002]

Shard digest `be53e4e9580f72f9`. Predictions were sealed per cell before its joint forward; every prediction file's hash was re-verified when scoring.
