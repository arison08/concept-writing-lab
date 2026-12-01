# Two-grating phase engine: discovery phases, `v2`

Run `research/audit/phase_runs/two_grating_phase_grid__discovery__discovery_v2`. 2 images, 8 joint arms (0 with clipping in any of their arms). Relative phases (eighths) [0.8, 4.0], A phases [0.5]. Engine = superposition at `b12` propagated through the saved detector. Errors are prediction minus the measured joint arm; image-weighted, image-bootstrap intervals (200 reps).

Execution backend `cuda`.

**Smoke run: plumbing and checks only.** Two images give no usable intervals; nothing here selects or tunes the frozen evaluation.

**Checks:** all passed. Pixel-affine additivity |J − (A + B − C)| on unclipped arms: input 1.79e-07, stem_bn 6.68e-06; on clipped arms (expected to fail): input –, stem_bn –. Input-tap propagation versus the real joint forward 1.05e-05; b12 versus proj_bn 4.77e-06; worst identity propagation 0.00e+00; hooks left 0; sentinel drift 0.00e+00.

## Gate-informative joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 8 | 0.2125 | +0.762 | +0.973 | -8.501 |
| g229_post | power | 8 | 0.3627 | +0.658 | +0.997 | +0.043 |
| g229_post | additive | 8 | 0.3626 | +0.654 | +0.977 | -7.854 |
| f229_mean3 | tap:b12 | 8 | 0.0107 | +0.687 | +0.716 | +0.550 |
| f229_mean3 | power | 8 | 0.0106 | +0.649 | +0.531 | +0.002 |
| f229_mean3 | additive | 8 | 0.0106 | +0.696 | +0.720 | +0.552 |
| g229_pre | tap:b12 | 8 | 0.4083 | +0.634 | +0.826 | +0.210 |
| g229_pre | power | 8 | 0.4033 | +0.639 | +0.805 | +0.003 |
| g229_pre | additive | 8 | 0.4031 | +0.643 | +0.825 | +0.238 |
| z229_center | tap:b12 | 8 | 0.0398 | +0.701 | +0.649 | +0.472 |
| z229_center | power | 8 | 0.0425 | +0.685 | +0.535 | +0.003 |
| z229_center | additive | 8 | 0.0398 | +0.701 | +0.649 | +0.472 |
| f229_center | tap:b12 | 8 | 0.0198 | +0.702 | +0.695 | +0.428 |
| f229_center | power | 8 | 0.0205 | +0.702 | +0.581 | +0.003 |
| f229_center | additive | 8 | 0.0192 | +0.716 | +0.681 | +0.455 |
| route229_dw | tap:b12 | 8 | 0.2475 | +0.762 | +0.973 | -8.501 |
| route229_dw | power | 8 | 0.4224 | +0.658 | +0.997 | +0.043 |
| route229_dw | additive | 8 | 0.4222 | +0.654 | +0.977 | -7.854 |
| x53 | tap:b12 | 8 | 0.0949 | +0.722 | +0.852 | +0.386 |
| x53 | power | 8 | 0.0949 | +0.714 | +0.843 | +0.003 |
| x53 | additive | 8 | 0.0949 | +0.722 | +0.852 | +0.386 |
| x72 | tap:b12 | 8 | 0.0863 | +0.727 | +0.400 | -4.433 |
| x72 | power | 8 | 0.0824 | +0.747 | +0.547 | -0.006 |
| x72 | additive | 8 | 0.0863 | +0.727 | +0.400 | -4.433 |
| L0t5:dw | tap:b12 | 8 | 0.5494 | +0.058 | +0.114 | -0.267 |
| L0t5:dw | power | 8 | 0.5855 | +0.271 | +0.145 | +0.001 |
| L0t5:dw | additive | 8 | 0.5952 | +0.230 | +0.046 | -0.438 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.1502 [-0.3230, +0.0226] | -0.1500 [-0.3229, +0.0228] |
| f229_mean3 | +0.0001 [-0.0003, +0.0005] | +0.0001 [-0.0003, +0.0006] |
| g229_pre | +0.0050 [-0.0126, +0.0226] | +0.0052 [-0.0125, +0.0228] |
| z229_center | -0.0027 [-0.0054, -0.0000] | -0.0000 [-0.0000, -0.0000] |
| f229_center | -0.0007 [-0.0030, +0.0016] | +0.0005 [-0.0006, +0.0016] |
| route229_dw | -0.1749 [-0.3761, +0.0264] | -0.1747 [-0.3760, +0.0266] |
| x53 | -0.0000 [-0.0000, -0.0000] | -0.0000 [-0.0000, -0.0000] |
| x72 | +0.0039 [-0.0000, +0.0078] | -0.0000 [-0.0000, +0.0000] |
| L0t5:dw | -0.0362 [-0.3725, +0.3002] | -0.0459 [-0.3723, +0.2806] |

## All unclipped joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 8 | 0.2125 | +0.762 | +0.973 | -8.501 |
| g229_post | power | 8 | 0.3627 | +0.658 | +0.997 | +0.043 |
| g229_post | additive | 8 | 0.3626 | +0.654 | +0.977 | -7.854 |
| f229_mean3 | tap:b12 | 8 | 0.0107 | +0.687 | +0.716 | +0.550 |
| f229_mean3 | power | 8 | 0.0106 | +0.649 | +0.531 | +0.002 |
| f229_mean3 | additive | 8 | 0.0106 | +0.696 | +0.720 | +0.552 |
| g229_pre | tap:b12 | 8 | 0.4083 | +0.634 | +0.826 | +0.210 |
| g229_pre | power | 8 | 0.4033 | +0.639 | +0.805 | +0.003 |
| g229_pre | additive | 8 | 0.4031 | +0.643 | +0.825 | +0.238 |
| z229_center | tap:b12 | 8 | 0.0398 | +0.701 | +0.649 | +0.472 |
| z229_center | power | 8 | 0.0425 | +0.685 | +0.535 | +0.003 |
| z229_center | additive | 8 | 0.0398 | +0.701 | +0.649 | +0.472 |
| f229_center | tap:b12 | 8 | 0.0198 | +0.702 | +0.695 | +0.428 |
| f229_center | power | 8 | 0.0205 | +0.702 | +0.581 | +0.003 |
| f229_center | additive | 8 | 0.0192 | +0.716 | +0.681 | +0.455 |
| route229_dw | tap:b12 | 8 | 0.2475 | +0.762 | +0.973 | -8.501 |
| route229_dw | power | 8 | 0.4224 | +0.658 | +0.997 | +0.043 |
| route229_dw | additive | 8 | 0.4222 | +0.654 | +0.977 | -7.854 |
| x53 | tap:b12 | 8 | 0.0949 | +0.722 | +0.852 | +0.386 |
| x53 | power | 8 | 0.0949 | +0.714 | +0.843 | +0.003 |
| x53 | additive | 8 | 0.0949 | +0.722 | +0.852 | +0.386 |
| x72 | tap:b12 | 8 | 0.0863 | +0.727 | +0.400 | -4.433 |
| x72 | power | 8 | 0.0824 | +0.747 | +0.547 | -0.006 |
| x72 | additive | 8 | 0.0863 | +0.727 | +0.400 | -4.433 |
| L0t5:dw | tap:b12 | 8 | 0.5494 | +0.058 | +0.114 | -0.267 |
| L0t5:dw | power | 8 | 0.5855 | +0.271 | +0.145 | +0.001 |
| L0t5:dw | additive | 8 | 0.5952 | +0.230 | +0.046 | -0.438 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.1502 [-0.3230, +0.0226] | -0.1500 [-0.3229, +0.0228] |
| f229_mean3 | +0.0001 [-0.0003, +0.0005] | +0.0001 [-0.0003, +0.0006] |
| g229_pre | +0.0050 [-0.0126, +0.0226] | +0.0052 [-0.0125, +0.0228] |
| z229_center | -0.0027 [-0.0054, -0.0000] | -0.0000 [-0.0000, -0.0000] |
| f229_center | -0.0007 [-0.0030, +0.0016] | +0.0005 [-0.0006, +0.0016] |
| route229_dw | -0.1749 [-0.3761, +0.0264] | -0.1747 [-0.3760, +0.0266] |
| x53 | -0.0000 [-0.0000, -0.0000] | -0.0000 [-0.0000, -0.0000] |
| x72 | +0.0039 [-0.0000, +0.0078] | -0.0000 [-0.0000, +0.0000] |
| L0t5:dw | -0.0362 [-0.3725, +0.3002] | -0.0459 [-0.3723, +0.2806] |

## Interaction size (all unclipped)

| readout | mean abs interaction J − A − B + C | mean abs joint change J − C |
|---|---:|---:|
| g229_post | 0.3626 | 0.5560 |
| f229_mean3 | 0.0106 | 0.0190 |
| g229_pre | 0.4031 | 0.6392 |
| z229_center | 0.0398 | 0.0740 |
| f229_center | 0.0192 | 0.0366 |
| route229_dw | 0.4222 | 0.6475 |
| x53 | 0.0949 | 0.1901 |
| x72 | 0.0863 | 0.1754 |
| L0t5:dw | 0.5952 | 0.7085 |

## By pair (all unclipped, MAE)

| pair | readout | engine | power | additive |
|---|---|---:|---:|---:|
| ori | g229_post | 0.2033 | 0.3605 | 0.3604 |
| ori | f229_mean3 | 0.0135 | 0.0134 | 0.0134 |
| sf | g229_post | 0.2218 | 0.3649 | 0.3647 |
| sf | f229_mean3 | 0.0080 | 0.0077 | 0.0077 |

## Phase profiles (image means of change from control)

| pair | contrast | A phase | rel | g229_post meas / eng / pow | f229_mean3 meas / eng / pow |
|---|---:|---:|---:|---|---|
| ori | 0.12 | 0.5 | 0.8 | -0.005 / +0.158 / +0.022 | +0.001 / -0.006 / -0.007 |
| ori | 0.12 | 0.5 | 4 | -0.026 / +0.217 / +0.022 | -0.012 / -0.009 / -0.007 |
| sf | 0.12 | 0.5 | 0.8 | +0.374 / +0.616 / +0.426 | +0.013 / +0.017 / +0.016 |
| sf | 0.12 | 0.5 | 4 | +0.394 / +0.596 / +0.427 | +0.011 / +0.015 / +0.016 |

## Superposition tap sweep (descriptive; all unclipped)

| tap | MAE g229_post | MAE f229_mean3 | MAE x53 | MAE g229_pre | median rel. residual at tap | max abs residual |
|---|---:|---:|---:|---:|---:|---:|
| input | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 1.79e-07 |
| stem_bn | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 6.68e-06 |
| b3 | 0.0344 | 0.0021 | 0.0273 | 0.0677 | +0.4152 | 2.10e+00 |
| b6 | 0.0813 | 0.0048 | 0.0487 | 0.1429 | +0.5184 | 2.09e+00 |
| b9 | 0.1093 | 0.0073 | 0.0661 | 0.2267 | +0.5677 | 1.49e+00 |
| b12 | 0.2125 | 0.0107 | 0.0949 | 0.4083 | +0.5654 | 8.61e-01 |
| proj_bn | 0.2125 | 0.0107 | 0.0949 | 0.4083 | +0.5596 | 1.42e+00 |

Taps `input` and `stem_bn` are affine in pixels, so their residuals measure float rounding unless an arm clipped. `proj_bn` is affine in `b12`, so their predictions agree.

## Pixel accounting (final fed image; min / median / max)

| pair, contrast | joints | clipped | power mismatch fraction | taper cross fraction | P(B)/P(A) isolated | power-baseline scale |
|---|---:|---:|---|---|---|---|
| ori, 0.12 | 4 | 0 | -0.0002 / +0.0001 / +0.0003 | -0.0002 / +0.0001 / +0.0003 | +1.000 / +1.000 / +1.000 | +1.000 / +1.000 / +1.000 |
| sf, 0.12 | 4 | 0 | -0.0005 / +0.0002 / +0.0009 | -0.0005 / +0.0002 / +0.0009 | +1.000 / +1.000 / +1.000 | +0.999 / +1.000 / +1.001 |

Shard digest `1e20862a484746ef`. Predictions were sealed per cell before its joint forward; every prediction file's hash was re-verified when scoring.
