# Two-grating phase engine: discovery phases, `v1`

Run `research/audit/phase_runs/phase_block2_image_transfer__discovery__discovery_v1`. 2 images, 4 joint arms (0 with clipping in any of their arms). Relative phases (eighths) [0.8, 4.0], A phases [0.5]. Engine = superposition at `b12` propagated through the saved detector. Errors are prediction minus the measured joint arm; image-weighted, image-bootstrap intervals (200 reps).

Execution backend `cuda`.

**Smoke run: plumbing and checks only.** Two images give no usable intervals; nothing here selects or tunes the frozen evaluation.

**Checks:** all passed. Pixel-affine additivity |J − (A + B − C)| on unclipped arms: input 1.79e-07, stem_bn 6.68e-06; on clipped arms (expected to fail): input –, stem_bn –. Input-tap propagation versus the real joint forward 5.72e-06; b12 versus proj_bn 4.29e-06; worst identity propagation 0.00e+00; hooks left 0; sentinel drift 0.00e+00.

## Gate-informative joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 4 | 0.2218 | +0.827 | -2.917 | -2.917 |
| g229_post | power | 4 | 0.3649 | +0.764 | +0.107 | +0.107 |
| g229_post | additive | 4 | 0.3647 | +0.763 | -2.572 | -2.572 |
| f229_mean3 | tap:b12 | 4 | 0.0080 | +0.793 | +0.713 | +0.713 |
| f229_mean3 | power | 4 | 0.0077 | +0.804 | +0.012 | +0.012 |
| f229_mean3 | additive | 4 | 0.0077 | +0.815 | +0.719 | +0.719 |
| g229_pre | tap:b12 | 4 | 0.3485 | +0.796 | +0.048 | +0.048 |
| g229_pre | power | 4 | 0.3347 | +0.816 | +0.002 | +0.002 |
| g229_pre | additive | 4 | 0.3344 | +0.817 | +0.141 | +0.141 |
| z229_center | tap:b12 | 4 | 0.0279 | +0.859 | +0.527 | +0.527 |
| z229_center | power | 4 | 0.0333 | +0.831 | +0.003 | +0.003 |
| z229_center | additive | 4 | 0.0279 | +0.859 | +0.527 | +0.527 |
| f229_center | tap:b12 | 4 | 0.0144 | +0.846 | +0.480 | +0.480 |
| f229_center | power | 4 | 0.0158 | +0.845 | +0.003 | +0.003 |
| f229_center | additive | 4 | 0.0134 | +0.870 | +0.508 | +0.508 |
| route229_dw | tap:b12 | 4 | 0.2583 | +0.827 | -2.917 | -2.917 |
| route229_dw | power | 4 | 0.4250 | +0.764 | +0.107 | +0.107 |
| route229_dw | additive | 4 | 0.4247 | +0.763 | -2.572 | -2.572 |
| x53 | tap:b12 | 4 | 0.0499 | -0.130 | -15.113 | -15.113 |
| x53 | power | 4 | 0.0499 | +0.015 | +0.059 | +0.059 |
| x53 | additive | 4 | 0.0499 | -0.130 | -15.113 | -15.113 |
| x72 | tap:b12 | 4 | 0.0775 | +0.803 | +0.447 | +0.447 |
| x72 | power | 4 | 0.0775 | +0.802 | -0.003 | -0.003 |
| x72 | additive | 4 | 0.0775 | +0.803 | +0.447 | +0.447 |
| L0t5:dw | tap:b12 | 4 | 0.2271 | +0.190 | -0.954 | -0.954 |
| L0t5:dw | power | 4 | 0.5302 | -2.543 | -0.004 | -0.004 |
| L0t5:dw | additive | 4 | 0.5497 | -2.656 | -0.633 | -0.633 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.1431 [-0.3230, +0.0368] | -0.1429 [-0.3229, +0.0371] |
| f229_mean3 | +0.0003 [-0.0003, +0.0008] | +0.0003 [-0.0003, +0.0009] |
| g229_pre | +0.0139 [-0.0090, +0.0368] | +0.0141 [-0.0089, +0.0371] |
| z229_center | -0.0054 [-0.0108, -0.0000] | +0.0000 [-0.0000, +0.0000] |
| f229_center | -0.0014 [-0.0051, +0.0023] | +0.0010 [-0.0003, +0.0023] |
| route229_dw | -0.1666 [-0.3762, +0.0429] | -0.1664 [-0.3760, +0.0432] |
| x53 | -0.0001 [-0.0001, -0.0001] | -0.0000 [-0.0000, +0.0000] |
| x72 | -0.0001 [-0.0001, -0.0000] | +0.0000 [-0.0000, +0.0000] |
| L0t5:dw | -0.3031 [-0.6756, +0.0694] | -0.3226 [-0.6753, +0.0301] |

## All unclipped joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 4 | 0.2218 | +0.827 | -2.917 | -2.917 |
| g229_post | power | 4 | 0.3649 | +0.764 | +0.107 | +0.107 |
| g229_post | additive | 4 | 0.3647 | +0.763 | -2.572 | -2.572 |
| f229_mean3 | tap:b12 | 4 | 0.0080 | +0.793 | +0.713 | +0.713 |
| f229_mean3 | power | 4 | 0.0077 | +0.804 | +0.012 | +0.012 |
| f229_mean3 | additive | 4 | 0.0077 | +0.815 | +0.719 | +0.719 |
| g229_pre | tap:b12 | 4 | 0.3485 | +0.796 | +0.048 | +0.048 |
| g229_pre | power | 4 | 0.3347 | +0.816 | +0.002 | +0.002 |
| g229_pre | additive | 4 | 0.3344 | +0.817 | +0.141 | +0.141 |
| z229_center | tap:b12 | 4 | 0.0279 | +0.859 | +0.527 | +0.527 |
| z229_center | power | 4 | 0.0333 | +0.831 | +0.003 | +0.003 |
| z229_center | additive | 4 | 0.0279 | +0.859 | +0.527 | +0.527 |
| f229_center | tap:b12 | 4 | 0.0144 | +0.846 | +0.480 | +0.480 |
| f229_center | power | 4 | 0.0158 | +0.845 | +0.003 | +0.003 |
| f229_center | additive | 4 | 0.0134 | +0.870 | +0.508 | +0.508 |
| route229_dw | tap:b12 | 4 | 0.2583 | +0.827 | -2.917 | -2.917 |
| route229_dw | power | 4 | 0.4250 | +0.764 | +0.107 | +0.107 |
| route229_dw | additive | 4 | 0.4247 | +0.763 | -2.572 | -2.572 |
| x53 | tap:b12 | 4 | 0.0499 | -0.130 | -15.113 | -15.113 |
| x53 | power | 4 | 0.0499 | +0.015 | +0.059 | +0.059 |
| x53 | additive | 4 | 0.0499 | -0.130 | -15.113 | -15.113 |
| x72 | tap:b12 | 4 | 0.0775 | +0.803 | +0.447 | +0.447 |
| x72 | power | 4 | 0.0775 | +0.802 | -0.003 | -0.003 |
| x72 | additive | 4 | 0.0775 | +0.803 | +0.447 | +0.447 |
| L0t5:dw | tap:b12 | 4 | 0.2271 | +0.190 | -0.954 | -0.954 |
| L0t5:dw | power | 4 | 0.5302 | -2.543 | -0.004 | -0.004 |
| L0t5:dw | additive | 4 | 0.5497 | -2.656 | -0.633 | -0.633 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.1431 [-0.3230, +0.0368] | -0.1429 [-0.3229, +0.0371] |
| f229_mean3 | +0.0003 [-0.0003, +0.0008] | +0.0003 [-0.0003, +0.0009] |
| g229_pre | +0.0139 [-0.0090, +0.0368] | +0.0141 [-0.0089, +0.0371] |
| z229_center | -0.0054 [-0.0108, -0.0000] | +0.0000 [-0.0000, +0.0000] |
| f229_center | -0.0014 [-0.0051, +0.0023] | +0.0010 [-0.0003, +0.0023] |
| route229_dw | -0.1666 [-0.3762, +0.0429] | -0.1664 [-0.3760, +0.0432] |
| x53 | -0.0001 [-0.0001, -0.0001] | -0.0000 [-0.0000, +0.0000] |
| x72 | -0.0001 [-0.0001, -0.0000] | +0.0000 [-0.0000, +0.0000] |
| L0t5:dw | -0.3031 [-0.6756, +0.0694] | -0.3226 [-0.6753, +0.0301] |

## Interaction size (all unclipped)

| readout | mean abs interaction J − A − B + C | mean abs joint change J − C |
|---|---:|---:|
| g229_post | 0.3647 | 0.7560 |
| f229_mean3 | 0.0077 | 0.0198 |
| g229_pre | 0.3344 | 0.8010 |
| z229_center | 0.0279 | 0.0851 |
| f229_center | 0.0134 | 0.0425 |
| route229_dw | 0.4247 | 0.8804 |
| x53 | 0.0499 | 0.2747 |
| x72 | 0.0775 | 0.1982 |
| L0t5:dw | 0.5497 | 0.4657 |

## By pair (all unclipped, MAE)

| pair | readout | engine | power | additive |
|---|---|---:|---:|---:|
| sf | g229_post | 0.2218 | 0.3649 | 0.3647 |
| sf | f229_mean3 | 0.0080 | 0.0077 | 0.0077 |

## Phase profiles (image means of change from control)

| pair | contrast | A phase | rel | g229_post meas / eng / pow | f229_mean3 meas / eng / pow |
|---|---:|---:|---:|---|---|
| sf | 0.12 | 0.5 | 0.8 | +0.374 / +0.616 / +0.426 | +0.013 / +0.017 / +0.016 |
| sf | 0.12 | 0.5 | 4 | +0.394 / +0.596 / +0.427 | +0.011 / +0.015 / +0.016 |

## Superposition tap sweep (descriptive; all unclipped)

| tap | MAE g229_post | MAE f229_mean3 | MAE x53 | MAE g229_pre | median rel. residual at tap | max abs residual |
|---|---:|---:|---:|---:|---:|---:|
| input | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 1.79e-07 |
| stem_bn | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 6.68e-06 |
| b1 | 0.0342 | 0.0021 | 0.0268 | 0.0486 | +0.3054 | 1.49e+00 |
| b2 | 0.0617 | 0.0033 | 0.0505 | 0.0825 | +0.4913 | 1.65e+00 |
| b12 | 0.2218 | 0.0080 | 0.0499 | 0.3485 | +0.5741 | 8.61e-01 |
| proj_bn | 0.2218 | 0.0080 | 0.0499 | 0.3485 | +0.5747 | 1.39e+00 |

Taps `input` and `stem_bn` are affine in pixels, so their residuals measure float rounding unless an arm clipped. `proj_bn` is affine in `b12`, so their predictions agree.

## Pixel accounting (final fed image; min / median / max)

| pair, contrast | joints | clipped | power mismatch fraction | taper cross fraction | P(B)/P(A) isolated | power-baseline scale |
|---|---:|---:|---|---|---|---|
| sf, 0.12 | 4 | 0 | -0.0005 / +0.0002 / +0.0009 | -0.0005 / +0.0002 / +0.0009 | +1.000 / +1.000 / +1.000 | +0.999 / +1.000 / +1.001 |

Shard digest `b7ebd7d806e36d79`. Predictions were sealed per cell before its joint forward; every prediction file's hash was re-verified when scoring.
