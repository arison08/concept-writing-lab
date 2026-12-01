# Two-grating phase engine: discovery phases, `cuda_smoke_v1`

Run `research/audit/phase_runs/two_grating_phase__discovery__discovery_cuda_smoke_v1`. 2 images, 64 joint arms (31 with clipping in any of their arms). Relative phases (eighths) [0, 2, 4, 6], A phases [0]. Engine = superposition at `b12` propagated through the saved detector. Errors are prediction minus the measured joint arm; image-weighted, image-bootstrap intervals (200 reps).

**Smoke run: plumbing and checks only.** Two images give no usable intervals; nothing here selects or tunes the frozen evaluation.

**Checks:** all passed. Pixel-affine additivity |J − (A + B − C)| on unclipped arms: input 1.79e-07, stem_bn 6.68e-06; on clipped arms (expected to fail): input 2.26e-01, stem_bn 2.38e+00. Input-tap propagation versus the real joint forward 1.24e-05; b12 versus proj_bn 5.72e-06; worst identity propagation 0.00e+00; hooks left 0; sentinel drift 0.00e+00.

## Gate-informative joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 25 | 0.0992 | +0.856 | +0.863 | +0.761 |
| g229_post | power | 25 | 0.2759 | +0.711 | +0.832 | -0.001 |
| g229_post | additive | 25 | 0.2710 | +0.738 | +0.876 | +0.699 |
| f229_mean3 | tap:b12 | 25 | 0.0082 | +0.766 | +0.855 | +0.699 |
| f229_mean3 | power | 25 | 0.0083 | +0.722 | +0.775 | +0.000 |
| f229_mean3 | additive | 25 | 0.0082 | +0.770 | +0.862 | +0.696 |
| g229_pre | tap:b12 | 25 | 0.2989 | +0.738 | +0.837 | +0.747 |
| g229_pre | power | 25 | 0.3053 | +0.701 | +0.771 | -0.001 |
| g229_pre | additive | 25 | 0.3003 | +0.742 | +0.852 | +0.743 |
| z229_center | tap:b12 | 25 | 0.0300 | +0.733 | +0.836 | +0.201 |
| z229_center | power | 25 | 0.0300 | +0.717 | +0.811 | +0.000 |
| z229_center | additive | 25 | 0.0300 | +0.733 | +0.836 | +0.201 |
| route229_dw | tap:b12 | 25 | 0.1155 | +0.856 | +0.863 | +0.761 |
| route229_dw | power | 25 | 0.3213 | +0.711 | +0.832 | -0.001 |
| route229_dw | additive | 25 | 0.3156 | +0.738 | +0.876 | +0.699 |
| x53 | tap:b12 | 25 | 0.0572 | +0.870 | +0.892 | +0.685 |
| x53 | power | 25 | 0.0595 | +0.822 | +0.841 | +0.002 |
| x53 | additive | 25 | 0.0572 | +0.870 | +0.892 | +0.685 |
| x72 | tap:b12 | 25 | 0.0759 | +0.799 | +0.896 | +0.451 |
| x72 | power | 25 | 0.0757 | +0.782 | +0.870 | -0.003 |
| x72 | additive | 25 | 0.0759 | +0.799 | +0.896 | +0.451 |
| L0t5:dw | tap:b12 | 25 | 0.5531 | +0.462 | +0.699 | +0.388 |
| L0t5:dw | power | 25 | 0.4812 | +0.511 | +0.497 | +0.001 |
| L0t5:dw | additive | 25 | 0.4715 | +0.556 | +0.552 | +0.461 |
| L0t5:person_margin | tap:b12 | 25 | 0.3751 | -0.852 | +0.006 | +0.319 |
| L0t5:person_margin | power | 25 | 0.2902 | -0.036 | +0.481 | +0.000 |
| L0t5:person_margin | additive | 25 | 0.2848 | +0.088 | +0.608 | +0.327 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.1767 [-0.3546, +0.0012] | -0.1717 [-0.3546, +0.0111] |
| f229_mean3 | -0.0002 [-0.0004, +0.0000] | -0.0000 [-0.0004, +0.0003] |
| g229_pre | -0.0063 [-0.0138, +0.0012] | -0.0014 [-0.0138, +0.0111] |
| z229_center | -0.0001 [-0.0006, +0.0005] | -0.0000 [-0.0000, +0.0000] |
| route229_dw | -0.2058 [-0.4129, +0.0014] | -0.2000 [-0.4129, +0.0129] |
| x53 | -0.0023 [-0.0029, -0.0018] | -0.0000 [-0.0000, -0.0000] |
| x72 | +0.0002 [-0.0000, +0.0004] | -0.0000 [-0.0000, -0.0000] |
| L0t5:dw | +0.0719 [-0.1639, +0.3077] | +0.0816 [-0.1840, +0.3472] |
| L0t5:person_margin | +0.0849 [+0.0382, +0.1315] | +0.0903 [+0.0498, +0.1308] |

## All unclipped joint arms

| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |
|---|---|---:|---:|---:|---:|---:|
| g229_post | tap:b12 | 33 | 0.0985 | +0.859 | +0.878 | +0.761 |
| g229_post | power | 33 | 0.1866 | +0.715 | +0.749 | -0.001 |
| g229_post | additive | 33 | 0.1816 | +0.742 | +0.788 | +0.699 |
| f229_mean3 | tap:b12 | 33 | 0.0092 | +0.649 | +0.803 | +0.624 |
| f229_mean3 | power | 33 | 0.0095 | +0.587 | +0.694 | +0.000 |
| f229_mean3 | additive | 33 | 0.0093 | +0.638 | +0.805 | +0.619 |
| g229_pre | tap:b12 | 33 | 0.3457 | +0.523 | +0.762 | +0.557 |
| g229_pre | power | 33 | 0.3547 | +0.468 | +0.688 | -0.001 |
| g229_pre | additive | 33 | 0.3497 | +0.503 | +0.766 | +0.546 |
| z229_center | tap:b12 | 33 | 0.0390 | +0.502 | +0.668 | +0.137 |
| z229_center | power | 33 | 0.0392 | +0.487 | +0.639 | +0.000 |
| z229_center | additive | 33 | 0.0390 | +0.502 | +0.668 | +0.137 |
| route229_dw | tap:b12 | 33 | 0.1148 | +0.859 | +0.878 | +0.761 |
| route229_dw | power | 33 | 0.2173 | +0.715 | +0.749 | -0.001 |
| route229_dw | additive | 33 | 0.2115 | +0.742 | +0.788 | +0.699 |
| x53 | tap:b12 | 33 | 0.0495 | +0.860 | +0.897 | +0.720 |
| x53 | power | 33 | 0.0639 | +0.778 | +0.815 | +0.000 |
| x53 | additive | 33 | 0.0495 | +0.860 | +0.897 | +0.720 |
| x72 | tap:b12 | 33 | 0.0851 | +0.741 | +0.886 | +0.575 |
| x72 | power | 33 | 0.0849 | +0.719 | +0.843 | -0.003 |
| x72 | additive | 33 | 0.0851 | +0.741 | +0.886 | +0.575 |
| L0t5:dw | tap:b12 | 33 | 0.4100 | +0.471 | +0.621 | +0.370 |
| L0t5:dw | power | 33 | 0.5280 | +0.352 | +0.444 | +0.001 |
| L0t5:dw | additive | 33 | 0.5282 | +0.394 | +0.498 | +0.432 |
| L0t5:person_margin | tap:b12 | 33 | 0.3607 | +0.583 | +0.784 | +0.391 |
| L0t5:person_margin | power | 33 | 0.2969 | +0.689 | +0.853 | -0.003 |
| L0t5:person_margin | additive | 33 | 0.2944 | +0.719 | +0.887 | +0.326 |

| readout | engine − power MAE | engine − additive MAE |
|---|---|---|
| g229_post | -0.0881 [-0.1773, +0.0012] | -0.0831 [-0.1773, +0.0111] |
| f229_mean3 | -0.0004 [-0.0007, +0.0000] | -0.0001 [-0.0005, +0.0003] |
| g229_pre | -0.0090 [-0.0192, +0.0012] | -0.0041 [-0.0192, +0.0111] |
| z229_center | -0.0002 [-0.0006, +0.0002] | +0.0000 [-0.0000, +0.0000] |
| route229_dw | -0.1026 [-0.2065, +0.0014] | -0.0968 [-0.2065, +0.0129] |
| x53 | -0.0143 [-0.0269, -0.0018] | -0.0000 [-0.0000, +0.0000] |
| x72 | +0.0002 [-0.0000, +0.0004] | -0.0000 [-0.0000, -0.0000] |
| L0t5:dw | -0.1180 [-0.1639, -0.0721] | -0.1182 [-0.1840, -0.0524] |
| L0t5:person_margin | +0.0637 [-0.0040, +0.1315] | +0.0663 [+0.0018, +0.1308] |

## Interaction size (all unclipped)

| readout | mean abs interaction J − A − B + C | mean abs joint change J − C |
|---|---:|---:|
| g229_post | 0.1816 | 0.3197 |
| f229_mean3 | 0.0093 | 0.0154 |
| g229_pre | 0.3497 | 0.4828 |
| z229_center | 0.0390 | 0.0525 |
| route229_dw | 0.2115 | 0.3723 |
| x53 | 0.0495 | 0.1696 |
| x72 | 0.0851 | 0.1966 |
| L0t5:dw | 0.5282 | 0.7153 |
| L0t5:person_margin | 0.2944 | 0.6183 |

## By pair (all unclipped, MAE)

| pair | readout | engine | power | additive |
|---|---|---:|---:|---:|
| ori | g229_post | 0.0843 | 0.1724 | 0.1745 |
| ori | f229_mean3 | 0.0090 | 0.0093 | 0.0091 |
| sf | g229_post | 0.1111 | 0.1987 | 0.1875 |
| sf | f229_mean3 | 0.0093 | 0.0096 | 0.0094 |

## Phase profiles (image means of change from control)

| pair | contrast | A phase | rel | g229_post meas / eng / pow | f229_mean3 meas / eng / pow |
|---|---:|---:|---:|---|---|
| ori | 0.12 | 0 | 0 | +0.052 / +0.090 / -0.008 | -0.001 / -0.007 / -0.011 |
| ori | 0.12 | 0 | 2 | -0.044 / +0.053 / -0.008 | -0.012 / -0.013 / -0.011 |
| ori | 0.12 | 0 | 4 | -0.035 / +0.080 / -0.008 | -0.012 / -0.014 / -0.011 |
| ori | 0.12 | 0 | 6 | +0.100 / +0.127 / -0.008 | -0.004 / -0.010 / -0.011 |
| sf | 0.12 | 0 | 0 | +0.232 / +0.325 / +0.219 | +0.002 / +0.000 / -0.000 |
| sf | 0.12 | 0 | 2 | +0.193 / +0.297 / +0.219 | +0.002 / +0.001 / -0.000 |
| sf | 0.12 | 0 | 4 | +0.185 / +0.292 / +0.219 | +0.005 / +0.000 / -0.000 |
| sf | 0.12 | 0 | 6 | +0.258 / +0.335 / +0.219 | +0.003 / -0.000 / -0.000 |
| sf | 0.24 | 0 | 4 | -0.095 / +0.112 / +0.155 | -0.007 / +0.003 / +0.005 |

## Superposition tap sweep (descriptive; all unclipped)

| tap | MAE g229_post | MAE f229_mean3 | MAE x53 | MAE g229_pre | median rel. residual at tap | max abs residual |
|---|---:|---:|---:|---:|---:|---:|
| input | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 1.79e-07 |
| stem_bn | 0.0000 | 0.0000 | 0.0000 | 0.0000 | +0.0000 | 6.68e-06 |
| b0 | 0.0152 | 0.0011 | 0.0114 | 0.0300 | +0.1305 | 2.56e+00 |
| b1 | 0.0198 | 0.0015 | 0.0301 | 0.0425 | +0.2832 | 2.31e+00 |
| b2 | 0.0485 | 0.0028 | 0.0561 | 0.0848 | +0.4690 | 1.79e+00 |
| b3 | 0.0575 | 0.0035 | 0.0671 | 0.1028 | +0.4906 | 3.16e+00 |
| b4 | 0.0544 | 0.0047 | 0.0572 | 0.1607 | +0.5140 | 2.09e+00 |
| b5 | 0.0686 | 0.0051 | 0.0716 | 0.1695 | +0.5489 | 2.34e+00 |
| b6 | 0.0850 | 0.0064 | 0.0646 | 0.2081 | +0.5510 | 3.08e+00 |
| b7 | 0.0419 | 0.0067 | 0.0810 | 0.2225 | +0.5569 | 1.64e+00 |
| b8 | 0.0494 | 0.0049 | 0.0600 | 0.1906 | +0.5417 | 1.53e+00 |
| b9 | 0.0632 | 0.0083 | 0.0580 | 0.2861 | +0.5598 | 1.56e+00 |
| b10 | 0.0624 | 0.0143 | 0.0943 | 0.4543 | +0.5687 | 1.98e+00 |
| b11 | 0.0915 | 0.0103 | 0.0539 | 0.3688 | +0.5610 | 6.99e-01 |
| b12 | 0.0985 | 0.0092 | 0.0495 | 0.3457 | +0.5435 | 9.40e-01 |
| proj_bn | 0.0985 | 0.0092 | 0.0495 | 0.3457 | +0.5354 | 1.44e+00 |

Taps `input` and `stem_bn` are affine in pixels, so their residuals measure float rounding unless an arm clipped. `proj_bn` is affine in `b12`, so their predictions agree.

## Pixel accounting (final fed image; min / median / max)

| pair, contrast | joints | clipped | power mismatch fraction | taper cross fraction | P(B)/P(A) isolated | power-baseline scale |
|---|---:|---:|---|---|---|---|
| ori, 0.12 | 16 | 0 | -0.0004 / -0.0000 / +0.0004 | -0.0004 / -0.0000 / +0.0004 | +1.000 / +1.000 / +1.000 | +0.999 / +1.000 / +1.000 |
| ori, 0.24 | 16 | 16 | -0.0211 / -0.0056 / -0.0000 | -0.0004 / -0.0000 / +0.0004 | +1.000 / +1.000 / +1.000 | +0.979 / +0.994 / +1.000 |
| sf, 0.12 | 16 | 0 | -0.0010 / +0.0000 / +0.0010 | -0.0010 / +0.0000 / +0.0010 | +1.000 / +1.000 / +1.000 | +0.999 / +1.000 / +1.001 |
| sf, 0.24 | 16 | 15 | -0.0224 / -0.0042 / +0.0010 | -0.0010 / +0.0000 / +0.0010 | +1.000 / +1.000 / +1.000 | +0.978 / +0.996 / +1.001 |

## Clipped joint arms (excluded above)

| readout | predictor | n | MAE |
|---|---|---:|---:|
| g229_post | tap:b12 | 31 | 0.3618 |
| g229_post | additive | 31 | 0.4170 |
| g229_post | power | 31 | 0.4198 |
| f229_mean3 | tap:b12 | 31 | 0.0154 |
| f229_mean3 | additive | 31 | 0.0150 |
| f229_mean3 | power | 31 | 0.0159 |

Shard digest `eca36ebcbc9f05ac`. Predictions were sealed per cell before its joint forward; every prediction file's hash was re-verified when scoring.
