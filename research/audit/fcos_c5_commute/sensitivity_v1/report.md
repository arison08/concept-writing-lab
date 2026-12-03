# FCOS C5 block-2 operation order

Development replay on 93 images. Correspondence rule `sensitivity`, `bilinear` cross-grid alignment, recipient FPN routing fixed. A = align donor block-1 output, then run the recipient's block 2. B = run block 2 on the donor grid, then align its output. The teacher is the aligned donor block-3 output. Every arm uses the same candidates and the shared support of all natural and round-trip arms under both interpolations.

## Coverage

| Cohort | Recipient | Images | Cases kept/attempted | Candidate locations | Patch cells kept/total |
| --- | --- | ---: | ---: | ---: | ---: |
| neither | orig | 14/16 | 24/27 | 565 | 5208/6873 |
| neither | resize | 13/16 | 22/27 | 617 | 5756/7485 |
| resize_only | orig | 9/11 | 11/13 | 186 | 1834/2722 |
| resize_only | resize | 8/11 | 10/13 | 251 | 1872/3152 |

## Operation order at the person logits

R² is against the teacher, relative to predicting no change. Order error difference = R²(B) − R²(A). Positive values favor run-then-align. Round-trip values use the round-trip teacher and are normalized by the natural teacher's change.

| Cohort | Recipient | R² A | R² B | Order error diff | 95% CI | Round-trip diff | 95% CI | Natural − round trip | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.635 | +0.865 | +0.229 | [+0.095, +0.432] | +0.048 | [+0.005, +0.102] | +0.182 | [+0.062, +0.362] |
| neither | resize | +0.809 | +0.908 | +0.099 | [+0.017, +0.247] | +0.199 | [+0.019, +0.548] | -0.101 | [-0.331, +0.043] |
| resize_only | orig | +0.575 | +0.723 | +0.148 | [-0.108, +0.723] | +0.043 | [-0.009, +0.162] | +0.105 | [-0.199, +0.631] |
| resize_only | resize | +0.844 | +0.950 | +0.106 | [+0.009, +0.622] | +0.143 | [+0.023, +0.612] | -0.038 | [-0.150, +0.161] |

Direct gap between the orders, Σ(A − B)² over Σ(baseline − teacher)²:

| Cohort | Recipient | Natural gap | 95% CI | Round-trip gap | 95% CI | Difference | 95% CI | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.268 | [+0.118, +0.490] | +0.108 | [+0.015, +0.276] | +0.160 | [-0.027, +0.411] | -2.155 |
| neither | resize | +0.166 | [+0.077, +0.357] | +0.326 | [+0.075, +0.942] | -0.160 | [-0.608, +0.042] | -2.690 |
| resize_only | orig | +0.225 | [+0.116, +0.422] | +0.083 | [+0.036, +0.180] | +0.142 | [+0.048, +0.285] | -3.662 |
| resize_only | resize | +0.091 | [+0.021, +0.358] | +0.112 | [+0.031, +0.508] | -0.021 | [-0.199, +0.049] | -1.010 |

## Operation responsible for the gap

Error share = change in teacher error when the alignment point moves past that operation, over the natural teacher change (signed, telescopes to the order error difference). Gap share = squared size of that step over the squared A − B gap.

| Cohort | Recipient | Step | Error share | 95% CI | Round-trip error share | Logit gap share | Round-trip gap share | Block-2 gap share | Round-trip block-2 share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | relu1 | -0.111 | [-0.280, +0.041] | -0.099 | +1.788 | +0.669 | +0.823 | +0.548 |
| neither | orig | conv2 | +0.245 | [+0.072, +0.461] | +0.137 | +0.473 | +0.841 | +0.223 | +0.530 |
| neither | orig | relu2 | +0.052 | [+0.001, +0.111] | +0.016 | +0.111 | +0.126 | +0.151 | +0.214 |
| neither | orig | add | -0.000 | [-0.000, -0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | orig | relu_out | +0.043 | [-0.045, +0.172] | -0.006 | +0.783 | +0.235 | +0.363 | +0.346 |
| neither | resize | relu1 | +0.044 | [-0.083, +0.207] | +0.218 | +1.507 | +0.905 | +0.746 | +0.788 |
| neither | resize | conv2 | -0.173 | [-0.630, -0.009] | +0.007 | +0.738 | +0.180 | +0.153 | +0.188 |
| neither | resize | relu2 | +0.067 | [-0.003, +0.222] | +0.019 | +0.081 | +0.051 | +0.145 | +0.133 |
| neither | resize | add | +0.000 | [+0.000, +0.001] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | resize | relu_out | +0.160 | [+0.031, +0.467] | -0.046 | +1.365 | +0.206 | +0.336 | +0.235 |
| resize_only | orig | relu1 | +0.026 | [-0.360, +0.943] | -0.017 | +2.202 | +1.368 | +0.792 | +0.508 |
| resize_only | orig | conv2 | +0.096 | [-0.026, +0.233] | +0.089 | +0.777 | +0.928 | +0.260 | +0.536 |
| resize_only | orig | relu2 | +0.050 | [-0.068, +0.130] | -0.001 | +0.201 | +0.173 | +0.203 | +0.250 |
| resize_only | orig | add | -0.000 | [-0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | relu_out | -0.024 | [-0.274, +0.108] | -0.028 | +1.481 | +0.449 | +0.393 | +0.361 |
| resize_only | resize | relu1 | +0.073 | [-0.135, +0.467] | +0.121 | +0.860 | +1.047 | +0.718 | +0.765 |
| resize_only | resize | conv2 | +0.025 | [-0.004, +0.063] | +0.009 | +0.270 | +0.452 | +0.177 | +0.202 |
| resize_only | resize | relu2 | -0.009 | [-0.077, +0.012] | +0.013 | +0.134 | +0.131 | +0.184 | +0.156 |
| resize_only | resize | add | +0.000 | [-0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu_out | +0.017 | [-0.016, +0.221] | +0.000 | +0.745 | +0.232 | +0.350 | +0.243 |

## Block-2 output

Squared A − B gap over the squared transferred change ‖B − recipient‖², on block-2 cells feeding the kept patch cells.

| Cohort | Recipient | Natural gap ratio | 95% CI | Round-trip gap ratio | 95% CI | Natural − round trip | 95% CI | Main path before final ReLU / gap | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.177 | [+0.160, +0.212] | +0.042 | [+0.032, +0.057] | +0.135 | [+0.126, +0.156] | +2.401 | -0.560 |
| neither | resize | +0.160 | [+0.132, +0.222] | +0.103 | [+0.076, +0.154] | +0.057 | [+0.048, +0.070] | +2.452 | -0.380 |
| resize_only | orig | +0.176 | [+0.166, +0.192] | +0.047 | [+0.042, +0.054] | +0.128 | [+0.120, +0.140] | +2.392 | -0.649 |
| resize_only | resize | +0.168 | [+0.140, +0.205] | +0.114 | [+0.097, +0.139] | +0.054 | [+0.037, +0.075] | +2.432 | -0.429 |

## Threshold outcomes (secondary)

Changed = success at 0.50 differs from the untouched recipient. For resize-only cases this is a rescue on the original recipient and a reversal on the resized recipient.

| Cohort | Recipient | A | B | Teacher | A only | B only | Round-trip A | Round-trip B | Mean score B − A | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | 0/24 | 0/24 | 0/24 | 0 | 0 | 0 | 0 | -0.003 | [-0.043, +0.037] |
| neither | resize | 2/22 | 2/22 | 2/22 | 0 | 0 | 0 | 0 | +0.007 | [-0.024, +0.050] |
| resize_only | orig | 0/11 | 0/11 | 0/11 | 0 | 0 | 0 | 0 | -0.004 | [-0.011, +0.002] |
| resize_only | resize | 2/10 | 1/10 | 1/10 | 1 | 0 | 1 | 2 | +0.002 | [-0.007, +0.011] |

## Translation control (original-size recipient)

| Cohort | Cases kept/attempted | Patch cells | RMS teacher effect | R² A | R² B | Logit gap | Block-2 gap ratio | Changed A/B/teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | 24/24 | 5208/6903 | +0.022 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |
| resize_only | 11/11 | 1834/2568 | +0.033 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |

## Checks

Native and replay checks: `{"backbone_runs": 46, "routing_2x_checks": 46, "native_block2_exact": 46, "classification_exact": 92, "baseline_replay_exact": 67, "replays_fixed": 1110, "skip_swap_exact": 46, "translation_runs": 23, "linear_step_max_rel": 0.0004402256163302809, "pointwise_relu_step_max_rel_bilinear": 0.8430012464523315, "pointwise_relu_step_max_rel_nearest": 0.0, "main_swap_vs_add_arm_max_rel": 2.6832580601876543e-07, "identity_values_max_rel": 2.8120809929532697e-06, "identity_block2_max_rel": 0.0001262472360394895, "identity_logit_max_abs": 0.0015010833740234375, "translation_block2_max_rel": 0.0}`

Synthetic checks: `{"constant_bilinear": 2.0694046122970517e-15, "linear_bilinear": 7.944354786538086e-16, "relu_steps_bilinear": 0.18986627395772296, "conv2_step_bilinear": 0.030406198954791932, "locality_bilinear": 0.0, "identity_values_bilinear": 9.399368610280956e-16, "identity_block_bilinear": 9.395383370148817e-16, "constant_nearest": 2.4343804286404766e-15, "linear_nearest": 8.699215376935658e-16, "relu_steps_nearest": 0.0, "conv2_step_nearest": 0.12227252046933161, "locality_nearest": 0.0, "identity_values_nearest": 0.0, "identity_block_nearest": 0.0, "shift_sampler_bilinear": 1.4543496296565459e-15, "shift_sampler_nearest": 0.0, "shift_interior": 9.547439519926513e-16, "shift_padding_rim": 0.43702049542139004}`

Whole-side support: `{"orig": {"support_cells": 16352, "c5_cells": 20330, "cells": 16352, "change": 171101.24702677305, "gap": 33099.63170516787, "rt_gap": 9309.056261287265}, "resize": {"support_cells": 22496, "c5_cells": 29040, "cells": 22496, "change": 281978.9555552127, "gap": 58923.05723082949, "rt_gap": 40514.047904944426}, "translation": {"support_cells": 16352, "c5_cells": 20330, "cells": 16352, "change": 12013.537880456928, "gap": 0.0, "rt_gap": 0}}`

## Limits

- The 93 images are the reused development split from earlier FCOS FPN and C5 replays. Intervals resample images and are descriptive. They are not held-out estimates.
- Both orders use the same deterministic block-2 weights. A gap between them shows that block 2 does not commute with this grid mapping. It does not show that block 2 creates the natural resize signal.
- Part of the conv2 term is unavoidable: the recipient's 3×3 stencil spans about 1.2 times more or less of the original image than the donor's. A better resampler would not remove that part.
- The round-trip control applies two resamplings and has no natural change. It bounds what resampling and grid mismatch produce on their own, but it is not an exact null for a single transfer.
- Step terms telescope in the fixed order of the bottleneck. Later steps are evaluated after earlier operations ran on the donor grid. A large cross-step share means the operations interact. In that case no single step should be named as the cause.
- Only P3/P4 receive the C5 change. GroupNorm moments, centerness, boxes and unselected logits stay fixed. Only selected person logits reach postprocessing. Threshold flips are secondary to the logit measures.
- The translation control shifts the normalized input by one C5 stride (32 px) with zero fill at the original size. Interior cells are aligned by indexing. This is a different image intervention from resizing.
