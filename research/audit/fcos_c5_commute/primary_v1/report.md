# FCOS C5 block-2 operation order

Development replay on 93 images. Correspondence rule `primary`, `bilinear` cross-grid alignment, recipient FPN routing fixed. A = align donor block-1 output, then run the recipient's block 2. B = run block 2 on the donor grid, then align its output. The teacher is the aligned donor block-3 output. Every arm uses the same candidates and the shared support of all natural and round-trip arms under both interpolations.

## Coverage

| Cohort | Recipient | Images | Cases kept/attempted | Candidate locations | Patch cells kept/total |
| --- | --- | ---: | ---: | ---: | ---: |
| neither | orig | 18/20 | 33/36 | 772 | 6666/9453 |
| neither | resize | 17/20 | 31/36 | 833 | 7445/10166 |
| resize_only | orig | 12/13 | 17/19 | 336 | 3391/4608 |
| resize_only | resize | 11/13 | 16/19 | 468 | 3569/5390 |

## Operation order at the person logits

R² is against the teacher, relative to predicting no change. Order error difference = R²(B) − R²(A). Positive values favor run-then-align. Round-trip values use the round-trip teacher and are normalized by the natural teacher's change.

| Cohort | Recipient | R² A | R² B | Order error diff | 95% CI | Round-trip diff | 95% CI | Natural − round trip | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.617 | +0.850 | +0.233 | [+0.107, +0.397] | +0.062 | [+0.020, +0.109] | +0.172 | [+0.041, +0.325] |
| neither | resize | +0.803 | +0.896 | +0.094 | [+0.023, +0.212] | +0.190 | [+0.033, +0.484] | -0.096 | [-0.294, +0.030] |
| resize_only | orig | -0.831 | +0.564 | +1.395 | [+0.031, +4.207] | +0.038 | [-0.003, +0.093] | +1.358 | [-0.001, +4.120] |
| resize_only | resize | +0.459 | +0.932 | +0.473 | [+0.045, +0.966] | +0.383 | [+0.071, +0.791] | +0.090 | [-0.067, +0.357] |

Direct gap between the orders, Σ(A − B)² over Σ(baseline − teacher)²:

| Cohort | Recipient | Natural gap | 95% CI | Round-trip gap | 95% CI | Difference | 95% CI | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.267 | [+0.149, +0.415] | +0.117 | [+0.028, +0.264] | +0.150 | [-0.020, +0.344] | -2.034 |
| neither | resize | +0.155 | [+0.076, +0.312] | +0.293 | [+0.076, +0.803] | -0.138 | [-0.508, +0.036] | -2.686 |
| resize_only | orig | +0.808 | [+0.138, +2.182] | +0.125 | [+0.039, +0.303] | +0.682 | [+0.088, +1.906] | -1.825 |
| resize_only | resize | +0.431 | [+0.059, +0.931] | +0.421 | [+0.060, +1.057] | +0.011 | [-0.163, +0.188] | -0.253 |

## Operation responsible for the gap

Error share = change in teacher error when the alignment point moves past that operation, over the natural teacher change (signed, telescopes to the order error difference). Gap share = squared size of that step over the squared A − B gap.

| Cohort | Recipient | Step | Error share | 95% CI | Round-trip error share | Logit gap share | Round-trip gap share | Block-2 gap share | Round-trip block-2 share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | relu1 | -0.112 | [-0.286, +0.038] | -0.100 | +1.722 | +0.595 | +0.814 | +0.521 |
| neither | orig | conv2 | +0.222 | [+0.066, +0.399] | +0.149 | +0.431 | +0.807 | +0.221 | +0.531 |
| neither | orig | relu2 | +0.047 | [-0.004, +0.107] | +0.015 | +0.120 | +0.108 | +0.154 | +0.213 |
| neither | orig | add | -0.000 | [-0.000, -0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | orig | relu_out | +0.077 | [-0.025, +0.225] | -0.002 | +0.762 | +0.205 | +0.370 | +0.347 |
| neither | resize | relu1 | +0.024 | [-0.092, +0.143] | +0.190 | +1.498 | +0.911 | +0.730 | +0.769 |
| neither | resize | conv2 | -0.141 | [-0.515, +0.010] | +0.013 | +0.718 | +0.192 | +0.156 | +0.192 |
| neither | resize | relu2 | +0.062 | [+0.001, +0.192] | +0.018 | +0.081 | +0.053 | +0.147 | +0.137 |
| neither | resize | add | +0.000 | [-0.000, +0.001] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | resize | relu_out | +0.148 | [+0.025, +0.413] | -0.031 | +1.390 | +0.228 | +0.350 | +0.244 |
| resize_only | orig | relu1 | +1.537 | [-0.033, +4.767] | -0.612 | +1.968 | +4.071 | +0.812 | +0.525 |
| resize_only | orig | conv2 | -0.169 | [-0.654, +0.109] | +0.614 | +0.359 | +3.180 | +0.239 | +0.524 |
| resize_only | orig | relu2 | -0.028 | [-0.157, +0.044] | +0.063 | +0.053 | +0.305 | +0.191 | +0.240 |
| resize_only | orig | add | +0.001 | [-0.000, +0.002] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | relu_out | +0.055 | [-0.184, +0.242] | -0.028 | +0.446 | +0.419 | +0.387 | +0.363 |
| resize_only | resize | relu1 | +0.401 | [+0.001, +0.846] | +0.347 | +0.944 | +0.790 | +0.733 | +0.777 |
| resize_only | resize | conv2 | +0.004 | [-0.065, +0.062] | +0.002 | +0.093 | +0.115 | +0.168 | +0.198 |
| resize_only | resize | relu2 | +0.043 | [-0.016, +0.125] | +0.034 | +0.043 | +0.034 | +0.170 | +0.150 |
| resize_only | resize | add | -0.000 | [-0.000, +0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu_out | +0.024 | [-0.014, +0.107] | -0.000 | +0.173 | +0.065 | +0.346 | +0.242 |

## Block-2 output

Squared A − B gap over the squared transferred change ‖B − recipient‖², on block-2 cells feeding the kept patch cells.

| Cohort | Recipient | Natural gap ratio | 95% CI | Round-trip gap ratio | 95% CI | Natural − round trip | 95% CI | Main path before final ReLU / gap | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.175 | [+0.161, +0.203] | +0.041 | [+0.032, +0.056] | +0.134 | [+0.127, +0.149] | +2.364 | -0.560 |
| neither | resize | +0.151 | [+0.128, +0.205] | +0.095 | [+0.073, +0.140] | +0.056 | [+0.050, +0.066] | +2.392 | -0.384 |
| resize_only | orig | +0.176 | [+0.164, +0.194] | +0.044 | [+0.038, +0.052] | +0.132 | [+0.123, +0.145] | +2.380 | -0.628 |
| resize_only | resize | +0.160 | [+0.137, +0.204] | +0.106 | [+0.085, +0.135] | +0.054 | [+0.040, +0.073] | +2.444 | -0.417 |

## Threshold outcomes (secondary)

Changed = success at 0.50 differs from the untouched recipient. For resize-only cases this is a rescue on the original recipient and a reversal on the resized recipient.

| Cohort | Recipient | A | B | Teacher | A only | B only | Round-trip A | Round-trip B | Mean score B − A | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | 0/33 | 0/33 | 0/33 | 0 | 0 | 0 | 0 | -0.003 | [-0.006, +0.002] |
| neither | resize | 4/31 | 3/31 | 3/31 | 1 | 0 | 1 | 1 | -0.006 | [-0.043, +0.030] |
| resize_only | orig | 1/17 | 2/17 | 2/17 | 0 | 1 | 0 | 0 | +0.004 | [-0.007, +0.019] |
| resize_only | resize | 6/16 | 5/16 | 5/16 | 2 | 1 | 4 | 5 | +0.006 | [-0.007, +0.028] |

## Translation control (original-size recipient)

| Cohort | Cases kept/attempted | Patch cells | RMS teacher effect | R² A | R² B | Logit gap | Block-2 gap ratio | Changed A/B/teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | 33/33 | 6666/9483 | +0.030 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |
| resize_only | 17/17 | 3391/4455 | +0.029 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |

## Checks

Native and replay checks: `{"backbone_runs": 50, "routing_2x_checks": 50, "native_block2_exact": 50, "classification_exact": 100, "baseline_replay_exact": 97, "replays_fixed": 1605, "skip_swap_exact": 50, "translation_runs": 25, "linear_step_max_rel": 0.0004402256163302809, "pointwise_relu_step_max_rel_bilinear": 0.8430012464523315, "pointwise_relu_step_max_rel_nearest": 0.0, "main_swap_vs_add_arm_max_rel": 2.6832580601876543e-07, "identity_values_max_rel": 2.8120809929532697e-06, "identity_block2_max_rel": 0.0001262472360394895, "identity_logit_max_abs": 0.0016374588012695312, "translation_block2_max_rel": 0.0}`

Synthetic checks: `{"constant_bilinear": 2.0694046122970517e-15, "linear_bilinear": 7.944354786538086e-16, "relu_steps_bilinear": 0.18986627395772296, "conv2_step_bilinear": 0.030406198954791932, "locality_bilinear": 0.0, "identity_values_bilinear": 9.399368610280956e-16, "identity_block_bilinear": 9.395383370148817e-16, "constant_nearest": 2.4343804286404766e-15, "linear_nearest": 8.699215376935658e-16, "relu_steps_nearest": 0.0, "conv2_step_nearest": 0.12227252046933161, "locality_nearest": 0.0, "identity_values_nearest": 0.0, "identity_block_nearest": 0.0, "shift_sampler_bilinear": 1.4543496296565459e-15, "shift_sampler_nearest": 0.0, "shift_interior": 9.547439519926513e-16, "shift_padding_rim": 0.43702049542139004}`

Whole-side support: `{"orig": {"support_cells": 17804, "c5_cells": 22130, "cells": 17804, "change": 185669.67308553436, "gap": 35805.676213703955, "rt_gap": 10043.078432129505}, "resize": {"support_cells": 24472, "c5_cells": 31590, "cells": 24472, "change": 305823.8618707488, "gap": 63920.00914879823, "rt_gap": 43988.663279122695}, "translation": {"support_cells": 17804, "c5_cells": 22130, "cells": 17804, "change": 13156.962205533788, "gap": 0.0, "rt_gap": 0}}`

## Limits

- The 93 images are the reused development split from earlier FCOS FPN and C5 replays. Intervals resample images and are descriptive. They are not held-out estimates.
- Both orders use the same deterministic block-2 weights. A gap between them shows that block 2 does not commute with this grid mapping. It does not show that block 2 creates the natural resize signal.
- Part of the conv2 term is unavoidable: the recipient's 3×3 stencil spans about 1.2 times more or less of the original image than the donor's. A better resampler would not remove that part.
- The round-trip control applies two resamplings and has no natural change. It bounds what resampling and grid mismatch produce on their own, but it is not an exact null for a single transfer.
- Step terms telescope in the fixed order of the bottleneck. Later steps are evaluated after earlier operations ran on the donor grid. A large cross-step share means the operations interact. In that case no single step should be named as the cause.
- Only P3/P4 receive the C5 change. GroupNorm moments, centerness, boxes and unselected logits stay fixed. Only selected person logits reach postprocessing. Threshold flips are secondary to the logit measures.
- The translation control shifts the normalized input by one C5 stride (32 px) with zero fill at the original size. Interior cells are aligned by indexing. This is a different image intervention from resizing.
