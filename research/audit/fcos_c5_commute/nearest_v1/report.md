# FCOS C5 block-2 operation order

Development replay on 93 images. Correspondence rule `primary`, `nearest` cross-grid alignment, recipient FPN routing fixed. A = align donor block-1 output, then run the recipient's block 2. B = run block 2 on the donor grid, then align its output. The teacher is the aligned donor block-3 output. Every arm uses the same candidates and the shared support of all natural and round-trip arms under both interpolations.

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
| neither | orig | +0.740 | +0.919 | +0.179 | [+0.092, +0.272] | +0.083 | [+0.015, +0.161] | +0.096 | [+0.042, +0.149] |
| neither | resize | +0.861 | +0.946 | +0.085 | [+0.044, +0.132] | +0.279 | [+0.101, +0.551] | -0.194 | [-0.425, -0.033] |
| resize_only | orig | +0.830 | +0.964 | +0.133 | [+0.047, +0.641] | +0.192 | [+0.018, +0.284] | -0.059 | [-0.213, +0.584] |
| resize_only | resize | +0.880 | +0.882 | +0.002 | [-0.147, +0.117] | +0.131 | [+0.012, +0.324] | -0.128 | [-0.383, +0.087] |

Direct gap between the orders, Σ(A − B)² over Σ(baseline − teacher)²:

| Cohort | Recipient | Natural gap | 95% CI | Round-trip gap | 95% CI | Difference | 95% CI | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.195 | [+0.108, +0.276] | +0.101 | [+0.037, +0.170] | +0.093 | [+0.052, +0.130] | -0.000 |
| neither | resize | +0.152 | [+0.053, +0.323] | +0.241 | [+0.139, +0.393] | -0.089 | [-0.168, -0.036] | -0.000 |
| resize_only | orig | +0.108 | [+0.048, +0.437] | +0.225 | [+0.029, +0.327] | -0.117 | [-0.252, +0.325] | -0.001 |
| resize_only | resize | +0.115 | [+0.042, +0.252] | +0.261 | [+0.056, +0.598] | -0.145 | [-0.391, +0.034] | +0.000 |

## Operation responsible for the gap

Error share = change in teacher error when the alignment point moves past that operation, over the natural teacher change (signed, telescopes to the order error difference). Gap share = squared size of that step over the squared A − B gap.

| Cohort | Recipient | Step | Error share | 95% CI | Round-trip error share | Logit gap share | Round-trip gap share | Block-2 gap share | Round-trip block-2 share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | relu1 | -0.000 | [-0.000, -0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | orig | conv2 | +0.179 | [+0.092, +0.272] | +0.083 | +1.000 | +1.000 | +1.000 | +1.000 |
| neither | orig | relu2 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | orig | add | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | orig | relu_out | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | resize | relu1 | -0.000 | [-0.000, +0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | resize | conv2 | +0.085 | [+0.044, +0.132] | +0.279 | +1.000 | +1.000 | +1.000 | +1.000 |
| neither | resize | relu2 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | resize | add | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| neither | resize | relu_out | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | relu1 | -0.000 | [-0.000, +0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | conv2 | +0.133 | [+0.047, +0.641] | +0.192 | +1.001 | +1.001 | +1.000 | +1.000 |
| resize_only | orig | relu2 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | add | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | relu_out | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu1 | -0.000 | [-0.000, +0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | conv2 | +0.002 | [-0.147, +0.117] | +0.131 | +1.000 | +1.000 | +1.000 | +1.000 |
| resize_only | resize | relu2 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | add | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu_out | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |

## Block-2 output

Squared A − B gap over the squared transferred change ‖B − recipient‖², on block-2 cells feeding the kept patch cells.

| Cohort | Recipient | Natural gap ratio | 95% CI | Round-trip gap ratio | 95% CI | Natural − round trip | 95% CI | Main path before final ReLU / gap | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | +0.123 | [+0.109, +0.148] | +0.068 | [+0.061, +0.085] | +0.055 | [+0.045, +0.069] | +3.346 | -0.000 |
| neither | resize | +0.099 | [+0.084, +0.132] | +0.114 | [+0.100, +0.148] | -0.015 | [-0.022, -0.007] | +3.457 | -0.000 |
| resize_only | orig | +0.136 | [+0.116, +0.170] | +0.073 | [+0.062, +0.089] | +0.063 | [+0.049, +0.086] | +3.322 | -0.000 |
| resize_only | resize | +0.108 | [+0.088, +0.144] | +0.129 | [+0.108, +0.162] | -0.020 | [-0.031, -0.005] | +3.393 | -0.000 |

## Threshold outcomes (secondary)

Changed = success at 0.50 differs from the untouched recipient. For resize-only cases this is a rescue on the original recipient and a reversal on the resized recipient.

| Cohort | Recipient | A | B | Teacher | A only | B only | Round-trip A | Round-trip B | Mean score B − A | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | 0/33 | 0/33 | 0/33 | 0 | 0 | 0 | 0 | -0.009 | [-0.037, +0.005] |
| neither | resize | 4/31 | 4/31 | 3/31 | 0 | 0 | 2 | 1 | +0.020 | [-0.002, +0.057] |
| resize_only | orig | 4/17 | 3/17 | 3/17 | 1 | 0 | 0 | 0 | +0.005 | [-0.005, +0.014] |
| resize_only | resize | 5/16 | 4/16 | 5/16 | 1 | 0 | 3 | 3 | +0.009 | [-0.002, +0.020] |

## Translation control (original-size recipient)

| Cohort | Cases kept/attempted | Patch cells | RMS teacher effect | R² A | R² B | Logit gap | Block-2 gap ratio | Changed A/B/teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | 33/33 | 6666/9483 | +0.030 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |
| resize_only | 17/17 | 3391/4455 | +0.029 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |

## Checks

Native and replay checks: `{"backbone_runs": 50, "routing_2x_checks": 50, "native_block2_exact": 50, "classification_exact": 100, "baseline_replay_exact": 97, "replays_fixed": 1605, "skip_swap_exact": 50, "translation_runs": 25, "linear_step_max_rel": 0.0002243650087621063, "pointwise_relu_step_max_rel_bilinear": 0.0, "pointwise_relu_step_max_rel_nearest": 0.0, "main_swap_vs_add_arm_max_rel": 0.0, "identity_values_max_rel": 0.0, "identity_block2_max_rel": 0.0, "identity_logit_max_abs": 0.0, "translation_block2_max_rel": 0.0}`

Synthetic checks: `{"constant_bilinear": 2.0694046122970517e-15, "linear_bilinear": 7.944354786538086e-16, "relu_steps_bilinear": 0.18986627395772296, "conv2_step_bilinear": 0.030406198954791932, "locality_bilinear": 0.0, "identity_values_bilinear": 9.399368610280956e-16, "identity_block_bilinear": 9.395383370148817e-16, "constant_nearest": 2.4343804286404766e-15, "linear_nearest": 8.699215376935658e-16, "relu_steps_nearest": 0.0, "conv2_step_nearest": 0.12227252046933161, "locality_nearest": 0.0, "identity_values_nearest": 0.0, "identity_block_nearest": 0.0, "shift_sampler_bilinear": 1.4543496296565459e-15, "shift_sampler_nearest": 0.0, "shift_interior": 9.547439519926513e-16, "shift_padding_rim": 0.43702049542139004}`

Whole-side support: `{"orig": {"support_cells": 17804, "c5_cells": 22130, "cells": 17804, "change": 270624.1168988538, "gap": 36309.3134696057, "rt_gap": 22209.784798641176}, "resize": {"support_cells": 24472, "c5_cells": 31590, "cells": 24472, "change": 447165.3866131586, "gap": 56596.9071903849, "rt_gap": 62796.842050482155}, "translation": {"support_cells": 17804, "c5_cells": 22130, "cells": 17804, "change": 13156.962205533788, "gap": 0.0, "rt_gap": 0}}`

## Limits

- The 93 images are the reused development split from earlier FCOS FPN and C5 replays. Intervals resample images and are descriptive. They are not held-out estimates.
- Both orders use the same deterministic block-2 weights. A gap between them shows that block 2 does not commute with this grid mapping. It does not show that block 2 creates the natural resize signal.
- Part of the conv2 term is unavoidable: the recipient's 3×3 stencil spans about 1.2 times more or less of the original image than the donor's. A better resampler would not remove that part.
- The round-trip control applies two resamplings and has no natural change. It bounds what resampling and grid mismatch produce on their own, but it is not an exact null for a single transfer.
- Step terms telescope in the fixed order of the bottleneck. Later steps are evaluated after earlier operations ran on the donor grid. A large cross-step share means the operations interact. In that case no single step should be named as the cause.
- Only P3/P4 receive the C5 change. GroupNorm moments, centerness, boxes and unselected logits stay fixed. Only selected person logits reach postprocessing. Threshold flips are secondary to the logit measures.
- The translation control shifts the normalized input by one C5 stride (32 px) with zero fill at the original size. Interior cells are aligned by indexing. This is a different image intervention from resizing.
