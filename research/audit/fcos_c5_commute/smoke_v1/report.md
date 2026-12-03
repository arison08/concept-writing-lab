# FCOS C5 block-2 operation order

Development replay on 5 images. Correspondence rule `primary`, `bilinear` cross-grid alignment, recipient FPN routing fixed. A = align donor block-1 output, then run the recipient's block 2. B = run block 2 on the donor grid, then align its output. The teacher is the aligned donor block-3 output. Every arm uses the same candidates and the shared support of all natural and round-trip arms under both interpolations.

## Coverage

| Cohort | Recipient | Images | Cases kept/attempted | Candidate locations | Patch cells kept/total |
| --- | --- | ---: | ---: | ---: | ---: |
| resize_only | orig | 1/1 | 1/2 | 33 | 273/566 |
| resize_only | resize | 1/1 | 1/2 | 53 | 295/801 |

## Operation order at the person logits

R² is against the teacher, relative to predicting no change. Order error difference = R²(B) − R²(A). Positive values favor run-then-align. Round-trip values use the round-trip teacher and are normalized by the natural teacher's change.

| Cohort | Recipient | R² A | R² B | Order error diff | 95% CI | Round-trip diff | 95% CI | Natural − round trip | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | -6.093 | -0.299 | +5.794 | [+5.794, +5.794] | +0.095 | [+0.095, +0.095] | +5.700 | [+5.700, +5.700] |
| resize_only | resize | -0.154 | +0.923 | +1.076 | [+1.076, +1.076] | +1.107 | [+1.107, +1.107] | -0.031 | [-0.031, -0.031] |

Direct gap between the orders, Σ(A − B)² over Σ(baseline − teacher)²:

| Cohort | Recipient | Natural gap | 95% CI | Round-trip gap | 95% CI | Difference | 95% CI | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | +2.712 | [+2.712, +2.712] | +0.404 | [+0.404, +0.404] | +2.308 | [+2.308, +2.308] | -1.644 |
| resize_only | resize | +1.358 | [+1.358, +1.358] | +1.630 | [+1.630, +1.630] | -0.271 | [-0.271, -0.271] | -0.182 |

## Operation responsible for the gap

Error share = change in teacher error when the alignment point moves past that operation, over the natural teacher change (signed, telescopes to the order error difference). Gap share = squared size of that step over the squared A − B gap.

| Cohort | Recipient | Step | Error share | 95% CI | Round-trip error share | Logit gap share | Round-trip gap share | Block-2 gap share | Round-trip block-2 share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | relu1 | +6.633 | [+6.633, +6.633] | -2.621 | +2.106 | +5.206 | +0.875 | +0.695 |
| resize_only | orig | conv2 | -1.043 | [-1.043, -1.043] | +2.738 | +0.394 | +4.681 | +0.229 | +0.494 |
| resize_only | orig | relu2 | -0.239 | [-0.239, -0.239] | +0.090 | +0.029 | +0.213 | +0.245 | +0.248 |
| resize_only | orig | add | +0.002 | [+0.002, +0.002] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | relu_out | +0.441 | [+0.441, +0.441] | -0.112 | +0.116 | +0.362 | +0.390 | +0.388 |
| resize_only | resize | relu1 | +0.901 | [+0.901, +0.901] | +1.117 | +1.042 | +0.824 | +0.844 | +0.868 |
| resize_only | resize | conv2 | -0.129 | [-0.129, -0.129] | -0.102 | +0.055 | +0.080 | +0.147 | +0.153 |
| resize_only | resize | relu2 | +0.210 | [+0.210, +0.210] | +0.109 | +0.041 | +0.020 | +0.183 | +0.144 |
| resize_only | resize | add | -0.000 | [-0.000, -0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu_out | +0.095 | [+0.095, +0.095] | -0.017 | +0.045 | +0.027 | +0.285 | +0.200 |

## Block-2 output

Squared A − B gap over the squared transferred change ‖B − recipient‖², on block-2 cells feeding the kept patch cells.

| Cohort | Recipient | Natural gap ratio | 95% CI | Round-trip gap ratio | 95% CI | Natural − round trip | 95% CI | Main path before final ReLU / gap | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | +0.194 | [+0.194, +0.194] | +0.051 | [+0.051, +0.051] | +0.143 | [+0.143, +0.143] | +2.391 | -0.739 |
| resize_only | resize | +0.185 | [+0.185, +0.185] | +0.136 | [+0.136, +0.136] | +0.048 | [+0.048, +0.048] | +2.618 | -0.459 |

## Threshold outcomes (secondary)

Changed = success at 0.50 differs from the untouched recipient. For resize-only cases this is a rescue on the original recipient and a reversal on the resized recipient.

| Cohort | Recipient | A | B | Teacher | A only | B only | Round-trip A | Round-trip B | Mean score B − A | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | 0/1 | 0/1 | 0/1 | 0 | 0 | 0 | 0 | +0.065 | [+0.065, +0.065] |
| resize_only | resize | 1/1 | 0/1 | 0/1 | 1 | 0 | 1 | 1 | +0.117 | [+0.117, +0.117] |

## Translation control (original-size recipient)

| Cohort | Cases kept/attempted | Patch cells | RMS teacher effect | R² A | R² B | Logit gap | Block-2 gap ratio | Changed A/B/teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1/1 | 273/413 | +0.059 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |

## Checks

Native and replay checks: `{"backbone_runs": 2, "routing_2x_checks": 2, "native_block2_exact": 2, "classification_exact": 4, "baseline_replay_exact": 2, "replays_fixed": 33, "skip_swap_exact": 2, "translation_runs": 1, "linear_step_max_rel": 0.00018761308456305414, "pointwise_relu_step_max_rel_bilinear": 0.38612791895866394, "pointwise_relu_step_max_rel_nearest": 0.0, "main_swap_vs_add_arm_max_rel": 1.3659489184192353e-07, "identity_values_max_rel": 2.1320088308129925e-06, "identity_block2_max_rel": 6.128278619144112e-05, "identity_logit_max_abs": 0.0012431144714355469, "translation_block2_max_rel": 0.0}`

Synthetic checks: `{"constant_bilinear": 2.0694046122970517e-15, "linear_bilinear": 7.944354786538086e-16, "relu_steps_bilinear": 0.18986627395772296, "conv2_step_bilinear": 0.030406198954791932, "locality_bilinear": 0.0, "identity_values_bilinear": 9.399368610280956e-16, "identity_block_bilinear": 9.395383370148817e-16, "constant_nearest": 2.4343804286404766e-15, "linear_nearest": 8.699215376935658e-16, "relu_steps_nearest": 0.0, "conv2_step_nearest": 0.12227252046933161, "locality_nearest": 0.0, "identity_values_nearest": 0.0, "identity_block_nearest": 0.0, "shift_sampler_bilinear": 1.4543496296565459e-15, "shift_sampler_nearest": 0.0, "shift_interior": 9.547439519926513e-16, "shift_padding_rim": 0.43702049542139004}`

Whole-side support: `{"orig": {"support_cells": 507, "c5_cells": 672, "cells": 507, "change": 6135.356465622614, "gap": 1018.1872075086785, "rt_gap": 321.28665837178414}, "resize": {"support_cells": 675, "c5_cells": 950, "cells": 675, "change": 10178.46857840536, "gap": 1947.9456803412097, "rt_gap": 1486.02227975581}, "translation": {"support_cells": 507, "c5_cells": 672, "cells": 507, "change": 394.9546862157016, "gap": 0.0, "rt_gap": 0}}`

## Limits

- The 93 images are the reused development split from earlier FCOS FPN and C5 replays. Intervals resample images and are descriptive. They are not held-out estimates.
- Both orders use the same deterministic block-2 weights. A gap between them shows that block 2 does not commute with this grid mapping. It does not show that block 2 creates the natural resize signal.
- Part of the conv2 term is unavoidable: the recipient's 3×3 stencil spans about 1.2 times more or less of the original image than the donor's. A better resampler would not remove that part.
- The round-trip control applies two resamplings and has no natural change. It bounds what resampling and grid mismatch produce on their own, but it is not an exact null for a single transfer.
- Step terms telescope in the fixed order of the bottleneck. Later steps are evaluated after earlier operations ran on the donor grid. A large cross-step share means the operations interact. In that case no single step should be named as the cause.
- Only P3/P4 receive the C5 change. GroupNorm moments, centerness, boxes and unselected logits stay fixed. Only selected person logits reach postprocessing. Threshold flips are secondary to the logit measures.
- The translation control shifts the normalized input by one C5 stride (32 px) with zero fill at the original size. Interior cells are aligned by indexing. This is a different image intervention from resizing.
