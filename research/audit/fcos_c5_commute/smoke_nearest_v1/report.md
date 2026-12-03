# FCOS C5 block-2 operation order

Development replay on 5 images. Correspondence rule `primary`, `nearest` cross-grid alignment, recipient FPN routing fixed. A = align donor block-1 output, then run the recipient's block 2. B = run block 2 on the donor grid, then align its output. The teacher is the aligned donor block-3 output. Every arm uses the same candidates and the shared support of all natural and round-trip arms under both interpolations.

## Coverage

| Cohort | Recipient | Images | Cases kept/attempted | Candidate locations | Patch cells kept/total |
| --- | --- | ---: | ---: | ---: | ---: |
| resize_only | orig | 1/1 | 1/2 | 33 | 273/566 |
| resize_only | resize | 1/1 | 1/2 | 53 | 295/801 |

## Operation order at the person logits

R² is against the teacher, relative to predicting no change. Order error difference = R²(B) − R²(A). Positive values favor run-then-align. Round-trip values use the round-trip teacher and are normalized by the natural teacher's change.

| Cohort | Recipient | R² A | R² B | Order error diff | 95% CI | Round-trip diff | 95% CI | Natural − round trip | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | +0.929 | +0.979 | +0.049 | [+0.049, +0.049] | +0.295 | [+0.295, +0.295] | -0.246 | [-0.246, -0.246] |
| resize_only | resize | +0.829 | +0.954 | +0.125 | [+0.125, +0.125] | +0.022 | [+0.022, +0.022] | +0.103 | [+0.103, +0.103] |

Direct gap between the orders, Σ(A − B)² over Σ(baseline − teacher)²:

| Cohort | Recipient | Natural gap | 95% CI | Round-trip gap | 95% CI | Difference | 95% CI | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | +0.056 | [+0.056, +0.056] | +0.343 | [+0.343, +0.343] | -0.287 | [-0.287, -0.287] | -0.000 |
| resize_only | resize | +0.310 | [+0.310, +0.310] | +0.909 | [+0.909, +0.909] | -0.599 | [-0.599, -0.599] | +0.000 |

## Operation responsible for the gap

Error share = change in teacher error when the alignment point moves past that operation, over the natural teacher change (signed, telescopes to the order error difference). Gap share = squared size of that step over the squared A − B gap.

| Cohort | Recipient | Step | Error share | 95% CI | Round-trip error share | Logit gap share | Round-trip gap share | Block-2 gap share | Round-trip block-2 share |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | relu1 | -0.000 | [-0.000, -0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | conv2 | +0.049 | [+0.049, +0.049] | +0.295 | +1.000 | +1.001 | +1.000 | +1.000 |
| resize_only | orig | relu2 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | add | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | orig | relu_out | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu1 | +0.000 | [+0.000, +0.000] | -0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | conv2 | +0.125 | [+0.125, +0.125] | +0.022 | +1.000 | +1.000 | +1.000 | +1.000 |
| resize_only | resize | relu2 | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | add | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |
| resize_only | resize | relu_out | +0.000 | [+0.000, +0.000] | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 |

## Block-2 output

Squared A − B gap over the squared transferred change ‖B − recipient‖², on block-2 cells feeding the kept patch cells.

| Cohort | Recipient | Natural gap ratio | 95% CI | Round-trip gap ratio | 95% CI | Natural − round trip | 95% CI | Main path before final ReLU / gap | Cross-step share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | +0.133 | [+0.133, +0.133] | +0.094 | [+0.094, +0.094] | +0.039 | [+0.039, +0.039] | +3.148 | +0.000 |
| resize_only | resize | +0.126 | [+0.126, +0.126] | +0.168 | [+0.168, +0.168] | -0.043 | [-0.043, -0.043] | +3.348 | -0.000 |

## Threshold outcomes (secondary)

Changed = success at 0.50 differs from the untouched recipient. For resize-only cases this is a rescue on the original recipient and a reversal on the resized recipient.

| Cohort | Recipient | A | B | Teacher | A only | B only | Round-trip A | Round-trip B | Mean score B − A | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | 0/1 | 0/1 | 0/1 | 0 | 0 | 0 | 0 | -0.018 | [-0.018, -0.018] |
| resize_only | resize | 0/1 | 0/1 | 0/1 | 0 | 0 | 1 | 0 | +0.051 | [+0.051, +0.051] |

## Translation control (original-size recipient)

| Cohort | Cases kept/attempted | Patch cells | RMS teacher effect | R² A | R² B | Logit gap | Block-2 gap ratio | Changed A/B/teacher |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1/1 | 273/413 | +0.059 | +1.000 | +1.000 | +0.000 | +0.000 | 0/0/0 |

## Checks

Native and replay checks: `{"backbone_runs": 2, "routing_2x_checks": 2, "native_block2_exact": 2, "classification_exact": 4, "baseline_replay_exact": 2, "replays_fixed": 33, "skip_swap_exact": 2, "translation_runs": 1, "linear_step_max_rel": 0.0001431004493497312, "pointwise_relu_step_max_rel_bilinear": 0.0, "pointwise_relu_step_max_rel_nearest": 0.0, "main_swap_vs_add_arm_max_rel": 0.0, "identity_values_max_rel": 0.0, "identity_block2_max_rel": 0.0, "identity_logit_max_abs": 0.0, "translation_block2_max_rel": 0.0}`

Synthetic checks: `{"constant_bilinear": 2.0694046122970517e-15, "linear_bilinear": 7.944354786538086e-16, "relu_steps_bilinear": 0.18986627395772296, "conv2_step_bilinear": 0.030406198954791932, "locality_bilinear": 0.0, "identity_values_bilinear": 9.399368610280956e-16, "identity_block_bilinear": 9.395383370148817e-16, "constant_nearest": 2.4343804286404766e-15, "linear_nearest": 8.699215376935658e-16, "relu_steps_nearest": 0.0, "conv2_step_nearest": 0.12227252046933161, "locality_nearest": 0.0, "identity_values_nearest": 0.0, "identity_block_nearest": 0.0, "shift_sampler_bilinear": 1.4543496296565459e-15, "shift_sampler_nearest": 0.0, "shift_interior": 9.547439519926513e-16, "shift_padding_rim": 0.43702049542139004}`

Whole-side support: `{"orig": {"support_cells": 507, "c5_cells": 672, "cells": 507, "change": 8885.38867685966, "gap": 1095.2468350321076, "rt_gap": 731.5908122241157}, "resize": {"support_cells": 675, "c5_cells": 950, "cells": 675, "change": 14970.089810780442, "gap": 1823.0381332437414, "rt_gap": 1946.9044461913188}, "translation": {"support_cells": 507, "c5_cells": 672, "cells": 507, "change": 394.9546862157016, "gap": 0.0, "rt_gap": 0}}`

## Limits

- The 93 images are the reused development split from earlier FCOS FPN and C5 replays. Intervals resample images and are descriptive. They are not held-out estimates.
- Both orders use the same deterministic block-2 weights. A gap between them shows that block 2 does not commute with this grid mapping. It does not show that block 2 creates the natural resize signal.
- Part of the conv2 term is unavoidable: the recipient's 3×3 stencil spans about 1.2 times more or less of the original image than the donor's. A better resampler would not remove that part.
- The round-trip control applies two resamplings and has no natural change. It bounds what resampling and grid mismatch produce on their own, but it is not an exact null for a single transfer.
- Step terms telescope in the fixed order of the bottleneck. Later steps are evaluated after earlier operations ran on the donor grid. A large cross-step share means the operations interact. In that case no single step should be named as the cause.
- Only P3/P4 receive the C5 change. GroupNorm moments, centerness, boxes and unselected logits stay fixed. Only selected person logits reach postprocessing. Threshold flips are secondary to the logit measures.
- The translation control shifts the normalized input by one C5 stride (32 px) with zero fill at the original size. Interior cells are aligned by indexing. This is a different image intervention from resizing.
