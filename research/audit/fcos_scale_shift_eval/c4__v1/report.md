# FCOS C4 replay at −8, 0 and +8 px: locked retrospective follow-up on previously scored images

Offsets fixed in lock `research/audit/fcos_scale_shift_eval/lock__v1.json`; no retrospective gate. Within each offset the 1.00x and 1.20x arms share the identical feature grid. Local C4 (`b0_local`) and full C5 transfers are native-index swaps at the mapped 1.00x candidate cells; recipient GroupNorm moments, centerness, geometry and unselected class logits stay fixed. `small` = 1.00x recipient, 1.20x donor (recoveries); `large` = 1.20x recipient, 1.00x donor (reversals). R² against native fits the actual native logit difference between the scales on the same cells. n counts people with P3/P4 candidates; support = candidate locations summed over them.

| Cohort | dx,dy | Recipient | n / eligible | Support | C4 R² vs native | C5 R² vs native | C4 R² vs C5 | C4 recov./rev. | C5 recov./rev. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 37/38 | 814 | +0.512 [+0.391, +0.627] | +0.645 [+0.490, +0.756] | +0.789 [+0.645, +0.927] | 6/0 | 5/0 |
| resize_only | +0,+0 | large | 37/38 | 814 | +0.589 [+0.457, +0.691] | +0.667 [+0.506, +0.784] | +0.897 [+0.844, +0.945] | 3/7 | 3/6 |
| resize_only | -8,+0 | small | 37/38 | 814 | +0.489 [+0.374, +0.575] | +0.642 [+0.489, +0.745] | +0.780 [+0.675, +0.900] | 4/2 | 5/2 |
| resize_only | -8,+0 | large | 37/38 | 814 | +0.598 [+0.472, +0.692] | +0.685 [+0.540, +0.789] | +0.890 [+0.845, +0.938] | 1/3 | 2/2 |
| resize_only | +8,+0 | small | 37/38 | 814 | +0.564 [+0.403, +0.677] | +0.603 [+0.424, +0.712] | +0.858 [+0.729, +0.946] | 4/2 | 4/2 |
| resize_only | +8,+0 | large | 37/38 | 814 | +0.600 [+0.477, +0.692] | +0.628 [+0.481, +0.729] | +0.895 [+0.810, +0.959] | 2/4 | 2/4 |
| neither | +0,+0 | small | 67/68 | 1350 | +0.493 [+0.345, +0.604] | +0.668 [+0.551, +0.751] | +0.739 [+0.644, +0.827] | 5/0 | 5/0 |
| neither | +0,+0 | large | 67/68 | 1350 | +0.489 [+0.302, +0.630] | +0.649 [+0.500, +0.756] | +0.786 [+0.682, +0.873] | 0/7 | 0/8 |
| neither | -8,+0 | small | 67/68 | 1350 | +0.576 [+0.458, +0.666] | +0.736 [+0.647, +0.795] | +0.768 [+0.648, +0.860] | 2/0 | 2/0 |
| neither | -8,+0 | large | 67/68 | 1350 | +0.566 [+0.419, +0.676] | +0.717 [+0.610, +0.790] | +0.785 [+0.641, +0.886] | 1/7 | 1/6 |
| neither | +8,+0 | small | 67/68 | 1350 | +0.446 [+0.178, +0.610] | +0.677 [+0.562, +0.759] | +0.722 [+0.592, +0.830] | 2/1 | 4/1 |
| neither | +8,+0 | large | 67/68 | 1350 | +0.446 [+0.164, +0.630] | +0.646 [+0.487, +0.755] | +0.765 [+0.642, +0.873] | 0/4 | 0/3 |

**Conditional subgroup: people whose native 1.20x arm recovered at that offset.** Denominators are the subgroup sizes; this conditions on the outcome and is not the main analysis.

| Cohort | dx,dy | Recipient | n / eligible | Support | C4 R² vs native | C5 R² vs native | C4 R² vs C5 | C4 recov./rev. | C5 recov./rev. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 21/38 | 456 | +0.515 [+0.401, +0.641] | +0.679 [+0.504, +0.805] | +0.771 [+0.596, +0.957] | 5/0 | 4/0 |
| resize_only | +0,+0 | large | 21/38 | 456 | +0.614 [+0.467, +0.723] | +0.695 [+0.501, +0.829] | +0.901 [+0.851, +0.960] | 0/7 | 0/6 |
| resize_only | -8,+0 | small | 21/38 | 501 | +0.474 [+0.321, +0.596] | +0.654 [+0.469, +0.778] | +0.744 [+0.630, +0.937] | 4/2 | 5/1 |
| resize_only | -8,+0 | large | 21/38 | 501 | +0.635 [+0.499, +0.719] | +0.713 [+0.546, +0.829] | +0.891 [+0.857, +0.939] | 0/3 | 0/2 |
| resize_only | +8,+0 | small | 18/38 | 435 | +0.551 [+0.285, +0.714] | +0.593 [+0.270, +0.743] | +0.821 [+0.623, +0.964] | 3/1 | 3/1 |
| resize_only | +8,+0 | large | 18/38 | 435 | +0.599 [+0.407, +0.718] | +0.620 [+0.361, +0.753] | +0.867 [+0.752, +0.966] | 0/4 | 0/4 |
| neither | +0,+0 | small | 11/68 | 195 | +0.592 [+0.195, +0.797] | +0.644 [+0.322, +0.799] | +0.923 [+0.792, +0.972] | 4/0 | 4/0 |
| neither | +0,+0 | large | 11/68 | 195 | +0.612 [+0.273, +0.810] | +0.701 [+0.457, +0.834] | +0.901 [+0.770, +0.949] | 0/7 | 0/8 |
| neither | -8,+0 | small | 9/68 | 119 | +0.732 [-0.980, +0.852] | +0.822 [+0.268, +0.878] | +0.891 [-0.521, +0.985] | 2/0 | 2/0 |
| neither | -8,+0 | large | 9/68 | 119 | +0.645 [-1.212, +0.896] | +0.809 [+0.400, +0.889] | +0.791 [-1.160, +0.966] | 0/7 | 0/6 |
| neither | +8,+0 | small | 6/68 | 98 | +0.533 [-0.479, +0.781] | +0.626 [+0.065, +0.814] | +0.861 [+0.698, +0.981] | 2/0 | 3/0 |
| neither | +8,+0 | large | 6/68 | 98 | +0.610 [-0.251, +0.842] | +0.637 [-0.177, +0.898] | +0.900 [+0.765, +0.983] | 0/4 | 0/3 |

Checks: `{"grid_checks": 636, "logits_match_native_stage": 636}`. Intermediate block stages are in score.json.
