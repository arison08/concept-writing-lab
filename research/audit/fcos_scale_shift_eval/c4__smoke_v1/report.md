# FCOS C4 replay: development-fixture smoke of the locked path (not a result)

Offsets fixed in lock `research/audit/fcos_scale_shift_eval/lock__smoke_v1.json`; no retrospective gate. Within each offset the 1.00x and 1.20x arms share the identical feature grid. Local C4 (`b0_local`) and full C5 transfers are native-index swaps at the mapped 1.00x candidate cells; recipient GroupNorm moments, centerness, geometry and unselected class logits stay fixed. `small` = 1.00x recipient, 1.20x donor (recoveries); `large` = 1.20x recipient, 1.00x donor (reversals). R² against native fits the actual native logit difference between the scales on the same cells. n counts people with P3/P4 candidates; support = candidate locations summed over them.

| Cohort | dx,dy | Recipient | n / eligible | Support | C4 R² vs native | C5 R² vs native | C4 R² vs C5 | C4 recov./rev. | C5 recov./rev. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 6/6 | 98 | +0.699 [+0.374, +0.887] | +0.719 [+0.423, +0.810] | +0.937 [+0.924, +0.961] | 1/0 | 1/0 |
| resize_only | +0,+0 | large | 6/6 | 98 | +0.420 [+0.185, +0.676] | +0.517 [+0.175, +0.656] | +0.868 [+0.565, +0.961] | 0/3 | 0/3 |
| resize_only | -8,+0 | small | 6/6 | 98 | +0.750 [+0.513, +0.779] | +0.782 [+0.522, +0.834] | +0.913 [+0.698, +0.943] | 1/0 | 1/0 |
| resize_only | -8,+0 | large | 6/6 | 98 | +0.701 [+0.235, +0.765] | +0.732 [+0.273, +0.828] | +0.879 [+0.247, +0.953] | 1/1 | 1/1 |
| resize_only | +8,+0 | small | 6/6 | 98 | +0.599 [+0.372, +0.822] | +0.676 [+0.347, +0.841] | +0.850 [+0.693, +0.980] | 0/0 | 0/0 |
| resize_only | +8,+0 | large | 6/6 | 98 | +0.491 [+0.286, +0.706] | +0.617 [+0.324, +0.820] | +0.838 [+0.762, +0.978] | 0/0 | 0/0 |
| neither | +0,+0 | small | 4/4 | 98 | +0.506 [+0.408, +0.668] | +0.515 [+0.427, +0.649] | +0.935 [+0.870, +0.983] | 0/0 | 0/0 |
| neither | +0,+0 | large | 4/4 | 98 | +0.411 [+0.304, +0.502] | +0.407 [+0.310, +0.461] | +0.948 [+0.883, +0.988] | 0/0 | 0/0 |
| neither | -8,+0 | small | 4/4 | 98 | +0.445 [+0.385, +0.456] | +0.545 [+0.409, +0.681] | +0.893 [+0.757, +0.960] | 0/0 | 0/0 |
| neither | -8,+0 | large | 4/4 | 98 | +0.573 [+0.340, +0.625] | +0.619 [+0.390, +0.675] | +0.951 [+0.837, +0.983] | 0/0 | 0/0 |
| neither | +8,+0 | small | 4/4 | 98 | +0.537 [+0.458, +0.625] | +0.554 [+0.489, +0.628] | +0.903 [+0.774, +0.968] | 0/1 | 0/1 |
| neither | +8,+0 | large | 4/4 | 98 | +0.720 [+0.378, +0.789] | +0.695 [+0.425, +0.758] | +0.963 [+0.873, +0.984] | 0/0 | 0/0 |

**Conditional subgroup: people whose native 1.20x arm recovered at that offset.** Denominators are the subgroup sizes; this conditions on the outcome and is not the main analysis.

| Cohort | dx,dy | Recipient | n / eligible | Support | C4 R² vs native | C5 R² vs native | C4 R² vs C5 | C4 recov./rev. | C5 recov./rev. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 3/6 | 67 | +0.695 [+0.302, +0.910] | +0.701 [+0.081, +0.812] | +0.942 [+0.749, +0.946] | 1/0 | 1/0 |
| resize_only | +0,+0 | large | 3/6 | 67 | +0.345 [+0.202, +0.606] | +0.451 [+0.292, +0.544] | +0.838 [+0.484, +0.880] | 0/3 | 0/3 |
| resize_only | -8,+0 | small | 1/6 | 33 | +0.792 [+0.792, +0.792] | +0.851 [+0.851, +0.851] | +0.929 [+0.929, +0.929] | 1/0 | 1/0 |
| resize_only | -8,+0 | large | 1/6 | 33 | +0.834 [+0.834, +0.834] | +0.879 [+0.879, +0.879] | +0.909 [+0.909, +0.909] | 0/1 | 0/1 |
| neither | +0,+0 | small | 1/4 | 30 | +0.668 [+0.668, +0.668] | +0.649 [+0.649, +0.649] | +0.975 [+0.975, +0.975] | 0/0 | 0/0 |
| neither | +0,+0 | large | 1/4 | 30 | +0.502 [+0.502, +0.502] | +0.461 [+0.461, +0.461] | +0.971 [+0.971, +0.971] | 0/0 | 0/0 |
| neither | -8,+0 | small | 1/4 | 30 | +0.447 [+0.447, +0.447] | +0.409 [+0.409, +0.409] | +0.945 [+0.945, +0.945] | 0/0 | 0/0 |
| neither | -8,+0 | large | 1/4 | 30 | +0.503 [+0.503, +0.503] | +0.390 [+0.390, +0.390] | +0.940 [+0.940, +0.940] | 0/0 | 0/0 |
| neither | +8,+0 | small | 1/4 | 30 | +0.625 [+0.625, +0.625] | +0.489 [+0.489, +0.489] | +0.882 [+0.882, +0.882] | 0/0 | 0/0 |
| neither | +8,+0 | large | 1/4 | 30 | +0.561 [+0.561, +0.561] | +0.493 [+0.493, +0.493] | +0.976 [+0.976, +0.976] | 0/0 | 0/0 |

Checks: `{"grid_checks": 60, "logits_match_native_stage": 60}`; development rows equal: `{"images_compared": 5, "identical": 5, "rows": 300}`. Intermediate block stages are in score.json.
