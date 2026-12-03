# FCOS C4 replay across prespecified offsets

Source native run `smoke_v1`. Gate met: True.
Within each offset, 1.00x and 1.20x arms share the identical feature grid. Native-index swaps at the mapped 1.00x candidate cells; recipient GroupNorm, centerness and geometry fixed. `small` = 1.00x recipient with 1.20x donor; `large` the reverse. R² vs native = fit to the actual native logit difference between the scales on those cells.

| Cohort | dx,dy | Recipient | Stage | Threshold changes | R² vs C5 | R² vs native |
| --- | --- | --- | --- | ---: | ---: | ---: |
| neither | -8,+0 | large | b0_local | 0/4 | +0.951 [+0.837, +0.983] | +0.573 [+0.340, +0.625] |
| neither | -8,+0 | large | c5_full | 0/4 | +1.000 [+1.000, +1.000] | +0.619 [+0.390, +0.675] |
| neither | -8,+0 | small | b0_local | 0/4 | +0.893 [+0.757, +0.960] | +0.445 [+0.385, +0.456] |
| neither | -8,+0 | small | c5_full | 0/4 | +1.000 [+1.000, +1.000] | +0.545 [+0.409, +0.681] |
| neither | +0,+0 | large | b0_local | 0/4 | +0.948 [+0.883, +0.988] | +0.411 [+0.304, +0.502] |
| neither | +0,+0 | large | c5_full | 0/4 | +1.000 [+1.000, +1.000] | +0.407 [+0.310, +0.461] |
| neither | +0,+0 | small | b0_local | 0/4 | +0.935 [+0.870, +0.983] | +0.506 [+0.408, +0.668] |
| neither | +0,+0 | small | c5_full | 0/4 | +1.000 [+1.000, +1.000] | +0.515 [+0.427, +0.649] |
| neither | +8,+0 | large | b0_local | 0/4 | +0.963 [+0.873, +0.984] | +0.720 [+0.378, +0.789] |
| neither | +8,+0 | large | c5_full | 0/4 | +1.000 [+1.000, +1.000] | +0.695 [+0.425, +0.758] |
| neither | +8,+0 | small | b0_local | 1/4 | +0.903 [+0.774, +0.968] | +0.537 [+0.458, +0.625] |
| neither | +8,+0 | small | c5_full | 1/4 | +1.000 [+1.000, +1.000] | +0.554 [+0.489, +0.628] |
| resize_only | -8,+0 | large | b0_local | 2/6 | +0.879 [+0.247, +0.953] | +0.701 [+0.235, +0.765] |
| resize_only | -8,+0 | large | c5_full | 2/6 | +1.000 [+1.000, +1.000] | +0.732 [+0.273, +0.828] |
| resize_only | -8,+0 | small | b0_local | 1/6 | +0.913 [+0.698, +0.943] | +0.750 [+0.513, +0.779] |
| resize_only | -8,+0 | small | c5_full | 1/6 | +1.000 [+1.000, +1.000] | +0.782 [+0.522, +0.834] |
| resize_only | +0,+0 | large | b0_local | 3/6 | +0.868 [+0.565, +0.961] | +0.420 [+0.185, +0.676] |
| resize_only | +0,+0 | large | c5_full | 3/6 | +1.000 [+1.000, +1.000] | +0.517 [+0.175, +0.656] |
| resize_only | +0,+0 | small | b0_local | 1/6 | +0.937 [+0.924, +0.961] | +0.699 [+0.374, +0.887] |
| resize_only | +0,+0 | small | c5_full | 1/6 | +1.000 [+1.000, +1.000] | +0.719 [+0.423, +0.810] |
| resize_only | +8,+0 | large | b0_local | 0/6 | +0.838 [+0.762, +0.978] | +0.491 [+0.286, +0.706] |
| resize_only | +8,+0 | large | c5_full | 0/6 | +1.000 [+1.000, +1.000] | +0.617 [+0.324, +0.820] |
| resize_only | +8,+0 | small | b0_local | 0/6 | +0.850 [+0.693, +0.980] | +0.599 [+0.372, +0.822] |
| resize_only | +8,+0 | small | c5_full | 0/6 | +1.000 [+1.000, +1.000] | +0.676 [+0.347, +0.841] |

Checks: `{"grid_checks": 60, "logits_match_native_stage": 60}`; zero-shift v1 comparison: `{"rows_compared": 100, "max_abs_diff": 0.0}`.
