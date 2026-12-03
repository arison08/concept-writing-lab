# FCOS C4 replay across prespecified offsets

Source native run `v1`. Gate met: True.
Within each offset, 1.00x and 1.20x arms share the identical feature grid. Native-index swaps at the mapped 1.00x candidate cells; recipient GroupNorm, centerness and geometry fixed. `small` = 1.00x recipient with 1.20x donor; `large` the reverse. R² vs native = fit to the actual native logit difference between the scales on those cells.

| Cohort | dx,dy | Recipient | Stage | Threshold changes | R² vs C5 | R² vs native |
| --- | --- | --- | --- | ---: | ---: | ---: |
| neither | -8,+0 | large | b0_local | 1/24 | +0.863 [+0.731, +0.943] | +0.529 [+0.330, +0.644] |
| neither | -8,+0 | large | c5_full | 1/24 | +1.000 [+1.000, +1.000] | +0.661 [+0.487, +0.770] |
| neither | -8,+0 | small | b0_local | 0/24 | +0.820 [+0.745, +0.924] | +0.493 [+0.363, +0.574] |
| neither | -8,+0 | small | c5_full | 0/24 | +1.000 [+1.000, +1.000] | +0.645 [+0.498, +0.763] |
| neither | +0,+0 | large | b0_local | 1/24 | +0.832 [+0.635, +0.972] | +0.538 [+0.331, +0.658] |
| neither | +0,+0 | large | c5_full | 0/24 | +1.000 [+1.000, +1.000] | +0.631 [+0.432, +0.793] |
| neither | +0,+0 | small | b0_local | 0/24 | +0.821 [+0.593, +0.954] | +0.446 [+0.254, +0.559] |
| neither | +0,+0 | small | c5_full | 0/24 | +1.000 [+1.000, +1.000] | +0.586 [+0.398, +0.757] |
| neither | +8,+0 | large | b0_local | 0/24 | +0.831 [+0.649, +0.967] | +0.574 [+0.378, +0.681] |
| neither | +8,+0 | large | c5_full | 0/24 | +1.000 [+1.000, +1.000] | +0.697 [+0.536, +0.793] |
| neither | +8,+0 | small | b0_local | 2/24 | +0.795 [+0.634, +0.941] | +0.507 [+0.385, +0.579] |
| neither | +8,+0 | small | c5_full | 1/24 | +1.000 [+1.000, +1.000] | +0.659 [+0.554, +0.775] |
| resize_only | -8,+0 | large | b0_local | 3/16 | +0.895 [+0.687, +0.956] | +0.528 [+0.112, +0.696] |
| resize_only | -8,+0 | large | c5_full | 2/16 | +1.000 [+1.000, +1.000] | +0.558 [+0.162, +0.752] |
| resize_only | -8,+0 | small | b0_local | 2/16 | +0.926 [+0.812, +0.955] | +0.580 [+0.195, +0.728] |
| resize_only | -8,+0 | small | c5_full | 2/16 | +1.000 [+1.000, +1.000] | +0.604 [+0.225, +0.774] |
| resize_only | +0,+0 | large | b0_local | 7/16 | +0.900 [+0.846, +0.971] | +0.470 [+0.316, +0.642] |
| resize_only | +0,+0 | large | c5_full | 7/16 | +1.000 [+1.000, +1.000] | +0.553 [+0.324, +0.752] |
| resize_only | +0,+0 | small | b0_local | 3/16 | +0.948 [+0.935, +0.964] | +0.621 [+0.373, +0.825] |
| resize_only | +0,+0 | small | c5_full | 3/16 | +1.000 [+1.000, +1.000] | +0.610 [+0.349, +0.793] |
| resize_only | +8,+0 | large | b0_local | 0/16 | +0.894 [+0.814, +0.967] | +0.411 [+0.180, +0.645] |
| resize_only | +8,+0 | large | c5_full | 0/16 | +1.000 [+1.000, +1.000] | +0.455 [+0.169, +0.703] |
| resize_only | +8,+0 | small | b0_local | 1/16 | +0.883 [+0.774, +0.972] | +0.432 [+0.165, +0.677] |
| resize_only | +8,+0 | small | c5_full | 1/16 | +1.000 [+1.000, +1.000] | +0.426 [+0.117, +0.682] |

Checks: `{"grid_checks": 246, "logits_match_native_stage": 246}`; zero-shift v1 comparison: `{"rows_compared": 400, "max_abs_diff": 0.0}`.
