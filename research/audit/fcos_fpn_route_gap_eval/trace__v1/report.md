# FCOS C5-route gap: locked retrospective follow-up on previously scored images

**Locked retrospective follow-up on previously scored images.** These 300 registered images already carry FCOS results. Cohorts, eligibility, candidate cells and C5 reference rows come from the locked scale × translation sweep. Lock `research/audit/fcos_fpn_route_gap_eval/lock__v1.json` (sha256 `329034f3d40e…`). Offsets (−8,0), (0,0), (+8,0); both recipient directions; the development local P3/P4 patch with recipient GroupNorm frozen; the classification tower is rerun for every joint transfer. C4 is the FPN source path (P4 lateral and top-down into P3), not the C4 backbone-state swap before layer4. Errors are against the native donor − recipient person-logit change at the same candidates, with identical support in every paired arm.

## Primary: C5-only error removed by adding C4

- **Primary, resize_only:** fraction removed **+0.808 [+0.739, +0.851]**; R² vs native +0.706 [+0.581, +0.786] → +0.944 [+0.910, +0.962] (gain +0.237 [+0.169, +0.339]).
- **Separate cohort, neither:** fraction removed **+0.716 [+0.615, +0.792]**; R² vs native +0.708 [+0.629, +0.765] → +0.917 [+0.870, +0.946] (gain +0.209 [+0.166, +0.259]).

Development reference (resize-only): R² C5 +0.566, C5+C4 +0.891, C5+C4+C3 +0.973; fraction removed by C4 +0.750.

## C3 after C4, the combined step and ordering

| Cohort | Contrast | From → to | R² from | R² to | Absolute R² gain | Fraction of residual removed | ΔMAE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| resize_only | add C4 to C5 (primary) | c5 → c5+c4 | +0.706 [+0.581, +0.786] | +0.944 [+0.910, +0.962] | +0.237 [+0.169, +0.339] | +0.808 [+0.739, +0.851] | -0.172 |
| resize_only | add C3 after C4 | c5+c4 → c5+c3+c4 | +0.944 [+0.910, +0.962] | +0.977 [+0.962, +0.986] | +0.034 [+0.018, +0.062] | +0.600 [+0.401, +0.762] | -0.045 |
| resize_only | combined: add C4+C3 to C5 | c5 → c5+c3+c4 | +0.706 [+0.581, +0.786] | +0.977 [+0.962, +0.986] | +0.271 [+0.193, +0.393] | +0.923 [+0.873, +0.956] | -0.217 |
| resize_only | add C3 to C5 | c5 → c5+c3 | +0.706 [+0.581, +0.786] | +0.776 [+0.691, +0.837] | +0.070 [+0.033, +0.137] | +0.238 [+0.133, +0.366] | -0.043 |
| resize_only | add C4 after C3 | c5+c3 → c5+c3+c4 | +0.776 [+0.691, +0.837] | +0.977 [+0.962, +0.986] | +0.201 [+0.141, +0.285] | +0.899 [+0.821, +0.943] | -0.174 |
| neither | add C4 to C5 (primary) | c5 → c5+c4 | +0.708 [+0.629, +0.765] | +0.917 [+0.870, +0.946] | +0.209 [+0.166, +0.259] | +0.716 [+0.615, +0.792] | -0.138 |
| neither | add C3 after C4 | c5+c4 → c5+c3+c4 | +0.917 [+0.870, +0.946] | +0.954 [+0.914, +0.978] | +0.036 [+0.022, +0.058] | +0.440 [+0.257, +0.641] | -0.041 |
| neither | combined: add C4+C3 to C5 | c5 → c5+c3+c4 | +0.708 [+0.629, +0.765] | +0.954 [+0.914, +0.978] | +0.245 [+0.195, +0.310] | +0.841 [+0.731, +0.919] | -0.179 |
| neither | add C3 to C5 | c5 → c5+c3 | +0.708 [+0.629, +0.765] | +0.769 [+0.706, +0.817] | +0.060 [+0.032, +0.099] | +0.207 [+0.117, +0.302] | -0.030 |
| neither | add C4 after C3 | c5+c3 → c5+c3+c4 | +0.769 [+0.706, +0.817] | +0.954 [+0.914, +0.978] | +0.185 [+0.144, +0.231] | +0.800 [+0.672, +0.894] | -0.149 |

Ordering rule: ordering holds when R²(c5) < R²(c5+c4) < R²(c5+c3+c4) and the 95% intervals of both the primary fraction and the C3-after-C4 R² gain exclude zero.

- resize_only: points ordered True; primary interval excludes zero True; C3-after-C4 gain interval excludes zero True; **ordering holds: True**.
- neither: points ordered True; primary interval excludes zero True; C3-after-C4 gain interval excludes zero True; **ordering holds: True**.

## Sample sizes and exclusions

| Cohort | Eligible people | Eligible images | People replayed | No P3/P4 candidates | Partial coverage | Person-offset-directions | Contributing images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 38 | 27 | 37 | 1 | 0 | 222 | 26 |
| neither | 68 | 48 | 67 | 1 | 0 | 402 | 47 |

People without P3/P4 candidates are listed in score.json (`counts`).

## Concentration

Top-5 share = signed reduction from the 5 people with the largest absolute change over the total; it exceeds 1 when other people's error rose.

- resize_only, add C4 to C5 (primary): error fell in 211/222 person-offset-directions (rose in 11); 35/37 people improved; top 5 people carry 0.49 of the reduction.
- resize_only, add C3 after C4: error fell in 183/222 person-offset-directions (rose in 21); 32/37 people improved; top 5 people carry 0.44 of the reduction.
- resize_only, combined: add C4+C3 to C5: error fell in 218/222 person-offset-directions (rose in 4); 37/37 people improved; top 5 people carry 0.46 of the reduction.
- neither, add C4 to C5 (primary): error fell in 366/402 person-offset-directions (rose in 36); 63/67 people improved; top 5 people carry 0.39 of the reduction.
- neither, add C3 after C4: error fell in 312/402 person-offset-directions (rose in 48); 55/67 people improved; top 5 people carry 0.29 of the reduction.
- neither, combined: add C4+C3 to C5: error fell in 393/402 person-offset-directions (rose in 9); 66/67 people improved; top 5 people carry 0.38 of the reduction.

## Per offset and direction

| Cohort | dx,dy | Recipient | Units | C5 R² | C5+C4 R² | C5+C4+C3 R² | C4 fraction removed | C3-after-C4 R² gain | Combined fraction removed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 37 | +0.704 [+0.563, +0.786] | +0.947 [+0.916, +0.964] | +0.982 [+0.970, +0.989] | +0.821 [+0.779, +0.849] | +0.035 [+0.021, +0.061] | +0.940 [+0.903, +0.965] |
| resize_only | +0,+0 | large | 37 | +0.758 [+0.609, +0.838] | +0.948 [+0.912, +0.966] | +0.964 [+0.927, +0.983] | +0.785 [+0.715, +0.831] | +0.017 [-0.005, +0.045] | +0.853 [+0.715, +0.933] |
| resize_only | -8,+0 | small | 37 | +0.672 [+0.524, +0.768] | +0.930 [+0.864, +0.962] | +0.984 [+0.974, +0.989] | +0.787 [+0.641, +0.863] | +0.054 [+0.025, +0.111] | +0.951 [+0.925, +0.970] |
| resize_only | -8,+0 | large | 37 | +0.729 [+0.592, +0.820] | +0.944 [+0.906, +0.966] | +0.972 [+0.942, +0.988] | +0.794 [+0.703, +0.858] | +0.028 [+0.013, +0.054] | +0.898 [+0.801, +0.954] |
| resize_only | +8,+0 | small | 37 | +0.664 [+0.510, +0.763] | +0.946 [+0.913, +0.963] | +0.985 [+0.978, +0.990] | +0.838 [+0.761, +0.884] | +0.039 [+0.023, +0.069] | +0.955 [+0.933, +0.972] |
| resize_only | +8,+0 | large | 37 | +0.710 [+0.564, +0.797] | +0.946 [+0.914, +0.964] | +0.977 [+0.963, +0.986] | +0.815 [+0.736, +0.868] | +0.031 [+0.015, +0.059] | +0.921 [+0.870, +0.957] |
| neither | +0,+0 | small | 67 | +0.715 [+0.629, +0.778] | +0.917 [+0.871, +0.944] | +0.946 [+0.892, +0.976] | +0.708 [+0.597, +0.790] | +0.029 [+0.008, +0.051] | +0.811 [+0.661, +0.911] |
| neither | +0,+0 | large | 67 | +0.722 [+0.626, +0.779] | +0.910 [+0.851, +0.943] | +0.946 [+0.891, +0.976] | +0.675 [+0.569, +0.763] | +0.036 [+0.015, +0.062] | +0.804 [+0.681, +0.903] |
| neither | -8,+0 | small | 67 | +0.732 [+0.635, +0.798] | +0.934 [+0.894, +0.956] | +0.962 [+0.922, +0.984] | +0.755 [+0.651, +0.819] | +0.028 [+0.011, +0.050] | +0.858 [+0.717, +0.937] |
| neither | -8,+0 | large | 67 | +0.735 [+0.628, +0.805] | +0.937 [+0.895, +0.961] | +0.970 [+0.944, +0.985] | +0.762 [+0.673, +0.829] | +0.033 [+0.018, +0.058] | +0.885 [+0.805, +0.938] |
| neither | +8,+0 | small | 67 | +0.671 [+0.560, +0.761] | +0.903 [+0.839, +0.938] | +0.945 [+0.896, +0.976] | +0.705 [+0.567, +0.801] | +0.042 [+0.023, +0.069] | +0.834 [+0.701, +0.926] |
| neither | +8,+0 | large | 67 | +0.666 [+0.529, +0.756] | +0.896 [+0.819, +0.941] | +0.949 [+0.904, +0.976] | +0.689 [+0.572, +0.788] | +0.053 [+0.027, +0.097] | +0.847 [+0.754, +0.920] |

Leave one offset out:

| Cohort | Dropped | C4 fraction removed | C3-after-C4 R² gain | Combined fraction removed |
| --- | --- | ---: | ---: | ---: |
| resize_only | drop +0,+0 | +0.810 [+0.722, +0.864] | +0.038 [+0.021, +0.069] | +0.933 [+0.894, +0.961] |
| resize_only | drop -8,+0 | +0.817 [+0.762, +0.853] | +0.030 [+0.016, +0.056] | +0.922 [+0.872, +0.955] |
| resize_only | drop +8,+0 | +0.798 [+0.727, +0.839] | +0.033 [+0.017, +0.063] | +0.914 [+0.850, +0.953] |
| neither | drop +0,+0 | +0.727 [+0.620, +0.803] | +0.038 [+0.023, +0.061] | +0.856 [+0.751, +0.927] |
| neither | drop -8,+0 | +0.695 [+0.585, +0.779] | +0.040 [+0.022, +0.065] | +0.826 [+0.711, +0.913] |
| neither | drop +8,+0 | +0.727 [+0.634, +0.795] | +0.031 [+0.018, +0.051] | +0.842 [+0.728, +0.918] |

## All local arms

| Cohort | Arm | R² vs native | RMSE | MAE |
| --- | --- | ---: | ---: | ---: |
| resize_only | no change | +0.000 | 0.703 | 0.519 |
| resize_only | noop | +0.000 [+0.000, +0.000] | 0.703 | 0.519 |
| resize_only | c5 | +0.706 [+0.581, +0.786] | 0.381 | 0.294 |
| resize_only | c3 | +0.094 [+0.048, +0.172] | 0.669 | 0.482 |
| resize_only | c4 | +0.354 [+0.258, +0.473] | 0.565 | 0.404 |
| resize_only | c3+c4 | +0.419 [+0.320, +0.561] | 0.536 | 0.374 |
| resize_only | c5+c3 | +0.776 [+0.691, +0.837] | 0.332 | 0.251 |
| resize_only | c5+c4 | +0.944 [+0.910, +0.962] | 0.167 | 0.122 |
| resize_only | c5+c3+c4 | +0.977 [+0.962, +0.986] | 0.105 | 0.077 |
| resize_only | whole_frozen (reference) | +0.977 [+0.962, +0.986] | 0.105 | 0.077 |
| resize_only | whole_native (reference) | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| resize_only | local_native (reference) | +0.973 [+0.944, +0.987] | 0.116 | 0.076 |
| neither | no change | +0.000 | 0.669 | 0.493 |
| neither | noop | +0.000 [+0.000, +0.000] | 0.669 | 0.493 |
| neither | c5 | +0.708 [+0.629, +0.765] | 0.361 | 0.270 |
| neither | c3 | +0.071 [+0.025, +0.123] | 0.645 | 0.471 |
| neither | c4 | +0.321 [+0.249, +0.385] | 0.551 | 0.406 |
| neither | c3+c4 | +0.373 [+0.285, +0.450] | 0.530 | 0.385 |
| neither | c5+c3 | +0.769 [+0.706, +0.817] | 0.322 | 0.239 |
| neither | c5+c4 | +0.917 [+0.870, +0.946] | 0.192 | 0.131 |
| neither | c5+c3+c4 | +0.954 [+0.914, +0.978] | 0.144 | 0.090 |
| neither | whole_frozen (reference) | +0.954 [+0.914, +0.978] | 0.144 | 0.090 |
| neither | whole_native (reference) | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| neither | local_native (reference) | +0.956 [+0.913, +0.981] | 0.140 | 0.084 |

## Detection rescues and reversals (secondary)

Candidate person logits replaced; recipient boxes, centerness and other class logits fixed. Rescues in the 1.00x-recipient direction, reversals in the 1.20x-recipient direction.

| Cohort | Arm | Rescues / n | Reversals / n |
| --- | --- | ---: | ---: |
| resize_only | reference_c5 | 14/111 | 12/111 |
| resize_only | c5 | 14/111 | 12/111 |
| resize_only | c3 | 5/111 | 8/111 |
| resize_only | c4 | 9/111 | 9/111 |
| resize_only | c3+c4 | 13/111 | 12/111 |
| resize_only | c5+c3 | 17/111 | 18/111 |
| resize_only | c5+c4 | 16/111 | 22/111 |
| resize_only | c5+c3+c4 | 22/111 | 25/111 |
| neither | reference_c5 | 11/201 | 17/201 |
| neither | c5 | 11/201 | 17/201 |
| neither | c3 | 3/201 | 7/201 |
| neither | c4 | 2/201 | 8/201 |
| neither | c3+c4 | 5/201 | 12/201 |
| neither | c5+c3 | 14/201 | 19/201 |
| neither | c5+c4 | 11/201 | 18/201 |
| neither | c5+c3+c4 | 16/201 | 19/201 |

## Checks

`{"c4_v1_max_abs_diff": 0, "c4_v1_rows": 624, "c4_v1_rows_equal": 624, "c5_reference_exact": 624, "c5_reference_rows": 624, "c5_vs_reference_logit": 0, "grid_checks": 636, "local_sum_vs_copy_feature": 0.00014488399028778076, "local_sum_vs_copy_logit": 0.0013403892517089844, "logits_match_native_stage": 636, "native_pyramids": 492, "noop_exact": 816, "noop_levels": 816, "path_sum_vs_map_feature": 0.00019213557243347168, "path_vs_telescoped_feature": 0.00019440054893493652, "replay_invariants": 7488, "sum_max": 5.960464477539063e-08, "whole_native_vs_donor_max": 0}`

Limits: previously scored images whose cohorts were selected with the related resize outcome; only P3/P4 candidates; selected person logits enter postprocessing; GroupNorm moments frozen on the local patch.
