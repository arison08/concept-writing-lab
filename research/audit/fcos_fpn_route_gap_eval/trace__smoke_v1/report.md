# FCOS C5-route gap: development-fixture smoke of the locked path (not a result)

Development fixture. Lock `research/audit/fcos_fpn_route_gap_eval/lock__smoke_v1.json` (sha256 `85d83d2013b4…`). Offsets (−8,0), (0,0), (+8,0); both recipient directions; the development local P3/P4 patch with recipient GroupNorm frozen; the classification tower is rerun for every joint transfer. C4 is the FPN source path (P4 lateral and top-down into P3), not the C4 backbone-state swap before layer4. Errors are against the native donor − recipient person-logit change at the same candidates, with identical support in every paired arm.

## Primary: C5-only error removed by adding C4

- **Primary, resize_only:** fraction removed **+0.863 [+0.806, +0.889]**; R² vs native +0.710 [+0.414, +0.769] → +0.960 [+0.907, +0.974] (gain +0.250 [+0.204, +0.507]).
- **Separate cohort, neither:** fraction removed **+0.930 [+0.726, +0.977]**; R² vs native +0.573 [+0.505, +0.591] → +0.970 [+0.872, +0.990] (gain +0.397 [+0.340, +0.414]).

Development reference (resize-only): R² C5 +0.566, C5+C4 +0.891, C5+C4+C3 +0.973; fraction removed by C4 +0.750.

## C3 after C4, the combined step and ordering

| Cohort | Contrast | From → to | R² from | R² to | Absolute R² gain | Fraction of residual removed | ΔMAE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| resize_only | add C4 to C5 (primary) | c5 → c5+c4 | +0.710 [+0.414, +0.769] | +0.960 [+0.907, +0.974] | +0.250 [+0.204, +0.507] | +0.863 [+0.806, +0.889] | -0.178 |
| resize_only | add C3 after C4 | c5+c4 → c5+c3+c4 | +0.960 [+0.907, +0.974] | +0.977 [+0.927, +0.990] | +0.017 [+0.014, +0.055] | +0.420 [+0.168, +0.746] | -0.029 |
| resize_only | combined: add C4+C3 to C5 | c5 → c5+c3+c4 | +0.710 [+0.414, +0.769] | +0.977 [+0.927, +0.990] | +0.267 [+0.221, +0.562] | +0.921 [+0.839, +0.962] | -0.207 |
| resize_only | add C3 to C5 | c5 → c5+c3 | +0.710 [+0.414, +0.769] | +0.742 [+0.417, +0.775] | +0.032 [+0.000, +0.154] | +0.109 [+0.001, +0.355] | -0.023 |
| resize_only | add C4 after C3 | c5+c3 → c5+c3+c4 | +0.742 [+0.417, +0.775] | +0.977 [+0.927, +0.990] | +0.235 [+0.192, +0.559] | +0.911 [+0.751, +0.959] | -0.184 |
| neither | add C4 to C5 (primary) | c5 → c5+c4 | +0.573 [+0.505, +0.591] | +0.970 [+0.872, +0.990] | +0.397 [+0.340, +0.414] | +0.930 [+0.726, +0.977] | -0.240 |
| neither | add C3 after C4 | c5+c4 → c5+c3+c4 | +0.970 [+0.872, +0.990] | +0.996 [+0.987, +0.998] | +0.026 [+0.008, +0.115] | +0.862 [+0.784, +0.900] | -0.053 |
| neither | combined: add C4+C3 to C5 | c5 → c5+c3+c4 | +0.573 [+0.505, +0.591] | +0.996 [+0.987, +0.998] | +0.423 [+0.407, +0.485] | +0.990 [+0.973, +0.995] | -0.293 |
| neither | add C3 to C5 | c5 → c5+c3 | +0.573 [+0.505, +0.591] | +0.646 [+0.580, +0.696] | +0.073 [+0.064, +0.165] | +0.171 [+0.151, +0.352] | -0.028 |
| neither | add C4 after C3 | c5+c3 → c5+c3+c4 | +0.646 [+0.580, +0.696] | +0.996 [+0.987, +0.998] | +0.350 [+0.291, +0.410] | +0.988 [+0.958, +0.994] | -0.265 |

Ordering rule: ordering holds when R²(c5) < R²(c5+c4) < R²(c5+c3+c4) and the 95% intervals of both the primary fraction and the C3-after-C4 R² gain exclude zero.

- resize_only: points ordered True; primary interval excludes zero True; C3-after-C4 gain interval excludes zero True; **ordering holds: True**.
- neither: points ordered True; primary interval excludes zero True; C3-after-C4 gain interval excludes zero True; **ordering holds: True**.

## Sample sizes and exclusions

| Cohort | Eligible people | Eligible images | People replayed | No P3/P4 candidates | Partial coverage | Person-offset-directions | Contributing images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 6 | 4 | 6 | 0 | 0 | 36 | 4 |
| neither | 4 | 3 | 4 | 0 | 0 | 24 | 3 |

People without P3/P4 candidates are listed in score.json (`counts`).

## Concentration

Top-5 share = signed reduction from the 5 people with the largest absolute change over the total; it exceeds 1 when other people's error rose.

- resize_only, add C4 to C5 (primary): error fell in 36/36 person-offset-directions (rose in 0); 6/6 people improved; top 5 people carry 0.97 of the reduction.
- resize_only, add C3 after C4: error fell in 27/36 person-offset-directions (rose in 9); 5/6 people improved; top 5 people carry 1.01 of the reduction.
- resize_only, combined: add C4+C3 to C5: error fell in 34/36 person-offset-directions (rose in 2); 6/6 people improved; top 5 people carry 0.98 of the reduction.
- neither, add C4 to C5 (primary): error fell in 24/24 person-offset-directions (rose in 0); 4/4 people improved; top 5 people carry 1.00 of the reduction.
- neither, add C3 after C4: error fell in 24/24 person-offset-directions (rose in 0); 4/4 people improved; top 5 people carry 1.00 of the reduction.
- neither, combined: add C4+C3 to C5: error fell in 24/24 person-offset-directions (rose in 0); 4/4 people improved; top 5 people carry 1.00 of the reduction.

## Per offset and direction

| Cohort | dx,dy | Recipient | Units | C5 R² | C5+C4 R² | C5+C4+C3 R² | C4 fraction removed | C3-after-C4 R² gain | Combined fraction removed |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 6 | +0.701 [+0.394, +0.811] | +0.974 [+0.912, +0.980] | +0.992 [+0.972, +0.993] | +0.914 [+0.807, +0.935] | +0.018 [+0.014, +0.060] | +0.974 [+0.950, +0.979] |
| resize_only | +0,+0 | large | 6 | +0.525 [+0.243, +0.617] | +0.972 [+0.909, +0.981] | +0.989 [+0.967, +0.995] | +0.940 [+0.847, +0.953] | +0.018 [+0.014, +0.075] | +0.978 [+0.953, +0.988] |
| resize_only | -8,+0 | small | 6 | +0.812 [+0.597, +0.843] | +0.977 [+0.925, +0.986] | +0.983 [+0.931, +0.991] | +0.876 [+0.779, +0.911] | +0.006 [+0.005, +0.036] | +0.909 [+0.798, +0.956] |
| resize_only | -8,+0 | large | 6 | +0.786 [+0.226, +0.851] | +0.946 [+0.858, +0.962] | +0.965 [+0.863, +0.983] | +0.749 [+0.703, +0.856] | +0.019 [+0.005, +0.068] | +0.839 [+0.719, +0.944] |
| resize_only | +8,+0 | small | 6 | +0.721 [+0.377, +0.830] | +0.929 [+0.875, +0.959] | +0.967 [+0.910, +0.994] | +0.745 [+0.683, +0.896] | +0.039 [+0.028, +0.052] | +0.883 [+0.767, +0.981] |
| resize_only | +8,+0 | large | 6 | +0.661 [+0.333, +0.806] | +0.947 [+0.892, +0.973] | +0.953 [+0.888, +0.992] | +0.843 [+0.821, +0.869] | +0.006 [-0.010, +0.053] | +0.861 [+0.803, +0.973] |
| neither | +0,+0 | small | 4 | +0.511 [+0.427, +0.649] | +0.956 [+0.809, +0.968] | +0.995 [+0.986, +0.997] | +0.910 [+0.633, +0.944] | +0.038 [+0.029, +0.177] | +0.989 [+0.973, +0.994] |
| neither | +0,+0 | large | 4 | +0.410 [+0.309, +0.461] | +0.942 [+0.534, +0.990] | +0.995 [+0.985, +0.998] | +0.901 [+0.326, +0.983] | +0.053 [+0.009, +0.451] | +0.992 [+0.978, +0.997] |
| neither | -8,+0 | small | 4 | +0.538 [+0.409, +0.690] | +0.970 [+0.874, +0.988] | +0.993 [+0.984, +0.995] | +0.936 [+0.766, +0.974] | +0.023 [+0.007, +0.110] | +0.986 [+0.961, +0.990] |
| neither | -8,+0 | large | 4 | +0.631 [+0.390, +0.675] | +0.979 [+0.906, +0.996] | +0.995 [+0.985, +0.997] | +0.944 [+0.824, +0.987] | +0.016 [+0.001, +0.079] | +0.987 [+0.975, +0.991] |
| neither | +8,+0 | small | 4 | +0.551 [+0.489, +0.632] | +0.978 [+0.867, +0.991] | +0.998 [+0.987, +1.000] | +0.951 [+0.740, +0.980] | +0.020 [+0.009, +0.124] | +0.996 [+0.965, +0.999] |
| neither | +8,+0 | large | 4 | +0.714 [+0.435, +0.758] | +0.981 [+0.873, +0.997] | +0.998 [+0.988, +0.999] | +0.934 [+0.749, +0.988] | +0.016 [+0.002, +0.117] | +0.992 [+0.978, +0.997] |

Leave one offset out:

| Cohort | Dropped | C4 fraction removed | C3-after-C4 R² gain | Combined fraction removed |
| --- | --- | ---: | ---: | ---: |
| resize_only | drop +0,+0 | +0.804 [+0.752, +0.871] | +0.016 [+0.008, +0.050] | +0.871 [+0.772, +0.963] |
| resize_only | drop -8,+0 | +0.888 [+0.833, +0.915] | +0.020 [+0.017, +0.059] | +0.942 [+0.873, +0.972] |
| resize_only | drop +8,+0 | +0.882 [+0.828, +0.904] | +0.015 [+0.013, +0.057] | +0.935 [+0.866, +0.959] |
| neither | drop +0,+0 | +0.942 [+0.787, +0.981] | +0.019 [+0.005, +0.107] | +0.990 [+0.971, +0.995] |
| neither | drop -8,+0 | +0.926 [+0.692, +0.975] | +0.029 [+0.009, +0.145] | +0.992 [+0.974, +0.997] |
| neither | drop +8,+0 | +0.923 [+0.640, +0.973] | +0.031 [+0.009, +0.156] | +0.988 [+0.973, +0.993] |

## All local arms

| Cohort | Arm | R² vs native | RMSE | MAE |
| --- | --- | ---: | ---: | ---: |
| resize_only | no change | +0.000 | 0.710 | 0.538 |
| resize_only | noop | +0.000 [+0.000, +0.000] | 0.710 | 0.538 |
| resize_only | c5 | +0.710 [+0.414, +0.769] | 0.382 | 0.281 |
| resize_only | c3 | +0.020 [-0.004, +0.098] | 0.703 | 0.531 |
| resize_only | c4 | +0.418 [+0.280, +0.624] | 0.542 | 0.397 |
| resize_only | c3+c4 | +0.419 [+0.360, +0.611] | 0.541 | 0.396 |
| resize_only | c5+c3 | +0.742 [+0.417, +0.775] | 0.361 | 0.258 |
| resize_only | c5+c4 | +0.960 [+0.907, +0.974] | 0.141 | 0.103 |
| resize_only | c5+c3+c4 | +0.977 [+0.927, +0.990] | 0.108 | 0.074 |
| resize_only | whole_frozen (reference) | +0.977 [+0.927, +0.990] | 0.107 | 0.074 |
| resize_only | whole_native (reference) | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| resize_only | local_native (reference) | +0.977 [+0.925, +0.989] | 0.109 | 0.073 |
| neither | no change | +0.000 | 0.702 | 0.476 |
| neither | noop | +0.000 [+0.000, +0.000] | 0.702 | 0.476 |
| neither | c5 | +0.573 [+0.505, +0.591] | 0.459 | 0.328 |
| neither | c3 | +0.062 [+0.046, +0.066] | 0.680 | 0.466 |
| neither | c4 | +0.666 [+0.385, +0.728] | 0.406 | 0.298 |
| neither | c3+c4 | +0.695 [+0.385, +0.774] | 0.388 | 0.285 |
| neither | c5+c3 | +0.646 [+0.580, +0.696] | 0.418 | 0.300 |
| neither | c5+c4 | +0.970 [+0.872, +0.990] | 0.121 | 0.088 |
| neither | c5+c3+c4 | +0.996 [+0.987, +0.998] | 0.045 | 0.035 |
| neither | whole_frozen (reference) | +0.996 [+0.987, +0.998] | 0.045 | 0.035 |
| neither | whole_native (reference) | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| neither | local_native (reference) | +0.997 [+0.992, +0.998] | 0.038 | 0.028 |

## Detection rescues and reversals (secondary)

Candidate person logits replaced; recipient boxes, centerness and other class logits fixed. Rescues in the 1.00x-recipient direction, reversals in the 1.20x-recipient direction.

| Cohort | Arm | Rescues / n | Reversals / n |
| --- | --- | ---: | ---: |
| resize_only | reference_c5 | 2/18 | 4/18 |
| resize_only | c5 | 2/18 | 4/18 |
| resize_only | c3 | 0/18 | 0/18 |
| resize_only | c4 | 0/18 | 2/18 |
| resize_only | c3+c4 | 0/18 | 2/18 |
| resize_only | c5+c3 | 2/18 | 4/18 |
| resize_only | c5+c4 | 2/18 | 4/18 |
| resize_only | c5+c3+c4 | 3/18 | 4/18 |
| neither | reference_c5 | 0/12 | 0/12 |
| neither | c5 | 0/12 | 0/12 |
| neither | c3 | 0/12 | 0/12 |
| neither | c4 | 0/12 | 1/12 |
| neither | c3+c4 | 1/12 | 1/12 |
| neither | c5+c3 | 0/12 | 0/12 |
| neither | c5+c4 | 2/12 | 2/12 |
| neither | c5+c3+c4 | 2/12 | 2/12 |

## Checks

`{"c4_v1_max_abs_diff": 0, "c4_v1_rows": 60, "c4_v1_rows_equal": 60, "c5_reference_exact": 60, "c5_reference_rows": 60, "c5_vs_reference_logit": 0, "grid_checks": 60, "local_sum_vs_copy_feature": 0.00011232122778892517, "local_sum_vs_copy_logit": 0.000904083251953125, "logits_match_native_stage": 60, "native_pyramids": 42, "noop_exact": 78, "noop_levels": 78, "path_sum_vs_map_feature": 0.00018100440502166748, "path_vs_telescoped_feature": 0.00017574429512023926, "replay_invariants": 720, "sum_max": 5.960464477539063e-08, "whole_native_vs_donor_max": 0}`; development records identical: `{"images": 5, "identical": 5}`

Limits: previously scored images whose cohorts were selected with the related resize outcome; only P3/P4 candidates; selected person logits enter postprocessing; GroupNorm moments frozen on the local patch.
