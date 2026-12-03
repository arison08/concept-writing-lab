# FCOS C5-route gap: FPN sources, patch extent and GroupNorm

Development replay on 5 images of the 93-image split, using the saved scale × translation cases, eligibility and mapped candidate cells at (−8,0), (0,0) and (+8,0). Within each offset the 1.00x and 1.20x renders share the identical grid; both recipient directions are pooled unless shown. Every arm recomputes the classification head; joint arms are replayed jointly, never summed. The target is the native donor − recipient person-logit change at the same P3/P4 candidates. C4 here is the FPN path (direct P4 lateral and top-down into P3), not the earlier swap of C4 activations before layer4.

## Primary: native-logit error removed by adding C3+C4 to C5 on the same patch

- **Primary, resize_only** (6 people, 36 person-offset-directions, 588 candidate logits, 4 images): fraction of C5-only error removed **+0.921 [+0.839, +0.962]**; R² vs native +0.710 [+0.414, +0.769] → +0.977 [+0.927, +0.990]; MAE 0.281 → 0.074 (no change 0.538).
- **Separate cohort, neither** (4 people, 24 person-offset-directions, 588 candidate logits, 3 images): fraction of C5-only error removed **+0.990 [+0.973, +0.995]**; R² vs native +0.573 [+0.505, +0.591] → +0.996 [+0.987, +0.998]; MAE 0.328 → 0.035 (no change 0.476).

## All arms against the native change

| Cohort | Arm | Patch | GroupNorm | R² vs native [95% CI] | RMSE | MAE |
| --- | --- | --- | --- | ---: | ---: | ---: |
| resize_only | no change | — | — | +0.000 | 0.710 | 0.538 |
| resize_only | noop | local | frozen | +0.000 [+0.000, +0.000] | 0.710 | 0.538 |
| resize_only | c5 | local | frozen | +0.710 [+0.414, +0.769] | 0.382 | 0.281 |
| resize_only | c3 | local | frozen | +0.020 [-0.004, +0.098] | 0.703 | 0.531 |
| resize_only | c4 | local | frozen | +0.418 [+0.280, +0.624] | 0.542 | 0.397 |
| resize_only | c3+c4 | local | frozen | +0.419 [+0.360, +0.611] | 0.541 | 0.396 |
| resize_only | c5+c3 | local | frozen | +0.742 [+0.417, +0.775] | 0.361 | 0.258 |
| resize_only | c5+c4 | local | frozen | +0.960 [+0.907, +0.974] | 0.141 | 0.103 |
| resize_only | c5+c3+c4 | local | frozen | +0.977 [+0.927, +0.990] | 0.108 | 0.074 |
| resize_only | whole_frozen | whole P3/P4 | frozen | +0.977 [+0.927, +0.990] | 0.107 | 0.074 |
| resize_only | whole_native | whole P3/P4 | native | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| resize_only | local_native | local | native | +0.977 [+0.925, +0.989] | 0.109 | 0.073 |
| neither | no change | — | — | +0.000 | 0.702 | 0.476 |
| neither | noop | local | frozen | +0.000 [+0.000, +0.000] | 0.702 | 0.476 |
| neither | c5 | local | frozen | +0.573 [+0.505, +0.591] | 0.459 | 0.328 |
| neither | c3 | local | frozen | +0.062 [+0.046, +0.066] | 0.680 | 0.466 |
| neither | c4 | local | frozen | +0.666 [+0.385, +0.728] | 0.406 | 0.298 |
| neither | c3+c4 | local | frozen | +0.695 [+0.385, +0.774] | 0.388 | 0.285 |
| neither | c5+c3 | local | frozen | +0.646 [+0.580, +0.696] | 0.418 | 0.300 |
| neither | c5+c4 | local | frozen | +0.970 [+0.872, +0.990] | 0.121 | 0.088 |
| neither | c5+c3+c4 | local | frozen | +0.996 [+0.987, +0.998] | 0.045 | 0.035 |
| neither | whole_frozen | whole P3/P4 | frozen | +0.996 [+0.987, +0.998] | 0.045 | 0.035 |
| neither | whole_native | whole P3/P4 | native | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| neither | local_native | local | native | +0.997 [+0.992, +0.998] | 0.038 | 0.028 |

## Contrasts (paired, same candidates)

Fraction = reduction in squared error as a share of the first arm's error. R² gain = the same reduction in units of the no-change error. The extent and normalization rows are a sequence of overlapping contrasts; they are not additive shares. Contrasts ending at `whole_native` remove all remaining error by construction (it reproduces the donor logits), so read their R² gain. With frozen GroupNorm the classification head sees 5 cells around each candidate (four 3×3 tower convolutions and the 3×3 classifier), which is the patch radius; local and whole-level frozen arms can then differ only where the patch is clipped at the image edge. Patch extent can matter mainly through recomputed GroupNorm statistics.

| Cohort | Contrast | From → to | Fraction of error removed | R² gain | ΔMAE |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | add C3+C4 to C5 (primary) | c5 → c5+c3+c4 | +0.921 [+0.839, +0.962] | +0.267 [+0.221, +0.562] | -0.207 |
| resize_only | add C3 to C5 | c5 → c5+c3 | +0.109 [+0.001, +0.355] | +0.032 [+0.000, +0.154] | -0.023 |
| resize_only | add C4 to C5 | c5 → c5+c4 | +0.863 [+0.806, +0.889] | +0.250 [+0.204, +0.507] | -0.178 |
| resize_only | C3+C4 without C5 vs C5 | c5 → c3+c4 | -1.008 [-1.664, +0.134] | -0.292 [-0.389, +0.069] | +0.115 |
| resize_only | whole level, frozen GN (extent) | c5+c3+c4 → whole_frozen | +0.010 [-0.000, +0.029] | +0.000 [-0.000, +0.000] | -0.000 |
| resize_only | native GN on local patch | c5+c3+c4 → local_native | -0.025 [-0.032, +0.072] | -0.001 [-0.002, +0.002] | -0.001 |
| resize_only | native GN on whole level | whole_frozen → whole_native | +1.000 [+1.000, +1.000] | +0.023 [+0.010, +0.073] | -0.074 |
| resize_only | whole level after native GN (extent) | local_native → whole_native | +1.000 [+1.000, +1.000] | +0.023 [+0.011, +0.075] | -0.073 |
| resize_only | GN gain local − GN gain whole | — | — | -0.023 [-0.075, -0.010] | — |
| neither | add C3+C4 to C5 (primary) | c5 → c5+c3+c4 | +0.990 [+0.973, +0.995] | +0.423 [+0.407, +0.485] | -0.293 |
| neither | add C3 to C5 | c5 → c5+c3 | +0.171 [+0.151, +0.352] | +0.073 [+0.064, +0.165] | -0.028 |
| neither | add C4 to C5 | c5 → c5+c4 | +0.930 [+0.726, +0.977] | +0.397 [+0.340, +0.414] | -0.240 |
| neither | C3+C4 without C5 vs C5 | c5 → c3+c4 | +0.286 [-0.312, +0.542] | +0.122 [-0.146, +0.268] | -0.042 |
| neither | whole level, frozen GN (extent) | c5+c3+c4 → whole_frozen | +0.001 [+0.000, +0.001] | +0.000 [+0.000, +0.000] | -0.000 |
| neither | native GN on local patch | c5+c3+c4 → local_native | +0.287 [+0.244, +0.378] | +0.001 [+0.001, +0.005] | -0.007 |
| neither | native GN on whole level | whole_frozen → whole_native | +1.000 [+1.000, +1.000] | +0.004 [+0.002, +0.013] | -0.035 |
| neither | whole level after native GN (extent) | local_native → whole_native | +1.000 [+1.000, +1.000] | +0.003 [+0.002, +0.008] | -0.028 |
| neither | GN gain local − GN gain whole | — | — | -0.003 [-0.008, -0.002] | — |

## Is the primary contrast driven by a few people or offsets?

- resize_only: error fell in 34/36 person-offset-directions (rose in 2); 6/6 people improved overall; the top 5 people account for 0.98 of the total reduction.
- neither: error fell in 24/24 person-offset-directions (rose in 0); 4/4 people improved overall; the top 5 people account for 1.00 of the total reduction.

| Cohort | dx,dy | Recipient | Units | C5 R² | C5+C3+C4 R² | Fraction removed | Whole frozen R² | Local native R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 6 | +0.701 [+0.394, +0.811] | +0.992 [+0.972, +0.993] | +0.974 [+0.950, +0.979] | +0.993 [+0.972, +0.994] | +0.992 [+0.979, +0.993] |
| resize_only | +0,+0 | large | 6 | +0.525 [+0.243, +0.617] | +0.989 [+0.967, +0.995] | +0.978 [+0.953, +0.988] | +0.989 [+0.967, +0.995] | +0.989 [+0.966, +0.995] |
| resize_only | -8,+0 | small | 6 | +0.812 [+0.597, +0.843] | +0.983 [+0.931, +0.991] | +0.909 [+0.798, +0.956] | +0.983 [+0.931, +0.991] | +0.983 [+0.931, +0.992] |
| resize_only | -8,+0 | large | 6 | +0.786 [+0.226, +0.851] | +0.965 [+0.863, +0.983] | +0.839 [+0.719, +0.944] | +0.966 [+0.863, +0.983] | +0.965 [+0.859, +0.983] |
| resize_only | +8,+0 | small | 6 | +0.721 [+0.377, +0.830] | +0.967 [+0.910, +0.994] | +0.883 [+0.767, +0.981] | +0.968 [+0.910, +0.994] | +0.966 [+0.907, +0.994] |
| resize_only | +8,+0 | large | 6 | +0.661 [+0.333, +0.806] | +0.953 [+0.888, +0.992] | +0.861 [+0.803, +0.973] | +0.954 [+0.888, +0.992] | +0.949 [+0.881, +0.992] |
| neither | +0,+0 | small | 4 | +0.511 [+0.427, +0.649] | +0.995 [+0.986, +0.997] | +0.989 [+0.973, +0.994] | +0.995 [+0.986, +0.997] | +0.996 [+0.989, +0.997] |
| neither | +0,+0 | large | 4 | +0.410 [+0.309, +0.461] | +0.995 [+0.985, +0.998] | +0.992 [+0.978, +0.997] | +0.995 [+0.985, +0.998] | +0.997 [+0.989, +0.998] |
| neither | -8,+0 | small | 4 | +0.538 [+0.409, +0.690] | +0.993 [+0.984, +0.995] | +0.986 [+0.961, +0.990] | +0.994 [+0.984, +0.995] | +0.995 [+0.988, +0.996] |
| neither | -8,+0 | large | 4 | +0.631 [+0.390, +0.675] | +0.995 [+0.985, +0.997] | +0.987 [+0.975, +0.991] | +0.995 [+0.985, +0.997] | +0.997 [+0.990, +0.998] |
| neither | +8,+0 | small | 4 | +0.551 [+0.489, +0.632] | +0.998 [+0.987, +1.000] | +0.996 [+0.965, +0.999] | +0.998 [+0.987, +1.000] | +0.998 [+0.990, +1.000] |
| neither | +8,+0 | large | 4 | +0.714 [+0.435, +0.758] | +0.998 [+0.988, +0.999] | +0.992 [+0.978, +0.997] | +0.998 [+0.988, +0.999] | +0.998 [+0.990, +1.000] |

Leave one offset out (primary fraction): resize_only|drop +0,+0 +0.871 [+0.772, +0.963]; resize_only|drop -8,+0 +0.942 [+0.873, +0.972]; resize_only|drop +8,+0 +0.935 [+0.866, +0.959]; neither|drop +0,+0 +0.990 [+0.971, +0.995]; neither|drop -8,+0 +0.992 [+0.974, +0.997]; neither|drop +8,+0 +0.988 [+0.973, +0.993].

## Threshold outcomes (secondary)

Rescues in the 1.00x-recipient direction and reversals in the 1.20x-recipient direction, with candidate person logits replaced and boxes, centerness and other class logits fixed.

| Cohort | Arm | 1.00x recipient: rescues / n | 1.20x recipient: reversals / n |
| --- | --- | ---: | ---: |
| resize_only | noop | 0/18 | 0/18 |
| resize_only | c5 | 2/18 | 4/18 |
| resize_only | c3 | 0/18 | 0/18 |
| resize_only | c4 | 0/18 | 2/18 |
| resize_only | c3+c4 | 0/18 | 2/18 |
| resize_only | c5+c3 | 2/18 | 4/18 |
| resize_only | c5+c4 | 2/18 | 4/18 |
| resize_only | c5+c3+c4 | 3/18 | 4/18 |
| resize_only | whole_frozen | 3/18 | 4/18 |
| resize_only | whole_native | 2/18 | 4/18 |
| resize_only | local_native | 3/18 | 4/18 |
| resize_only | reference_c5 | 2/18 | 4/18 |
| neither | noop | 0/12 | 0/12 |
| neither | c5 | 0/12 | 0/12 |
| neither | c3 | 0/12 | 0/12 |
| neither | c4 | 0/12 | 1/12 |
| neither | c3+c4 | 1/12 | 1/12 |
| neither | c5+c3 | 0/12 | 0/12 |
| neither | c5+c4 | 2/12 | 2/12 |
| neither | c5+c3+c4 | 2/12 | 2/12 |
| neither | whole_frozen | 2/12 | 2/12 |
| neither | whole_native | 2/12 | 2/12 |
| neither | local_native | 2/12 | 2/12 |
| neither | reference_c5 | 0/12 | 0/12 |

## Coverage and checks

Levels: P3 sources ['c3', 'c4', 'c5'], P4 sources ['c4', 'c5']; P5, P6 and P7 in every arm (no P5–P7 candidates are replayed). Candidates P3 954, P4 222; patch cells P3 12126 of 796224, P4 3468 of 58728 (summed over rows); mapped members on P5–P7 outside the analysis 0.

`{"c4_v1_max_abs_diff": 0, "c4_v1_rows": 60, "c4_v1_rows_equal": 60, "c5_reference_exact": 60, "c5_reference_rows": 60, "c5_vs_reference_logit": 0, "grid_checks": 60, "local_sum_vs_copy_feature": 0.00011232122778892517, "local_sum_vs_copy_logit": 0.000904083251953125, "logits_match_native_stage": 60, "native_pyramids": 42, "noop_exact": 78, "noop_levels": 78, "path_sum_vs_map_feature": 0.00018100440502166748, "path_vs_telescoped_feature": 0.00017574429512023926, "replay_invariants": 720, "sum_max": 5.960464477539063e-08, "whole_native_vs_donor_max": 0}`

Tolerances: telescoped source split vs native maps 2e-05; path deltas vs telescoped split and donor maps 0.001; reordered equivalent logit replays 0.002. The C5 arm uses the earlier replay's arithmetic and is compared with it exactly. Whole-level native GroupNorm is an accounting identity: it must return the donor's native logits. The local patch, frozen moments and P3/P4-only transfer are the earlier replay's conventions.
