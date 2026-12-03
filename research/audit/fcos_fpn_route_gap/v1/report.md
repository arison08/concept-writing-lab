# FCOS C5-route gap: FPN sources, patch extent and GroupNorm

Development replay on 93 images of the 93-image split, using the saved scale × translation cases, eligibility and mapped candidate cells at (−8,0), (0,0) and (+8,0). Within each offset the 1.00x and 1.20x renders share the identical grid; both recipient directions are pooled unless shown. Every arm recomputes the classification head; joint arms are replayed jointly, never summed. The target is the native donor − recipient person-logit change at the same P3/P4 candidates. C4 here is the FPN path (direct P4 lateral and top-down into P3), not the earlier swap of C4 activations before layer4.

## Primary: native-logit error removed by adding C3+C4 to C5 on the same patch

- **Primary, resize_only** (16 people, 96 person-offset-directions, 1926 candidate logits, 10 images): fraction of C5-only error removed **+0.937 [+0.884, +0.966]**; R² vs native +0.566 [+0.328, +0.723] → +0.973 [+0.939, +0.986]; MAE 0.266 → 0.066 (no change 0.401).
- **Separate cohort, neither** (24 people, 144 person-offset-directions, 3450 candidate logits, 13 images): fraction of C5-only error removed **+0.939 [+0.898, +0.979]**; R² vs native +0.707 [+0.543, +0.839] → +0.982 [+0.964, +0.993]; MAE 0.227 → 0.058 (no change 0.402).

## All arms against the native change

| Cohort | Arm | Patch | GroupNorm | R² vs native [95% CI] | RMSE | MAE |
| --- | --- | --- | --- | ---: | ---: | ---: |
| resize_only | no change | — | — | +0.000 | 0.535 | 0.401 |
| resize_only | noop | local | frozen | +0.000 [+0.000, +0.000] | 0.535 | 0.401 |
| resize_only | c5 | local | frozen | +0.566 [+0.328, +0.723] | 0.352 | 0.266 |
| resize_only | c3 | local | frozen | +0.082 [-0.015, +0.253] | 0.512 | 0.380 |
| resize_only | c4 | local | frozen | +0.430 [+0.351, +0.528] | 0.404 | 0.292 |
| resize_only | c3+c4 | local | frozen | +0.475 [+0.380, +0.620] | 0.387 | 0.275 |
| resize_only | c5+c3 | local | frozen | +0.677 [+0.492, +0.769] | 0.304 | 0.232 |
| resize_only | c5+c4 | local | frozen | +0.891 [+0.771, +0.956] | 0.176 | 0.119 |
| resize_only | c5+c3+c4 | local | frozen | +0.973 [+0.939, +0.986] | 0.088 | 0.066 |
| resize_only | whole_frozen | whole P3/P4 | frozen | +0.973 [+0.939, +0.986] | 0.088 | 0.066 |
| resize_only | whole_native | whole P3/P4 | native | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| resize_only | local_native | local | native | +0.975 [+0.942, +0.987] | 0.085 | 0.062 |
| neither | no change | — | — | +0.000 | 0.589 | 0.402 |
| neither | noop | local | frozen | +0.000 [+0.000, +0.000] | 0.589 | 0.402 |
| neither | c5 | local | frozen | +0.707 [+0.543, +0.839] | 0.319 | 0.227 |
| neither | c3 | local | frozen | +0.035 [+0.010, +0.064] | 0.579 | 0.396 |
| neither | c4 | local | frozen | +0.444 [+0.241, +0.649] | 0.439 | 0.291 |
| neither | c3+c4 | local | frozen | +0.472 [+0.254, +0.681] | 0.428 | 0.281 |
| neither | c5+c3 | local | frozen | +0.745 [+0.598, +0.856] | 0.297 | 0.213 |
| neither | c5+c4 | local | frozen | +0.960 [+0.918, +0.984] | 0.118 | 0.091 |
| neither | c5+c3+c4 | local | frozen | +0.982 [+0.964, +0.993] | 0.079 | 0.058 |
| neither | whole_frozen | whole P3/P4 | frozen | +0.982 [+0.964, +0.993] | 0.079 | 0.058 |
| neither | whole_native | whole P3/P4 | native | +1.000 [+1.000, +1.000] | 0.000 | 0.000 |
| neither | local_native | local | native | +0.983 [+0.967, +0.993] | 0.077 | 0.057 |

## Contrasts (paired, same candidates)

Fraction = reduction in squared error as a share of the first arm's error. R² gain = the same reduction in units of the no-change error. The extent and normalization rows are a sequence of overlapping contrasts; they are not additive shares. Contrasts ending at `whole_native` remove all remaining error by construction (it reproduces the donor logits), so read their R² gain. With frozen GroupNorm the classification head sees 5 cells around each candidate (four 3×3 tower convolutions and the 3×3 classifier), which is the patch radius; local and whole-level frozen arms can then differ only where the patch is clipped at the image edge. Patch extent can matter mainly through recomputed GroupNorm statistics.

| Cohort | Contrast | From → to | Fraction of error removed | R² gain | ΔMAE |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | add C3+C4 to C5 (primary) | c5 → c5+c3+c4 | +0.937 [+0.884, +0.966] | +0.407 [+0.258, +0.635] | -0.200 |
| resize_only | add C3 to C5 | c5 → c5+c3 | +0.256 [+0.034, +0.455] | +0.111 [+0.011, +0.275] | -0.034 |
| resize_only | add C4 to C5 | c5 → c5+c4 | +0.750 [+0.620, +0.851] | +0.325 [+0.219, +0.485] | -0.147 |
| resize_only | C3+C4 without C5 vs C5 | c5 → c3+c4 | -0.211 [-1.205, +0.404] | -0.091 [-0.334, +0.265] | +0.009 |
| resize_only | whole level, frozen GN (extent) | c5+c3+c4 → whole_frozen | +0.005 [-0.001, +0.016] | +0.000 [-0.000, +0.000] | -0.000 |
| resize_only | native GN on local patch | c5+c3+c4 → local_native | +0.065 [-0.003, +0.174] | +0.002 [-0.000, +0.005] | -0.004 |
| resize_only | native GN on whole level | whole_frozen → whole_native | +1.000 [+1.000, +1.000] | +0.027 [+0.014, +0.061] | -0.066 |
| resize_only | whole level after native GN (extent) | local_native → whole_native | +1.000 [+1.000, +1.000] | +0.025 [+0.013, +0.058] | -0.062 |
| resize_only | GN gain local − GN gain whole | — | — | -0.025 [-0.058, -0.012] | — |
| neither | add C3+C4 to C5 (primary) | c5 → c5+c3+c4 | +0.939 [+0.898, +0.979] | +0.275 [+0.149, +0.440] | -0.169 |
| neither | add C3 to C5 | c5 → c5+c3 | +0.130 [+0.054, +0.180] | +0.038 [+0.011, +0.075] | -0.014 |
| neither | add C4 to C5 | c5 → c5+c4 | +0.864 [+0.788, +0.937] | +0.253 [+0.137, +0.410] | -0.136 |
| neither | C3+C4 without C5 vs C5 | c5 → c3+c4 | -0.803 [-3.603, +0.260] | -0.235 [-0.579, +0.114] | +0.054 |
| neither | whole level, frozen GN (extent) | c5+c3+c4 → whole_frozen | -0.000 [-0.000, +0.000] | -0.000 [-0.000, +0.000] | +0.000 |
| neither | native GN on local patch | c5+c3+c4 → local_native | +0.046 [-0.217, +0.171] | +0.001 [-0.002, +0.004] | -0.001 |
| neither | native GN on whole level | whole_frozen → whole_native | +1.000 [+1.000, +1.000] | +0.018 [+0.007, +0.036] | -0.058 |
| neither | whole level after native GN (extent) | local_native → whole_native | +1.000 [+1.000, +1.000] | +0.017 [+0.007, +0.033] | -0.057 |
| neither | GN gain local − GN gain whole | — | — | -0.017 [-0.033, -0.007] | — |

## Is the primary contrast driven by a few people or offsets?

- resize_only: error fell in 94/96 person-offset-directions (rose in 2); 16/16 people improved overall; the top 5 people account for 0.68 of the total reduction.
- neither: error fell in 139/144 person-offset-directions (rose in 5); 24/24 people improved overall; the top 5 people account for 0.61 of the total reduction.

| Cohort | dx,dy | Recipient | Units | C5 R² | C5+C3+C4 R² | Fraction removed | Whole frozen R² | Local native R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | +0,+0 | small | 16 | +0.591 [+0.377, +0.762] | +0.983 [+0.954, +0.993] | +0.958 [+0.885, +0.983] | +0.983 [+0.954, +0.993] | +0.984 [+0.959, +0.994] |
| resize_only | +0,+0 | large | 16 | +0.542 [+0.376, +0.696] | +0.983 [+0.959, +0.992] | +0.964 [+0.915, +0.981] | +0.983 [+0.959, +0.992] | +0.985 [+0.963, +0.993] |
| resize_only | -8,+0 | small | 16 | +0.654 [+0.313, +0.800] | +0.976 [+0.932, +0.989] | +0.931 [+0.865, +0.965] | +0.976 [+0.932, +0.989] | +0.978 [+0.935, +0.990] |
| resize_only | -8,+0 | large | 16 | +0.622 [+0.229, +0.796] | +0.963 [+0.898, +0.982] | +0.902 [+0.824, +0.960] | +0.963 [+0.897, +0.982] | +0.965 [+0.899, +0.983] |
| resize_only | +8,+0 | small | 16 | +0.454 [+0.171, +0.704] | +0.967 [+0.934, +0.986] | +0.939 [+0.877, +0.971] | +0.967 [+0.934, +0.987] | +0.969 [+0.936, +0.987] |
| resize_only | +8,+0 | large | 16 | +0.473 [+0.216, +0.696] | +0.956 [+0.919, +0.977] | +0.917 [+0.858, +0.954] | +0.956 [+0.919, +0.978] | +0.958 [+0.921, +0.979] |
| neither | +0,+0 | small | 24 | +0.667 [+0.441, +0.840] | +0.983 [+0.970, +0.991] | +0.948 [+0.912, +0.980] | +0.983 [+0.970, +0.991] | +0.981 [+0.972, +0.991] |
| neither | +0,+0 | large | 24 | +0.706 [+0.451, +0.868] | +0.984 [+0.969, +0.994] | +0.946 [+0.903, +0.980] | +0.984 [+0.969, +0.994] | +0.985 [+0.973, +0.992] |
| neither | -8,+0 | small | 24 | +0.695 [+0.506, +0.826] | +0.980 [+0.959, +0.993] | +0.935 [+0.876, +0.978] | +0.980 [+0.959, +0.993] | +0.982 [+0.962, +0.993] |
| neither | -8,+0 | large | 24 | +0.724 [+0.521, +0.836] | +0.982 [+0.962, +0.994] | +0.936 [+0.888, +0.977] | +0.982 [+0.962, +0.994] | +0.984 [+0.965, +0.994] |
| neither | +8,+0 | small | 24 | +0.701 [+0.557, +0.842] | +0.982 [+0.962, +0.994] | +0.939 [+0.882, +0.986] | +0.982 [+0.962, +0.994] | +0.983 [+0.965, +0.995] |
| neither | +8,+0 | large | 24 | +0.749 [+0.550, +0.858] | +0.981 [+0.958, +0.994] | +0.926 [+0.873, +0.979] | +0.981 [+0.958, +0.994] | +0.983 [+0.963, +0.994] |

Leave one offset out (primary fraction): resize_only|drop +0,+0 +0.922 [+0.858, +0.961]; resize_only|drop -8,+0 +0.946 [+0.898, +0.970]; resize_only|drop +8,+0 +0.942 [+0.887, +0.969]; neither|drop +0,+0 +0.934 [+0.881, +0.979]; neither|drop -8,+0 +0.940 [+0.900, +0.980]; neither|drop +8,+0 +0.942 [+0.905, +0.978].

## Threshold outcomes (secondary)

Rescues in the 1.00x-recipient direction and reversals in the 1.20x-recipient direction, with candidate person logits replaced and boxes, centerness and other class logits fixed.

| Cohort | Arm | 1.00x recipient: rescues / n | 1.20x recipient: reversals / n |
| --- | --- | ---: | ---: |
| resize_only | noop | 0/48 | 0/48 |
| resize_only | c5 | 5/48 | 8/48 |
| resize_only | c3 | 2/48 | 1/48 |
| resize_only | c4 | 6/48 | 7/48 |
| resize_only | c3+c4 | 7/48 | 7/48 |
| resize_only | c5+c3 | 5/48 | 10/48 |
| resize_only | c5+c4 | 12/48 | 12/48 |
| resize_only | c5+c3+c4 | 15/48 | 14/48 |
| resize_only | whole_frozen | 15/48 | 14/48 |
| resize_only | whole_native | 13/48 | 16/48 |
| resize_only | local_native | 15/48 | 14/48 |
| resize_only | reference_c5 | 5/48 | 8/48 |
| neither | noop | 0/72 | 0/72 |
| neither | c5 | 0/72 | 1/72 |
| neither | c3 | 0/72 | 1/72 |
| neither | c4 | 2/72 | 5/72 |
| neither | c3+c4 | 3/72 | 5/72 |
| neither | c5+c3 | 1/72 | 2/72 |
| neither | c5+c4 | 6/72 | 6/72 |
| neither | c5+c3+c4 | 6/72 | 6/72 |
| neither | whole_frozen | 6/72 | 6/72 |
| neither | whole_native | 6/72 | 6/72 |
| neither | local_native | 6/72 | 6/72 |
| neither | reference_c5 | 0/72 | 1/72 |

## Coverage and checks

Levels: P3 sources ['c3', 'c4', 'c5'], P4 sources ['c4', 'c5']; P5, P6 and P7 in every arm (no P5–P7 candidates are replayed). Candidates P3 4050, P4 1326; patch cells P3 47954 of 3280224, P4 20670 of 422520 (summed over rows); mapped members on P5–P7 outside the analysis 198.

`{"c4_v1_max_abs_diff": 0, "c4_v1_rows": 240, "c4_v1_rows_equal": 240, "c5_reference_exact": 240, "c5_reference_rows": 240, "c5_vs_reference_logit": 0, "grid_checks": 246, "local_sum_vs_copy_feature": 0.0001402050256729126, "local_sum_vs_copy_logit": 0.000904083251953125, "logits_match_native_stage": 246, "native_pyramids": 177, "noop_exact": 342, "noop_levels": 342, "path_sum_vs_map_feature": 0.00018503516912460327, "path_vs_telescoped_feature": 0.0001971796154975891, "replay_invariants": 2880, "sum_max": 5.960464477539063e-08, "whole_native_vs_donor_max": 0}`

Tolerances: telescoped source split vs native maps 2e-05; path deltas vs telescoped split and donor maps 0.001; reordered equivalent logit replays 0.002. The C5 arm uses the earlier replay's arithmetic and is compared with it exactly. Whole-level native GroupNorm is an accounting identity: it must return the donor's native logits. The local patch, frozen moments and P3/P4-only transfer are the earlier replay's conventions.
