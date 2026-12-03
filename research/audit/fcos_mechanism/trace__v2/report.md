# FCOS resize mechanism (research/audit/fcos_mechanism/trace__v2)

**Discovery on tuning images.** 277 images. Original-size threshold 0.482947 (frozen in select__v1). Intervals: 95% paired image bootstrap (5000 resamples). Cohort comparisons are descriptive; swap results are interventions on the replayed postprocess with everything else held at the recipient run.

## Checks

- Replay equals torchvision postprocess (bitwise): 554/554 runs. Explicit forward vs model(): 554 exact, max diff 0.00e+00.
- No-op swap replays exact: 824/824. Score-only swaps left boxes unchanged: 4944/4944. Max box round trip 6.10e-05 px.
- Saved-run replay (554 runs with a saved record): dets identical 554, 0.50 TP/FP equal 554, assignments equal 554. Order-free pairing checks recorded for 554 runs, max box diff 0.00e+00 px, max score diff 0.00e+00, unpaired detections 0. 0.50 TP ours {'orig': 831, 'resize': 854} vs saved {'orig': 831, 'resize': 854}; FP ours {'orig': 142, 'resize': 184} vs saved {'orig': 142, 'resize': 184}.
- NMS-suppressed recorded candidates: 1776; suppressor found 1776, reliable 1768. Top-k boundaries with tied scores: 1; cap-boundary ties: 0.

## Who is recovered (descriptive)

Low-confidence cohort: 150 people. Resize only 45, threshold only 5, both 10, neither 90. Resize minus threshold recovered: 26.7% [19.2, 34.6]. Baseline misses (diagnostic): 103, resize-recovered 8.

| All images, per image | Resize − baseline | Threshold − baseline | Resize − threshold |
|---|---:|---:|---:|
| Correct detections ≥ op. point | +0.083 [+0.004, +0.166] | +0.054 [+0.029, +0.083] | +0.029 [-0.040, +0.101] |
| False positives | +0.152 [+0.065, +0.238] | +0.148 [+0.097, +0.206] | +0.004 [-0.083, +0.090] |
| Lost confident matches | +0.152 [+0.108, +0.199] | +0.000 [+0.000, +0.000] | |

Totals: TP baseline 831, resize 854, threshold 846; FP 142, 184, 183; lost 42 (resize), 0 (threshold).

## Correspondence coverage (primary rule)

Defensible classes (left of `ambiguous`) enter the intervention tables; every class keeps its count here.

| Group / outcome | Total | defensible_same_location | same_level_location_change | cross_level_change | defensible_no_original_candidate | defensible_no_resized_candidate | ambiguous | no_comparable_box | no_comparable_location | no_anchor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low_conf|both | 10 | 3 | 5 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| low_conf|neither | 90 | 29 | 33 | 26 | 0 | 0 | 2 | 0 | 0 | 0 |
| low_conf|resize_only | 45 | 19 | 20 | 5 | 0 | 0 | 1 | 0 | 0 | 0 |
| low_conf|threshold_only | 5 | 2 | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| miss|neither | 95 | 23 | 28 | 2 | 9 | 2 | 3 | 3 | 0 | 25 |
| miss|resize_only | 8 | 3 | 4 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |

Sensitivity (box rule): same pair as primary for 69/253 objects; explanation agrees for 31/63 resize-recovered objects. Coverage: {'low_conf': {'same_level_location_change': 65, 'cross_level_change': 27, 'ambiguous': 47, 'defensible_same_location': 10, 'no_comparable_box': 1}, 'miss': {'cross_level_change': 3, 'ambiguous': 21, 'same_level_location_change': 35, 'no_anchor': 25, 'defensible_no_original_candidate': 5, 'no_comparable_box': 7, 'defensible_same_location': 7}}.

## Interventions on defensible pairs

Forward: resized values transplanted into the original run (success = the person is matched at ≥ 0.50). Reverse: original values put back into the 1.20x run (undo = no longer matched at ≥ 0.50).

**low_conf|cross_level_change|not_recovered** (n = 28)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/28 | 0/28 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/28 | 1/28 | +0.073 / -0.076 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/28 | 1/28 | +0.016 / -0.019 | +0.000 / +0.000 | 0 | 0 | 28 |
| box | 2/28 | 0/28 | +0.000 / +0.000 | +0.094 / -0.094 | 0 | 0 | 27 |
| cls+ctr | 0/28 | 2/28 | +0.092 / -0.092 | +0.000 / +0.000 | 0 | 0 | 28 |
| cls+box | 1/28 | 0/28 | +0.073 / -0.076 | +0.094 / -0.094 | 0 | 0 | 27 |
| ctr+box | 1/28 | 0/28 | +0.016 / -0.019 | +0.094 / -0.094 | 0 | 0 | 28 |
| cls+ctr+box | 0/28 | 0/28 | +0.092 / -0.092 | +0.094 / -0.094 | 0 | 0 | 28 |
| full | 0/28 | 0/28 | +0.092 / -0.092 | +0.094 / -0.094 | 0 | 0 | 28 |
| region_cls | 0/28 | 2/28 | +0.073 / -0.076 | +0.000 / +0.000 | 0 | 1 | 0 |
| region_ctr | 2/28 | 2/28 | +0.016 / -0.019 | +0.000 / +0.000 | 2 | 1 | 28 |
| region_box | 2/28 | 0/28 | +0.000 / +0.000 | +0.094 / -0.094 | 0 | 0 | 27 |
| region_cls+ctr | 1/28 | 2/28 | +0.092 / -0.092 | +0.000 / +0.000 | 1 | 0 | 28 |
| region_full | 0/28 | 1/28 | +0.092 / -0.092 | +0.094 / -0.094 | 0 | 1 | 28 |
| oracle_remove_suppressor | 0/24 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/12 | 0/22 | +0.060 / -0.101 | +0.058 / -0.079 | 0 | 0 | 12 |

**low_conf|cross_level_change|resize_recovered** (n = 7)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/7 | 0/7 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 3/7 | 1/7 | +0.190 / -0.195 | +0.000 / +0.000 | 0 | 5 | 0 |
| ctr | 0/7 | 1/7 | +0.026 / -0.032 | +0.000 / +0.000 | 0 | 2 | 7 |
| box | 0/7 | 0/7 | +0.000 / +0.000 | +0.091 / -0.091 | 0 | 1 | 7 |
| cls+ctr | 6/7 | 1/7 | +0.222 / -0.222 | +0.000 / +0.000 | 0 | 6 | 7 |
| cls+box | 3/7 | 1/7 | +0.190 / -0.195 | +0.091 / -0.091 | 0 | 5 | 7 |
| ctr+box | 0/7 | 1/7 | +0.026 / -0.032 | +0.091 / -0.091 | 0 | 3 | 7 |
| cls+ctr+box | 6/7 | 1/7 | +0.222 / -0.222 | +0.091 / -0.091 | 0 | 6 | 7 |
| full | 6/7 | 1/7 | +0.222 / -0.222 | +0.091 / -0.091 | 0 | 6 | 7 |
| region_cls | 3/7 | 4/7 | +0.190 / -0.195 | +0.000 / +0.000 | 0 | 2 | 0 |
| region_ctr | 2/7 | 2/7 | +0.026 / -0.032 | +0.000 / +0.000 | 1 | 1 | 7 |
| region_box | 2/7 | 1/7 | +0.000 / +0.000 | +0.091 / -0.091 | 2 | 0 | 7 |
| region_cls+ctr | 6/7 | 5/7 | +0.222 / -0.222 | +0.000 / +0.000 | 0 | 2 | 7 |
| region_full | 7/7 | 7/7 | +0.222 / -0.222 | +0.091 / -0.091 | 0 | 0 | 7 |
| oracle_remove_suppressor | 0/7 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 3/7 | – / -0.222 | – / -0.091 | 0 | 4 | 0 |

**low_conf|defensible_same_location|not_recovered** (n = 31)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/31 | 0/31 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/31 | 1/31 | +0.004 / -0.006 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 1/31 | 0/31 | +0.001 / -0.002 | +0.000 / +0.000 | 0 | 0 | 31 |
| box | 0/31 | 0/31 | +0.000 / +0.000 | +0.022 / -0.022 | 0 | 0 | 31 |
| cls+ctr | 0/31 | 0/31 | +0.006 / -0.006 | +0.000 / +0.000 | 0 | 0 | 31 |
| cls+box | 0/31 | 1/31 | +0.004 / -0.006 | +0.022 / -0.022 | 0 | 0 | 31 |
| ctr+box | 1/31 | 0/31 | +0.001 / -0.002 | +0.022 / -0.022 | 0 | 0 | 31 |
| cls+ctr+box | 0/31 | 0/31 | +0.006 / -0.006 | +0.022 / -0.022 | 0 | 0 | 31 |
| full | 0/31 | 0/31 | +0.006 / -0.006 | +0.022 / -0.022 | 0 | 0 | 31 |
| region_cls | 0/31 | 2/31 | +0.004 / -0.006 | +0.000 / +0.000 | 0 | 1 | 0 |
| region_ctr | 2/31 | 0/31 | +0.001 / -0.002 | +0.000 / +0.000 | 1 | 0 | 31 |
| region_box | 0/31 | 0/31 | +0.000 / +0.000 | +0.022 / -0.022 | 0 | 0 | 31 |
| region_cls+ctr | 0/31 | 0/31 | +0.006 / -0.006 | +0.000 / +0.000 | 0 | 0 | 31 |
| region_full | 0/31 | 0/31 | +0.006 / -0.006 | +0.022 / -0.022 | 0 | 0 | 31 |
| oracle_remove_suppressor | not applicable | | | | | | |
| oracle_full_remove_suppressor | 0/6 | 0/20 | -0.066 / -0.046 | +0.018 / -0.007 | 0 | 0 | 6 |

**low_conf|defensible_same_location|resize_recovered** (n = 22)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/22 | 0/22 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 12/22 | 6/22 | +0.086 / -0.092 | +0.000 / +0.000 | 0 | 13 | 0 |
| ctr | 6/22 | 6/22 | +0.038 / -0.044 | +0.000 / +0.000 | 0 | 8 | 22 |
| box | 0/22 | 0/22 | +0.000 / +0.000 | +0.029 / -0.029 | 0 | 0 | 22 |
| cls+ctr | 22/22 | 9/22 | +0.130 / -0.130 | +0.000 / +0.000 | 0 | 13 | 22 |
| cls+box | 12/22 | 6/22 | +0.086 / -0.092 | +0.029 / -0.029 | 0 | 13 | 22 |
| ctr+box | 6/22 | 6/22 | +0.038 / -0.044 | +0.029 / -0.029 | 0 | 8 | 22 |
| cls+ctr+box | 22/22 | 9/22 | +0.130 / -0.130 | +0.029 / -0.029 | 0 | 13 | 22 |
| full | 22/22 | 9/22 | +0.130 / -0.130 | +0.029 / -0.029 | 0 | 13 | 22 |
| region_cls | 12/22 | 15/22 | +0.086 / -0.092 | +0.000 / +0.000 | 2 | 1 | 0 |
| region_ctr | 6/22 | 10/22 | +0.038 / -0.044 | +0.000 / +0.000 | 0 | 2 | 22 |
| region_box | 0/22 | 0/22 | +0.000 / +0.000 | +0.029 / -0.029 | 0 | 0 | 22 |
| region_cls+ctr | 22/22 | 22/22 | +0.130 / -0.130 | +0.000 / +0.000 | 0 | 0 | 22 |
| region_full | 22/22 | 22/22 | +0.130 / -0.130 | +0.029 / -0.029 | 0 | 0 | 22 |
| oracle_remove_suppressor | not applicable | | | | | | |
| oracle_full_remove_suppressor | 0/0 | 14/19 | – / -0.137 | – / -0.027 | 0 | 5 | 0 |

**low_conf|same_level_location_change|not_recovered** (n = 34)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/34 | 0/34 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/34 | 3/34 | +0.009 / -0.010 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 1/34 | 0/34 | +0.027 / -0.029 | +0.000 / +0.000 | 0 | 0 | 34 |
| box | 2/34 | 0/34 | +0.000 / +0.000 | +0.011 / -0.011 | 0 | 0 | 34 |
| cls+ctr | 0/34 | 2/34 | +0.037 / -0.037 | +0.000 / +0.000 | 0 | 0 | 34 |
| cls+box | 0/34 | 1/34 | +0.009 / -0.010 | +0.011 / -0.011 | 0 | 0 | 34 |
| ctr+box | 3/34 | 0/34 | +0.027 / -0.029 | +0.011 / -0.011 | 0 | 0 | 34 |
| cls+ctr+box | 0/34 | 0/34 | +0.037 / -0.037 | +0.011 / -0.011 | 0 | 0 | 34 |
| full | 0/34 | 0/34 | +0.037 / -0.037 | +0.011 / -0.011 | 0 | 0 | 34 |
| region_cls | 2/34 | 2/34 | +0.009 / -0.010 | +0.000 / +0.000 | 2 | 1 | 0 |
| region_ctr | 3/34 | 0/34 | +0.027 / -0.029 | +0.000 / +0.000 | 3 | 0 | 34 |
| region_box | 0/34 | 1/34 | +0.000 / +0.000 | +0.011 / -0.011 | 0 | 1 | 34 |
| region_cls+ctr | 2/34 | 1/34 | +0.037 / -0.037 | +0.000 / +0.000 | 2 | 0 | 34 |
| region_full | 0/34 | 0/34 | +0.037 / -0.037 | +0.011 / -0.011 | 0 | 0 | 34 |
| oracle_remove_suppressor | 1/32 | 0/3 | +0.000 / +0.000 | +0.000 / +0.000 | 1 | 0 | 0 |
| oracle_full_remove_suppressor | 0/13 | 0/21 | -0.015 / -0.071 | +0.011 / -0.034 | 0 | 0 | 13 |

**low_conf|same_level_location_change|resize_recovered** (n = 25)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/25 | 0/25 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 10/25 | 5/25 | +0.096 / -0.108 | +0.000 / +0.000 | 0 | 18 | 0 |
| ctr | 2/25 | 5/25 | +0.052 / -0.065 | +0.000 / +0.000 | 0 | 15 | 25 |
| box | 1/25 | 2/25 | +0.000 / +0.000 | +0.027 / -0.027 | 0 | 0 | 25 |
| cls+ctr | 22/25 | 5/25 | +0.161 / -0.161 | +0.000 / +0.000 | 0 | 20 | 25 |
| cls+box | 11/25 | 6/25 | +0.096 / -0.108 | +0.027 / -0.027 | 0 | 18 | 25 |
| ctr+box | 3/25 | 6/25 | +0.052 / -0.065 | +0.027 / -0.027 | 0 | 15 | 25 |
| cls+ctr+box | 24/25 | 5/25 | +0.161 / -0.161 | +0.027 / -0.027 | 0 | 20 | 25 |
| full | 24/25 | 5/25 | +0.161 / -0.161 | +0.027 / -0.027 | 0 | 20 | 25 |
| region_cls | 17/25 | 18/25 | +0.096 / -0.108 | +0.000 / +0.000 | 10 | 5 | 0 |
| region_ctr | 5/25 | 7/25 | +0.052 / -0.065 | +0.000 / +0.000 | 3 | 10 | 25 |
| region_box | 1/25 | 2/25 | +0.000 / +0.000 | +0.027 / -0.027 | 1 | 0 | 25 |
| region_cls+ctr | 23/25 | 21/25 | +0.161 / -0.161 | +0.000 / +0.000 | 0 | 4 | 25 |
| region_full | 25/25 | 24/25 | +0.161 / -0.161 | +0.027 / -0.027 | 0 | 1 | 25 |
| oracle_remove_suppressor | 0/25 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/1 | 14/25 | +0.068 / -0.161 | -0.056 / -0.027 | 0 | 11 | 1 |

**miss|cross_level_change|not_recovered** (n = 2)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/2 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/2 | 0/2 | +0.023 / -0.026 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/2 | 0/2 | +0.023 / -0.026 | +0.000 / +0.000 | 0 | 0 | 2 |
| box | 0/2 | 0/2 | +0.000 / +0.000 | +0.032 / -0.032 | 0 | 0 | 2 |
| cls+ctr | 0/2 | 0/2 | +0.049 / -0.049 | +0.000 / +0.000 | 0 | 0 | 2 |
| cls+box | 0/2 | 0/2 | +0.023 / -0.026 | +0.032 / -0.032 | 0 | 0 | 2 |
| ctr+box | 0/2 | 0/2 | +0.023 / -0.026 | +0.032 / -0.032 | 0 | 0 | 2 |
| cls+ctr+box | 0/2 | 0/2 | +0.049 / -0.049 | +0.032 / -0.032 | 0 | 0 | 2 |
| full | 0/2 | 0/2 | +0.049 / -0.049 | +0.032 / -0.032 | 0 | 0 | 2 |
| region_cls | 0/2 | 0/2 | +0.023 / -0.026 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/2 | 0/2 | +0.023 / -0.026 | +0.000 / +0.000 | 0 | 0 | 2 |
| region_box | 0/2 | 0/2 | +0.000 / +0.000 | +0.032 / -0.032 | 0 | 0 | 2 |
| region_cls+ctr | 0/2 | 0/2 | +0.049 / -0.049 | +0.000 / +0.000 | 0 | 0 | 2 |
| region_full | 0/2 | 0/2 | +0.049 / -0.049 | +0.032 / -0.032 | 0 | 0 | 2 |
| oracle_remove_suppressor | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 0/1 | – / -0.090 | – / -0.078 | 0 | 0 | 0 |

**miss|defensible_no_original_candidate|not_recovered** (n = 9)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/9 | 0/9 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/9 | 1/9 | +0.032 / -0.036 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/9 | 0/9 | +0.016 / -0.020 | +0.000 / +0.000 | 0 | 0 | 9 |
| box | 0/9 | 0/9 | +0.000 / +0.000 | +0.262 / -0.262 | 0 | 0 | 9 |
| cls+ctr | 0/9 | 0/9 | +0.052 / -0.052 | +0.000 / +0.000 | 0 | 0 | 9 |
| cls+box | 0/9 | 0/9 | +0.032 / -0.036 | +0.262 / -0.262 | 0 | 0 | 9 |
| ctr+box | 1/9 | 0/9 | +0.016 / -0.020 | +0.262 / -0.262 | 0 | 0 | 9 |
| cls+ctr+box | 0/9 | 0/9 | +0.052 / -0.052 | +0.262 / -0.262 | 0 | 0 | 9 |
| full | 0/9 | 0/9 | +0.052 / -0.052 | +0.262 / -0.262 | 0 | 0 | 9 |
| region_cls | 0/9 | 1/9 | +0.032 / -0.036 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/9 | 0/9 | +0.016 / -0.020 | +0.000 / +0.000 | 0 | 0 | 9 |
| region_box | 0/9 | 0/9 | +0.000 / +0.000 | +0.262 / -0.262 | 0 | 0 | 9 |
| region_cls+ctr | 0/9 | 0/9 | +0.052 / -0.052 | +0.000 / +0.000 | 0 | 0 | 9 |
| region_full | 0/9 | 0/9 | +0.052 / -0.052 | +0.262 / -0.262 | 0 | 0 | 9 |
| oracle_remove_suppressor | 0/5 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/2 | 0/1 | -0.002 / -0.001 | +0.176 / -0.144 | 0 | 0 | 2 |

**miss|defensible_no_original_candidate|resize_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 0/1 | +0.045 / -0.071 | +0.000 / +0.000 | 0 | 1 | 0 |
| ctr | 0/1 | 0/1 | +0.197 / -0.223 | +0.000 / +0.000 | 0 | 1 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.306 / -0.306 | 0 | 1 | 1 |
| cls+ctr | 0/1 | 0/1 | +0.268 / -0.268 | +0.000 / +0.000 | 0 | 1 | 1 |
| cls+box | 0/1 | 0/1 | +0.045 / -0.071 | +0.306 / -0.306 | 0 | 1 | 1 |
| ctr+box | 1/1 | 0/1 | +0.197 / -0.223 | +0.306 / -0.306 | 0 | 1 | 1 |
| cls+ctr+box | 1/1 | 0/1 | +0.268 / -0.268 | +0.306 / -0.306 | 0 | 1 | 1 |
| full | 1/1 | 0/1 | +0.268 / -0.268 | +0.306 / -0.306 | 0 | 1 | 1 |
| region_cls | 0/1 | 0/1 | +0.045 / -0.071 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 1/1 | +0.197 / -0.223 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 1/1 | +0.000 / +0.000 | +0.306 / -0.306 | 0 | 0 | 1 |
| region_cls+ctr | 0/1 | 1/1 | +0.268 / -0.268 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 1/1 | 1/1 | +0.268 / -0.268 | +0.306 / -0.306 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | not applicable | | | | | | |

**miss|defensible_no_resized_candidate|not_recovered** (n = 2)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/2 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/2 | 0/2 | -0.014 / +0.014 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/2 | 0/2 | +0.001 / -0.001 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/2 | 0/2 | +0.000 / +0.000 | -0.238 / +0.238 | 0 | 0 | 1 |
| cls+ctr | 0/2 | 0/2 | -0.013 / +0.013 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/2 | 0/2 | -0.014 / +0.014 | -0.238 / +0.238 | 0 | 0 | 1 |
| ctr+box | 0/2 | 0/2 | +0.001 / -0.001 | -0.238 / +0.238 | 0 | 0 | 1 |
| cls+ctr+box | 0/2 | 0/2 | -0.013 / +0.013 | -0.238 / +0.238 | 0 | 0 | 1 |
| full | 0/2 | 0/2 | -0.013 / +0.013 | -0.238 / +0.238 | 0 | 0 | 1 |
| region_cls | 0/2 | 0/2 | -0.014 / +0.014 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/2 | 0/2 | +0.001 / -0.001 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/2 | 0/2 | +0.000 / +0.000 | -0.238 / +0.238 | 0 | 0 | 1 |
| region_cls+ctr | 0/2 | 0/2 | -0.013 / +0.013 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 0/2 | 0/2 | -0.013 / +0.013 | -0.238 / +0.238 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/0 | 0/1 | – / +0.000 | – / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/1 | 0/0 | -0.021 / – | -0.135 / – | 0 | 0 | 1 |

**miss|defensible_same_location|not_recovered** (n = 23)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/23 | 0/23 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/23 | 0/23 | +0.007 / -0.009 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/23 | 0/23 | +0.009 / -0.011 | +0.000 / +0.000 | 0 | 0 | 22 |
| box | 0/23 | 0/23 | +0.000 / +0.000 | +0.015 / -0.015 | 0 | 0 | 21 |
| cls+ctr | 0/23 | 0/23 | +0.018 / -0.018 | +0.000 / +0.000 | 0 | 0 | 22 |
| cls+box | 0/23 | 0/23 | +0.007 / -0.009 | +0.015 / -0.015 | 0 | 0 | 21 |
| ctr+box | 0/23 | 0/23 | +0.009 / -0.011 | +0.015 / -0.015 | 0 | 0 | 22 |
| cls+ctr+box | 0/23 | 0/23 | +0.018 / -0.018 | +0.015 / -0.015 | 0 | 0 | 22 |
| full | 0/23 | 0/23 | +0.018 / -0.018 | +0.015 / -0.015 | 0 | 0 | 22 |
| region_cls | 0/23 | 0/23 | +0.007 / -0.009 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/23 | 0/23 | +0.009 / -0.011 | +0.000 / +0.000 | 0 | 0 | 22 |
| region_box | 0/23 | 0/23 | +0.000 / +0.000 | +0.015 / -0.015 | 0 | 0 | 21 |
| region_cls+ctr | 0/23 | 0/23 | +0.018 / -0.018 | +0.000 / +0.000 | 0 | 0 | 22 |
| region_full | 0/23 | 0/23 | +0.018 / -0.018 | +0.015 / -0.015 | 0 | 0 | 22 |
| oracle_remove_suppressor | 0/4 | 0/3 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/2 | 0/7 | -0.060 / -0.054 | -0.020 / -0.023 | 0 | 0 | 2 |

**miss|defensible_same_location|resize_recovered** (n = 3)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/3 | 0/3 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/3 | 2/3 | +0.059 / -0.072 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/3 | 2/3 | +0.035 / -0.048 | +0.000 / +0.000 | 0 | 0 | 3 |
| box | 1/3 | 1/3 | +0.000 / +0.000 | +0.162 / -0.162 | 0 | 0 | 3 |
| cls+ctr | 2/3 | 2/3 | +0.107 / -0.107 | +0.000 / +0.000 | 0 | 0 | 3 |
| cls+box | 0/3 | 3/3 | +0.059 / -0.072 | +0.162 / -0.162 | 0 | 0 | 3 |
| ctr+box | 1/3 | 3/3 | +0.035 / -0.048 | +0.162 / -0.162 | 0 | 0 | 3 |
| cls+ctr+box | 2/3 | 3/3 | +0.107 / -0.107 | +0.162 / -0.162 | 0 | 0 | 3 |
| full | 2/3 | 3/3 | +0.107 / -0.107 | +0.162 / -0.162 | 0 | 0 | 3 |
| region_cls | 0/3 | 2/3 | +0.059 / -0.072 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/3 | 3/3 | +0.035 / -0.048 | +0.000 / +0.000 | 0 | 0 | 3 |
| region_box | 1/3 | 1/3 | +0.000 / +0.000 | +0.162 / -0.162 | 0 | 0 | 3 |
| region_cls+ctr | 2/3 | 2/3 | +0.107 / -0.107 | +0.000 / +0.000 | 0 | 0 | 3 |
| region_full | 3/3 | 3/3 | +0.107 / -0.107 | +0.162 / -0.162 | 0 | 0 | 3 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 1/1 | 0/0 | -0.073 / – | +0.120 / – | 0 | 0 | 1 |

**miss|same_level_location_change|not_recovered** (n = 28)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/28 | 0/28 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/28 | 0/28 | +0.012 / -0.014 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/28 | 0/28 | +0.012 / -0.014 | +0.000 / +0.000 | 0 | 0 | 28 |
| box | 0/28 | 0/28 | +0.000 / +0.000 | +0.082 / -0.082 | 0 | 0 | 28 |
| cls+ctr | 0/28 | 0/28 | +0.026 / -0.026 | +0.000 / +0.000 | 0 | 0 | 28 |
| cls+box | 0/28 | 0/28 | +0.012 / -0.014 | +0.082 / -0.082 | 0 | 0 | 28 |
| ctr+box | 0/28 | 0/28 | +0.012 / -0.014 | +0.082 / -0.082 | 0 | 0 | 28 |
| cls+ctr+box | 0/28 | 0/28 | +0.026 / -0.026 | +0.082 / -0.082 | 0 | 0 | 28 |
| full | 0/28 | 0/28 | +0.026 / -0.026 | +0.082 / -0.082 | 0 | 0 | 28 |
| region_cls | 0/28 | 0/28 | +0.012 / -0.014 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/28 | 0/28 | +0.012 / -0.014 | +0.000 / +0.000 | 0 | 0 | 28 |
| region_box | 0/28 | 0/28 | +0.000 / +0.000 | +0.082 / -0.082 | 0 | 0 | 28 |
| region_cls+ctr | 0/28 | 0/28 | +0.026 / -0.026 | +0.000 / +0.000 | 0 | 0 | 28 |
| region_full | 0/28 | 0/28 | +0.026 / -0.026 | +0.082 / -0.082 | 0 | 0 | 28 |
| oracle_remove_suppressor | 0/14 | 0/11 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/10 | 0/13 | -0.018 / -0.008 | +0.115 / -0.095 | 0 | 0 | 10 |

**miss|same_level_location_change|resize_recovered** (n = 4)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/4 | 0/4 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/4 | 1/4 | +0.045 / -0.050 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/4 | 2/4 | +0.038 / -0.043 | +0.000 / +0.000 | 0 | 1 | 4 |
| box | 2/4 | 3/4 | +0.000 / +0.000 | +0.115 / -0.115 | 0 | 0 | 4 |
| cls+ctr | 1/4 | 2/4 | +0.088 / -0.088 | +0.000 / +0.000 | 0 | 1 | 4 |
| cls+box | 2/4 | 4/4 | +0.045 / -0.050 | +0.115 / -0.115 | 0 | 0 | 4 |
| ctr+box | 3/4 | 3/4 | +0.038 / -0.043 | +0.115 / -0.115 | 0 | 1 | 4 |
| cls+ctr+box | 4/4 | 3/4 | +0.088 / -0.088 | +0.115 / -0.115 | 0 | 1 | 4 |
| full | 4/4 | 3/4 | +0.088 / -0.088 | +0.115 / -0.115 | 0 | 1 | 4 |
| region_cls | 0/4 | 2/4 | +0.045 / -0.050 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/4 | 2/4 | +0.038 / -0.043 | +0.000 / +0.000 | 0 | 1 | 4 |
| region_box | 2/4 | 3/4 | +0.000 / +0.000 | +0.115 / -0.115 | 0 | 0 | 4 |
| region_cls+ctr | 1/4 | 2/4 | +0.088 / -0.088 | +0.000 / +0.000 | 0 | 1 | 4 |
| region_full | 4/4 | 4/4 | +0.088 / -0.088 | +0.115 / -0.115 | 0 | 0 | 4 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.022 | – / -0.197 | 0 | 0 | 0 |

Defensible resize-recovered low-confidence people (any location relation): 54. Fractions with 95% intervals; decisive = sufficient forward and necessary reverse, at the candidate or region (non-exclusive across factors):

| Factor set | Forward rescue (candidate) | Reverse undo (candidate) | Forward rescue (region) | Reverse undo (region) | Decisive |
|---|---:|---:|---:|---:|---:|
| cls | 46.3% [34.1, 58.7] | 22.2% [12.8, 32.4] | 59.3% [46.7, 72.4] | 68.5% [56.7, 80.0] | 40.7% [28.1, 53.8] |
| ctr | 14.8% [6.2, 24.6] | 22.2% [12.8, 32.5] | 24.1% [13.5, 35.1] | 35.2% [22.6, 47.2] | 7.4% [1.7, 14.8] |
| box | 1.9% [0.0, 6.5] | 3.7% [0.0, 9.7] | 5.6% [0.0, 12.8] | 5.6% [0.0, 12.3] | 1.9% [0.0, 6.5] |
| cls+ctr | 92.6% [83.0, 100.0] | 27.8% [17.4, 38.9] | 94.4% [87.7, 100.0] | 88.9% [79.6, 96.5] | 85.2% [73.5, 94.9] |
| cls+box | 48.1% [36.0, 60.9] | 24.1% [14.3, 34.9] | – | – | 5.6% [0.0, 12.8] |
| ctr+box | 16.7% [7.5, 27.3] | 24.1% [14.1, 34.7] | – | – | 5.6% [0.0, 12.8] |
| cls+ctr+box | 96.3% [88.0, 100.0] | 27.8% [17.4, 38.9] | – | – | 27.8% [17.4, 38.9] |
| full | 96.3% [88.0, 100.0] | 27.8% [17.4, 38.9] | 100.0% [100.0, 100.0] | 98.1% [94.0, 100.0] | 98.1% [94.0, 100.0] |

## Mechanism (decision rule applied to resize-recovered people)

Applied to each resize-recovered person (1.20x match to the same annotation at score >= 0.50) under the primary correspondence. A factor set X is sufficient if its forward swap (resized values into the original run) rescues the person (matched at >= 0.50) at the aligned candidate or across its region; necessary if its reverse swap (original values back into the 1.20x run) undoes the recovery at the aligned candidate or across its region; decisive if both. (1) Correspondence ambiguous, no_comparable_location or without an anchor -> joint_or_unresolved (unresolved correspondence). (2) no_comparable_box -> geometry_or_new_candidate (newly viable candidate). (2b) Defensible, but the original run had no person candidate with IoU >= 0.5 to the person -> geometry_or_new_candidate (no original localized candidate), annotated with decisive factors. (3) Defensible, but the resized winner's counterpart is a different location (same_level_shift) or level (cross_level) from the original winner -> survival_change, annotated with the decisive single factors at the new winner. (4) Same location: exactly one decisive single factor -> classification (cls), centerness (ctr) or geometry_or_new_candidate (box); several -> joint_or_unresolved (redundant singles); none, but a pair or triple is decisive -> joint_or_unresolved (combination); only the full location -> joint_or_unresolved (other-class logits); the full location is not sufficient -> survival_change (original competitors block); not necessary -> joint_or_unresolved (redundant resized candidates); otherwise joint_or_unresolved (asymmetric). Region swaps change every above-floor person candidate whose box overlaps the aligned box at IoU >= 0.5, each from its own counterpart. Interventions are tallied on defensible pairs; other statuses keep their own denominators.

- **low_conf** (resize-recovered 55): classification 9 (16.4% [6.0, 28.8]); centerness 3 (5.5% [0.0, 12.3]); geometry_or_new_candidate 0 (0.0% [0.0, 0.0]); survival_change 32 (58.2% [43.6, 71.0]); joint_or_unresolved 11 (20.0% [10.0, 31.6])
- **miss** (resize-recovered 8): classification 0 (0.0% [0.0, 0.0]); centerness 0 (0.0% [0.0, 0.0]); geometry_or_new_candidate 2 (25.0% [0.0, 66.7]); survival_change 4 (50.0% [14.3, 85.7]); joint_or_unresolved 2 (25.0% [0.0, 53.3])
- Details: {"low_conf": {"resize_only": {"single:cls": 8, "cross_level|decisive:none": 3, "same_level_shift:1|decisive:cls": 11, "combination:cls+ctr": 8, "same_level_shift:1|decisive:none": 7, "single:ctr": 3, "cross_level|decisive:cls": 2, "unresolved_correspondence:ambiguous": 1, "same_level_shift:5|decisive:box": 1, "same_level_shift:2|decisive:none": 1}, "both": {"same_level_shift:1|decisive:none": 4, "same_level_shift:2|decisive:none": 1, "single:cls": 1, "cross_level|decisive:ctr": 1, "combination:cls+ctr": 2, "cross_level|decisive:none": 1}}, "miss": {"resize_only": {"same_level_shift:1|decisive:none": 2, "no_original_localized_candidate|decisive:none": 1, "combination:cls+ctr": 2, "single:box": 1, "same_level_shift:1|decisive:box": 2}}}

## Examples

- **classification** — image 156071, ann 1692969 (low_conf, resize_only, single:cls): score 0.45675399899482727 → 0.5426527261734009; correspondence defensible/same_location; orig orig/L0/loc1815 logit -0.98 ctr 1.17 (final), resize resize/L0/loc2457 logit -0.63 ctr 1.70 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **classification** — image 82085, ann 1747014 (low_conf, resize_only, single:cls): score 0.3613894581794739 → 0.6514021754264832; correspondence defensible/same_location; orig orig/L0/loc7043 logit -1.34 ctr 0.52 (final), resize resize/L0/loc9961 logit 0.35 ctr 0.97 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **survival_change** — image 156071, ann 1740502 (low_conf, resize_only, cross_level|decisive:none): score 0.46312424540519714 → 0.5078091025352478; correspondence defensible/cross_level; orig orig/L2/loc305 logit -0.54 ctr -0.46 (nms_suppressed), resize resize/L2/loc439 logit -0.21 ctr 0.31 (final); swaps [fwd success, rev success] {'cls': [False, False], 'ctr': [False, False], 'box': [False, True], 'cls+ctr': [True, False], 'cls+box': [False, False], 'ctr+box': [False, False], 'cls+ctr+box': [True, False], 'full': [True, False], 'region_cls': [False, False], 'region_ctr': [False, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **survival_change** — image 60507, ann 1322396 (low_conf, both, same_level_shift:1|decisive:none): score 0.4965552091598511 → 0.5557048320770264; correspondence defensible/same_level_shift; orig orig/L0/loc2526 logit -1.06 ctr 0.79 (nms_suppressed), resize resize/L0/loc3533 logit -0.48 ctr 1.43 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, True], 'region_ctr': [True, True], 'region_box': [False, True], 'region_cls+ctr': [True, True], 'region_full': [True, False]}
- **joint_or_unresolved** — image 133969, ann 1331636 (low_conf, resize_only, combination:cls+ctr): score 0.45974117517471313 → 0.5084904432296753; correspondence defensible/same_location; orig orig/L0/loc5108 logit -0.96 ctr 1.19 (final), resize resize/L0/loc7310 logit -0.81 ctr 1.65 (final); swaps [fwd success, rev success] {'cls': [False, False], 'ctr': [False, False], 'box': [False, True], 'cls+ctr': [True, False], 'cls+box': [False, False], 'ctr+box': [False, False], 'cls+ctr+box': [True, False], 'full': [True, False], 'region_cls': [False, False], 'region_ctr': [False, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **joint_or_unresolved** — image 224664, ann 2207233 (low_conf, resize_only, combination:cls+ctr): score 0.34651654958724976 → 0.5180532336235046; correspondence defensible/same_location; orig orig/L0/loc6438 logit -0.76 ctr -0.51 (final), resize resize/L0/loc9015 logit -0.53 ctr 0.96 (final); swaps [fwd success, rev success] {'cls': [False, False], 'ctr': [False, False], 'box': [False, True], 'cls+ctr': [True, False], 'cls+box': [False, False], 'ctr+box': [False, False], 'cls+ctr+box': [True, False], 'full': [True, False], 'region_cls': [False, False], 'region_ctr': [False, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **centerness** — image 309655, ann 1306864 (low_conf, resize_only, single:ctr): score 0.4578685164451599 → 0.5125349164009094; correspondence defensible/same_location; orig orig/L0/loc7073 logit -0.67 ctr 0.49 (final), resize resize/L0/loc9921 logit -0.67 ctr 1.24 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [True, False], 'box': [False, True], 'cls+ctr': [True, False], 'cls+box': [False, True], 'ctr+box': [True, False], 'cls+ctr+box': [True, False], 'full': [True, False], 'region_cls': [False, True], 'region_ctr': [True, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **centerness** — image 566282, ann 1263983 (low_conf, resize_only, single:ctr): score 0.41006234288215637 → 0.607826292514801; correspondence defensible/same_location; orig orig/L0/loc7418 logit -0.52 ctr -0.20 (final), resize resize/L0/loc10818 logit 0.08 ctr 0.89 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [True, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [False, True], 'ctr+box': [True, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [False, True], 'region_ctr': [True, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **geometry_or_new_candidate** — image 204329, ann 1692891 (miss, resize_only, no_original_localized_candidate|decisive:none): score None → 0.6050713062286377; correspondence defensible/no_original_anchor; orig orig/L0/loc5802 logit 0.10 ctr -1.28 (nms_suppressed), resize resize/L0/loc8402 logit 0.72 ctr 0.18 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [False, True], 'cls+box': [False, True], 'ctr+box': [True, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [False, True], 'region_ctr': [False, False], 'region_box': [False, False], 'region_cls+ctr': [False, False], 'region_full': [True, False]}
- **geometry_or_new_candidate** — image 459272, ann 1763725 (miss, resize_only, single:box): score None → 0.661148726940155; correspondence defensible/same_location; orig orig/L1/loc2083 logit 0.80 ctr 1.27 (final), resize resize/L1/loc2979 logit 0.23 ctr 1.29 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [False, True], 'box': [True, False], 'cls+ctr': [False, True], 'cls+box': [False, False], 'ctr+box': [True, False], 'cls+ctr+box': [False, False], 'full': [False, False], 'region_cls': [False, True], 'region_ctr': [False, False], 'region_box': [True, False], 'region_cls+ctr': [False, True], 'region_full': [True, False]}

## Stage census of anchors (descriptive)

{"low_conf|neither|orig": {"final": 90}, "low_conf|neither|resize": {"final": 83, "nms_suppressed": 5, "cap_removed": 2}, "miss|neither|orig": {"nms_suppressed": 22, "topk_removed": 13, "no_localized_candidate": 36, "cap_removed": 22, "below_floor": 2}, "miss|neither|resize": {"nms_suppressed": 18, "no_localized_candidate": 27, "cap_removed": 17, "final": 18, "topk_removed": 15}, "low_conf|resize_only|orig": {"final": 45}, "low_conf|resize_only|resize": {"final": 45}, "low_conf|both|orig": {"final": 10}, "low_conf|both|resize": {"final": 10}, "low_conf|threshold_only|orig": {"final": 5}, "low_conf|threshold_only|resize": {"final": 5}, "miss|resize_only|orig": {"nms_suppressed": 4, "no_localized_candidate": 1, "final": 1, "topk_removed": 2}, "miss|resize_only|resize": {"final": 8}}

