# FCOS resize mechanism (research/audit/fcos_mechanism/evaluation__v1)

**Retrospective follow-up on 300 previously scored FCOS evaluation images (locked rule).** 300 images. Original-size threshold 0.482947 (frozen in select__v1). Intervals: 95% paired image bootstrap (5000 resamples). Cohort comparisons are descriptive; swap results are interventions on the replayed postprocess with everything else held at the recipient run.

## Checks

- Replay equals torchvision postprocess (bitwise): 600/600 runs. Explicit forward vs model(): 600 exact, max diff 0.00e+00.
- No-op swap replays exact: 818/818. Score-only swaps left boxes unchanged: 4908/4908. Max box round trip 6.10e-05 px.
- Saved-run replay (600 runs with a saved record): dets identical 600, 0.50 TP/FP equal 600, assignments equal 600. Order-free pairing checks recorded for 600 runs, max box diff 0.00e+00 px, max score diff 0.00e+00, unpaired detections 0. 0.50 TP ours {'orig': 809, 'resize': 839} vs saved {'orig': 809, 'resize': 839}; FP ours {'orig': 152, 'resize': 175} vs saved {'orig': 152, 'resize': 175}.
- NMS-suppressed recorded candidates: 1768; suppressor found 1768, reliable 1757. Top-k boundaries with tied scores: 0; cap-boundary ties: 0.

## Who is recovered (descriptive)

Low-confidence cohort: 150 people. Resize only 39, threshold only 5, both 14, neither 92. Resize minus threshold recovered: 22.7% [14.4, 31.1]. Baseline misses (diagnostic): 121, resize-recovered 7.

| All images, per image | Resize − baseline | Threshold − baseline | Resize − threshold |
|---|---:|---:|---:|
| Correct detections ≥ op. point | +0.100 [+0.027, +0.177] | +0.063 [+0.033, +0.100] | +0.037 [-0.030, +0.107] |
| False positives | +0.077 [-0.007, +0.160] | +0.137 [+0.090, +0.187] | -0.060 [-0.147, +0.023] |
| Lost confident matches | +0.107 [+0.070, +0.147] | +0.000 [+0.000, +0.000] | |

Totals: TP baseline 809, resize 839, threshold 828; FP 152, 175, 193; lost 32 (resize), 0 (threshold).

## Correspondence coverage (primary rule)

Defensible classes (left of `ambiguous`) enter the intervention tables; every class keeps its count here.

| Group / outcome | Total | defensible_same_location | same_level_location_change | cross_level_change | defensible_no_original_candidate | defensible_no_resized_candidate | ambiguous | no_comparable_box | no_comparable_location | no_anchor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low_conf|both | 14 | 8 | 5 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| low_conf|neither | 92 | 32 | 40 | 16 | 0 | 0 | 4 | 0 | 0 | 0 |
| low_conf|resize_only | 39 | 20 | 11 | 7 | 0 | 0 | 1 | 0 | 0 | 0 |
| low_conf|threshold_only | 5 | 1 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| miss|neither | 114 | 16 | 34 | 2 | 13 | 4 | 2 | 4 | 0 | 39 |
| miss|resize_only | 7 | 1 | 5 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |

Sensitivity (box rule): same pair as primary for 94/271 objects; explanation agrees for 30/60 resize-recovered objects. Coverage: {'miss': {'no_anchor': 39, 'no_comparable_box': 10, 'same_level_location_change': 33, 'defensible_same_location': 16, 'defensible_no_original_candidate': 8, 'defensible_no_resized_candidate': 2, 'ambiguous': 11, 'cross_level_change': 2}, 'low_conf': {'same_level_location_change': 69, 'cross_level_change': 19, 'ambiguous': 48, 'defensible_same_location': 14}}.

## Interventions on defensible pairs

Forward: resized values transplanted into the original run (success = the person is matched at ≥ 0.50). Reverse: original values put back into the 1.20x run (undo = no longer matched at ≥ 0.50).

**low_conf|cross_level_change|not_recovered** (n = 18)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/18 | 0/18 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 1/18 | 0/18 | +0.024 / -0.028 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/18 | 1/18 | +0.026 / -0.029 | +0.000 / +0.000 | 0 | 0 | 18 |
| box | 0/18 | 0/18 | +0.000 / +0.000 | +0.067 / -0.067 | 0 | 0 | 18 |
| cls+ctr | 0/18 | 0/18 | +0.053 / -0.053 | +0.000 / +0.000 | 0 | 0 | 18 |
| cls+box | 1/18 | 0/18 | +0.024 / -0.028 | +0.067 / -0.067 | 0 | 0 | 18 |
| ctr+box | 0/18 | 1/18 | +0.026 / -0.029 | +0.067 / -0.067 | 0 | 0 | 18 |
| cls+ctr+box | 0/18 | 0/18 | +0.053 / -0.053 | +0.067 / -0.067 | 0 | 0 | 18 |
| full | 0/18 | 0/18 | +0.053 / -0.053 | +0.067 / -0.067 | 0 | 0 | 18 |
| region_cls | 1/18 | 3/18 | +0.024 / -0.028 | +0.000 / +0.000 | 0 | 3 | 0 |
| region_ctr | 1/18 | 1/18 | +0.026 / -0.029 | +0.000 / +0.000 | 1 | 0 | 18 |
| region_box | 1/18 | 0/18 | +0.000 / +0.000 | +0.067 / -0.067 | 1 | 0 | 18 |
| region_cls+ctr | 0/18 | 1/18 | +0.053 / -0.053 | +0.000 / +0.000 | 0 | 1 | 18 |
| region_full | 0/18 | 0/18 | +0.053 / -0.053 | +0.067 / -0.067 | 0 | 0 | 18 |
| oracle_remove_suppressor | 0/16 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/9 | 0/13 | +0.026 / -0.084 | +0.007 / -0.073 | 0 | 0 | 9 |

**low_conf|cross_level_change|resize_recovered** (n = 8)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/8 | 0/8 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 5/8 | 1/8 | +0.190 / -0.200 | +0.000 / +0.000 | 0 | 7 | 0 |
| ctr | 0/8 | 0/8 | +0.027 / -0.036 | +0.000 / +0.000 | 0 | 4 | 8 |
| box | 1/8 | 2/8 | +0.000 / +0.000 | +0.055 / -0.055 | 0 | 0 | 8 |
| cls+ctr | 5/8 | 1/8 | +0.226 / -0.226 | +0.000 / +0.000 | 0 | 7 | 8 |
| cls+box | 7/8 | 1/8 | +0.190 / -0.200 | +0.055 / -0.055 | 0 | 7 | 8 |
| ctr+box | 2/8 | 0/8 | +0.027 / -0.036 | +0.055 / -0.055 | 0 | 4 | 8 |
| cls+ctr+box | 8/8 | 1/8 | +0.226 / -0.226 | +0.055 / -0.055 | 0 | 7 | 8 |
| full | 8/8 | 1/8 | +0.226 / -0.226 | +0.055 / -0.055 | 0 | 7 | 8 |
| region_cls | 6/8 | 4/8 | +0.190 / -0.200 | +0.000 / +0.000 | 0 | 2 | 0 |
| region_ctr | 1/8 | 0/8 | +0.027 / -0.036 | +0.000 / +0.000 | 1 | 1 | 8 |
| region_box | 2/8 | 2/8 | +0.000 / +0.000 | +0.055 / -0.055 | 1 | 0 | 8 |
| region_cls+ctr | 6/8 | 6/8 | +0.226 / -0.226 | +0.000 / +0.000 | 0 | 2 | 8 |
| region_full | 8/8 | 8/8 | +0.226 / -0.226 | +0.055 / -0.055 | 0 | 0 | 8 |
| oracle_remove_suppressor | 0/7 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 4/8 | – / -0.226 | – / -0.055 | 0 | 4 | 0 |

**low_conf|defensible_same_location|not_recovered** (n = 33)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/33 | 0/33 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 2/33 | 0/33 | +0.006 / -0.006 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/33 | 2/33 | +0.005 / -0.005 | +0.000 / +0.000 | 0 | 0 | 33 |
| box | 0/33 | 0/33 | +0.000 / +0.000 | -0.016 / +0.016 | 0 | 0 | 33 |
| cls+ctr | 0/33 | 0/33 | +0.011 / -0.011 | +0.000 / +0.000 | 0 | 0 | 33 |
| cls+box | 2/33 | 0/33 | +0.006 / -0.006 | -0.016 / +0.016 | 0 | 0 | 33 |
| ctr+box | 0/33 | 2/33 | +0.005 / -0.005 | -0.016 / +0.016 | 0 | 0 | 33 |
| cls+ctr+box | 0/33 | 0/33 | +0.011 / -0.011 | -0.016 / +0.016 | 0 | 0 | 33 |
| full | 0/33 | 0/33 | +0.011 / -0.011 | -0.016 / +0.016 | 0 | 0 | 33 |
| region_cls | 2/33 | 0/33 | +0.006 / -0.006 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/33 | 2/33 | +0.005 / -0.005 | +0.000 / +0.000 | 0 | 1 | 33 |
| region_box | 0/33 | 0/33 | +0.000 / +0.000 | -0.016 / +0.016 | 0 | 0 | 33 |
| region_cls+ctr | 0/33 | 0/33 | +0.011 / -0.011 | +0.000 / +0.000 | 0 | 0 | 33 |
| region_full | 0/33 | 0/33 | +0.011 / -0.011 | -0.016 / +0.016 | 0 | 0 | 33 |
| oracle_remove_suppressor | 0/0 | 0/1 | – / +0.000 | – / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/9 | 0/13 | -0.064 / -0.072 | -0.019 / +0.018 | 0 | 0 | 9 |

**low_conf|defensible_same_location|resize_recovered** (n = 28)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/28 | 0/28 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 22/28 | 8/28 | +0.079 / -0.086 | +0.000 / +0.000 | 0 | 17 | 0 |
| ctr | 11/28 | 2/28 | +0.044 / -0.052 | +0.000 / +0.000 | 0 | 10 | 28 |
| box | 0/28 | 0/28 | +0.000 / +0.000 | +0.013 / -0.013 | 0 | 0 | 28 |
| cls+ctr | 28/28 | 9/28 | +0.131 / -0.131 | +0.000 / +0.000 | 0 | 19 | 28 |
| cls+box | 22/28 | 8/28 | +0.079 / -0.086 | +0.013 / -0.013 | 0 | 17 | 28 |
| ctr+box | 11/28 | 2/28 | +0.044 / -0.052 | +0.013 / -0.013 | 0 | 10 | 28 |
| cls+ctr+box | 28/28 | 9/28 | +0.131 / -0.131 | +0.013 / -0.013 | 0 | 19 | 28 |
| full | 28/28 | 9/28 | +0.131 / -0.131 | +0.013 / -0.013 | 0 | 19 | 28 |
| region_cls | 23/28 | 16/28 | +0.079 / -0.086 | +0.000 / +0.000 | 5 | 1 | 0 |
| region_ctr | 11/28 | 6/28 | +0.044 / -0.052 | +0.000 / +0.000 | 0 | 6 | 28 |
| region_box | 2/28 | 0/28 | +0.000 / +0.000 | +0.013 / -0.013 | 2 | 0 | 28 |
| region_cls+ctr | 28/28 | 26/28 | +0.131 / -0.131 | +0.000 / +0.000 | 1 | 2 | 28 |
| region_full | 28/28 | 28/28 | +0.131 / -0.131 | +0.013 / -0.013 | 1 | 0 | 28 |
| oracle_remove_suppressor | not applicable | | | | | | |
| oracle_full_remove_suppressor | 0/0 | 14/25 | – / -0.140 | – / -0.009 | 0 | 11 | 0 |

**low_conf|same_level_location_change|not_recovered** (n = 42)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/42 | 0/42 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/42 | 1/42 | +0.007 / -0.008 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 1/42 | 0/42 | +0.027 / -0.028 | +0.000 / +0.000 | 0 | 0 | 42 |
| box | 0/42 | 0/42 | +0.000 / +0.000 | +0.005 / -0.005 | 0 | 0 | 42 |
| cls+ctr | 0/42 | 0/42 | +0.035 / -0.035 | +0.000 / +0.000 | 0 | 0 | 42 |
| cls+box | 0/42 | 1/42 | +0.007 / -0.008 | +0.005 / -0.005 | 0 | 0 | 42 |
| ctr+box | 1/42 | 0/42 | +0.027 / -0.028 | +0.005 / -0.005 | 0 | 0 | 42 |
| cls+ctr+box | 0/42 | 0/42 | +0.035 / -0.035 | +0.005 / -0.005 | 0 | 0 | 42 |
| full | 0/42 | 0/42 | +0.035 / -0.035 | +0.005 / -0.005 | 0 | 0 | 42 |
| region_cls | 0/42 | 2/42 | +0.007 / -0.008 | +0.000 / +0.000 | 0 | 2 | 0 |
| region_ctr | 1/42 | 0/42 | +0.027 / -0.028 | +0.000 / +0.000 | 1 | 0 | 42 |
| region_box | 0/42 | 2/42 | +0.000 / +0.000 | +0.005 / -0.005 | 0 | 2 | 42 |
| region_cls+ctr | 2/42 | 1/42 | +0.035 / -0.035 | +0.000 / +0.000 | 2 | 1 | 42 |
| region_full | 0/42 | 0/42 | +0.035 / -0.035 | +0.005 / -0.005 | 0 | 0 | 42 |
| oracle_remove_suppressor | 0/39 | 0/3 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/17 | 0/30 | -0.024 / -0.071 | -0.019 / -0.019 | 0 | 0 | 17 |

**low_conf|same_level_location_change|resize_recovered** (n = 16)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/16 | 0/16 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 8/16 | 2/16 | +0.081 / -0.091 | +0.000 / +0.000 | 0 | 12 | 0 |
| ctr | 2/16 | 2/16 | +0.043 / -0.053 | +0.000 / +0.000 | 0 | 9 | 16 |
| box | 1/16 | 3/16 | +0.000 / +0.000 | +0.028 / -0.028 | 0 | 1 | 16 |
| cls+ctr | 13/16 | 3/16 | +0.134 / -0.134 | +0.000 / +0.000 | 0 | 12 | 16 |
| cls+box | 11/16 | 4/16 | +0.081 / -0.091 | +0.028 / -0.028 | 0 | 12 | 16 |
| ctr+box | 4/16 | 4/16 | +0.043 / -0.053 | +0.028 / -0.028 | 0 | 9 | 16 |
| cls+ctr+box | 16/16 | 4/16 | +0.134 / -0.134 | +0.028 / -0.028 | 0 | 12 | 16 |
| full | 16/16 | 4/16 | +0.134 / -0.134 | +0.028 / -0.028 | 0 | 12 | 16 |
| region_cls | 8/16 | 12/16 | +0.081 / -0.091 | +0.000 / +0.000 | 5 | 2 | 0 |
| region_ctr | 2/16 | 4/16 | +0.043 / -0.053 | +0.000 / +0.000 | 1 | 6 | 16 |
| region_box | 2/16 | 4/16 | +0.000 / +0.000 | +0.028 / -0.028 | 1 | 0 | 16 |
| region_cls+ctr | 12/16 | 14/16 | +0.134 / -0.134 | +0.000 / +0.000 | 0 | 1 | 16 |
| region_full | 16/16 | 16/16 | +0.134 / -0.134 | +0.028 / -0.028 | 0 | 0 | 16 |
| oracle_remove_suppressor | 0/15 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 8/15 | – / -0.134 | – / +0.003 | 0 | 7 | 0 |

**miss|cross_level_change|not_recovered** (n = 2)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/2 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/2 | 0/2 | +0.083 / -0.091 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/2 | 0/2 | +0.020 / -0.028 | +0.000 / +0.000 | 0 | 0 | 2 |
| box | 0/2 | 0/2 | +0.000 / +0.000 | -0.034 / +0.034 | 0 | 0 | 2 |
| cls+ctr | 0/2 | 0/2 | +0.111 / -0.111 | +0.000 / +0.000 | 0 | 0 | 2 |
| cls+box | 0/2 | 0/2 | +0.083 / -0.091 | -0.034 / +0.034 | 0 | 0 | 2 |
| ctr+box | 0/2 | 0/2 | +0.020 / -0.028 | -0.034 / +0.034 | 0 | 0 | 2 |
| cls+ctr+box | 0/2 | 0/2 | +0.111 / -0.111 | -0.034 / +0.034 | 0 | 0 | 2 |
| full | 0/2 | 0/2 | +0.111 / -0.111 | -0.034 / +0.034 | 0 | 0 | 2 |
| region_cls | 0/2 | 0/2 | +0.083 / -0.091 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/2 | 0/2 | +0.020 / -0.028 | +0.000 / +0.000 | 0 | 0 | 2 |
| region_box | 0/2 | 0/2 | +0.000 / +0.000 | -0.034 / +0.034 | 0 | 0 | 2 |
| region_cls+ctr | 0/2 | 0/2 | +0.111 / -0.111 | +0.000 / +0.000 | 0 | 0 | 2 |
| region_full | 0/2 | 0/2 | +0.111 / -0.111 | -0.034 / +0.034 | 0 | 0 | 2 |
| oracle_remove_suppressor | 0/2 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/2 | 0/2 | +0.111 / -0.111 | -0.034 / +0.034 | 0 | 0 | 2 |

**miss|defensible_no_original_candidate|not_recovered** (n = 13)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/13 | 0/13 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/13 | 0/13 | +0.017 / -0.020 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/13 | 0/13 | +0.020 / -0.022 | +0.000 / +0.000 | 0 | 0 | 13 |
| box | 0/13 | 0/13 | +0.000 / +0.000 | +0.224 / -0.224 | 0 | 0 | 12 |
| cls+ctr | 0/13 | 0/13 | +0.040 / -0.040 | +0.000 / +0.000 | 0 | 0 | 13 |
| cls+box | 0/13 | 0/13 | +0.017 / -0.020 | +0.224 / -0.224 | 0 | 0 | 12 |
| ctr+box | 0/13 | 0/13 | +0.020 / -0.022 | +0.224 / -0.224 | 0 | 0 | 13 |
| cls+ctr+box | 0/13 | 0/13 | +0.040 / -0.040 | +0.224 / -0.224 | 0 | 0 | 13 |
| full | 0/13 | 0/13 | +0.040 / -0.040 | +0.224 / -0.224 | 0 | 0 | 12 |
| region_cls | 0/13 | 0/13 | +0.017 / -0.020 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/13 | 0/13 | +0.020 / -0.022 | +0.000 / +0.000 | 0 | 0 | 13 |
| region_box | 0/13 | 0/13 | +0.000 / +0.000 | +0.224 / -0.224 | 0 | 0 | 12 |
| region_cls+ctr | 0/13 | 0/13 | +0.040 / -0.040 | +0.000 / +0.000 | 0 | 0 | 13 |
| region_full | 0/13 | 0/13 | +0.040 / -0.040 | +0.224 / -0.224 | 0 | 0 | 12 |
| oracle_remove_suppressor | 0/8 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/2 | 0/3 | +0.013 / +0.027 | +0.116 / -0.189 | 0 | 0 | 2 |

**miss|defensible_no_resized_candidate|not_recovered** (n = 4)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/4 | 0/4 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/4 | 0/4 | -0.001 / +0.002 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/4 | 0/4 | +0.013 / -0.012 | +0.000 / +0.000 | 0 | 0 | 4 |
| box | 0/4 | 0/4 | +0.000 / +0.000 | -0.197 / +0.197 | 0 | 0 | 4 |
| cls+ctr | 0/4 | 0/4 | +0.012 / -0.012 | +0.000 / +0.000 | 0 | 0 | 4 |
| cls+box | 0/4 | 0/4 | -0.001 / +0.002 | -0.197 / +0.197 | 0 | 0 | 4 |
| ctr+box | 0/4 | 0/4 | +0.013 / -0.012 | -0.197 / +0.197 | 0 | 0 | 4 |
| cls+ctr+box | 0/4 | 0/4 | +0.012 / -0.012 | -0.197 / +0.197 | 0 | 0 | 4 |
| full | 0/4 | 0/4 | +0.012 / -0.012 | -0.197 / +0.197 | 0 | 0 | 4 |
| region_cls | 0/4 | 0/4 | -0.001 / +0.002 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/4 | 0/4 | +0.013 / -0.012 | +0.000 / +0.000 | 0 | 0 | 4 |
| region_box | 0/4 | 0/4 | +0.000 / +0.000 | -0.197 / +0.197 | 0 | 0 | 4 |
| region_cls+ctr | 0/4 | 0/4 | +0.012 / -0.012 | +0.000 / +0.000 | 0 | 0 | 4 |
| region_full | 0/4 | 0/4 | +0.012 / -0.012 | -0.197 / +0.197 | 0 | 0 | 4 |
| oracle_remove_suppressor | not applicable | | | | | | |
| oracle_full_remove_suppressor | 0/1 | 0/1 | -0.008 / -0.080 | -0.259 / +0.280 | 0 | 0 | 1 |

**miss|defensible_same_location|not_recovered** (n = 16)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/16 | 0/16 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/16 | 0/16 | +0.033 / -0.038 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/16 | 0/16 | +0.019 / -0.024 | +0.000 / +0.000 | 0 | 0 | 16 |
| box | 0/16 | 0/16 | +0.000 / +0.000 | +0.012 / -0.012 | 0 | 0 | 16 |
| cls+ctr | 0/16 | 0/16 | +0.057 / -0.057 | +0.000 / +0.000 | 0 | 0 | 16 |
| cls+box | 0/16 | 0/16 | +0.033 / -0.038 | +0.012 / -0.012 | 0 | 0 | 16 |
| ctr+box | 0/16 | 0/16 | +0.019 / -0.024 | +0.012 / -0.012 | 0 | 0 | 16 |
| cls+ctr+box | 0/16 | 0/16 | +0.057 / -0.057 | +0.012 / -0.012 | 0 | 0 | 16 |
| full | 0/16 | 0/16 | +0.057 / -0.057 | +0.012 / -0.012 | 0 | 0 | 16 |
| region_cls | 0/16 | 0/16 | +0.033 / -0.038 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/16 | 0/16 | +0.019 / -0.024 | +0.000 / +0.000 | 0 | 0 | 16 |
| region_box | 0/16 | 0/16 | +0.000 / +0.000 | +0.012 / -0.012 | 0 | 0 | 16 |
| region_cls+ctr | 0/16 | 0/16 | +0.057 / -0.057 | +0.000 / +0.000 | 0 | 0 | 16 |
| region_full | 0/16 | 0/16 | +0.057 / -0.057 | +0.012 / -0.012 | 0 | 0 | 16 |
| oracle_remove_suppressor | 0/5 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/2 | 0/5 | -0.010 / -0.097 | -0.018 / -0.099 | 0 | 0 | 2 |

**miss|defensible_same_location|resize_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 1/1 | 0/1 | +0.102 / -0.111 | +0.000 / +0.000 | 0 | 1 | 0 |
| ctr | 0/1 | 0/1 | +0.038 / -0.047 | +0.000 / +0.000 | 0 | 1 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.130 / -0.130 | 0 | 0 | 1 |
| cls+ctr | 1/1 | 0/1 | +0.149 / -0.149 | +0.000 / +0.000 | 0 | 1 | 1 |
| cls+box | 1/1 | 0/1 | +0.102 / -0.111 | +0.130 / -0.130 | 0 | 1 | 1 |
| ctr+box | 0/1 | 0/1 | +0.038 / -0.047 | +0.130 / -0.130 | 0 | 1 | 1 |
| cls+ctr+box | 1/1 | 0/1 | +0.149 / -0.149 | +0.130 / -0.130 | 0 | 1 | 1 |
| full | 1/1 | 0/1 | +0.149 / -0.149 | +0.130 / -0.130 | 0 | 1 | 1 |
| region_cls | 0/1 | 1/1 | +0.102 / -0.111 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.038 / -0.047 | +0.000 / +0.000 | 0 | 1 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.130 / -0.130 | 0 | 0 | 1 |
| region_cls+ctr | 1/1 | 1/1 | +0.149 / -0.149 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 1/1 | 1/1 | +0.149 / -0.149 | +0.130 / -0.130 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 0/1 | – / -0.149 | – / -0.130 | 0 | 1 | 0 |

**miss|same_level_location_change|not_recovered** (n = 34)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/34 | 0/34 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/34 | 1/34 | +0.020 / -0.022 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/34 | 0/34 | +0.012 / -0.014 | +0.000 / +0.000 | 0 | 0 | 33 |
| box | 0/34 | 0/34 | +0.000 / +0.000 | +0.053 / -0.053 | 0 | 0 | 31 |
| cls+ctr | 0/34 | 0/34 | +0.034 / -0.034 | +0.000 / +0.000 | 0 | 0 | 33 |
| cls+box | 0/34 | 0/34 | +0.020 / -0.022 | +0.053 / -0.053 | 0 | 0 | 31 |
| ctr+box | 1/34 | 0/34 | +0.012 / -0.014 | +0.053 / -0.053 | 0 | 0 | 33 |
| cls+ctr+box | 0/34 | 0/34 | +0.034 / -0.034 | +0.053 / -0.053 | 0 | 0 | 33 |
| full | 0/34 | 0/34 | +0.034 / -0.034 | +0.053 / -0.053 | 0 | 0 | 33 |
| region_cls | 0/34 | 1/34 | +0.020 / -0.022 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/34 | 0/34 | +0.012 / -0.014 | +0.000 / +0.000 | 0 | 0 | 33 |
| region_box | 0/34 | 0/34 | +0.000 / +0.000 | +0.053 / -0.053 | 0 | 0 | 31 |
| region_cls+ctr | 0/34 | 0/34 | +0.034 / -0.034 | +0.000 / +0.000 | 0 | 0 | 33 |
| region_full | 0/34 | 0/34 | +0.034 / -0.034 | +0.053 / -0.053 | 0 | 0 | 33 |
| oracle_remove_suppressor | 0/17 | 0/7 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/5 | 0/16 | -0.028 / -0.036 | +0.041 / -0.073 | 0 | 0 | 5 |

**miss|same_level_location_change|resize_recovered** (n = 5)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/5 | 0/5 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/5 | 3/5 | +0.051 / -0.055 | +0.000 / +0.000 | 0 | 2 | 0 |
| ctr | 0/5 | 3/5 | +0.035 / -0.040 | +0.000 / +0.000 | 0 | 1 | 5 |
| box | 1/5 | 4/5 | +0.000 / +0.000 | +0.166 / -0.166 | 0 | 1 | 5 |
| cls+ctr | 0/5 | 3/5 | +0.091 / -0.091 | +0.000 / +0.000 | 0 | 2 | 5 |
| cls+box | 2/5 | 3/5 | +0.051 / -0.055 | +0.166 / -0.166 | 0 | 2 | 5 |
| ctr+box | 2/5 | 4/5 | +0.035 / -0.040 | +0.166 / -0.166 | 0 | 1 | 5 |
| cls+ctr+box | 4/5 | 3/5 | +0.091 / -0.091 | +0.166 / -0.166 | 0 | 2 | 5 |
| full | 4/5 | 3/5 | +0.091 / -0.091 | +0.166 / -0.166 | 0 | 2 | 5 |
| region_cls | 0/5 | 2/5 | +0.051 / -0.055 | +0.000 / +0.000 | 0 | 1 | 0 |
| region_ctr | 0/5 | 2/5 | +0.035 / -0.040 | +0.000 / +0.000 | 0 | 2 | 5 |
| region_box | 3/5 | 5/5 | +0.000 / +0.000 | +0.166 / -0.166 | 2 | 0 | 5 |
| region_cls+ctr | 0/5 | 2/5 | +0.091 / -0.091 | +0.000 / +0.000 | 0 | 2 | 5 |
| region_full | 5/5 | 5/5 | +0.091 / -0.091 | +0.166 / -0.166 | 0 | 0 | 5 |
| oracle_remove_suppressor | 0/3 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 1/1 | 4/4 | +0.009 / -0.073 | +0.058 / -0.112 | 0 | 0 | 1 |

Defensible resize-recovered low-confidence people (any location relation): 52. Fractions with 95% intervals; decisive = sufficient forward and necessary reverse, at the candidate or region (non-exclusive across factors):

| Factor set | Forward rescue (candidate) | Reverse undo (candidate) | Forward rescue (region) | Reverse undo (region) | Decisive |
|---|---:|---:|---:|---:|---:|
| cls | 67.3% [52.7, 79.6] | 21.2% [10.5, 32.3] | 71.2% [57.7, 83.0] | 61.5% [47.5, 75.4] | 48.1% [32.8, 63.2] |
| ctr | 25.0% [12.5, 37.7] | 7.7% [1.7, 15.7] | 26.9% [13.6, 40.4] | 19.2% [9.6, 29.5] | 7.7% [1.8, 14.5] |
| box | 3.8% [0.0, 10.6] | 9.6% [2.1, 18.8] | 11.5% [3.8, 21.3] | 11.5% [3.6, 20.9] | 7.7% [1.7, 15.9] |
| cls+ctr | 88.5% [78.0, 96.4] | 25.0% [11.7, 39.1] | 88.5% [79.1, 96.4] | 88.5% [78.7, 96.2] | 86.5% [75.5, 95.1] |
| cls+box | 76.9% [65.7, 87.2] | 25.0% [13.0, 37.3] | – | – | 17.3% [7.5, 28.2] |
| ctr+box | 32.7% [19.6, 46.2] | 11.5% [3.6, 21.3] | – | – | 3.8% [0.0, 9.8] |
| cls+ctr+box | 100.0% [100.0, 100.0] | 26.9% [13.5, 41.5] | – | – | 26.9% [13.5, 41.5] |
| full | 100.0% [100.0, 100.0] | 26.9% [13.5, 41.5] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |

## Mechanism (decision rule applied to resize-recovered people)

Applied to each resize-recovered person (1.20x match to the same annotation at score >= 0.50) under the primary correspondence. A factor set X is sufficient if its forward swap (resized values into the original run) rescues the person (matched at >= 0.50) at the aligned candidate or across its region; necessary if its reverse swap (original values back into the 1.20x run) undoes the recovery at the aligned candidate or across its region; decisive if both. (1) Correspondence ambiguous, no_comparable_location or without an anchor -> joint_or_unresolved (unresolved correspondence). (2) no_comparable_box -> geometry_or_new_candidate (newly viable candidate). (2b) Defensible, but the original run had no person candidate with IoU >= 0.5 to the person -> geometry_or_new_candidate (no original localized candidate), annotated with decisive factors. (3) Defensible, but the resized winner's counterpart is a different location (same_level_shift) or level (cross_level) from the original winner -> survival_change, annotated with the decisive single factors at the new winner. (4) Same location: exactly one decisive single factor -> classification (cls), centerness (ctr) or geometry_or_new_candidate (box); several -> joint_or_unresolved (redundant singles); none, but a pair or triple is decisive -> joint_or_unresolved (combination); only the full location -> joint_or_unresolved (other-class logits); the full location is not sufficient -> survival_change (original competitors block); not necessary -> joint_or_unresolved (redundant resized candidates); otherwise joint_or_unresolved (asymmetric). Region swaps change every above-floor person candidate whose box overlaps the aligned box at IoU >= 0.5, each from its own counterpart. Interventions are tallied on defensible pairs; other statuses keep their own denominators.

- **low_conf** (resize-recovered 53): classification 14 (26.4% [15.2, 37.1]); centerness 3 (5.7% [0.0, 12.0]); geometry_or_new_candidate 0 (0.0% [0.0, 0.0]); survival_change 24 (45.3% [30.6, 60.9]); joint_or_unresolved 12 (22.6% [11.8, 35.6])
- **miss** (resize-recovered 7): classification 1 (14.3% [0.0, 50.0]); centerness 0 (0.0% [0.0, 0.0]); geometry_or_new_candidate 1 (14.3% [0.0, 50.0]); survival_change 5 (71.4% [33.3, 100.0]); joint_or_unresolved 0 (0.0% [0.0, 0.0])
- Details: {"low_conf": {"both": {"same_level_shift:1|decisive:cls": 2, "single:cls": 4, "cross_level|decisive:none": 1, "same_level_shift:1|decisive:ctr+box": 1, "combination:cls+ctr": 3, "same_level_shift:1|decisive:none": 2, "single:ctr": 1}, "resize_only": {"unresolved_correspondence:ambiguous": 1, "single:cls": 10, "cross_level|decisive:cls": 4, "same_level_shift:1|decisive:cls": 5, "cross_level|decisive:none": 1, "combination:cls+ctr": 7, "single:ctr": 2, "cross_level|decisive:box": 2, "same_level_shift:1|decisive:none": 5, "full_location_only": 1, "same_level_shift:1|decisive:box": 1}}, "miss": {"resize_only": {"single:cls": 1, "same_level_shift:2|decisive:box": 1, "same_level_shift:1|decisive:box": 1, "same_level_shift:3|decisive:none": 1, "same_level_shift:1|decisive:none": 1, "same_level_shift:3|decisive:box": 1, "newly_viable_candidate": 1}}}

## Examples

- **survival_change** — image 350148, ann 1749917 (low_conf, both, same_level_shift:1|decisive:cls): score 0.4952976405620575 → 0.5079341530799866; correspondence defensible/same_level_shift; orig orig/L2/loc424 logit -0.88 ctr 1.30 (nms_suppressed), resize resize/L2/loc599 logit -0.61 ctr 1.00 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **survival_change** — image 136715, ann 1324823 (low_conf, resize_only, cross_level|decisive:cls): score 0.48161807656288147 → 0.5334393978118896; correspondence defensible/cross_level; orig orig/L1/loc890 logit -0.88 ctr 0.37 (nms_suppressed), resize resize/L1/loc1261 logit -0.22 ctr 0.58 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **joint_or_unresolved** — image 132375, ann 263934 (low_conf, resize_only, unresolved_correspondence:ambiguous): score 0.4067949652671814 → 0.6304365992546082; correspondence ambiguous/same_level_shift; orig orig/L0/loc1749 logit -1.50 ctr -0.01 (nms_suppressed), resize resize/L0/loc2541 logit 0.04 ctr 1.27 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **joint_or_unresolved** — image 199236, ann 251599 (low_conf, both, combination:cls+ctr): score 0.4864311218261719 → 0.5997888445854187; correspondence defensible/same_location; orig orig/L0/loc7561 logit -0.86 ctr 1.35 (final), resize resize/L0/loc10992 logit -0.36 ctr 1.94 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [True, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [True, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, True], 'region_ctr': [True, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **classification** — image 132375, ann 210625 (miss, resize_only, single:cls): score None → 0.5588778853416443; correspondence defensible/same_location; orig orig/L0/loc1753 logit -0.82 ctr 0.20 (nms_suppressed), resize resize/L0/loc2385 logit -0.10 ctr 0.65 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [False, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **classification** — image 136715, ann 1297603 (low_conf, resize_only, single:cls): score 0.48003482818603516 → 0.550316333770752; correspondence defensible/same_location; orig orig/L0/loc4600 logit -0.95 ctr 1.58 (final), resize resize/L0/loc6672 logit -0.63 ctr 1.91 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **centerness** — image 138639, ann 2150858 (low_conf, resize_only, single:ctr): score 0.37526050209999084 → 0.6617400050163269; correspondence defensible/same_location; orig orig/L0/loc8858 logit -0.55 ctr -0.47 (final), resize resize/L0/loc12501 logit 0.43 ctr 0.96 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [True, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [False, True], 'ctr+box': [True, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [False, True], 'region_ctr': [True, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **centerness** — image 267537, ann 1273073 (low_conf, both, single:ctr): score 0.4960574209690094 → 0.5156481266021729; correspondence defensible/same_location; orig orig/L3/loc136 logit 0.13 ctr -0.16 (final), resize resize/L3/loc180 logit -0.46 ctr 0.78 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [True, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [False, True], 'ctr+box': [True, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [False, True], 'region_ctr': [True, False], 'region_box': [True, True], 'region_cls+ctr': [True, True], 'region_full': [True, False]}
- **geometry_or_new_candidate** — image 338219, ann 1702863 (miss, resize_only, newly_viable_candidate): score None → 0.5751677751541138; correspondence no_comparable_box/same_level_shift; orig orig/L0/loc3275 logit -0.40 ctr -0.13 (final), resize resize/L0/loc4656 logit -0.03 ctr 0.71 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [False, True], 'cls+box': [False, True], 'ctr+box': [True, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [False, True], 'region_ctr': [False, False], 'region_box': [False, False], 'region_cls+ctr': [False, False], 'region_full': [True, False]}

## Stage census of anchors (descriptive)

{"miss|neither|orig": {"no_localized_candidate": 55, "cap_removed": 21, "nms_suppressed": 19, "topk_removed": 18, "final": 1}, "miss|neither|resize": {"no_localized_candidate": 43, "final": 34, "topk_removed": 11, "cap_removed": 13, "nms_suppressed": 13}, "low_conf|both|orig": {"final": 14}, "low_conf|both|resize": {"final": 14}, "low_conf|neither|orig": {"final": 92}, "low_conf|neither|resize": {"final": 85, "nms_suppressed": 5, "cap_removed": 2}, "low_conf|resize_only|orig": {"final": 39}, "low_conf|resize_only|resize": {"final": 39}, "miss|resize_only|orig": {"nms_suppressed": 5, "cap_removed": 2}, "miss|resize_only|resize": {"final": 7}, "low_conf|threshold_only|orig": {"final": 5}, "low_conf|threshold_only|resize": {"final": 5}}

