# FCOS resize mechanism (research/audit/fcos_mechanism/smoke__smoke_v2)

**Smoke on tuning images (not a result).** 3 images. Original-size threshold 0.482947 (frozen in select__v1). Intervals: 95% paired image bootstrap (200 resamples). Cohort comparisons are descriptive; swap results are interventions on the replayed postprocess with everything else held at the recipient run.

## Checks

- Replay equals torchvision postprocess (bitwise): 6/6 runs. Explicit forward vs model(): 6 exact, max diff 0.00e+00.
- No-op swap replays exact: 32/32. Score-only swaps left boxes unchanged: 192/192. Max box round trip 3.05e-05 px.
- Saved-run replay (6 runs with a saved record): dets identical 0, 0.50 TP/FP equal 6, assignments equal 6. Order-free pairing checks recorded for 6 runs, max box diff 1.59e-01 px, max score diff 5.07e-04, unpaired detections 2. 0.50 TP ours {'orig': 16, 'resize': 18} vs saved {'orig': 16, 'resize': 18}; FP ours {'orig': 1, 'resize': 3} vs saved {'orig': 1, 'resize': 3}.
- NMS-suppressed recorded candidates: 69; suppressor found 69, reliable 69. Top-k boundaries with tied scores: 0; cap-boundary ties: 0.

## Who is recovered (descriptive)

Low-confidence cohort: 5 people. Resize only 2, threshold only 0, both 0, neither 3. Resize minus threshold recovered: 40.0% [0.0, 50.0]. Baseline misses (diagnostic): 4, resize-recovered 0.

| All images, per image | Resize − baseline | Threshold − baseline | Resize − threshold |
|---|---:|---:|---:|
| Correct detections ≥ op. point | +0.667 [+0.000, +2.000] | +0.000 [+0.000, +0.000] | +0.667 [+0.000, +2.000] |
| False positives | +0.667 [+0.000, +1.000] | +0.667 [+0.000, +1.000] | +0.000 [+0.000, +0.000] |
| Lost confident matches | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | |

Totals: TP baseline 16, resize 18, threshold 16; FP 1, 3, 3; lost 0 (resize), 0 (threshold).

## Correspondence coverage (primary rule)

Defensible classes (left of `ambiguous`) enter the intervention tables; every class keeps its count here.

| Group / outcome | Total | defensible_same_location | same_level_location_change | cross_level_change | defensible_no_original_candidate | defensible_no_resized_candidate | ambiguous | no_comparable_box | no_comparable_location | no_anchor |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| low_conf|neither | 3 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| low_conf|resize_only | 2 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| miss|neither | 4 | 1 | 2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |

Sensitivity (box rule): same pair as primary for 2/9 objects; explanation agrees for 1/2 resize-recovered objects. Coverage: {'low_conf': {'same_level_location_change': 3, 'cross_level_change': 2}, 'miss': {'same_level_location_change': 2, 'cross_level_change': 1, 'ambiguous': 1}}.

## Interventions on defensible pairs

Forward: resized values transplanted into the original run (success = the person is matched at ≥ 0.50). Reverse: original values put back into the 1.20x run (undo = no longer matched at ≥ 0.50).

**low_conf|cross_level_change|not_recovered** (n = 1)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 0/1 | +0.136 / -0.148 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/1 | 0/1 | +0.020 / -0.032 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.137 / -0.137 | 0 | 0 | 1 |
| cls+ctr | 0/1 | 0/1 | +0.169 / -0.169 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/1 | 0/1 | +0.136 / -0.148 | +0.137 / -0.137 | 0 | 0 | 1 |
| ctr+box | 0/1 | 0/1 | +0.020 / -0.032 | +0.137 / -0.137 | 0 | 0 | 1 |
| cls+ctr+box | 0/1 | 0/1 | +0.169 / -0.169 | +0.137 / -0.137 | 0 | 0 | 1 |
| full | 0/1 | 0/1 | +0.169 / -0.169 | +0.137 / -0.137 | 0 | 0 | 1 |
| region_cls | 0/1 | 0/1 | +0.136 / -0.148 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.020 / -0.032 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.137 / -0.137 | 0 | 0 | 1 |
| region_cls+ctr | 0/1 | 0/1 | +0.169 / -0.169 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 0/1 | 0/1 | +0.169 / -0.169 | +0.137 / -0.137 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 0/1 | – / -0.169 | – / -0.137 | 0 | 0 | 0 |

**low_conf|cross_level_change|resize_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 1/1 | +0.039 / -0.048 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/1 | 1/1 | +0.083 / -0.091 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.050 / -0.050 | 0 | 0 | 1 |
| cls+ctr | 1/1 | 1/1 | +0.130 / -0.130 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/1 | 1/1 | +0.039 / -0.048 | +0.050 / -0.050 | 0 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | +0.083 / -0.091 | +0.050 / -0.050 | 0 | 0 | 1 |
| cls+ctr+box | 1/1 | 1/1 | +0.130 / -0.130 | +0.050 / -0.050 | 0 | 0 | 1 |
| full | 1/1 | 1/1 | +0.130 / -0.130 | +0.050 / -0.050 | 0 | 0 | 1 |
| region_cls | 0/1 | 1/1 | +0.039 / -0.048 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 1/1 | +0.083 / -0.091 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.050 / -0.050 | 0 | 0 | 1 |
| region_cls+ctr | 1/1 | 1/1 | +0.130 / -0.130 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 1/1 | 1/1 | +0.130 / -0.130 | +0.050 / -0.050 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.130 | – / -0.050 | 0 | 0 | 0 |

**low_conf|defensible_same_location|not_recovered** (n = 1)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 0/1 | +0.000 / -0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/1 | 0/1 | +0.004 / -0.004 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.046 / -0.046 | 0 | 0 | 1 |
| cls+ctr | 0/1 | 0/1 | +0.005 / -0.005 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/1 | 0/1 | +0.000 / -0.000 | +0.046 / -0.046 | 0 | 0 | 1 |
| ctr+box | 0/1 | 0/1 | +0.004 / -0.004 | +0.046 / -0.046 | 0 | 0 | 1 |
| cls+ctr+box | 0/1 | 0/1 | +0.005 / -0.005 | +0.046 / -0.046 | 0 | 0 | 1 |
| full | 0/1 | 0/1 | +0.005 / -0.005 | +0.046 / -0.046 | 0 | 0 | 1 |
| region_cls | 0/1 | 0/1 | +0.000 / -0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.004 / -0.004 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.046 / -0.046 | 0 | 0 | 1 |
| region_cls+ctr | 0/1 | 0/1 | +0.005 / -0.005 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 0/1 | 0/1 | +0.005 / -0.005 | +0.046 / -0.046 | 0 | 0 | 1 |
| oracle_remove_suppressor | not applicable | | | | | | |
| oracle_full_remove_suppressor | 0/0 | 0/1 | – / -0.005 | – / -0.046 | 0 | 0 | 0 |

**low_conf|defensible_same_location|resize_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 1/1 | 0/1 | +0.059 / -0.062 | +0.000 / +0.000 | 0 | 1 | 0 |
| ctr | 0/1 | 0/1 | +0.024 / -0.027 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.045 / -0.045 | 0 | 0 | 1 |
| cls+ctr | 1/1 | 0/1 | +0.086 / -0.086 | +0.000 / +0.000 | 0 | 1 | 1 |
| cls+box | 1/1 | 0/1 | +0.059 / -0.062 | +0.045 / -0.045 | 0 | 1 | 1 |
| ctr+box | 0/1 | 0/1 | +0.024 / -0.027 | +0.045 / -0.045 | 0 | 0 | 1 |
| cls+ctr+box | 1/1 | 0/1 | +0.086 / -0.086 | +0.045 / -0.045 | 0 | 1 | 1 |
| full | 1/1 | 0/1 | +0.086 / -0.086 | +0.045 / -0.045 | 0 | 1 | 1 |
| region_cls | 1/1 | 1/1 | +0.059 / -0.062 | +0.000 / +0.000 | 1 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.024 / -0.027 | +0.000 / +0.000 | 0 | 1 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.045 / -0.045 | 0 | 0 | 1 |
| region_cls+ctr | 1/1 | 1/1 | +0.086 / -0.086 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 1/1 | 1/1 | +0.086 / -0.086 | +0.045 / -0.045 | 0 | 0 | 1 |
| oracle_remove_suppressor | not applicable | | | | | | |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.086 | – / -0.045 | 0 | 0 | 0 |

**low_conf|same_level_location_change|not_recovered** (n = 1)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 0/1 | +0.100 / -0.109 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/1 | 0/1 | +0.029 / -0.038 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | -0.118 / +0.118 | 0 | 0 | 1 |
| cls+ctr | 0/1 | 0/1 | +0.138 / -0.138 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/1 | 0/1 | +0.100 / -0.109 | -0.118 / +0.118 | 0 | 0 | 1 |
| ctr+box | 0/1 | 0/1 | +0.029 / -0.038 | -0.118 / +0.118 | 0 | 0 | 1 |
| cls+ctr+box | 0/1 | 0/1 | +0.138 / -0.138 | -0.118 / +0.118 | 0 | 0 | 1 |
| full | 0/1 | 0/1 | +0.138 / -0.138 | -0.118 / +0.118 | 0 | 0 | 1 |
| region_cls | 0/1 | 0/1 | +0.100 / -0.109 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.029 / -0.038 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | -0.118 / +0.118 | 0 | 0 | 1 |
| region_cls+ctr | 0/1 | 0/1 | +0.138 / -0.138 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 0/1 | 0/1 | +0.138 / -0.138 | -0.118 / +0.118 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 0/1 | – / -0.138 | – / +0.118 | 0 | 0 | 0 |

**miss|cross_level_change|not_recovered** (n = 1)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 0/1 | +0.044 / -0.050 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/1 | 0/1 | +0.040 / -0.046 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.078 / -0.078 | 0 | 0 | 1 |
| cls+ctr | 0/1 | 0/1 | +0.090 / -0.090 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/1 | 0/1 | +0.044 / -0.050 | +0.078 / -0.078 | 0 | 0 | 1 |
| ctr+box | 0/1 | 0/1 | +0.040 / -0.046 | +0.078 / -0.078 | 0 | 0 | 1 |
| cls+ctr+box | 0/1 | 0/1 | +0.090 / -0.090 | +0.078 / -0.078 | 0 | 0 | 1 |
| full | 0/1 | 0/1 | +0.090 / -0.090 | +0.078 / -0.078 | 0 | 0 | 1 |
| region_cls | 0/1 | 0/1 | +0.044 / -0.050 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.040 / -0.046 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.078 / -0.078 | 0 | 0 | 1 |
| region_cls+ctr | 0/1 | 0/1 | +0.090 / -0.090 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 0/1 | 0/1 | +0.090 / -0.090 | +0.078 / -0.078 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 0/1 | – / -0.090 | – / -0.078 | 0 | 0 | 0 |

**miss|defensible_same_location|not_recovered** (n = 1)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 0/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/1 | 0/1 | +0.032 / -0.032 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/1 | 0/1 | +0.000 / -0.000 | +0.000 / +0.000 | 0 | 0 | 1 |
| box | 0/1 | 0/1 | +0.000 / +0.000 | +0.184 / -0.184 | 0 | 0 | 1 |
| cls+ctr | 0/1 | 0/1 | +0.032 / -0.032 | +0.000 / +0.000 | 0 | 0 | 1 |
| cls+box | 0/1 | 0/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 0 | 1 |
| ctr+box | 0/1 | 0/1 | +0.000 / -0.000 | +0.184 / -0.184 | 0 | 0 | 1 |
| cls+ctr+box | 0/1 | 0/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 0 | 1 |
| full | 0/1 | 0/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 0 | 1 |
| region_cls | 0/1 | 0/1 | +0.032 / -0.032 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/1 | 0/1 | +0.000 / -0.000 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_box | 0/1 | 0/1 | +0.000 / +0.000 | +0.184 / -0.184 | 0 | 0 | 1 |
| region_cls+ctr | 0/1 | 0/1 | +0.032 / -0.032 | +0.000 / +0.000 | 0 | 0 | 1 |
| region_full | 0/1 | 0/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 0 | 1 |
| oracle_remove_suppressor | 0/0 | 0/1 | – / +0.000 | – / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | not applicable | | | | | | |

**miss|same_level_location_change|not_recovered** (n = 2)

| Swap | Forward matched ≥ 0.50 | Reverse matched ≥ 0.50 | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|---:|
| noop | 0/2 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| cls | 0/2 | 0/2 | -0.018 / +0.018 | +0.000 / +0.000 | 0 | 0 | 0 |
| ctr | 0/2 | 0/2 | +0.020 / -0.020 | +0.000 / +0.000 | 0 | 0 | 2 |
| box | 0/2 | 0/2 | +0.000 / +0.000 | +0.164 / -0.164 | 0 | 0 | 2 |
| cls+ctr | 0/2 | 0/2 | +0.002 / -0.002 | +0.000 / +0.000 | 0 | 0 | 2 |
| cls+box | 0/2 | 0/2 | -0.018 / +0.018 | +0.164 / -0.164 | 0 | 0 | 2 |
| ctr+box | 0/2 | 0/2 | +0.020 / -0.020 | +0.164 / -0.164 | 0 | 0 | 2 |
| cls+ctr+box | 0/2 | 0/2 | +0.002 / -0.002 | +0.164 / -0.164 | 0 | 0 | 2 |
| full | 0/2 | 0/2 | +0.002 / -0.002 | +0.164 / -0.164 | 0 | 0 | 2 |
| region_cls | 0/2 | 0/2 | -0.018 / +0.018 | +0.000 / +0.000 | 0 | 0 | 0 |
| region_ctr | 0/2 | 0/2 | +0.020 / -0.020 | +0.000 / +0.000 | 0 | 0 | 2 |
| region_box | 0/2 | 0/2 | +0.000 / +0.000 | +0.164 / -0.164 | 0 | 0 | 2 |
| region_cls+ctr | 0/2 | 0/2 | +0.002 / -0.002 | +0.000 / +0.000 | 0 | 0 | 2 |
| region_full | 0/2 | 0/2 | +0.002 / -0.002 | +0.164 / -0.164 | 0 | 0 | 2 |
| oracle_remove_suppressor | 0/1 | 0/2 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 | 0 |
| oracle_full_remove_suppressor | 0/2 | 0/0 | +0.002 / – | +0.164 / – | 0 | 0 | 2 |

Defensible resize-recovered low-confidence people (any location relation): 2. Fractions with 95% intervals; decisive = sufficient forward and necessary reverse, at the candidate or region (non-exclusive across factors):

| Factor set | Forward rescue (candidate) | Reverse undo (candidate) | Forward rescue (region) | Reverse undo (region) | Decisive |
|---|---:|---:|---:|---:|---:|
| cls | 50.0% [50.0, 50.0] | 50.0% [50.0, 50.0] | 50.0% [50.0, 50.0] | 100.0% [100.0, 100.0] | 50.0% [50.0, 50.0] |
| ctr | 0.0% [0.0, 0.0] | 50.0% [50.0, 50.0] | 0.0% [0.0, 0.0] | 50.0% [50.0, 50.0] | 0.0% [0.0, 0.0] |
| box | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] |
| cls+ctr | 100.0% [100.0, 100.0] | 50.0% [50.0, 50.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |
| cls+box | 50.0% [50.0, 50.0] | 50.0% [50.0, 50.0] | – | – | 0.0% [0.0, 0.0] |
| ctr+box | 0.0% [0.0, 0.0] | 50.0% [50.0, 50.0] | – | – | 0.0% [0.0, 0.0] |
| cls+ctr+box | 100.0% [100.0, 100.0] | 50.0% [50.0, 50.0] | – | – | 50.0% [50.0, 50.0] |
| full | 100.0% [100.0, 100.0] | 50.0% [50.0, 50.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] | 100.0% [100.0, 100.0] |

## Mechanism (decision rule applied to resize-recovered people)

Applied to each resize-recovered person (1.20x match to the same annotation at score >= 0.50) under the primary correspondence. A factor set X is sufficient if its forward swap (resized values into the original run) rescues the person (matched at >= 0.50) at the aligned candidate or across its region; necessary if its reverse swap (original values back into the 1.20x run) undoes the recovery at the aligned candidate or across its region; decisive if both. (1) Correspondence ambiguous, no_comparable_location or without an anchor -> joint_or_unresolved (unresolved correspondence). (2) no_comparable_box -> geometry_or_new_candidate (newly viable candidate). (2b) Defensible, but the original run had no person candidate with IoU >= 0.5 to the person -> geometry_or_new_candidate (no original localized candidate), annotated with decisive factors. (3) Defensible, but the resized winner's counterpart is a different location (same_level_shift) or level (cross_level) from the original winner -> survival_change, annotated with the decisive single factors at the new winner. (4) Same location: exactly one decisive single factor -> classification (cls), centerness (ctr) or geometry_or_new_candidate (box); several -> joint_or_unresolved (redundant singles); none, but a pair or triple is decisive -> joint_or_unresolved (combination); only the full location -> joint_or_unresolved (other-class logits); the full location is not sufficient -> survival_change (original competitors block); not necessary -> joint_or_unresolved (redundant resized candidates); otherwise joint_or_unresolved (asymmetric). Region swaps change every above-floor person candidate whose box overlaps the aligned box at IoU >= 0.5, each from its own counterpart. Interventions are tallied on defensible pairs; other statuses keep their own denominators.

- **low_conf** (resize-recovered 2): classification 1 (50.0% [50.0, 50.0]); centerness 0 (0.0% [0.0, 0.0]); geometry_or_new_candidate 0 (0.0% [0.0, 0.0]); survival_change 1 (50.0% [50.0, 50.0]); joint_or_unresolved 0 (0.0% [0.0, 0.0])
- **miss** (resize-recovered 0): classification 0 (n/a); centerness 0 (n/a); geometry_or_new_candidate 0 (n/a); survival_change 0 (n/a); joint_or_unresolved 0 (n/a)
- Details: {"low_conf": {"resize_only": {"single:cls": 1, "cross_level|decisive:none": 1}}}

## Examples

- **classification** — image 156071, ann 1692969 (low_conf, resize_only, single:cls): score 0.456729531288147 → 0.5426005125045776; correspondence defensible/same_location; orig orig/L0/loc1815 logit -0.98 ctr 1.17 (final), resize resize/L0/loc2457 logit -0.63 ctr 1.70 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True], 'region_cls': [True, False], 'region_ctr': [False, True], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}
- **survival_change** — image 156071, ann 1740502 (low_conf, resize_only, cross_level|decisive:none): score 0.4632287621498108 → 0.5077633261680603; correspondence defensible/cross_level; orig orig/L2/loc305 logit -0.55 ctr -0.46 (nms_suppressed), resize resize/L2/loc439 logit -0.21 ctr 0.31 (final); swaps [fwd success, rev success] {'cls': [False, False], 'ctr': [False, False], 'box': [False, True], 'cls+ctr': [True, False], 'cls+box': [False, False], 'ctr+box': [False, False], 'cls+ctr+box': [True, False], 'full': [True, False], 'region_cls': [False, False], 'region_ctr': [False, False], 'region_box': [False, True], 'region_cls+ctr': [True, False], 'region_full': [True, False]}

## Stage census of anchors (descriptive)

{"low_conf|resize_only|orig": {"final": 2}, "low_conf|resize_only|resize": {"final": 2}, "low_conf|neither|orig": {"final": 3}, "low_conf|neither|resize": {"final": 3}, "miss|neither|orig": {"nms_suppressed": 2, "topk_removed": 2}, "miss|neither|resize": {"nms_suppressed": 4}}

