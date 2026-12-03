# FCOS resize mechanism (research/audit/fcos_mechanism/smoke__smoke_v1)

**Discovery on tuning images.** 3 images. Original-size threshold 0.482947 (frozen in select__v1). Intervals: 95% paired image bootstrap (200 resamples). Cohort comparisons are descriptive; swap results are interventions on the replayed postprocess with everything else held at the recipient run.

## Checks

- Replay equals torchvision postprocess (bitwise): 6/6 runs. Explicit forward vs model(): 6 exact, max diff 0.00e+00.
- No-op swap replays exact: 32/32. Score-only swaps left boxes unchanged: 96/96. Max box round trip 3.05e-05 px.
- Saved-run replay (6 runs with a saved record): dets identical 0, 0.50 TP/FP equal 6, assignments equal 6; max box diff 4.53e+02, max score diff 3.13e-03. 0.50 TP ours {'orig': 16, 'resize': 18} vs saved {'orig': 16, 'resize': 18}; FP ours {'orig': 1, 'resize': 3} vs saved {'orig': 1, 'resize': 3}.
- NMS-suppressed recorded candidates: 71; suppressor found 71, reliable 71. Top-k boundaries with tied scores: 0; cap-boundary ties: 0.

## Who is recovered (descriptive)

Low-confidence cohort: 5 people. Resize only 2, threshold only 0, both 0, neither 3. Resize minus threshold recovered: 40.0% [0.0, 50.0]. Baseline misses (diagnostic): 4, resize-recovered 0.

| All images, per image | Resize − baseline | Threshold − baseline | Resize − threshold |
|---|---:|---:|---:|
| Correct detections ≥ op. point | +0.667 [+0.000, +2.000] | +0.000 [+0.000, +0.000] | +0.667 [+0.000, +2.000] |
| False positives | +0.667 [+0.000, +1.000] | +0.667 [+0.000, +1.000] | +0.000 [+0.000, +0.000] |
| Lost confident matches | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | |

Totals: TP baseline 16, resize 18, threshold 16; FP 1, 3, 3; lost 0 (resize), 0 (threshold).

## Correspondence coverage (primary rule)

| Group / outcome | defensible_same_location | same_level_location_change | cross_level_change | ambiguous | no_comparable_box | no_comparable_location | no_anchor |
|---|---:|---:|---:|---:|---:|---:|---:|
| low_conf|neither | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| low_conf|resize_only | 0 | 0 | 0 | 2 | 0 | 0 | 0 |
| miss|neither | 1 | 1 | 1 | 1 | 0 | 0 | 0 |

Sensitivity (box rule): same pair as primary for 2/9 objects; explanation agrees for 0/2 resize-recovered objects. Coverage: {'low_conf': {'same_level_location_change': 3, 'cross_level_change': 2}, 'miss': {'same_level_location_change': 2, 'cross_level_change': 1, 'ambiguous': 1}}.

## Interventions on defensible pairs

Forward: resized values transplanted into the original run (success = the person is matched at ≥ 0.50). Reverse: original values put back into the 1.20x run (undo = no longer matched at ≥ 0.50).

**low_conf|cross_level_change|not_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued with other winner | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| cls | 0/1 | 1/1 | +0.136 / -0.148 | +0.000 / +0.000 | 0 | 0 |
| ctr | 0/1 | 1/1 | +0.020 / -0.032 | +0.000 / +0.000 | 0 | 1 |
| box | 0/1 | 1/1 | +0.000 / +0.000 | +0.137 / -0.137 | 0 | 1 |
| cls+ctr | 0/1 | 1/1 | +0.169 / -0.169 | +0.000 / +0.000 | 0 | 1 |
| cls+box | 0/1 | 1/1 | +0.136 / -0.148 | +0.137 / -0.137 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | +0.020 / -0.032 | +0.137 / -0.137 | 0 | 1 |
| cls+ctr+box | 0/1 | 1/1 | +0.169 / -0.169 | +0.137 / -0.137 | 0 | 1 |
| full | 0/1 | 1/1 | +0.169 / -0.169 | +0.137 / -0.137 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.169 | – / -0.137 | 0 | 0 |

**low_conf|defensible_same_location|not_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued with other winner | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| cls | 0/1 | 1/1 | +0.000 / -0.000 | +0.000 / +0.000 | 0 | 0 |
| ctr | 0/1 | 1/1 | +0.004 / -0.004 | +0.000 / +0.000 | 0 | 1 |
| box | 0/1 | 1/1 | +0.000 / +0.000 | +0.046 / -0.046 | 0 | 1 |
| cls+ctr | 0/1 | 1/1 | +0.005 / -0.005 | +0.000 / +0.000 | 0 | 1 |
| cls+box | 0/1 | 1/1 | +0.000 / -0.000 | +0.046 / -0.046 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | +0.004 / -0.004 | +0.046 / -0.046 | 0 | 1 |
| cls+ctr+box | 0/1 | 1/1 | +0.005 / -0.005 | +0.046 / -0.046 | 0 | 1 |
| full | 0/1 | 1/1 | +0.005 / -0.005 | +0.046 / -0.046 | 0 | 1 |
| oracle_remove_suppressor | 0/0 | 0/0 | – / – | – / – | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.005 | – / -0.046 | 0 | 0 |

**low_conf|same_level_location_change|not_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued with other winner | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| cls | 0/1 | 1/1 | +0.100 / -0.109 | +0.000 / +0.000 | 0 | 0 |
| ctr | 0/1 | 1/1 | +0.029 / -0.038 | +0.000 / +0.000 | 0 | 1 |
| box | 0/1 | 1/1 | +0.000 / +0.000 | -0.118 / +0.118 | 0 | 1 |
| cls+ctr | 0/1 | 1/1 | +0.138 / -0.138 | +0.000 / +0.000 | 0 | 1 |
| cls+box | 0/1 | 1/1 | +0.100 / -0.109 | -0.118 / +0.118 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | +0.029 / -0.038 | -0.118 / +0.118 | 0 | 1 |
| cls+ctr+box | 0/1 | 1/1 | +0.138 / -0.138 | -0.118 / +0.118 | 0 | 1 |
| full | 0/1 | 1/1 | +0.138 / -0.138 | -0.118 / +0.118 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 0/0 | +0.000 / – | +0.000 / – | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.138 | – / +0.118 | 0 | 0 |

**miss|cross_level_change|not_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued with other winner | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| cls | 0/1 | 1/1 | +0.044 / -0.050 | +0.000 / +0.000 | 0 | 0 |
| ctr | 0/1 | 1/1 | +0.040 / -0.046 | +0.000 / +0.000 | 0 | 1 |
| box | 0/1 | 1/1 | +0.000 / +0.000 | +0.078 / -0.078 | 0 | 1 |
| cls+ctr | 0/1 | 1/1 | +0.090 / -0.090 | +0.000 / +0.000 | 0 | 1 |
| cls+box | 0/1 | 1/1 | +0.044 / -0.050 | +0.078 / -0.078 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | +0.040 / -0.046 | +0.078 / -0.078 | 0 | 1 |
| cls+ctr+box | 0/1 | 1/1 | +0.090 / -0.090 | +0.078 / -0.078 | 0 | 1 |
| full | 0/1 | 1/1 | +0.090 / -0.090 | +0.078 / -0.078 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 1/1 | – / -0.090 | – / -0.078 | 0 | 0 |

**miss|defensible_same_location|not_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued with other winner | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| cls | 0/1 | 1/1 | +0.032 / -0.032 | +0.000 / +0.000 | 0 | 0 |
| ctr | 0/1 | 1/1 | +0.000 / -0.000 | +0.000 / +0.000 | 0 | 1 |
| box | 0/1 | 1/1 | +0.000 / +0.000 | +0.184 / -0.184 | 0 | 1 |
| cls+ctr | 0/1 | 1/1 | +0.032 / -0.032 | +0.000 / +0.000 | 0 | 1 |
| cls+box | 0/1 | 1/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | +0.000 / -0.000 | +0.184 / -0.184 | 0 | 1 |
| cls+ctr+box | 0/1 | 1/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 1 |
| full | 0/1 | 1/1 | +0.032 / -0.032 | +0.184 / -0.184 | 0 | 1 |
| oracle_remove_suppressor | 0/0 | 1/1 | – / +0.000 | – / +0.000 | 0 | 0 |
| oracle_full_remove_suppressor | 0/0 | 0/0 | – / – | – / – | 0 | 0 |

**miss|same_level_location_change|not_recovered** (n = 1)

| Swap | Forward rescue | Reverse undo | Δ aligned score (fwd / rev) | Δ aligned IoU (fwd / rev) | Rescued with other winner | Touches other classes (fwd) |
|---|---:|---:|---:|---:|---:|---:|
| noop | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| cls | 0/1 | 1/1 | -0.032 / +0.030 | +0.000 / +0.000 | 0 | 0 |
| ctr | 0/1 | 1/1 | -0.009 / +0.007 | +0.000 / +0.000 | 0 | 1 |
| box | 0/1 | 1/1 | +0.000 / +0.000 | +0.177 / -0.177 | 0 | 1 |
| cls+ctr | 0/1 | 1/1 | -0.039 / +0.039 | +0.000 / +0.000 | 0 | 1 |
| cls+box | 0/1 | 1/1 | -0.032 / +0.030 | +0.177 / -0.177 | 0 | 1 |
| ctr+box | 0/1 | 1/1 | -0.009 / +0.007 | +0.177 / -0.177 | 0 | 1 |
| cls+ctr+box | 0/1 | 1/1 | -0.039 / +0.039 | +0.177 / -0.177 | 0 | 1 |
| full | 0/1 | 1/1 | -0.039 / +0.039 | +0.177 / -0.177 | 0 | 1 |
| oracle_remove_suppressor | 0/1 | 1/1 | +0.000 / +0.000 | +0.000 / +0.000 | 0 | 0 |
| oracle_full_remove_suppressor | 0/1 | 0/0 | -0.039 / – | +0.177 / – | 0 | 1 |

Forward-rescue and reverse-undo fractions among defensible resize-recovered low-confidence people:

- cls: rescue n/a, undo n/a
- ctr: rescue n/a, undo n/a
- box: rescue n/a, undo n/a
- cls+ctr: rescue n/a, undo n/a
- cls+box: rescue n/a, undo n/a
- ctr+box: rescue n/a, undo n/a
- cls+ctr+box: rescue n/a, undo n/a
- full: rescue n/a, undo n/a

## Mechanism (decision rule applied to resize-recovered people)

Applied to each resize-recovered person (1.20x match to the same annotation at score >= 0.50), primary correspondence. (1) Correspondence ambiguous, no_comparable_location or without an anchor -> joint_or_unresolved (unresolved correspondence). (2) no_comparable_box -> geometry_or_new_candidate (newly viable candidate). (3) Defensible but the resized winner sits at a different location (same_level_shift) or level (cross_level) from the original winner -> survival_change. (4) Same location: a single factor is decisive when its forward swap rescues (original run then matches the person at >= 0.50) AND its reverse swap undoes (1.20x run no longer does). Exactly one decisive single factor -> classification (cls), centerness (ctr) or geometry_or_new_candidate (box). Several -> joint_or_unresolved (redundant singles). None, but a pair/triple combination is decisive -> joint_or_unresolved (combination). Only the full-location swap is decisive -> joint_or_unresolved (other-class logits). Full swap fails forward or reverse -> survival_change (context: competing candidates). Otherwise joint_or_unresolved (asymmetric). Interventions are counted only on defensible pairs; other statuses are reported with their own denominators.

- **low_conf** (resize-recovered 2): classification 0 (0.0% [0.0, 0.0]); centerness 0 (0.0% [0.0, 0.0]); geometry_or_new_candidate 0 (0.0% [0.0, 0.0]); survival_change 0 (0.0% [0.0, 0.0]); joint_or_unresolved 2 (100.0% [100.0, 100.0])
- **miss** (resize-recovered 0): classification 0 (n/a); centerness 0 (n/a); geometry_or_new_candidate 0 (n/a); survival_change 0 (n/a); joint_or_unresolved 0 (n/a)
- Details: {"low_conf": {"resize_only": {"unresolved_correspondence:ambiguous": 2}}}

## Examples

- **joint_or_unresolved** — image 156071, ann 1692969 (low_conf, resize_only, unresolved_correspondence:ambiguous): score 0.456729531288147 → 0.5426005125045776; correspondence ambiguous/same_level_shift; orig orig/L0/loc1679 logit -1.02 ctr 1.12 (nms_suppressed), resize resize/L0/loc2457 logit -0.63 ctr 1.70 (final); swaps [fwd success, rev success] {'cls': [True, True], 'ctr': [False, True], 'box': [False, True], 'cls+ctr': [True, True], 'cls+box': [True, True], 'ctr+box': [False, True], 'cls+ctr+box': [True, True], 'full': [True, True]}
- **joint_or_unresolved** — image 156071, ann 1740502 (low_conf, resize_only, unresolved_correspondence:ambiguous): score 0.4632287621498108 → 0.5077633261680603; correspondence ambiguous/cross_level; orig orig/L2/loc304 logit 0.44 ctr -0.33 (nms_suppressed), resize resize/L2/loc439 logit -0.21 ctr 0.31 (final); swaps [fwd success, rev success] {'cls': [False, True], 'ctr': [False, False], 'box': [True, False], 'cls+ctr': [False, True], 'cls+box': [False, False], 'ctr+box': [True, False], 'cls+ctr+box': [True, False], 'full': [True, False]}

## Stage census of anchors (descriptive)

{"low_conf|resize_only|orig": {"final": 2}, "low_conf|resize_only|resize": {"final": 2}, "low_conf|neither|orig": {"final": 3}, "low_conf|neither|resize": {"final": 3}, "miss|neither|orig": {"nms_suppressed": 2, "topk_removed": 2}, "miss|neither|resize": {"nms_suppressed": 4}}

