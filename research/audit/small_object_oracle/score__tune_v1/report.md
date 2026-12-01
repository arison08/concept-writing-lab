# Small-object box oracle versus score oracle

**Ground-truth-guided diagnostics on the 500 already-used tuning images: ground truth chooses which anchors get a box replacement or a fixed +1.5 class-logit boost. Held-out scoring is pending.**

The census reconciled with the planning counts: 1657 small objects, 1239 final misses, 949 without a usable box and 290 with one (fit and check cohorts and baseline stages also match). [Protocol](../../../small_object_oracle_protocol.md) · [Frozen targets](../frozen__tune_v1.json)

| Oracle | Edit | Miss group | Candidates | Excluded by shared-anchor rule | Edited targets (images) |
|---|---|---|---:|---:|---:|
| box | decoded box := ground truth; scores fixed | no usable box | 949 | 41 | 908 (205) |
| score | target-class logit +1.5; boxes fixed | usable box | 290 | 2 | 288 (147) |

Baseline fate of the edited targets' selected anchors: box: dropped_by_per_class_topk 292, in_final_output 256, dropped_by_detection_cap 219, nms_suppressed 84, below_score_threshold 57; score: dropped_by_per_class_topk 127, dropped_by_detection_cap 79, nms_suppressed 60, below_score_threshold 20, in_final_output 2.

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, census_anchor_reproduced True, census_usable_reproduced True, census_hit_reproduced True, identity_box True, identity_score True, box_only_planned_rows True, box_rows_equal_planned True, score_only_planned_entries True, score_delta_max_abs_error 4.8e-07.

## IoU 0.50

| Measure | Box oracle total [95% CI] | Box per edited target | Score oracle total [95% CI] | Score per edited target |
|---|---:|---:|---:|---:|
| Net new small-object matches | +301 [+244, +362] | +0.331 [+0.285, +0.378] | +198 [+159, +241] | +0.688 [+0.618, +0.749] |
| Small-object gains (gross) | +306 [+248, +368] | +0.337 [+0.290, +0.385] | +199 [+160, +242] | +0.691 [+0.621, +0.753] |
| Small-object losses (gross) | +5 [+1, +10] | +0.006 [+0.001, +0.011] | +1 [+0, +3] | +0.003 [+0.000, +0.012] |
| Edited targets newly matched | +303 [+246, +365] | +0.334 [+0.288, +0.381] | +199 [+160, +242] | +0.691 [+0.621, +0.753] |
| Other small objects gained | +3 [+0, +7] | +0.003 [+0.000, +0.008] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Other small objects lost | +5 [+1, +10] | +0.006 [+0.001, +0.011] | +1 [+0, +3] | +0.003 [+0.000, +0.012] |
| Non-small objects gained | +0 [+0, +0] | +0.000 [+0.000, +0.000] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Non-small objects lost | +1 [+0, +3] | +0.001 [+0.000, +0.004] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Net change outside the target group | -3 [-9, +3] | -0.003 [-0.010, +0.003] | -1 [-3, +0] | -0.003 [-0.012, +0.000] |
| Net change, all objects | +300 [+243, +360] | +0.330 [+0.284, +0.377] | +198 [+159, +241] | +0.688 [+0.618, +0.749] |
| Change in false positives | -300 [-360, -243] | -0.330 [-0.377, -0.284] | -198 [-241, -159] | -0.688 [-0.749, -0.618] |

Causes (ranking / NMS / cap / geometry / reassignment):

- box oracle: target gained 0 / 47 / 0 / 256 / 0; other small gained 0 / 2 / 0 / 1 / 0; other small lost 0 / 0 / 0 / 4 / 1; non small lost 0 / 0 / 0 / 1 / 0.
- score oracle: target gained 84 / 53 / 62 / 0 / 0; other small lost 0 / 1 / 0 / 0 / 0.

## IoU 0.75

| Measure | Box oracle total [95% CI] | Box per edited target | Score oracle total [95% CI] | Score per edited target |
|---|---:|---:|---:|---:|
| Net new small-object matches | +304 [+246, +366] | +0.335 [+0.289, +0.382] | +16 [+8, +25] | +0.056 [+0.030, +0.081] |
| Small-object gains (gross) | +304 [+246, +366] | +0.335 [+0.289, +0.382] | +16 [+8, +25] | +0.056 [+0.030, +0.081] |
| Small-object losses (gross) | +0 [+0, +0] | +0.000 [+0.000, +0.000] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Edited targets newly matched | +303 [+246, +365] | +0.334 [+0.288, +0.381] | +16 [+8, +25] | +0.056 [+0.030, +0.081] |
| Other small objects gained | +1 [+0, +3] | +0.001 [+0.000, +0.004] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Other small objects lost | +0 [+0, +0] | +0.000 [+0.000, +0.000] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Non-small objects gained | +0 [+0, +0] | +0.000 [+0.000, +0.000] | +0 [+0, +0] | +0.000 [+0.000, +0.000] |
| Non-small objects lost | +0 [+0, +0] | +0.000 [+0.000, +0.000] | +1 [+0, +3] | +0.003 [+0.000, +0.012] |
| Net change outside the target group | +1 [+0, +3] | +0.001 [+0.000, +0.004] | -1 [-3, +0] | -0.003 [-0.012, +0.000] |
| Net change, all objects | +304 [+246, +366] | +0.335 [+0.289, +0.382] | +15 [+7, +25] | +0.052 [+0.025, +0.079] |
| Change in false positives | -304 [-366, -246] | -0.335 [-0.382, -0.289] | -15 [-25, -7] | -0.052 [-0.079, -0.025] |

Causes (ranking / NMS / cap / geometry / reassignment):

- box oracle: target gained 0 / 47 / 0 / 256 / 0; other small gained 0 / 1 / 0 / 0 / 0.
- score oracle: target gained 6 / 1 / 9 / 0 / 0; non small lost 0 / 1 / 0 / 0 / 0.

Edited images: box 205, score 147. Per-target values divide totals by edited targets, and their intervals resample images with numerator and denominator together. False positives are final detections left unmatched (all classes).
