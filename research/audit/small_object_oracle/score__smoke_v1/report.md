# Small-object box oracle versus score oracle

**Ground-truth-guided diagnostics on the 500 already-used tuning images: ground truth chooses which anchors get a box replacement or a fixed +1.5 class-logit boost. Held-out scoring is pending.**

**Smoke run** on the first two tuning images with a target; it verifies the pipeline.

The census reconciled with the planning counts: 1657 small objects, 1239 final misses, 949 without a usable box and 290 with one (fit and check cohorts and baseline stages also match). [Protocol](../../../small_object_oracle_protocol.md) · [Frozen targets](../frozen__smoke_v1.json)

| Oracle | Edit | Miss group | Candidates | Excluded by shared-anchor rule | Edited targets (images) |
|---|---|---|---:|---:|---:|
| box | decoded box := ground truth; scores fixed | no usable box | 949 | 0 | 11 (2) |
| score | target-class logit +1.5; boxes fixed | usable box | 290 | 0 | 3 (2) |

Baseline fate of the edited targets' selected anchors: box: dropped_by_per_class_topk 6, in_final_output 2, dropped_by_detection_cap 2, nms_suppressed 1; score: dropped_by_per_class_topk 2, dropped_by_detection_cap 1.

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, census_anchor_reproduced True, census_usable_reproduced True, census_hit_reproduced True, identity_box True, identity_score True, box_only_planned_rows True, box_rows_equal_planned True, score_only_planned_entries True, score_delta_max_abs_error 0.0e+00.

## IoU 0.50

| Measure | Box oracle total [95% CI] | Box per edited target | Score oracle total [95% CI] | Score per edited target |
|---|---:|---:|---:|---:|
| Net new small-object matches | +2 | +0.182 | +2 | +0.667 |
| Small-object gains (gross) | +2 | +0.182 | +2 | +0.667 |
| Small-object losses (gross) | +0 | +0.000 | +0 | +0.000 |
| Edited targets newly matched | +2 | +0.182 | +2 | +0.667 |
| Other small objects gained | +0 | +0.000 | +0 | +0.000 |
| Other small objects lost | +0 | +0.000 | +0 | +0.000 |
| Non-small objects gained | +0 | +0.000 | +0 | +0.000 |
| Non-small objects lost | +0 | +0.000 | +0 | +0.000 |
| Net change outside the target group | +0 | +0.000 | +0 | +0.000 |
| Net change, all objects | +2 | +0.182 | +2 | +0.667 |
| Change in false positives | -2 | -0.182 | -2 | -0.667 |

Causes (ranking / NMS / cap / geometry / reassignment):

- box oracle: target gained 0 / 0 / 0 / 2 / 0.
- score oracle: target gained 1 / 0 / 1 / 0 / 0.

## IoU 0.75

| Measure | Box oracle total [95% CI] | Box per edited target | Score oracle total [95% CI] | Score per edited target |
|---|---:|---:|---:|---:|
| Net new small-object matches | +2 | +0.182 | +0 | +0.000 |
| Small-object gains (gross) | +2 | +0.182 | +0 | +0.000 |
| Small-object losses (gross) | +0 | +0.000 | +0 | +0.000 |
| Edited targets newly matched | +2 | +0.182 | +0 | +0.000 |
| Other small objects gained | +0 | +0.000 | +0 | +0.000 |
| Other small objects lost | +0 | +0.000 | +0 | +0.000 |
| Non-small objects gained | +0 | +0.000 | +0 | +0.000 |
| Non-small objects lost | +0 | +0.000 | +0 | +0.000 |
| Net change outside the target group | +0 | +0.000 | +0 | +0.000 |
| Net change, all objects | +2 | +0.182 | +0 | +0.000 |
| Change in false positives | -2 | -0.182 | +0 | +0.000 |

Causes (ranking / NMS / cap / geometry / reassignment):

- box oracle: target gained 0 / 0 / 0 / 2 / 0.
- score oracle: no match changes.

Edited images: box 2, score 2. Per-target values divide totals by edited targets, and their intervals resample images with numerator and denominator together. False positives are final detections left unmatched (all classes).
