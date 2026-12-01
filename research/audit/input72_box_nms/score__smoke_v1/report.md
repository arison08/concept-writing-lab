# Oracle input-72 box edits through NMS and matching

**Tuning-only oracle ceiling: ground truth chooses each edit; NMS and one-to-one matching then run normally with class scores fixed. Held-out scoring is pending.**

**Smoke run** on the first two tuning images with a planned edit; it verifies the pipeline.

Plan: 1309 census detections (score ≥ 0.10), giving 109 matched and 87 borderline unmatched (IoU in [0.40, 0.50) with a person). 1113 other unmatched detections stay unedited. 0 targets had no candidate better than no edit. 3 edits ({'matched': 2, 'borderline': 1}) applied jointly in 2 of 2 images. 0 images had edit windows within two cells. Class logits are fixed at their unedited values; the edited forward would have moved them by up to 0.070. [Protocol](../../../input72_box_nms_protocol.md) · [Plan](../plan__smoke_v1.json)

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, matcher_equals_rome True, zero_edit_identical True, preservation_outside_max_abs 0.0e+00, preservation_inside_max_abs 6.0e-08, census_boxes_reproduced_max_abs_px 0.0e+00, single_edit_joint_vs_isolated_max_abs_px 0.0e+00.

Edited target anchors: IoU with their target 0.6321 unedited, 0.6366 isolated, 0.6366 after the joint forward. Joint boxes differed from isolated boxes by at most 0.000 px (0 edits over 0.01 px).

## Matches after NMS and one-to-one matching

| IoU | Person TP before → after | Person gains (box / NMS / assignment) | Person losses (box / NMS / assignment) | Person net [95% CI] | All-class net [95% CI] |
|---|---|---|---|---:|---:|
| 0.50 | 15 → 15 | 0 (0 / 0 / 0) | 0 (0 / 0 / 0) | +0 | +0 |
| 0.75 | 7 → 7 | 0 (0 / 0 / 0) | 0 (0 / 0 / 0) | +0 | +0 |

All-class gains and losses (box / NMS / assignment):

- IoU 0.50: TP 18 → 18; gained 0 (0 / 0 / 0), lost 0 (0 / 0 / 0).
- IoU 0.75: TP 8 → 8; gained 0 (0 / 0 / 0), lost 0 (0 / 0 / 0).

## NMS changes, counted separately

Across all images, 3 detections entered and 3 left the final kept set (persons: 2 entered, 2 left). Class scores are fixed, so the pre-NMS candidate set is unchanged and every entry or exit comes from moved boxes. 118 kept detections changed box.
