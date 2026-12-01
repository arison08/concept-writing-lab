# Oracle input-72 box edits through NMS and matching

**Tuning-only oracle ceiling: ground truth chooses each edit; NMS and one-to-one matching then run normally with class scores fixed. Held-out scoring is pending.**

Plan: 1309 census detections (score ≥ 0.10), giving 109 matched and 87 borderline unmatched (IoU in [0.40, 0.50) with a person). 1113 other unmatched detections stay unedited. 0 targets had no candidate better than no edit. 196 edits ({'matched': 109, 'borderline': 87}) applied jointly in 65 of 500 images. 30 images had edit windows within two cells. Class logits are fixed at their unedited values; the edited forward would have moved them by up to 0.198. [Protocol](../../../input72_box_nms_protocol.md) · [Plan](../plan__v1.json)

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, matcher_equals_rome True, zero_edit_identical True, preservation_outside_max_abs 0.0e+00, preservation_inside_max_abs 1.2e-07, census_boxes_reproduced_max_abs_px 0.0e+00, single_edit_joint_vs_isolated_max_abs_px 1.5e-05.

Edited target anchors: IoU with their target 0.5654 unedited, 0.5801 isolated, 0.5802 after the joint forward. Joint boxes differed from isolated boxes by at most 2.501 px (114 edits over 0.01 px).

## Matches after NMS and one-to-one matching

| IoU | Person TP before → after | Person gains (box / NMS / assignment) | Person losses (box / NMS / assignment) | Person net [95% CI] | All-class net [95% CI] |
|---|---|---|---|---:|---:|
| 0.50 | 759 → 764 | 7 (7 / 0 / 0) | 2 (0 / 2 / 0) | +5 [+0, +11] | +5 [-1, +12] |
| 0.75 | 379 → 379 | 3 (3 / 0 / 0) | 3 (1 / 2 / 0) | +0 [-5, +5] | +0 [-5, +5] |

All-class gains and losses (box / NMS / assignment):

- IoU 0.50: TP 2197 → 2202; gained 8 (8 / 0 / 0), lost 3 (1 / 2 / 0).
- IoU 0.75: TP 1102 → 1102; gained 3 (3 / 0 / 0), lost 3 (1 / 2 / 0).

## NMS changes, counted separately

Across all images, 110 detections entered and 110 left the final kept set (persons: 64 entered, 81 left). Class scores are fixed, so the pre-NMS candidate set is unchanged and every entry or exit comes from moved boxes. 5883 kept detections changed box.

## Match changes (first examples)

| Image | Annotation | Class | Change | Cause | IoU before | IoU after |
|---|---|---:|---|---|---:|---:|
| 266768 | 1281279 | 1 | loss | nms | 0.6622 | — |
| 531134 | 568593 | 1 | gain | box | 0.4871 | 0.5411 |
| 314251 | 1712516 | 1 | loss | nms | 0.5074 | — |
| 281687 | 2149012 | 1 | gain | box | 0.4977 | 0.5136 |
| 569030 | 2003285 | 1 | gain | box | 0.4944 | 0.5213 |
| 540932 | 1282960 | 1 | gain | box | 0.4542 | 0.5594 |
| 236599 | 2150695 | 1 | gain | box | 0.4959 | 0.5001 |
| 266892 | 1332186 | 1 | gain | box | 0.4993 | 0.5084 |
| 541123 | 2232119 | 43 | gain | box | 0.4821 | 0.5047 |
| 367095 | 206151 | 1 | gain | box | 0.4967 | 0.5060 |
| 392722 | 1174444 | 31 | loss | box | 0.5032 | 0.4942 |
| 546823 | 1286926 | 1 | gain | box | 0.7199 | 0.7548 |
