# FCOS residual-miss replay on an expanded support: retrospective analysis of previously scored images

**Retrospective analysis of previously scored images.** Cases come from the locked route-gap trace and the native scale × translation sweep on the 300 registered images, selected using the related resize outcome. Counts are person-offset cases; a person can contribute up to three offsets. Expanded support: radius-1 dilation of the original P3/P4 support plus the donor's native winner on each cell's own level. Non-person logits fixed in every arm.

## Rescues by arm and coverage group

| Group | Cases | recipient | orig_logit | exp_logit | exp_logit_ctr | exp_logit_box | exp_all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| outside_p3p4 | 5 | 0 | 0 | 0 | 2 | 1 | 5 |
| outside_p5plus | 5 | 0 | 0 | 1 | 2 | 4 | 5 |
| inside_all_below | 12 | 0 | 0 | 0 | 10 | 1 | 7 |
| all | 22 | 0 | 0 | 1 | 14 | 6 | 17 |

Minimal arm per case (`needs`): logit_only, logit_ctr, logit_box, ctr_or_box (either suffices), joint (only all three), not_rescued.

- outside_p3p4: `{"logit_ctr": 2, "joint": 2, "logit_box": 1}`
- outside_p5plus: `{"logit_ctr": 1, "logit_only": 1, "logit_box": 3}`
- inside_all_below: `{"logit_ctr": 10, "logit_box": 1, "not_rescued": 1}`

Cases rescued only when centerness or geometry changes with the logits: 136715/2031586/+0,+0, 257566/1689328/+0,+0, 434247/228947/-8,+0, 434247/228947/+0,+0, 434247/228947/+8,+0, 193162/1236401/+0,+0, 259640/1305639/-8,+0, 259640/1305639/+0,+0, 259640/1305639/+8,+0, 57597/1332328/-8,+0, 57597/1332328/+0,+0, 119641/553211/-8,+0, 119641/553211/+0,+0, 132375/263934/+0,+0, 138639/1250467/+0,+0, 345027/2006186/-8,+0, 432898/1758095/+0,+0, 445602/2021646/-8,+0, 445602/2021646/+0,+0, 445602/2021646/+8,+0.

Cases rescued only by all three changed jointly: 257566/1689328/+0,+0, 434247/228947/+8,+0.

## Failure verdicts by arm

Verdict order: success; localization (no person candidate anywhere with recipient-frame IoU ≥ 0.50); operating_threshold (localized, none with joint score ≥ 0.50); otherwise the stage that removed the best qualifying candidate (topk, nms, cap) or assignment (it survived but was not matched to the target). Best-localized stage gives where the highest-scoring localized candidate stopped (below_floor = score floor).

| Arm | Verdicts | Best-localized stage |
| --- | --- | --- |
| recipient | `{"operating_threshold": 19, "assignment": 3}` | `{"final": 21, "nms_suppressed": 1}` |
| orig_logit | `{"operating_threshold": 19, "assignment": 3}` | `{"final": 19, "nms_suppressed": 3}` |
| exp_logit | `{"operating_threshold": 18, "success": 1, "assignment": 3}` | `{"final": 20, "nms_suppressed": 2}` |
| exp_logit_ctr | `{"success": 14, "operating_threshold": 5, "assignment": 3}` | `{"final": 20, "nms_suppressed": 2}` |
| exp_logit_box | `{"operating_threshold": 12, "success": 6, "localization": 4}` | `{"final": 18, "None": 4}` |
| exp_all | `{"success": 17, "localization": 4, "operating_threshold": 1}` | `{"final": 18, "None": 4}` |

## Per case

| Case | Group | Winner | Expanded cells | Needs | recipient | orig_logit | exp_logit | exp_logit_ctr | exp_logit_box | exp_all | Donor winner score | Donor box IoU, recipient frame |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 136715/2031586/+0,+0 | outside_p3p4 | P3 | 82 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.516 | 0.602 |
| 257566/1689328/+0,+0 | outside_p3p4 | P3 | 21 | joint | operating_threshold | operating_threshold | operating_threshold | operating_threshold | operating_threshold | success | 0.505 | 0.543 |
| 434247/228947/-8,+0 | outside_p3p4 | P3 | 23 | logit_box | operating_threshold | operating_threshold | operating_threshold | operating_threshold | success | success | 0.559 | 0.661 |
| 434247/228947/+0,+0 | outside_p3p4 | P3 | 23 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.519 | 0.683 |
| 434247/228947/+8,+0 | outside_p3p4 | P3 | 23 | joint | operating_threshold | operating_threshold | operating_threshold | operating_threshold | operating_threshold | success | 0.549 | 0.583 |
| 193162/1236401/+0,+0 | outside_p5plus | P5 | 75 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.547 | 0.694 |
| 193162/1236401/+8,+0 | outside_p5plus | P5 | 75 | logit_only | operating_threshold | operating_threshold | success | success | success | success | 0.577 | 0.713 |
| 259640/1305639/-8,+0 | outside_p5plus | P5 | 67 | logit_box | assignment | assignment | assignment | assignment | success | success | 0.764 | 0.574 |
| 259640/1305639/+0,+0 | outside_p5plus | P5 | 67 | logit_box | assignment | assignment | assignment | assignment | success | success | 0.688 | 0.643 |
| 259640/1305639/+8,+0 | outside_p5plus | P5 | 67 | logit_box | assignment | assignment | assignment | assignment | success | success | 0.716 | 0.554 |
| 57597/1332328/-8,+0 | inside_all_below | P3 | 40 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.504 | 0.727 |
| 57597/1332328/+0,+0 | inside_all_below | P3 | 40 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.505 | 0.660 |
| 119641/553211/-8,+0 | inside_all_below | P3 | 33 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.524 | 0.723 |
| 119641/553211/+0,+0 | inside_all_below | P3 | 33 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.548 | 0.827 |
| 132375/263934/+0,+0 | inside_all_below | P3 | 42 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.510 | 0.564 |
| 138639/1250467/+0,+0 | inside_all_below | P3 | 35 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.516 | 0.675 |
| 345027/2006186/-8,+0 | inside_all_below | P3 | 20 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | localization | localization | 0.523 | 0.434 |
| 432898/1758095/+0,+0 | inside_all_below | P3 | 20 | logit_box | operating_threshold | operating_threshold | operating_threshold | operating_threshold | success | success | 0.576 | 0.722 |
| 445602/2021646/-8,+0 | inside_all_below | P3 | 24 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | localization | localization | 0.554 | 0.386 |
| 445602/2021646/+0,+0 | inside_all_below | P3 | 24 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | localization | localization | 0.548 | 0.395 |
| 445602/2021646/+8,+0 | inside_all_below | P3 | 24 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | localization | localization | 0.502 | 0.414 |
| 554002/2031960/+0,+0 | inside_all_below | P4 | 99 | not_rescued | operating_threshold | operating_threshold | operating_threshold | operating_threshold | operating_threshold | operating_threshold | 0.554 | 0.366 |

## Geometry and checks

Transplanted boxes: `{"boxes": 957, "clipped": 0, "decode_max_px": 0, "invalid_clipped": 0, "invalid_preclip": 0}` (decode on recipient anchors vs donor decode, px; invalid = non-finite or non-positive area).

Non-person candidates above the score floor whose score or box moved at touched locations, summed over cases: `{"recipient": 0, "orig_logit": 0, "exp_logit": 0, "exp_logit_ctr": 26357, "exp_logit_box": 22421, "exp_all": 26357}`.

`{"native_outcomes_equal": 44, "native_replays_exact": 44, "orig_logit_outcome_equal": 22, "replay_invariants": 132, "route_logits_equal": 378, "saved_cells_equal": 494, "self_transplant_exact": 22}`

Limits: retrospective; cases selected with the related resize outcome; centerness and boxes are location-level, so the ctr and box arms also move non-person scores and boxes at touched locations (counted above); the donor box describes the 1.2x-zoomed person (a donor box equal to the zoomed target box would have IoU 1/1.44 = 0.69 with the recipient target), so geometry transplant tests donor geometry, not a recipient-correct box. Winner provenance per arm (original, neighborhood, winner, outside_support) is in score.json and cases.csv.
