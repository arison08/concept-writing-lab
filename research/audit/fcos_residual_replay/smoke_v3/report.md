# FCOS residual-miss replay on an expanded support: retrospective analysis of previously scored images

**Retrospective analysis of previously scored images.** Cases come from the locked route-gap trace and the native scale × translation sweep on the 300 registered images, selected using the related resize outcome. Counts are person-offset cases; a person can contribute up to three offsets. Smoke subset: numbers are checks, not results. Expanded support: radius-1 dilation of the original P3/P4 support plus the donor's native winner on each cell's own level. Non-person logits fixed in every arm.

## Rescues by arm and coverage group

| Group | Cases | recipient | orig_logit | exp_logit | exp_logit_ctr | exp_logit_box | exp_all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| outside_p3p4 | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| outside_p5plus | 2 | 0 | 0 | 1 | 2 | 1 | 2 |
| inside_all_below | 2 | 0 | 0 | 0 | 2 | 0 | 2 |
| all | 5 | 0 | 0 | 1 | 5 | 1 | 5 |

Minimal arm per case (`needs`): logit_only, logit_ctr, logit_box, ctr_or_box (either suffices), joint (only all three), not_rescued.

- outside_p3p4: `{"logit_ctr": 1}`
- outside_p5plus: `{"logit_ctr": 1, "logit_only": 1}`
- inside_all_below: `{"logit_ctr": 2}`

Cases rescued only when centerness or geometry changes with the logits: 136715/2031586/+0,+0, 193162/1236401/+0,+0, 119641/553211/-8,+0, 119641/553211/+0,+0.

Cases rescued only by all three changed jointly: none.

## Failure verdicts by arm

Verdict order: success; localization (no person candidate anywhere with recipient-frame IoU ≥ 0.50); operating_threshold (localized, none with joint score ≥ 0.50); otherwise the stage that removed the best qualifying candidate (topk, nms, cap) or assignment (it survived but was not matched to the target). Best-localized stage gives where the highest-scoring localized candidate stopped (below_floor = score floor).

| Arm | Verdicts | Best-localized stage |
| --- | --- | --- |
| recipient | `{"operating_threshold": 5}` | `{"final": 5}` |
| orig_logit | `{"operating_threshold": 5}` | `{"final": 5}` |
| exp_logit | `{"operating_threshold": 4, "success": 1}` | `{"final": 5}` |
| exp_logit_ctr | `{"success": 5}` | `{"final": 5}` |
| exp_logit_box | `{"operating_threshold": 4, "success": 1}` | `{"final": 5}` |
| exp_all | `{"success": 5}` | `{"final": 5}` |

## Per case

| Case | Group | Winner | Expanded cells | Needs | recipient | orig_logit | exp_logit | exp_logit_ctr | exp_logit_box | exp_all | Donor winner score | Donor box IoU, recipient frame |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |
| 136715/2031586/+0,+0 | outside_p3p4 | P3 | 82 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.516 | 0.602 |
| 193162/1236401/+0,+0 | outside_p5plus | P5 | 75 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.547 | 0.694 |
| 193162/1236401/+8,+0 | outside_p5plus | P5 | 75 | logit_only | operating_threshold | operating_threshold | success | success | success | success | 0.577 | 0.713 |
| 119641/553211/-8,+0 | inside_all_below | P3 | 33 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.524 | 0.723 |
| 119641/553211/+0,+0 | inside_all_below | P3 | 33 | logit_ctr | operating_threshold | operating_threshold | operating_threshold | success | operating_threshold | success | 0.548 | 0.827 |

## Geometry and checks

Transplanted boxes: `{"boxes": 298, "clipped": 0, "decode_max_px": 0, "invalid_clipped": 0, "invalid_preclip": 0}` (decode on recipient anchors vs donor decode, px; invalid = non-finite or non-positive area).

Non-person candidates above the score floor whose score or box moved at touched locations, summed over cases: `{"recipient": 0, "orig_logit": 0, "exp_logit": 0, "exp_logit_ctr": 7675, "exp_logit_box": 6747, "exp_all": 7675}`.

`{"native_outcomes_equal": 10, "native_replays_exact": 10, "orig_logit_outcome_equal": 5, "replay_invariants": 30, "route_logits_equal": 126, "saved_cells_equal": 186, "self_transplant_exact": 5}`

Limits: retrospective; cases selected with the related resize outcome; centerness and boxes are location-level, so the ctr and box arms also move non-person scores and boxes at touched locations (counted above); the donor box describes the 1.2x-zoomed person (a donor box equal to the zoomed target box would have IoU 1/1.44 = 0.69 with the recipient target), so geometry transplant tests donor geometry, not a recipient-correct box. Winner provenance per arm (original, neighborhood, winner, outside_support) is in score.json and cases.csv.
