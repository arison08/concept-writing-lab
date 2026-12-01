# Direct box edits versus activation patches through NMS and matching

**Tuning-only oracle control: ground truth chooses each edit, the chosen box replaces only its target box, class scores stay fixed, and normal NMS and matching are re-run. Held-out scoring is pending.**

Same plan as the activation-patch run: 196 oracle-chosen edits in 65 of 500 tuning images. In the direct control, only the target anchors' decoded boxes change, to exactly the planned boxes. Every other box and all class logits stay at baseline. [Protocol](../../../input72_box_direct_protocol.md) · [Plan](../plan__v1.json) · [Activation-patch report](../score__v1/report.md)

Verification: baseline_postprocess_reproduced True, only_planned_anchors_changed True, planned_boxes_exact True, baseline_tp_equals_patch_run True.

## Match changes

| IoU | Run | Person TP before → after | Person gains (box / NMS / assignment) | Person losses (box / NMS / assignment) | Person net [95% CI] | All-class net [95% CI] |
|---|---|---|---|---|---:|---:|
| 0.50 | direct boxes | 759 → 763 | 5 (5 / 0 / 0) | 1 (0 / 1 / 0) | +4 [+0, +9] | +4 [+0, +9] |
| 0.50 | activation patch | 759 → 764 | 7 (7 / 0 / 0) | 2 (0 / 2 / 0) | +5 [+0, +11] | +5 [-1, +12] |
| 0.75 | direct boxes | 379 → 379 | 1 (1 / 0 / 0) | 1 (0 / 1 / 0) | +0 [-3, +3] | +0 [-3, +3] |
| 0.75 | activation patch | 379 → 379 | 3 (3 / 0 / 0) | 3 (1 / 2 / 0) | +0 [-5, +5] | +0 [-5, +5] |

| IoU | Direct − patch, person net [95% CI] | Direct − patch, all-class net [95% CI] | Person gains: both / direct only / patch only | Person losses: both / direct only / patch only |
|---|---:|---:|---|---|
| 0.50 | -1 [-5, +2] | -1 [-6, +3] | 5 / 0 / 2 | 1 / 0 / 1 |
| 0.75 | +0 [-4, +4] | +0 [-4, +4] | 1 / 0 / 2 | 1 / 0 / 2 |

## NMS and side effects

| Run | Entered kept set (persons) | Left kept set (persons) | Kept boxes moved (targets included) |
|---|---:|---:|---:|
| direct boxes | 32 (17) | 32 (27) | 194 |
| activation patch | 110 (64) | 110 (81) | 5883 |

Moved boxes count kept detections whose final box changed. In the direct control, only planned target boxes can move, so its count is the targets that stayed kept.
