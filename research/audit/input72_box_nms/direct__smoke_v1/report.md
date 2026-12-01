# Direct box edits versus activation patches through NMS and matching

**Tuning-only oracle control: ground truth chooses each edit, the chosen box replaces only its target box, class scores stay fixed, and normal NMS and matching are re-run. Held-out scoring is pending.**

**Smoke run** on the activation-patch smoke images; it verifies the pipeline.

Same plan as the activation-patch run: 3 oracle-chosen edits in 2 of 2 tuning images. In the direct control, only the target anchors' decoded boxes change, to exactly the planned boxes. Every other box and all class logits stay at baseline. [Protocol](../../../input72_box_direct_protocol.md) · [Plan](../plan__smoke_v1.json) · [Activation-patch report](../score__smoke_v1/report.md)

Verification: baseline_postprocess_reproduced True, only_planned_anchors_changed True, planned_boxes_exact True, baseline_tp_equals_patch_run True.

## Match changes

| IoU | Run | Person TP before → after | Person gains (box / NMS / assignment) | Person losses (box / NMS / assignment) | Person net [95% CI] | All-class net [95% CI] |
|---|---|---|---|---|---:|---:|
| 0.50 | direct boxes | 15 → 15 | 0 (0 / 0 / 0) | 0 (0 / 0 / 0) | +0 | +0 |
| 0.50 | activation patch | 15 → 15 | 0 (0 / 0 / 0) | 0 (0 / 0 / 0) | +0 | +0 |
| 0.75 | direct boxes | 7 → 7 | 0 (0 / 0 / 0) | 0 (0 / 0 / 0) | +0 | +0 |
| 0.75 | activation patch | 7 → 7 | 0 (0 / 0 / 0) | 0 (0 / 0 / 0) | +0 | +0 |

| IoU | Direct − patch, person net [95% CI] | Direct − patch, all-class net [95% CI] | Person gains: both / direct only / patch only | Person losses: both / direct only / patch only |
|---|---:|---:|---|---|
| 0.50 | +0 | +0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 0.75 | +0 | +0 | 0 / 0 / 0 | 0 / 0 / 0 |

## NMS and side effects

| Run | Entered kept set (persons) | Left kept set (persons) | Kept boxes moved (targets included) |
|---|---:|---:|---:|
| direct boxes | 0 (0) | 0 (0) | 3 |
| activation patch | 3 (2) | 3 (2) | 118 |

Moved boxes count kept detections whose final box changed. In the direct control, only planned target boxes can move, so its count is the targets that stayed kept.
