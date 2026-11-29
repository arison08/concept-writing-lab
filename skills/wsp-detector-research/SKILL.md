---
name: wsp-detector-research
description: Continue the SSDLite MobileNetV3 interpretability and weight-editing research in wsp-replication, including channel 229, fixed-anchor intervention, COCO evaluation, and exploratory MOT17 tracking.
---

# Continue detector research

Read [current status](../../notes/STATUS.md). Inspect a run’s script, saved summary, and raw numerical records when interpreting its result. Use [reproducibility notes](../../notes/REPRODUCIBILITY.md) for image reservations, commands, and experiment-specific caveats.

- The current question is what drives native channel 229 upstream of the first box head. Start at the backbone-contribution diagnostic if interpreting or continuing that thread.
- For one detection, hold the anchor index fixed and inspect raw logits and regression offsets before filtering and NMS. Separate anchor type from spatial cell.
- For ReLU6 diagnostics, preserve the pre-activation before the in-place operation. Check reconstruction residuals and signed effects. Distinguish the backbone’s Hardswish from the regression head’s ReLU6.
- Choose hypotheses and thresholds on discovery images. Report image counts and resample whole images for intervals. Handle ties in AUC and matched-pair scoring. Compare observational labels with targeted interventions before naming a visual cue.
- Preserve the original held-out and discovery/validation roles. See the image split table before picking fresh data.
- Aryan normally runs the experiments. Give smoke and pilot commands with distinct output tags. If asked to run directly, check for an existing job first.
- Teach top-down from the user’s concrete measurements. End an interpretation with a testable distinction when the user asks how to continue.
