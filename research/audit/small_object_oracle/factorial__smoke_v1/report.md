# Box correction × score promotion on missed small objects

**Ground-truth-guided diagnostics on the 500 already-used tuning images: box correction, score promotion (+1.5) and both, on one frozen set of missed small objects and anchors. Held-out scoring is pending.**

**Smoke run** on the first two tuning images with a target; it verifies the pipeline.

Targets: 1196 frozen `small_object_oracle` tune_v1 targets (after 41 + 2 within-group shared-anchor exclusions). The cross-group shared-anchor rule removed 0 more, leaving 14 targets in 2 images ({'no_usable_box': 11, 'usable_box': 3}). Every condition edits the same anchors jointly per image. [Protocol](../../../small_object_factorial_protocol.md) · [Frozen targets](../factorial_frozen__smoke_v1.json)

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, census_reproduced True, identity_reproduced True, box_rows_only_planned True, score_entries_only_planned True, both_equals_union True, score_delta_max_abs_error 4.8e-07, baseline_tp_equals_prior_run True, prior_images_compared 8.

## Per-target recovery at IoU 0.50

| Targets | Box and score each alone | Box alone only | Score alone only | Only both | Not recovered | Either single | Both condition | Single but not both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (14) | 0 | 2 | 2 | 9 | 1 | 4 | 13 | 0 |
| no usable box (11) | 0 | 2 | 0 | 9 | 0 | 2 | 11 | 0 |
| usable box (3) | 0 | 0 | 2 | 0 | 1 | 2 | 2 | 0 |

## Per-target recovery at IoU 0.75

| Targets | Box and score each alone | Box alone only | Score alone only | Only both | Not recovered | Either single | Both condition | Single but not both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (14) | 0 | 2 | 0 | 11 | 1 | 2 | 13 | 0 |
| no usable box (11) | 0 | 2 | 0 | 9 | 0 | 2 | 11 | 0 |
| usable box (3) | 0 | 0 | 0 | 2 | 1 | 0 | 2 | 0 |

## Run level (all 500 images)

| IoU | Condition | Net matches, all objects [95% CI] | Net small-object matches [95% CI] | Change in false positives |
|---|---|---:|---:|---:|
| 0.50 | baseline | 19 matches | 1 small matches | 581 FP |
| 0.50 | box | +2 | +2 | -2 |
| 0.50 | score | +2 | +2 | -2 |
| 0.50 | both | +13 | +13 | -13 |
| 0.75 | baseline | 10 matches | 0 small matches | 590 FP |
| 0.75 | box | +2 | +2 | -2 |
| 0.75 | score | +0 | +0 | +0 |
| 0.75 | both | +13 | +13 | -13 |

COCO bbox evaluation on the 500 tuning images (maxDets 100). Point estimates, no interval:

| Condition | AP small (0.50:0.95) | AP50 small | AP75 small | AP all | AP50 all | AP75 all |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 8.33 | 16.67 | 0.00 | 28.34 | 45.30 | 19.84 |
| box | 13.41 | 21.74 | 5.07 | 29.50 | 46.74 | 20.79 |
| score | 10.06 | 33.65 | 0.00 | 28.46 | 55.66 | 19.73 |
| both | 71.76 | 80.09 | 63.43 | 53.52 | 72.36 | 45.10 |

False positives are final detections left unmatched. Because the 300-detection cap almost always binds, their change mirrors the change in matches.
