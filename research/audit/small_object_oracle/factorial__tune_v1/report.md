# Box correction × score promotion on missed small objects

**Ground-truth-guided diagnostics on the 500 already-used tuning images: box correction, score promotion (+1.5) and both, on one frozen set of missed small objects and anchors. Held-out scoring is pending.**

Targets: 1196 frozen `small_object_oracle` tune_v1 targets (after 41 + 2 within-group shared-anchor exclusions). The cross-group shared-anchor rule removed 8 more, leaving 1188 targets in 229 images ({'no_usable_box': 900, 'usable_box': 288}). Every condition edits the same anchors jointly per image. [Protocol](../../../small_object_factorial_protocol.md) · [Frozen targets](../factorial_frozen__tune_v1.json)

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, census_reproduced True, identity_reproduced True, box_rows_only_planned True, score_entries_only_planned True, both_equals_union True, score_delta_max_abs_error 9.5e-07, baseline_tp_equals_prior_run True, prior_images_compared 704.

## Per-target recovery at IoU 0.50

| Targets | Box and score each alone | Box alone only | Score alone only | Only both | Not recovered | Either single | Both condition | Single but not both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (1188) | 36 | 302 | 163 | 364 | 323 | 501 | 865 | 0 |
| no usable box (900) | 0 | 300 | 0 | 361 | 239 | 300 | 661 | 0 |
| usable box (288) | 36 | 2 | 163 | 3 | 84 | 201 | 204 | 0 |

## Per-target recovery at IoU 0.75

| Targets | Box and score each alone | Box alone only | Score alone only | Only both | Not recovered | Either single | Both condition | Single but not both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (1188) | 0 | 336 | 16 | 513 | 323 | 352 | 865 | 0 |
| no usable box (900) | 0 | 300 | 0 | 361 | 239 | 300 | 661 | 0 |
| usable box (288) | 0 | 36 | 16 | 152 | 84 | 52 | 204 | 0 |

## Run level (500 images)

| IoU | Condition | Net matches, all objects [95% CI] | Net small-object matches [95% CI] | Change in false positives |
|---|---|---:|---:|---:|
| 0.50 | baseline | 2197 matches | 418 small matches | 147770 FP |
| 0.50 | box | +333 [+272, +398] | +334 [+273, +399] | -333 [-398, -272] |
| 0.50 | score | +199 [+159, +241] | +198 [+158, +240] | -199 [-241, -159] |
| 0.50 | both | +859 [+727, +998] | +860 [+728, +999] | -859 [-998, -727] |
| 0.75 | baseline | 1102 matches | 47 small matches | 148865 FP |
| 0.75 | box | +340 [+278, +408] | +340 [+278, +408] | -340 [-408, -278] |
| 0.75 | score | +14 [+5, +23] | +15 [+7, +24] | -14 [-23, -5] |
| 0.75 | both | +868 [+735, +1009] | +868 [+735, +1009] | -868 [-1009, -735] |

COCO bbox evaluation on the 500 tuning images (maxDets 100). Point estimates, no interval:

| Condition | AP small (0.50:0.95) | AP50 small | AP75 small | AP all | AP50 all | AP75 all |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1.85 | 5.82 | 0.91 | 24.58 | 38.01 | 25.92 |
| box | 3.63 | 8.20 | 2.53 | 24.99 | 38.68 | 26.29 |
| score | 4.04 | 14.74 | 0.85 | 24.79 | 39.38 | 25.86 |
| both | 35.52 | 41.16 | 34.13 | 30.77 | 46.16 | 32.06 |

False positives are final detections left unmatched. Because the 300-detection cap almost always binds, their change mirrors the change in matches.
