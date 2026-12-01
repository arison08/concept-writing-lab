# Input-72 edits on real small-object boxes (tuning feasibility)

**Oracle-guided fixed-anchor test on already-used tuning images: ground truth supplies the desired width direction. Final detection, NMS and held-out scoring are pending.**

**Smoke run** on the first two tuning images that contain a target. It verifies the pipeline; the numbers below are not a result.

5 targets in 2 images (2 widen, 3 narrow) from 11 small objects in 2 already-used tuning images. Status counts: border 1, target 5, unmatched 5. Each target keeps one level-0 type-5 anchor and its ground-truth box. Every method gets the same 12 frozen candidates plus no edit. Each candidate is a development-bank input-72 pattern at common RMS 0.1020 (quarter strength), applied with sign + and −. Class scores are never edited or used. Intervals resample images (targets averaged within image). [Protocol](../../../input72_box_edit_protocol.md) · [Frozen manifest](../frozen__smoke_v1.json)

Verification (max abs): zero_edit_reg_identical True, zero_edit_local_max_abs 0.0e+00, local_vs_patched_forward_max_abs 4.0e-06, local_vs_real_window_head_max_abs 2.5e-06, unedited_offsets_vs_reforward_max_abs 0.0e+00, no_edit_box_vs_detector_max_abs_px 0.0e+00, preservation_outside_max_abs 0.0e+00, preservation_inside_vs_pattern_max_abs 6.0e-08, local_vs_patched_iou_max_abs 1.5e-06.

## All targets (5 targets, 2 images)

| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | Width right, IoU fell |
|---|---:|---:|---:|---:|---:|---:|
| no_edit | +0.00000 | 0.01516 | 0.0% | 0.0% | 100.0% | 0.0% |
| random | -0.00003 | 0.01519 | 50.0% | 50.0% | 0.0% | 40.3% |
| average | -0.01248 | 0.02764 | 0.0% | 100.0% | 0.0% | 83.3% |
| full_linear | -0.01297 | 0.02813 | 0.0% | 100.0% | 0.0% | 100.0% |
| oracle | +0.01516 | 0.00000 | 100.0% | 0.0% | 0.0% | 0.0% |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| full_linear − average | -0.00049 |
| full_linear − random | -0.01294 |
| average − random | -0.01245 |

Across all candidates: unedited IoU 0.533; mean absolute width change 0.139 px; largest IoU change per target 0.01578; width moved the intended way for 55.6% of candidates. For 40.3% of candidates, width moved the intended way while height or position made IoU fall.

## Widening targets (2 targets, 2 images)

| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | Width right, IoU fell |
|---|---:|---:|---:|---:|---:|---:|
| no_edit | +0.00000 | 0.01772 | 0.0% | 0.0% | 100.0% | 0.0% |
| random | -0.00025 | 0.01796 | 50.0% | 50.0% | 0.0% | 37.5% |
| average | -0.01641 | 0.03413 | 0.0% | 100.0% | 0.0% | 100.0% |
| full_linear | -0.01556 | 0.03327 | 0.0% | 100.0% | 0.0% | 100.0% |
| oracle | +0.01772 | 0.00000 | 100.0% | 0.0% | 0.0% | 0.0% |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| full_linear − average | +0.00086 |
| full_linear − random | -0.01531 |
| average − random | -0.01616 |

Across all candidates: unedited IoU 0.559; mean absolute width change 0.063 px; largest IoU change per target 0.01867; width moved the intended way for 62.5% of candidates. For 37.5% of candidates, width moved the intended way while height or position made IoU fall.

## Narrowing targets (3 targets, 2 images)

| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | Width right, IoU fell |
|---|---:|---:|---:|---:|---:|---:|
| no_edit | +0.00000 | 0.01189 | 0.0% | 0.0% | 100.0% | 0.0% |
| random | +0.00013 | 0.01176 | 50.0% | 50.0% | 0.0% | 41.7% |
| average | -0.00852 | 0.02042 | 0.0% | 100.0% | 0.0% | 75.0% |
| full_linear | -0.00926 | 0.02116 | 0.0% | 100.0% | 0.0% | 100.0% |
| oracle | +0.01189 | 0.00000 | 100.0% | 0.0% | 0.0% | 0.0% |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| full_linear − average | -0.00074 |
| full_linear − random | -0.00939 |
| average − random | -0.00865 |

Across all candidates: unedited IoU 0.532; mean absolute width change 0.189 px; largest IoU change per target 0.01234; width moved the intended way for 50.0% of candidates. For 41.7% of candidates, width moved the intended way while height or position made IoU fall.
