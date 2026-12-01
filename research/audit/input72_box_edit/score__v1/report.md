# Input-72 edits on real small-object boxes (tuning feasibility)

**Oracle-guided fixed-anchor test on already-used tuning images: ground truth supplies the desired width direction. Final detection, NMS and held-out scoring are pending.**

516 targets in 180 images (214 widen, 302 narrow) from 1664 small objects in 500 already-used tuning images. Status counts: border 155, crowd 7, shared_anchor 11, small_width_error 185, target 516, unmatched 790. Each target keeps one level-0 type-5 anchor and its ground-truth box. Every method gets the same 12 frozen candidates plus no edit. Each candidate is a development-bank input-72 pattern at common RMS 0.1020 (quarter strength), applied with sign + and −. Class scores are never edited or used. Intervals resample images (targets averaged within image). [Protocol](../../../input72_box_edit_protocol.md) · [Frozen manifest](../frozen__v1.json)

Verification (max abs): zero_edit_reg_identical True, zero_edit_local_max_abs 0.0e+00, local_vs_patched_forward_max_abs 1.4e-05, local_vs_real_window_head_max_abs 8.5e-06, unedited_offsets_vs_reforward_max_abs 0.0e+00, no_edit_box_vs_detector_max_abs_px 0.0e+00, preservation_outside_max_abs 0.0e+00, preservation_inside_vs_pattern_max_abs 2.3e-07, local_vs_patched_iou_max_abs 5.7e-06.

## All targets (516 targets, 180 images)

| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | Width right, IoU fell |
|---|---:|---:|---:|---:|---:|---:|
| no_edit | +0.00000 [+0.00000, +0.00000] | 0.01903 [0.01718, 0.02101] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] |
| random | -0.00117 [-0.00178, -0.00068] | 0.02020 [0.01839, 0.02210] | 47.5% [46.3%, 48.6%] | 52.5% [51.4%, 53.7%] | 0.0% [0.0%, 0.0%] | 20.6% [18.5%, 22.7%] |
| average | +0.00461 [+0.00194, +0.00732] | 0.01442 [0.01204, 0.01703] | 58.9% [53.2%, 64.7%] | 41.1% [35.3%, 46.8%] | 0.0% [0.0%, 0.0%] | 38.2% [32.6%, 44.0%] |
| full_linear | +0.00500 [+0.00242, +0.00764] | 0.01403 [0.01163, 0.01659] | 60.3% [54.4%, 65.9%] | 39.7% [34.1%, 45.6%] | 0.0% [0.0%, 0.0%] | 39.5% [33.8%, 45.3%] |
| oracle | +0.01903 [+0.01718, +0.02101] | 0.00000 [0.00000, 0.00000] | 99.1% [97.8%, 100.0%] | 0.0% [0.0%, 0.0%] | 0.9% [0.0%, 2.2%] | 0.0% [0.0%, 0.0%] |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| full_linear − average | +0.00039 [-0.00037, +0.00118] |
| full_linear − random | +0.00617 [+0.00368, +0.00874] |
| average − random | +0.00578 [+0.00321, +0.00837] |

Across all candidates: unedited IoU 0.463 [0.449, 0.477]; mean absolute width change 0.207 [0.188, 0.226] px; largest IoU change per target 0.02393 [0.02166, 0.02633]; width moved the intended way for 49.8% [49.1%, 50.4%] of candidates. For 20.6% [18.5%, 22.7%] of candidates, width moved the intended way while height or position made IoU fall.

## Widening targets (214 targets, 122 images)

| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | Width right, IoU fell |
|---|---:|---:|---:|---:|---:|---:|
| no_edit | +0.00000 [+0.00000, +0.00000] | 0.01936 [0.01687, 0.02201] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] |
| random | -0.00154 [-0.00243, -0.00078] | 0.02090 [0.01846, 0.02347] | 47.8% [46.0%, 49.3%] | 52.2% [50.7%, 54.0%] | 0.0% [0.0%, 0.0%] | 22.7% [19.9%, 25.6%] |
| average | +0.00357 [+0.00006, +0.00720] | 0.01578 [0.01265, 0.01923] | 52.7% [44.9%, 60.7%] | 47.3% [39.3%, 55.1%] | 0.0% [0.0%, 0.0%] | 45.1% [37.2%, 52.8%] |
| full_linear | +0.00395 [+0.00051, +0.00750] | 0.01540 [0.01224, 0.01887] | 54.8% [47.0%, 62.5%] | 45.2% [37.5%, 53.0%] | 0.0% [0.0%, 0.0%] | 45.2% [37.5%, 53.0%] |
| oracle | +0.01936 [+0.01687, +0.02201] | 0.00000 [0.00000, 0.00000] | 98.6% [96.4%, 99.9%] | 0.0% [0.0%, 0.0%] | 1.4% [0.1%, 3.6%] | 0.0% [0.0%, 0.0%] |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| full_linear − average | +0.00038 [-0.00052, +0.00127] |
| full_linear − random | +0.00550 [+0.00216, +0.00898] |
| average − random | +0.00512 [+0.00166, +0.00866] |

Across all candidates: unedited IoU 0.479 [0.460, 0.498]; mean absolute width change 0.194 [0.168, 0.223] px; largest IoU change per target 0.02555 [0.02243, 0.02886]; width moved the intended way for 50.3% [49.3%, 51.1%] of candidates. For 22.7% [19.9%, 25.6%] of candidates, width moved the intended way while height or position made IoU fall.

## Narrowing targets (302 targets, 131 images)

| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | Width right, IoU fell |
|---|---:|---:|---:|---:|---:|---:|
| no_edit | +0.00000 [+0.00000, +0.00000] | 0.01932 [0.01700, 0.02196] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] |
| random | -0.00063 [-0.00103, -0.00027] | 0.01995 [0.01762, 0.02259] | 48.1% [47.0%, 49.0%] | 51.9% [51.0%, 52.9%] | 0.0% [0.0%, 0.0%] | 17.1% [14.7%, 19.5%] |
| average | +0.00710 [+0.00408, +0.01027] | 0.01222 [0.00945, 0.01527] | 67.8% [61.1%, 74.3%] | 32.2% [25.7%, 38.9%] | 0.0% [0.0%, 0.0%] | 28.6% [22.4%, 35.1%] |
| full_linear | +0.00709 [+0.00421, +0.01017] | 0.01223 [0.00952, 0.01522] | 68.1% [61.5%, 74.4%] | 31.9% [25.6%, 38.5%] | 0.0% [0.0%, 0.0%] | 31.1% [24.8%, 37.6%] |
| oracle | +0.01932 [+0.01700, +0.02196] | 0.00000 [0.00000, 0.00000] | 100.0% [100.0%, 100.0%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] |

| Paired difference in IoU change | Mean [95% interval] |
|---|---:|
| full_linear − average | -0.00001 [-0.00131, +0.00124] |
| full_linear − random | +0.00772 [+0.00482, +0.01078] |
| average − random | +0.00773 [+0.00470, +0.01089] |

Across all candidates: unedited IoU 0.461 [0.444, 0.477]; mean absolute width change 0.203 [0.183, 0.224] px; largest IoU change per target 0.02247 [0.01965, 0.02591]; width moved the intended way for 49.6% [49.1%, 50.1%] of candidates. For 17.1% [14.7%, 19.5%] of candidates, width moved the intended way while height or position made IoU fall.
