# Fresh-test discovery smoke: discovery_smoke

Discovery replay through the fresh-test code path. 46 discovery images; no fresh image read.
Result: **PASS**.

- records vs boundary pilot: {'pre_max_abs': 0.0, 'active_flips': 0, 'd_mismatch': 0, 'fg_mismatch': 0, 'cells': 18400}
- rows vs frozen fit: {'images_with_row_count_mismatch': 0, 'measured_max_abs': 1.1444091796875e-05, 'raw_shortlist_max_abs': 0.0, 'direction_or_offset_mismatch': 0}
- scorer MAE vs saved fit rows: max abs difference 1.01e-07
- frozen constants replayed from discovery: max abs difference 1.91e-06

These are discovery scores, on the pairs used to fit the constants. They check the code, not generalization.

## Primary endpoint

Active-recipient width (`into_active:dw`): paired image-weighted MAE, corrected minus direction-only = **-0.202 [-0.231, -0.177]** (95% image bootstrap, 5000 resamples, seed 20261130).
1762 pairs from 46 images. Corrected lower in 46 images, higher in 0.
Pre-registered reading: **corrected shortlist better than direction-only (interval below zero)**.

## All conditions

MAE: mean absolute error in encoded offset units, averaged within image, then across images.

| condition | pairs | images | raw MAE | corrected MAE | direction-only MAE | corrected − direction-only | corrected − raw | raw − direction-only |
|---|---:|---:|---:|---:|---:|---|---|---|
| into_inactive:dw | 1762 | 46 | 0.971 | 0.836 | 1.196 | -0.360 [-0.408, -0.316] | -0.135 [-0.184, -0.089] | -0.225 [-0.289, -0.156] |
| into_inactive:dh | 1762 | 46 | 1.080 | 0.954 | 1.497 | -0.543 [-0.615, -0.478] | -0.126 [-0.181, -0.076] | -0.417 [-0.492, -0.341] |
| into_active:dw (primary) | 1762 | 46 | 1.075 | 0.763 | 0.965 | -0.202 [-0.231, -0.177] | -0.312 [-0.378, -0.248] | +0.110 [+0.048, +0.175] |
| into_active:dh | 1762 | 46 | 1.130 | 0.844 | 1.228 | -0.384 [-0.431, -0.343] | -0.285 [-0.346, -0.228] | -0.099 [-0.169, -0.023] |

## Sign agreement (|x| < 0.05 counts as zero)

| condition | raw | corrected | direction-only |
|---|---:|---:|---:|
| into_inactive:dw | 0.82 | 0.76 | 0.72 |
| into_inactive:dh | 0.85 | 0.78 | 0.71 |
| into_active:dw | 0.80 | 0.85 | 0.85 |
| into_active:dh | 0.93 | 0.85 | 0.85 |

## Residual (measured − raw shortlist) versus the frozen correction

| condition | fitted constant | image-weighted median | image-weighted mean | p5 | p25 | p50 | p75 | p95 | share above constant |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| into_inactive:dw | -0.517 | -0.517 | -0.595 [-0.722, -0.476] | -2.820 | -1.373 | -0.560 | +0.072 | +1.307 | 0.48 |
| into_inactive:dh | -0.540 | -0.540 | -0.656 [-0.796, -0.523] | -3.234 | -1.474 | -0.589 | +0.092 | +1.487 | 0.48 |
| into_active:dw | +0.863 | +0.863 | +0.937 [+0.840, +1.045] | -0.626 | +0.230 | +0.887 | +1.568 | +2.942 | 0.51 |
| into_active:dh | +0.844 | +0.844 | +0.963 [+0.863, +1.070] | -0.735 | +0.193 | +0.889 | +1.621 | +3.198 | 0.51 |

Measured change versus the frozen direction-only constant:

| condition | direction-only constant | image-weighted median of measured | p5 | p50 | p95 |
|---|---:|---:|---:|---:|---:|
| into_inactive:dw | -0.794 | -0.794 | -4.000 | -0.861 | +1.853 |
| into_inactive:dh | -0.840 | -0.840 | -4.935 | -0.983 | +2.207 |
| into_active:dw | +1.062 | +1.062 | -0.700 | +1.100 | +3.787 |
| into_active:dh | +1.337 | +1.337 | -0.980 | +1.382 | +4.786 |

## Pairs where the corrected prediction loses most to direction-only (into_active:dw)

| image | recipient | donor | measured | raw | corrected | direction-only | omitted channels | extra abs error |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 60449 | (9, 15) | (10, 16) | +1.032 | +1.054 | +1.917 | +1.062 | -0.022 | +0.854 |
| 60449 | (8, 15) | (9, 16) | +1.131 | +1.028 | +1.891 | +1.062 | +0.103 | +0.692 |
| 459634 | (9, 2) | (12, 1) | +1.297 | -0.414 | +0.449 | +1.062 | +1.711 | +0.613 |
| 426795 | (8, 14) | (6, 14) | +0.521 | +0.807 | +1.671 | +1.062 | -0.287 | +0.608 |
| 426795 | (5, 2) | (6, 1) | +0.722 | +0.721 | +1.585 | +1.062 | +0.001 | +0.522 |
| 42102 | (7, 19) | (4, 18) | +1.149 | +0.893 | +1.756 | +1.062 | +0.256 | +0.521 |
| 168619 | (6, 15) | (8, 16) | +1.741 | -0.310 | +0.553 | +1.062 | +2.051 | +0.509 |
| 168619 | (11, 15) | (15, 14) | +0.637 | +0.706 | +1.569 | +1.062 | -0.069 | +0.506 |

## Checks

- full_672_sum_vs_measured_head: max abs 6.39e-06
- explicit_vs_real_head_change: max abs 1.14e-05
- baseline_head_explicit_vs_real: max abs 9.54e-06
- features0_explicit_vs_real: max abs 6.20e-06
- features0_last_layer_vs_full_block: max abs 0.00e+00
- identity_swap: max abs 0.00e+00
- gate_vs_record_pre: max abs 3.46e-06

## Counts

- unmatched_active: 2105
- active_far_cells: 3867
- inactive_far_cells: 5075
- discovery_images: 46
- images_with_pairs: 46
- pairs: 1762

Constants, shortlist and swap come from the frozen discovery fit. Nothing was refitted on these images. The fitted constant is a prediction aid; it does not identify a pathway.
