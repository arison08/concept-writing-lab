# Fresh-image test of the corrected shortlist: v1

COCO val2017 ids[3000:3200], registered in `research/audit/shortlist_fresh_manifest_v1.json` before scoring. Frozen fit: `research/audit/shortlist_validation_residual_fit_v1.json` (46 discovery images). Nothing refitted.
Predictions: raw shortlist = exact 229+173+43 contribution; corrected = raw + frozen residual constant; direction-only = frozen discovery median.

## Primary endpoint

Active-recipient width (`into_active:dw`): paired image-weighted MAE, corrected minus direction-only = **-0.210 [-0.224, -0.198]** (95% image bootstrap, 5000 resamples, seed 20261130).
7669 pairs from 193 images. Corrected lower in 193 images, higher in 0.
Pre-registered reading: **corrected shortlist better than direction-only (interval below zero)**.

## All conditions

MAE: mean absolute error in encoded offset units, averaged within image, then across images.

| condition | pairs | images | raw MAE | corrected MAE | direction-only MAE | corrected − direction-only | corrected − raw | raw − direction-only |
|---|---:|---:|---:|---:|---:|---|---|---|
| into_inactive:dw | 7669 | 193 | 1.008 | 0.906 | 1.270 | -0.365 [-0.384, -0.345] | -0.102 [-0.124, -0.080] | -0.262 [-0.293, -0.232] |
| into_inactive:dh | 7669 | 193 | 1.117 | 1.023 | 1.565 | -0.542 [-0.572, -0.513] | -0.093 [-0.116, -0.070] | -0.448 [-0.481, -0.415] |
| into_active:dw (primary) | 7669 | 193 | 1.105 | 0.790 | 1.001 | -0.210 [-0.224, -0.198] | -0.315 [-0.343, -0.284] | +0.104 [+0.071, +0.135] |
| into_active:dh | 7669 | 193 | 1.160 | 0.863 | 1.246 | -0.383 [-0.404, -0.362] | -0.297 [-0.328, -0.264] | -0.086 [-0.129, -0.046] |

## Sign agreement (|x| < 0.05 counts as zero)

| condition | raw | corrected | direction-only |
|---|---:|---:|---:|
| into_inactive:dw | 0.83 | 0.76 | 0.70 |
| into_inactive:dh | 0.84 | 0.79 | 0.69 |
| into_active:dw | 0.80 | 0.84 | 0.84 |
| into_active:dh | 0.92 | 0.84 | 0.84 |

## Residual (measured − raw shortlist) versus the frozen correction

| condition | fitted constant | image-weighted median | image-weighted mean | p5 | p25 | p50 | p75 | p95 | share above constant |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| into_inactive:dw | -0.517 | -0.491 | -0.587 [-0.646, -0.525] | -2.774 | -1.341 | -0.521 | +0.156 | +1.461 | 0.50 |
| into_inactive:dh | -0.540 | -0.469 | -0.653 [-0.723, -0.582] | -3.164 | -1.505 | -0.526 | +0.186 | +1.586 | 0.50 |
| into_active:dw | +0.863 | +0.855 | +0.960 [+0.911, +1.007] | -0.610 | +0.221 | +0.856 | +1.595 | +2.976 | 0.50 |
| into_active:dh | +0.844 | +0.867 | +0.991 [+0.936, +1.044] | -0.670 | +0.190 | +0.850 | +1.643 | +3.236 | 0.50 |

Measured change versus the frozen direction-only constant:

| condition | direction-only constant | image-weighted median of measured | p5 | p50 | p95 |
|---|---:|---:|---:|---:|---:|
| into_inactive:dw | -0.794 | -0.695 | -3.796 | -0.759 | +2.060 |
| into_inactive:dh | -0.840 | -0.732 | -4.731 | -0.826 | +2.421 |
| into_active:dw | +1.062 | +1.047 | -0.672 | +1.038 | +3.867 |
| into_active:dh | +1.337 | +1.289 | -0.903 | +1.268 | +4.753 |

## Pairs where the corrected prediction loses most to direction-only (into_active:dw)

| image | recipient | donor | measured | raw | corrected | direction-only | omitted channels | extra abs error |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 163117 | (2, 14) | (3, 17) | +2.340 | -1.135 | -0.272 | +1.062 | +3.475 | +1.334 |
| 130386 | (14, 11) | (15, 15) | +2.708 | -0.822 | +0.041 | +1.062 | +3.530 | +1.021 |
| 163117 | (2, 13) | (3, 16) | +2.902 | -0.794 | +0.069 | +1.062 | +3.696 | +0.993 |
| 130386 | (14, 10) | (15, 13) | +1.740 | -0.688 | +0.175 | +1.062 | +2.428 | +0.887 |
| 257624 | (12, 0) | (14, 1) | +1.213 | +1.358 | +2.221 | +1.062 | -0.145 | +0.858 |
| 161128 | (13, 19) | (13, 18) | +1.044 | +0.959 | +1.823 | +1.062 | +0.084 | +0.760 |
| 491216 | (6, 15) | (7, 16) | +0.468 | +0.948 | +1.811 | +1.062 | -0.479 | +0.749 |
| 535608 | (7, 19) | (7, 18) | +1.074 | +0.971 | +1.834 | +1.062 | +0.103 | +0.749 |

## Checks

- full_672_sum_vs_measured_head: max abs 8.09e-06
- explicit_vs_real_head_change: max abs 1.05e-05
- baseline_head_explicit_vs_real: max abs 8.58e-06
- features0_explicit_vs_real: max abs 6.68e-06
- features0_last_layer_vs_full_block: max abs 0.00e+00
- identity_swap: max abs 0.00e+00
- gate_vs_record_pre: max abs 3.70e-06

## Counts

- slice_images: 200
- images_with_usable_masks: 200
- images_with_far_background_cells: 195
- images_with_matched_pairs: 193
- matched_pairs: 7669
- rows (pairs x 2 directions x 2 offsets): 30676
- unmatched_active: 7556
- active_far_cells: 15225
- inactive_far_cells: 22384

Constants, shortlist and swap come from the frozen discovery fit. Nothing was refitted on these images. The fitted constant is a prediction aid; it does not identify a pathway.
