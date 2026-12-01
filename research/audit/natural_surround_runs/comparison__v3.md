# Natural surround: matched phase-shuffled controls (pixel comparison)

Discovery images only. No detector forward. Selection used pixel statistics only.

Runs: smoke16 `research/audit/natural_surround_runs/pixels__smoke16__v3.json`, subset `research/audit/natural_surround_runs/pixels__subset__v3.json`.

## Acceptance bars (per cell; registered in `CONFIG` before any redesigned control was rendered)

- Unchanged from block89: native RMS >= 0.03; clipped channel values <= 0.5% of the square in every arm; fed annulus RMS within 5% of the unclipped construction in every arm; shuffled / natural fed in-band (24–48 px) power fraction in [0.8, 1.25]; cell pass rate >= 90%.
- Added: shuffled / natural fed annulus RMS in [0.95, 1.05]; phase disruption |in-band amplitude-weighted mean cos Δφ| <= 0.25 and |annulus pixel correlation| <= 0.25, each against the natural perturbation and its 180° rotation.
- Retry budget 16 seeds per cell in a fixed order; the first draw passing every bar is used. `old` is the single block89 draw. `old_retry` is the block89 construction with retries (attempt 0 = the block89 seed). `annulus_matched` is the redesign (5 projections, final fed-RMS scaling).

## Same 16 smoke cells: 2 images, 16 cells

Reproduction of the block89 smoke_v3 natural rows: rendered natural and old-shuffle arms bit-identical True; block89 rule pass count reproduced True (10/16); band ratio max |Δ| 0.0e+00; explicit-seed reimplementation equal True.

Cells whose natural arm alone meets the clipping and RMS bars: 16/16.

| Method | first draw, block89 rule | first draw, all bars | accepted within budget | pass rate | meets 90% | accepted, eligible cells | draws rendered |
|---|---:|---:|---:|---:|---|---:|---:|
| old | 10/16 | 2/16 | 2/16 | 12.5% | no | 2/16 (12.5%) | 16 |
| old_retry | 10/16 | 2/16 | 13/16 | 81.2% | no | 13/16 (81.2%) | 116 |
| annulus_matched | 16/16 | 9/16 | 16/16 | 100.0% | yes | 16/16 (100.0%) | 48 |

Failures counted over every rendered draw (a draw can fail several bars):

- old: {'band_ratio': 6, 'phase_coherence': 10, 'pixel_corr': 5}; cells without an accepted draw: 14; their closest draw failed {'band_ratio+phase_coherence+pixel_corr': 1, 'pixel_corr': 1, 'phase_coherence+pixel_corr': 2, 'band_ratio+pixel_corr': 1, 'band_ratio+phase_coherence': 2, 'phase_coherence': 5, 'band_ratio': 2}
- old_retry: {'band_ratio': 67, 'phase_coherence': 50, 'pixel_corr': 36}; cells without an accepted draw: 3; their closest draw failed {'band_ratio': 2, 'phase_coherence': 1}
- annulus_matched: {'phase_coherence': 30, 'pixel_corr': 15}; cells without an accepted draw: 0

First draw, before any selection — median [10th, 90th percentile] (max):

| Method | band ratio | RMS ratio | coherence | coherence 180° | corr | corr 180° | max clip |
|---|---|---|---|---|---|---|---|
| old | 1.060 [0.766, 1.582] (max 1.809) | 1.000 [0.998, 1.002] (max 1.005) | 0.142 [-0.397, 0.373] (max 0.599) | -0.196 [-0.434, 0.165] (max 0.219) | -0.045 [-0.229, 0.223] (max 0.392) | 0.019 [-0.245, 0.235] (max 0.343) | 0.000 [0.000, 0.000] (max 0.001) |
| old_retry | 1.060 [0.766, 1.582] (max 1.809) | 1.000 [0.998, 1.002] (max 1.005) | 0.142 [-0.397, 0.373] (max 0.599) | -0.196 [-0.434, 0.165] (max 0.219) | -0.045 [-0.229, 0.223] (max 0.392) | 0.019 [-0.245, 0.235] (max 0.343) | 0.000 [0.000, 0.000] (max 0.001) |
| annulus_matched | 1.005 [0.974, 1.036] (max 1.135) | 1.000 [1.000, 1.000] (max 1.000) | 0.138 [-0.211, 0.354] (max 0.453) | 0.002 [-0.155, 0.248] (max 0.381) | 0.020 [-0.234, 0.198] (max 0.233) | 0.016 [-0.158, 0.326] (max 0.466) | 0.000 [0.000, 0.000] (max 0.001) |

Residual mismatch of the accepted draws — median [10th, 90th percentile] (max):

| Method | band ratio | RMS ratio | coherence | corr | log2 power-fraction ratio by octave (median [p10, p90]) |
|---|---|---|---|---|---|
| old | 0.818 [0.807, 0.828] (max 0.831) | 1.001 [1.000, 1.001] (max 1.001) | 0.187 [0.163, 0.211] (max 0.217) | 0.066 [-0.032, 0.164] (max 0.189) | 8-16: -0.00 [-0.11, +0.11]; 16-32: -0.14 [-0.30, +0.02]; 24-48: -0.29 [-0.31, -0.27]; 32-64: +0.11 [-0.15, +0.38]; 64-128: -0.00 [-0.16, +0.16] |
| old_retry | 0.881 [0.831, 1.156] (max 1.232) | 1.000 [0.995, 1.004] (max 1.007) | 0.052 [-0.160, 0.205] (max 0.222) | 0.052 [-0.175, 0.170] (max 0.203) | 8-16: +0.11 [-0.15, +0.34]; 16-32: +0.04 [-0.44, +0.39]; 24-48: -0.18 [-0.27, +0.21]; 32-64: -0.06 [-0.26, +0.40]; 64-128: +0.08 [-0.43, +0.19] |
| annulus_matched | 1.016 [0.975, 1.063] (max 1.135) | 1.000 [1.000, 1.000] (max 1.000) | 0.012 [-0.174, 0.204] (max 0.229) | 0.039 [-0.119, 0.183] (max 0.241) | 8-16: +0.03 [+0.01, +0.10]; 16-32: +0.05 [+0.01, +0.17]; 24-48: +0.02 [-0.04, +0.09]; 32-64: -0.00 [-0.05, +0.08]; 64-128: -0.05 [-0.16, -0.00] |

## Separate discovery subset (registered design): 44 images, 352 cells

Explicit-seed reimplementation of the old shuffle equal to block89's function: True.

Cells whose natural arm alone meets the clipping and RMS bars: 332/352.

| Method | first draw, block89 rule | first draw, all bars | accepted within budget | pass rate | meets 90% | accepted, eligible cells | draws rendered |
|---|---:|---:|---:|---:|---|---:|---:|
| old | 211/352 | 63/352 | 63/352 | 17.9% | no | 63/332 (19.0%) | 352 |
| old_retry | 211/352 | 63/352 | 269/352 | 76.4% | no | 269/332 (81.0%) | 2446 |
| annulus_matched | 326/352 | 105/352 | 297/352 | 84.4% | no | 297/332 (89.5%) | 1993 |

Failures counted over every rendered draw (a draw can fail several bars):

- old: {'band_ratio': 125, 'phase_coherence': 183, 'pixel_corr': 134, 'clipping': 20, 'rms_vs_unclipped': 15, 'rms_match': 17}; cells without an accepted draw: 289; their closest draw failed {'band_ratio+phase_coherence+pixel_corr': 24, 'phase_coherence': 72, 'phase_coherence+pixel_corr': 48, 'pixel_corr': 28, 'band_ratio+phase_coherence': 30, 'band_ratio': 38, 'band_ratio+pixel_corr': 29, 'clipping+rms_vs_unclipped+rms_match': 6, 'clipping+rms_vs_unclipped+rms_match+phase_coherence+pixel_corr': 3, 'clipping+rms_match+phase_coherence': 1, 'clipping': 1, 'clipping+rms_vs_unclipped+band_ratio+rms_match+phase_coherence': 1, 'clipping+rms_vs_unclipped+rms_match+pixel_corr': 1, 'clipping+band_ratio+phase_coherence': 1, 'clipping+rms_vs_unclipped+rms_match+phase_coherence': 2, 'clipping+rms_vs_unclipped+band_ratio+rms_match': 2, 'clipping+phase_coherence+pixel_corr': 1, 'clipping+rms_match': 1}
- old_retry: {'band_ratio': 1141, 'phase_coherence': 1297, 'pixel_corr': 1148, 'clipping': 320, 'rms_vs_unclipped': 240, 'rms_match': 271}; cells without an accepted draw: 83; their closest draw failed {'band_ratio+pixel_corr': 3, 'pixel_corr': 29, 'band_ratio': 17, 'phase_coherence': 13, 'clipping+rms_vs_unclipped+rms_match': 15, 'phase_coherence+pixel_corr': 1, 'clipping+rms_match': 2, 'clipping': 2, 'clipping+pixel_corr': 1}
- annulus_matched: {'band_ratio': 88, 'phase_coherence': 1036, 'pixel_corr': 1133, 'clipping': 320, 'rms_vs_unclipped': 240}; cells without an accepted draw: 55; their closest draw failed {'pixel_corr': 31, 'phase_coherence': 4, 'clipping+rms_vs_unclipped': 15, 'clipping': 5}

First draw, before any selection — median [10th, 90th percentile] (max):

| Method | band ratio | RMS ratio | coherence | coherence 180° | corr | corr 180° | max clip |
|---|---|---|---|---|---|---|---|
| old | 1.049 [0.778, 1.492] (max 3.471) | 1.001 [0.995, 1.010] (max 1.220) | 0.011 [-0.317, 0.325] (max 0.709) | -0.018 [-0.287, 0.344] (max 0.596) | -0.010 [-0.267, 0.270] (max 0.652) | -0.018 [-0.259, 0.291] (max 0.715) | 0.000 [0.000, 0.001] (max 0.019) |
| old_retry | 1.049 [0.778, 1.492] (max 3.471) | 1.001 [0.995, 1.010] (max 1.220) | 0.011 [-0.317, 0.325] (max 0.709) | -0.018 [-0.287, 0.344] (max 0.596) | -0.010 [-0.267, 0.270] (max 0.652) | -0.018 [-0.259, 0.291] (max 0.715) | 0.000 [0.000, 0.001] (max 0.019) |
| annulus_matched | 1.026 [0.978, 1.122] (max 1.428) | 1.000 [1.000, 1.000] (max 1.000) | -0.005 [-0.314, 0.309] (max 0.632) | 0.019 [-0.283, 0.341] (max 0.606) | 0.012 [-0.326, 0.283] (max 0.591) | 0.011 [-0.279, 0.311] (max 0.758) | 0.000 [0.000, 0.001] (max 0.019) |

Residual mismatch of the accepted draws — median [10th, 90th percentile] (max):

| Method | band ratio | RMS ratio | coherence | corr | log2 power-fraction ratio by octave (median [p10, p90]) |
|---|---|---|---|---|---|
| old | 0.980 [0.833, 1.167] (max 1.247) | 1.000 [0.995, 1.006] (max 1.038) | 0.024 [-0.160, 0.197] (max 0.249) | -0.001 [-0.152, 0.124] (max 0.217) | 8-16: +0.09 [-0.18, +0.46]; 16-32: -0.02 [-0.32, +0.26]; 24-48: -0.03 [-0.26, +0.22]; 32-64: -0.02 [-0.39, +0.34]; 64-128: -0.01 [-0.57, +0.35] |
| old_retry | 1.005 [0.847, 1.199] (max 1.248) | 1.000 [0.995, 1.007] (max 1.041) | 0.010 [-0.189, 0.185] (max 0.249) | -0.023 [-0.193, 0.149] (max 0.243) | 8-16: +0.10 [-0.17, +0.45]; 16-32: +0.05 [-0.22, +0.33]; 24-48: +0.01 [-0.24, +0.26]; 32-64: -0.01 [-0.35, +0.26]; 64-128: -0.06 [-0.44, +0.36] |
| annulus_matched | 1.021 [0.980, 1.115] (max 1.238) | 1.000 [1.000, 1.000] (max 1.000) | 0.006 [-0.187, 0.181] (max 0.249) | 0.007 [-0.179, 0.171] (max 0.248) | 8-16: +0.04 [+0.01, +0.12]; 16-32: +0.04 [-0.01, +0.14]; 24-48: +0.03 [-0.03, +0.16]; 32-64: +0.01 [-0.06, +0.13]; 64-128: -0.06 [-0.14, -0.00] |

## Post hoc: same subset, retry budget 64: 44 images, 352 cells

Chosen after reading the registered subset result, on the same images. It shows what a larger pixel-only retry budget buys; it is not a validation of that budget.

Explicit-seed reimplementation of the old shuffle equal to block89's function: True.

Cells whose natural arm alone meets the clipping and RMS bars: 332/352.

| Method | first draw, block89 rule | first draw, all bars | accepted within budget | pass rate | meets 90% | accepted, eligible cells | draws rendered |
|---|---:|---:|---:|---:|---|---:|---:|
| old | 211/352 | 63/352 | 63/352 | 17.9% | no | 63/332 (19.0%) | 352 |
| old_retry | 211/352 | 63/352 | 305/352 | 86.6% | no | 305/332 (91.9%) | 5200 |
| annulus_matched | 326/352 | 105/352 | 317/352 | 90.1% | yes | 317/332 (95.5%) | 4047 |

Failures counted over every rendered draw (a draw can fail several bars):

- old: {'band_ratio': 125, 'phase_coherence': 183, 'pixel_corr': 134, 'clipping': 20, 'rms_vs_unclipped': 15, 'rms_match': 17}; cells without an accepted draw: 289; their closest draw failed {'band_ratio+phase_coherence+pixel_corr': 24, 'phase_coherence': 72, 'phase_coherence+pixel_corr': 48, 'pixel_corr': 28, 'band_ratio+phase_coherence': 30, 'band_ratio': 38, 'band_ratio+pixel_corr': 29, 'clipping+rms_vs_unclipped+rms_match': 6, 'clipping+rms_vs_unclipped+rms_match+phase_coherence+pixel_corr': 3, 'clipping+rms_match+phase_coherence': 1, 'clipping': 1, 'clipping+rms_vs_unclipped+band_ratio+rms_match+phase_coherence': 1, 'clipping+rms_vs_unclipped+rms_match+pixel_corr': 1, 'clipping+band_ratio+phase_coherence': 1, 'clipping+rms_vs_unclipped+rms_match+phase_coherence': 2, 'clipping+rms_vs_unclipped+band_ratio+rms_match': 2, 'clipping+phase_coherence+pixel_corr': 1, 'clipping+rms_match': 1}
- old_retry: {'band_ratio': 2673, 'phase_coherence': 2728, 'pixel_corr': 2634, 'clipping': 1280, 'rms_vs_unclipped': 960, 'rms_match': 1085}; cells without an accepted draw: 47; their closest draw failed {'pixel_corr': 16, 'clipping+rms_vs_unclipped+rms_match': 15, 'phase_coherence': 4, 'clipping+rms_match': 1, 'band_ratio': 7, 'clipping': 3, 'clipping+pixel_corr': 1}
- annulus_matched: {'band_ratio': 261, 'phase_coherence': 2080, 'pixel_corr': 2340, 'clipping': 1280, 'rms_vs_unclipped': 960}; cells without an accepted draw: 35; their closest draw failed {'pixel_corr': 15, 'clipping+rms_vs_unclipped': 15, 'clipping': 5}

First draw, before any selection — median [10th, 90th percentile] (max):

| Method | band ratio | RMS ratio | coherence | coherence 180° | corr | corr 180° | max clip |
|---|---|---|---|---|---|---|---|
| old | 1.049 [0.778, 1.492] (max 3.471) | 1.001 [0.995, 1.010] (max 1.220) | 0.011 [-0.317, 0.325] (max 0.709) | -0.018 [-0.287, 0.344] (max 0.596) | -0.010 [-0.267, 0.270] (max 0.652) | -0.018 [-0.259, 0.291] (max 0.715) | 0.000 [0.000, 0.001] (max 0.019) |
| old_retry | 1.049 [0.778, 1.492] (max 3.471) | 1.001 [0.995, 1.010] (max 1.220) | 0.011 [-0.317, 0.325] (max 0.709) | -0.018 [-0.287, 0.344] (max 0.596) | -0.010 [-0.267, 0.270] (max 0.652) | -0.018 [-0.259, 0.291] (max 0.715) | 0.000 [0.000, 0.001] (max 0.019) |
| annulus_matched | 1.026 [0.978, 1.122] (max 1.428) | 1.000 [1.000, 1.000] (max 1.000) | -0.005 [-0.314, 0.309] (max 0.632) | 0.019 [-0.283, 0.341] (max 0.606) | 0.012 [-0.326, 0.283] (max 0.591) | 0.011 [-0.279, 0.311] (max 0.758) | 0.000 [0.000, 0.001] (max 0.019) |

Residual mismatch of the accepted draws — median [10th, 90th percentile] (max):

| Method | band ratio | RMS ratio | coherence | corr | log2 power-fraction ratio by octave (median [p10, p90]) |
|---|---|---|---|---|---|
| old | 0.980 [0.833, 1.167] (max 1.247) | 1.000 [0.995, 1.006] (max 1.038) | 0.024 [-0.160, 0.197] (max 0.249) | -0.001 [-0.152, 0.124] (max 0.217) | 8-16: +0.09 [-0.18, +0.46]; 16-32: -0.02 [-0.32, +0.26]; 24-48: -0.03 [-0.26, +0.22]; 32-64: -0.02 [-0.39, +0.34]; 64-128: -0.01 [-0.57, +0.35] |
| old_retry | 1.020 [0.858, 1.203] (max 1.248) | 1.000 [0.995, 1.007] (max 1.041) | 0.004 [-0.189, 0.186] (max 0.249) | -0.023 [-0.193, 0.152] (max 0.243) | 8-16: +0.11 [-0.16, +0.49]; 16-32: +0.06 [-0.22, +0.38]; 24-48: +0.03 [-0.22, +0.27]; 32-64: +0.00 [-0.34, +0.28]; 64-128: -0.08 [-0.43, +0.33] |
| annulus_matched | 1.024 [0.982, 1.126] (max 1.242) | 1.000 [1.000, 1.000] (max 1.000) | -0.000 [-0.192, 0.179] (max 0.249) | 0.004 [-0.184, 0.177] (max 0.248) | 8-16: +0.05 [+0.01, +0.14]; 16-32: +0.04 [-0.01, +0.14]; 24-48: +0.03 [-0.03, +0.17]; 32-64: +0.01 [-0.06, +0.15]; 64-128: -0.07 [-0.14, -0.00] |

## Reading

The phase bars are two-sided and referenced to the natural perturbation; the first-draw rows of `old` (fully random Fourier phase) give their null distribution. A shared annulus taper and a few dominant low-frequency components make chance coherence large, so these bars mainly reject draws that happen to resemble the natural texture. Seeds, scales and every failed draw are saved per cell in the JSON runs.
