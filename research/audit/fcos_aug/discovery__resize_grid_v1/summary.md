# FCOS augmentation discovery (research/audit/fcos_aug/discovery__resize_grid_v1)

277 tuning images. Cohort: original-image person match with score in [0.3, 0.5). Floor 0.05. 95% paired image-bootstrap intervals (2000 resamples). Discovery numbers choose the arm; they are not evidence for it.

| Arm | Cohort | Recovered ≥ threshold | Lost match | Δ score (retained) | Δ FP / image | Lost ≥ threshold / image | Net TP ≥ threshold / image | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale:1.1` | 150 | 28.0% [20.9, 35.5] | 4.0% [0.8, 8.3] | +0.034 [+0.022, +0.046] | +0.126 [+0.032, +0.217] | +0.144 [+0.101, +0.191] | +0.029 [-0.029, +0.090] | 0.00% |
| `scale:1.15` | 150 | 34.7% [26.7, 43.4] | 4.7% [1.6, 8.2] | +0.041 [+0.028, +0.054] | +0.155 [+0.072, +0.242] | +0.123 [+0.079, +0.170] | +0.105 [+0.029, +0.181] | 0.00% |
| `scale:1.2` | 150 | 36.7% [28.8, 45.0] | 5.3% [2.1, 9.2] | +0.060 [+0.045, +0.073] | +0.152 [+0.065, +0.235] | +0.152 [+0.105, +0.199] | +0.083 [+0.004, +0.166] | 0.00% |
| `scale:1.25` | 150 | 38.0% [29.5, 47.1] | 3.3% [0.6, 7.4] | +0.067 [+0.051, +0.084] | +0.285 [+0.170, +0.404] | +0.159 [+0.105, +0.213] | +0.090 [+0.018, +0.170] | 0.00% |
| `scale:1.3` | 150 | 45.3% [35.8, 54.4] | 5.3% [1.6, 9.6] | +0.073 [+0.058, +0.088] | +0.235 [+0.112, +0.357] | +0.094 [+0.054, +0.137] | +0.184 [+0.101, +0.274] | 0.00% |

Baseline misses (no original match at the floor): {'no_localized_candidate': 39, 'candidate_removed_in_postprocess': 63, 'claimed_by_other_annotation': 1}.

