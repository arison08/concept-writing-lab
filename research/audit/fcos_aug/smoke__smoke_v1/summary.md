# FCOS augmentation smoke (research/audit/fcos_aug/smoke__smoke_v1)

2 tuning images. Cohort: original-image person match with score in [0.3, 0.5). Floor 0.05. 95% paired image-bootstrap intervals (2000 resamples). Discovery numbers choose the arm; they are not evidence for it.

| Arm | Cohort | Recovered ≥ threshold | Lost match | Δ score (retained) | Δ FP / image | Lost ≥ threshold / image | Net TP ≥ threshold / image | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `brightness:1.2` | 1 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | -0.004 [-0.004, -0.004] | +1.000 [+0.000, +2.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 5.49% |
| `contrast:0.8` | 1 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.033 [+0.033, +0.033] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | 0.00% |
| `scale:1.2` | 1 | 0.0% [0.0, 0.0] | 0.0% [0.0, 0.0] | +0.005 [+0.005, +0.005] | +1.500 [+1.000, +2.000] | +0.500 [+0.000, +1.000] | -0.500 [-1.000, +0.000] | 0.00% |

Baseline misses (no original match at the floor): {'no_localized_candidate': 0, 'candidate_removed_in_postprocess': 2, 'claimed_by_other_annotation': 0}.

