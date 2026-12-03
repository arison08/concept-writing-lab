# FCOS feature transfer and GroupNorm

Exploratory replay on 5 development images. Candidate correspondence uses the primary rule. Threshold outcomes and remote logits come from the same annotated interventions.

| Group | Recipient | Intervention | Outcomes changed | Mean remote RMS (logits) | Remote score crossings |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | full_fixed | 2/2 | 0.00000 | 0/22558 |
| resize_only | orig | full_native | 2/2 | 0.01396 | 0/22558 |
| resize_only | orig | full_stats_only | 0/2 | 0.01396 | 0/22558 |
| resize_only | orig | shuffle_fixed | 0/2 | 0.00000 | 0/22558 |
| resize_only | orig | shuffle_native | 0/2 | 0.01620 | 0/22558 |
| resize_only | orig | shuffle_stats_only | 0/2 | 0.01620 | 0/22558 |
| resize_only | resize | full_fixed | 2/2 | 0.00000 | 0/36626 |
| resize_only | resize | full_native | 2/2 | 0.02408 | 3/36626 |
| resize_only | resize | full_stats_only | 0/2 | 0.02408 | 3/36626 |
| resize_only | resize | shuffle_fixed | 0/2 | 0.00000 | 0/36626 |
| resize_only | resize | shuffle_native | 0/2 | 0.01408 | 2/36626 |
| resize_only | resize | shuffle_stats_only | 0/2 | 0.01408 | 2/36626 |

## Paired image bootstrap

| Group | Recipient | Contrast | Rate difference | 95% interval |
| --- | --- | --- | ---: | ---: |
| resize_only | orig | full_fixed minus shuffle_fixed | +100.0% | [+100.0%, +100.0%] |
| resize_only | orig | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | full_native minus shuffle_native | +100.0% | [+100.0%, +100.0%] |
| resize_only | orig | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | full_fixed minus shuffle_fixed | +100.0% | [+100.0%, +100.0%] |
| resize_only | resize | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | full_native minus shuffle_native | +100.0% | [+100.0%, +100.0%] |
| resize_only | resize | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |

Checks across 8 candidate-level patches. Maximum clean fixed-statistics error 0 logit. Maximum remote shift with statistics fixed 0 logit. Maximum remote difference between full and statistics-only inputs replayed with the same patched moments 0 logit. Remote crossings are raw person scores at 0.50 before filtering. Only selected logits enter postprocessing.
