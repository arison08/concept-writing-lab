# FCOS feature transfer and GroupNorm

Exploratory replay on 93 development images. Candidate correspondence uses the primary rule. Threshold outcomes and remote logits come from the same annotated interventions.

| Group | Recipient | Intervention | Outcomes changed | Mean remote RMS (logits) | Remote score crossings |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | full_fixed | 0/36 | 0.00000 | 0/471294 |
| neither | orig | full_native | 0/36 | 0.01824 | 17/471294 |
| neither | orig | full_stats_only | 0/36 | 0.01824 | 17/471294 |
| neither | orig | shuffle_fixed | 0/36 | 0.00000 | 0/471294 |
| neither | orig | shuffle_native | 0/36 | 0.00989 | 10/471294 |
| neither | orig | shuffle_stats_only | 0/36 | 0.00989 | 10/471294 |
| neither | resize | full_fixed | 3/36 | 0.00000 | 0/699510 |
| neither | resize | full_native | 3/36 | 0.01537 | 23/699510 |
| neither | resize | full_stats_only | 1/36 | 0.01537 | 23/699510 |
| neither | resize | shuffle_fixed | 7/36 | 0.00000 | 0/699510 |
| neither | resize | shuffle_native | 7/36 | 0.01245 | 20/699510 |
| neither | resize | shuffle_stats_only | 0/36 | 0.01245 | 20/699510 |
| resize_only | orig | full_fixed | 8/19 | 0.00000 | 0/248484 |
| resize_only | orig | full_native | 8/19 | 0.01400 | 2/248484 |
| resize_only | orig | full_stats_only | 0/19 | 0.01400 | 2/248484 |
| resize_only | orig | shuffle_fixed | 1/19 | 0.00000 | 0/248484 |
| resize_only | orig | shuffle_native | 1/19 | 0.00831 | 2/248484 |
| resize_only | orig | shuffle_stats_only | 0/19 | 0.00831 | 2/248484 |
| resize_only | resize | full_fixed | 10/19 | 0.00000 | 0/370774 |
| resize_only | resize | full_native | 10/19 | 0.01083 | 14/370774 |
| resize_only | resize | full_stats_only | 0/19 | 0.01083 | 14/370774 |
| resize_only | resize | shuffle_fixed | 1/19 | 0.00000 | 0/370774 |
| resize_only | resize | shuffle_native | 1/19 | 0.00895 | 8/370774 |
| resize_only | resize | shuffle_stats_only | 0/19 | 0.00895 | 8/370774 |

## Paired image bootstrap

| Group | Recipient | Contrast | Rate difference | 95% interval |
| --- | --- | --- | ---: | ---: |
| neither | orig | full_fixed minus shuffle_fixed | +0.0% | [+0.0%, +0.0%] |
| neither | orig | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| neither | orig | full_native minus shuffle_native | +0.0% | [+0.0%, +0.0%] |
| neither | orig | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |
| neither | resize | full_fixed minus shuffle_fixed | -11.1% | [-24.2%, -2.2%] |
| neither | resize | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| neither | resize | full_native minus shuffle_native | -11.1% | [-24.2%, -2.2%] |
| neither | resize | full_stats_only minus shuffle_stats_only | +2.8% | [+0.0%, +10.5%] |
| resize_only | orig | full_fixed minus shuffle_fixed | +36.8% | [+11.1%, +61.9%] |
| resize_only | orig | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | full_native minus shuffle_native | +36.8% | [+11.1%, +61.9%] |
| resize_only | orig | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | full_fixed minus shuffle_fixed | +47.4% | [+12.0%, +78.6%] |
| resize_only | resize | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | full_native minus shuffle_native | +47.4% | [+12.0%, +78.6%] |
| resize_only | resize | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |

Checks across 199 candidate-level patches. Maximum clean fixed-statistics error 0 logit. Maximum remote shift with statistics fixed 0 logit. Maximum remote difference between full and statistics-only inputs replayed with the same patched moments 0 logit. Remote crossings are raw person scores at 0.50 before filtering. Only selected logits enter postprocessing.
