# FCOS feature transfer and GroupNorm

Exploratory replay on 93 development images. Candidate correspondence uses the sensitivity rule. Threshold outcomes and remote logits come from the same annotated interventions.

| Group | Recipient | Intervention | Outcomes changed | Mean remote RMS (logits) | Remote score crossings |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | full_fixed | 0/27 | 0.00000 | 0/344639 |
| neither | orig | full_native | 0/27 | 0.02085 | 13/344639 |
| neither | orig | full_stats_only | 0/27 | 0.02085 | 13/344639 |
| neither | orig | shuffle_fixed | 0/27 | 0.00000 | 0/344639 |
| neither | orig | shuffle_native | 0/27 | 0.01120 | 7/344639 |
| neither | orig | shuffle_stats_only | 0/27 | 0.01120 | 7/344639 |
| neither | resize | full_fixed | 2/27 | 0.00000 | 0/510044 |
| neither | resize | full_native | 2/27 | 0.01805 | 20/510044 |
| neither | resize | full_stats_only | 1/27 | 0.01805 | 20/510044 |
| neither | resize | shuffle_fixed | 5/27 | 0.00000 | 0/510044 |
| neither | resize | shuffle_native | 5/27 | 0.01473 | 16/510044 |
| neither | resize | shuffle_stats_only | 0/27 | 0.01473 | 16/510044 |
| resize_only | orig | full_fixed | 4/13 | 0.00000 | 0/159149 |
| resize_only | orig | full_native | 4/13 | 0.01713 | 2/159149 |
| resize_only | orig | full_stats_only | 0/13 | 0.01713 | 2/159149 |
| resize_only | orig | shuffle_fixed | 0/13 | 0.00000 | 0/159149 |
| resize_only | orig | shuffle_native | 0/13 | 0.01015 | 2/159149 |
| resize_only | orig | shuffle_stats_only | 0/13 | 0.01015 | 2/159149 |
| resize_only | resize | full_fixed | 5/13 | 0.00000 | 0/235084 |
| resize_only | resize | full_native | 5/13 | 0.01062 | 11/235084 |
| resize_only | resize | full_stats_only | 0/13 | 0.01062 | 11/235084 |
| resize_only | resize | shuffle_fixed | 1/13 | 0.00000 | 0/235084 |
| resize_only | resize | shuffle_native | 1/13 | 0.00968 | 7/235084 |
| resize_only | resize | shuffle_stats_only | 0/13 | 0.00968 | 7/235084 |

## Paired image bootstrap

| Group | Recipient | Contrast | Rate difference | 95% interval |
| --- | --- | --- | ---: | ---: |
| neither | orig | full_fixed minus shuffle_fixed | +0.0% | [+0.0%, +0.0%] |
| neither | orig | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| neither | orig | full_native minus shuffle_native | +0.0% | [+0.0%, +0.0%] |
| neither | orig | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |
| neither | resize | full_fixed minus shuffle_fixed | -11.1% | [-25.0%, +0.0%] |
| neither | resize | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| neither | resize | full_native minus shuffle_native | -11.1% | [-25.0%, +0.0%] |
| neither | resize | full_stats_only minus shuffle_stats_only | +3.7% | [+0.0%, +14.3%] |
| resize_only | orig | full_fixed minus shuffle_fixed | +30.8% | [+7.1%, +63.6%] |
| resize_only | orig | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | full_native minus shuffle_native | +30.8% | [+7.1%, +63.6%] |
| resize_only | orig | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | full_fixed minus shuffle_fixed | +30.8% | [-9.1%, +69.2%] |
| resize_only | resize | full_native minus full_fixed | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | full_native minus shuffle_native | +30.8% | [-9.1%, +69.2%] |
| resize_only | resize | full_stats_only minus shuffle_stats_only | +0.0% | [+0.0%, +0.0%] |

Checks across 145 candidate-level patches. Maximum clean fixed-statistics error 0 logit. Maximum remote shift with statistics fixed 0 logit. Maximum remote difference between full and statistics-only inputs replayed with the same patched moments 0 logit. Remote crossings are raw person scores at 0.50 before filtering. Only selected logits enter postprocessing.
