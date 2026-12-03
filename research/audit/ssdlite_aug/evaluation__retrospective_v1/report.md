# SSDLite 320 vs 384 px retrospective comparison (retrospective_v1)

**All three locked criteria passed.** The 300 images are disjoint from resize tuning and all have prior SSDLite records from the ROME cohort. [Registration audit](../registration_audit__retrospective_v1.md)

Evaluate SSDLite at 320 px (baseline) and 384 px on the registered images with score floor 0.05. Cohort: non-crowd person annotations whose 320 px greedy one-to-one match (IoU >= 0.5) scores in [0.3, 0.5). Primary endpoint: fraction of the entire cohort whose same-annotation 384 px match scores >= 0.5. Confirmed only if, with 95% paired image-bootstrap intervals (5000 resamples, seed 0): (1) the primary lower bound exceeds 0.2; (2) the upper bound of added false positives per image at >= 0.5 is at most 0.25; (3) the upper bound of 320 px confident matches lost per image is at most 0.2. Fewer than 40 cohort objects gives no verdict. Net confident true positives, lost-match rate and the miss census are reported, not tested.

| Arm | Cohort | Recovered ≥ threshold | Lost match | Δ score (retained) | Δ FP / image | Lost ≥ threshold / image | Net TP ≥ threshold / image | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale:1.2` | 69 | 46.4% [33.3, 58.1] | 8.7% [2.9, 15.7] | +0.124 [+0.059, +0.184] | +0.150 [+0.093, +0.207] | +0.127 [+0.087, +0.170] | +0.093 [+0.027, +0.167] | 0.00% |

- Criteria: {'recovery_lower_bound_above_min': True, 'fp_upper_bound_within_budget': True, 'lost_upper_bound_within_budget': True}.
- 300 registered images.
- Baseline misses: {'no_localized_candidate': 365, 'candidate_removed_in_postprocess': 71, 'claimed_by_other_annotation': 7}.
