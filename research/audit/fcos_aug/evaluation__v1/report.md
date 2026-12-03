# FCOS augmentation evaluation (v1)

**Verdict: replicates within budget.**

Evaluate baseline and scale:1.2 on the registered images. Cohort: non-crowd person annotations whose original-image greedy one-to-one match (IoU >= 0.5) has score in [0.3, 0.5). Primary endpoint: fraction of the entire baseline cohort whose same-annotation match in the arm scores >= 0.5. The effect replicates only if, with 95% paired image-bootstrap intervals (5000 resamples, seed 0): (1) the primary lower bound exceeds 0.2; (2) the upper bound of the change in false positives per image at >= 0.5 is at most 0.25; (3) the upper bound of baseline operating-threshold matches lost per image is at most 0.2. With fewer than 40 cohort objects the test is underpowered and gives no verdict. Lost-match rate, retained score change and net operating true positives per image are reported, not tested.

| Arm | Cohort | Recovered ≥ threshold | Lost match | Δ score (retained) | Δ FP / image | Lost ≥ threshold / image | Net TP ≥ threshold / image | Clip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scale:1.2` | 150 | 35.3% [27.4, 42.8] | 6.0% [2.5, 10.1] | +0.058 [+0.041, +0.075] | +0.077 [-0.007, +0.160] | +0.107 [+0.070, +0.147] | +0.100 [+0.027, +0.177] | 0.00% |

- Criteria: recovery True, false-positive budget True, lost-match budget True.
- 300 registered images; cohort in 83 images.
- Baseline misses: {'no_localized_candidate': 55, 'candidate_removed_in_postprocess': 65, 'claimed_by_other_annotation': 1}.
