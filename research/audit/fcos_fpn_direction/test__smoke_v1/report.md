# FCOS FPN feature-direction development test

5 image-disjoint tuning images. Alignment: primary. The feature interventions target annotated cases. They measure mediation and do not estimate deployment performance. The entire classification level is recomputed with native GroupNorm; only the selected person logits enter postprocessing. Donor-derived projection magnitudes are also used for the random controls.

| Cohort | Recipient | Intervention | Threshold outcomes changed | 95% interval |
| --- | --- | --- | ---: | ---: |
| resize_only | orig | direction | 0/2 | 0.0%–0.0% |
| resize_only | orig | fixed_dose | 0/2 | 0.0%–0.0% |
| resize_only | orig | full | 2/2 | 100.0%–100.0% |
| resize_only | orig | logit_oracle | 1/2 | 50.0%–50.0% |
| resize_only | orig | noop | 0/2 | 0.0%–0.0% |
| resize_only | orig | random0 | 0/2 | 0.0%–0.0% |
| resize_only | orig | random1 | 0/2 | 0.0%–0.0% |
| resize_only | orig | random2 | 0/2 | 0.0%–0.0% |
| resize_only | orig | random3 | 0/2 | 0.0%–0.0% |
| resize_only | resize | direction | 0/2 | 0.0%–0.0% |
| resize_only | resize | fixed_dose | 0/2 | 0.0%–0.0% |
| resize_only | resize | full | 2/2 | 100.0%–100.0% |
| resize_only | resize | logit_oracle | 2/2 | 100.0%–100.0% |
| resize_only | resize | noop | 0/2 | 0.0%–0.0% |
| resize_only | resize | random0 | 0/2 | 0.0%–0.0% |
| resize_only | resize | random1 | 0/2 | 0.0%–0.0% |
| resize_only | resize | random2 | 0/2 | 0.0%–0.0% |
| resize_only | resize | random3 | 0/2 | 0.0%–0.0% |

## Shared direction versus mean of four norm-matched random directions

| Cohort | Recipient | Subset | Objects | Paired rate difference | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | all | 2 | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | all | 2 | +0.0% | [+0.0%, +0.0%] |
