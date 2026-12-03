# FCOS FPN feature-direction development test

93 image-disjoint tuning images. Alignment: sensitivity. The feature interventions target annotated cases. They measure mediation and do not estimate deployment performance. The entire classification level is recomputed with native GroupNorm; only the selected person logits enter postprocessing. Donor-derived projection magnitudes are also used for the random controls.

| Cohort | Recipient | Intervention | Threshold outcomes changed | 95% interval |
| --- | --- | --- | ---: | ---: |
| neither | orig | direction | 0/27 | 0.0%–0.0% |
| neither | orig | fixed_dose | 0/27 | 0.0%–0.0% |
| neither | orig | full | 0/27 | 0.0%–0.0% |
| neither | orig | logit_oracle | 0/27 | 0.0%–0.0% |
| neither | orig | noop | 0/27 | 0.0%–0.0% |
| neither | orig | random0 | 0/27 | 0.0%–0.0% |
| neither | orig | random1 | 0/27 | 0.0%–0.0% |
| neither | orig | random2 | 0/27 | 0.0%–0.0% |
| neither | orig | random3 | 0/27 | 0.0%–0.0% |
| neither | resize | direction | 3/27 | 0.0%–25.9% |
| neither | resize | fixed_dose | 3/27 | 0.0%–26.7% |
| neither | resize | full | 2/27 | 0.0%–19.1% |
| neither | resize | logit_oracle | 2/27 | 0.0%–21.7% |
| neither | resize | noop | 0/27 | 0.0%–0.0% |
| neither | resize | random0 | 1/27 | 0.0%–11.1% |
| neither | resize | random1 | 0/27 | 0.0%–0.0% |
| neither | resize | random2 | 1/27 | 0.0%–11.1% |
| neither | resize | random3 | 3/27 | 0.0%–25.7% |
| resize_only | orig | direction | 0/13 | 0.0%–0.0% |
| resize_only | orig | fixed_dose | 0/13 | 0.0%–0.0% |
| resize_only | orig | full | 4/13 | 7.1%–63.6% |
| resize_only | orig | logit_oracle | 10/13 | 52.6%–100.0% |
| resize_only | orig | noop | 0/13 | 0.0%–0.0% |
| resize_only | orig | random0 | 0/13 | 0.0%–0.0% |
| resize_only | orig | random1 | 0/13 | 0.0%–0.0% |
| resize_only | orig | random2 | 0/13 | 0.0%–0.0% |
| resize_only | orig | random3 | 0/13 | 0.0%–0.0% |
| resize_only | resize | direction | 0/13 | 0.0%–0.0% |
| resize_only | resize | fixed_dose | 0/13 | 0.0%–0.0% |
| resize_only | resize | full | 5/13 | 8.3%–71.4% |
| resize_only | resize | logit_oracle | 10/13 | 50.0%–100.0% |
| resize_only | resize | noop | 0/13 | 0.0%–0.0% |
| resize_only | resize | random0 | 0/13 | 0.0%–0.0% |
| resize_only | resize | random1 | 0/13 | 0.0%–0.0% |
| resize_only | resize | random2 | 0/13 | 0.0%–0.0% |
| resize_only | resize | random3 | 0/13 | 0.0%–0.0% |

## Shared direction versus mean of four norm-matched random directions

| Cohort | Recipient | Subset | Objects | Paired rate difference | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | all | 27 | +0.0% | [+0.0%, +0.0%] |
| neither | orig | alignment_agrees | 5 | +0.0% | [+0.0%, +0.0%] |
| neither | resize | all | 27 | +6.5% | [-4.5%, +19.8%] |
| neither | resize | alignment_agrees | 5 | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | all | 13 | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | alignment_agrees | 4 | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | all | 13 | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | alignment_agrees | 4 | +0.0% | [+0.0%, +0.0%] |
