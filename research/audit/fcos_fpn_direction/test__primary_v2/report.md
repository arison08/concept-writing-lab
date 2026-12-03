# FCOS FPN feature-direction development test

93 image-disjoint tuning images. Alignment: primary. The feature interventions target annotated cases. They measure mediation and do not estimate deployment performance. The entire classification level is recomputed with native GroupNorm; only the selected person logits enter postprocessing. Donor-derived projection magnitudes are also used for the random controls.

| Cohort | Recipient | Intervention | Threshold outcomes changed | 95% interval |
| --- | --- | --- | ---: | ---: |
| neither | orig | direction | 0/36 | 0.0%–0.0% |
| neither | orig | fixed_dose | 0/36 | 0.0%–0.0% |
| neither | orig | full | 0/36 | 0.0%–0.0% |
| neither | orig | logit_oracle | 0/36 | 0.0%–0.0% |
| neither | orig | noop | 0/36 | 0.0%–0.0% |
| neither | orig | random0 | 0/36 | 0.0%–0.0% |
| neither | orig | random1 | 0/36 | 0.0%–0.0% |
| neither | orig | random2 | 0/36 | 0.0%–0.0% |
| neither | orig | random3 | 0/36 | 0.0%–0.0% |
| neither | orig | rank4 | 0/36 | 0.0%–0.0% |
| neither | orig | residual | 0/36 | 0.0%–0.0% |
| neither | orig | spatial_shuffle | 0/36 | 0.0%–0.0% |
| neither | resize | direction | 4/36 | 2.3%–25.0% |
| neither | resize | fixed_dose | 4/36 | 2.2%–25.9% |
| neither | resize | full | 3/36 | 0.0%–20.6% |
| neither | resize | logit_oracle | 2/36 | 0.0%–16.7% |
| neither | resize | noop | 0/36 | 0.0%–0.0% |
| neither | resize | random0 | 1/36 | 0.0%–8.3% |
| neither | resize | random1 | 0/36 | 0.0%–0.0% |
| neither | resize | random2 | 1/36 | 0.0%–8.3% |
| neither | resize | random3 | 3/36 | 0.0%–19.4% |
| neither | resize | rank4 | 3/36 | 0.0%–20.6% |
| neither | resize | residual | 1/36 | 0.0%–10.7% |
| neither | resize | spatial_shuffle | 7/36 | 7.5%–37.0% |
| resize_only | orig | direction | 0/19 | 0.0%–0.0% |
| resize_only | orig | fixed_dose | 0/19 | 0.0%–0.0% |
| resize_only | orig | full | 8/19 | 16.7%–66.7% |
| resize_only | orig | logit_oracle | 15/19 | 62.5%–94.1% |
| resize_only | orig | noop | 0/19 | 0.0%–0.0% |
| resize_only | orig | random0 | 0/19 | 0.0%–0.0% |
| resize_only | orig | random1 | 0/19 | 0.0%–0.0% |
| resize_only | orig | random2 | 0/19 | 0.0%–0.0% |
| resize_only | orig | random3 | 0/19 | 0.0%–0.0% |
| resize_only | orig | rank4 | 4/19 | 5.9%–33.3% |
| resize_only | orig | residual | 8/19 | 16.7%–66.7% |
| resize_only | orig | spatial_shuffle | 1/19 | 0.0%–20.0% |
| resize_only | resize | direction | 0/19 | 0.0%–0.0% |
| resize_only | resize | fixed_dose | 0/19 | 0.0%–0.0% |
| resize_only | resize | full | 10/19 | 22.7%–80.0% |
| resize_only | resize | logit_oracle | 16/19 | 61.9%–100.0% |
| resize_only | resize | noop | 0/19 | 0.0%–0.0% |
| resize_only | resize | random0 | 0/19 | 0.0%–0.0% |
| resize_only | resize | random1 | 0/19 | 0.0%–0.0% |
| resize_only | resize | random2 | 0/19 | 0.0%–0.0% |
| resize_only | resize | random3 | 0/19 | 0.0%–0.0% |
| resize_only | resize | rank4 | 3/19 | 0.0%–35.0% |
| resize_only | resize | residual | 10/19 | 29.4%–75.0% |
| resize_only | resize | spatial_shuffle | 1/19 | 0.0%–18.8% |

## Shared direction versus mean of four norm-matched random directions

| Cohort | Recipient | Subset | Objects | Paired rate difference | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | all | 36 | +0.0% | [+0.0%, +0.0%] |
| neither | orig | alignment_agrees | 6 | +0.0% | [+0.0%, +0.0%] |
| neither | resize | all | 36 | +7.6% | [-2.0%, +21.4%] |
| neither | resize | alignment_agrees | 6 | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | all | 19 | +0.0% | [+0.0%, +0.0%] |
| resize_only | orig | alignment_agrees | 4 | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | all | 19 | +0.0% | [+0.0%, +0.0%] |
| resize_only | resize | alignment_agrees | 4 | +0.0% | [+0.0%, +0.0%] |
