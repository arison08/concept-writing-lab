# FCOS scale × translation: locked retrospective follow-up on previously scored images

**Locked retrospective follow-up on previously scored images.** These 300 images already have FCOS results (`research/audit/fcos_mechanism/evaluation__v1`). Lock `research/audit/fcos_scale_shift_eval/lock__v1.json` (sha256 `e00f9e978537…`). Rendering, eligibility, matching and scoring are the development runner's functions, unchanged.

## Primary endpoint

Primary: 1.20x − 1.00x recovery at score >= 0.50 and IoU >= 0.50, averaged within person over the eight nonzero offsets (one resampling per arm), then over eligible people; unmatched targets count as failures; paired 95% percentile image bootstrap.

- Resize-only eligible people: 38 on 27 images. Effect: **+31.2 [+21.7, +40.2]** percentage points.

## Eligibility and sample sizes

| Cohort | Source people | Eligible | Excluded people by reason |
| --- | ---: | ---: | --- |
| resize_only | 39 | 38 | {"already_cropped_in_zoom_v1": 1, "fixed_cell_support": 1, "mapped_neighborhood_support": 1, "target_crop": 1} |
| neither | 92 | 68 | {"already_cropped_in_zoom_v1": 21, "fixed_cell_support": 10, "mapped_neighborhood_support": 21, "target_crop": 21} |

Reasons are counted per person, and a person can have several; eligibility was fixed from the baseline run before any new arm.

## Recovery and logits, 1.20x − 1.00x

| Cohort | People | Images | Measure | Eight nonzero offsets | Nine offsets | Mean at 1.20x | Mean at 1.00x |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| resize_only | 38 | 27 | success | +31.2 [+21.7, +40.2] | +34.2 [+25.7, +42.2] | +57.6 [+47.9, +66.3] | +23.4 [+14.9, +32.2] |
| resize_only | 38 | 27 | fixed | +0.090 [+0.004, +0.176] | +0.101 [+0.012, +0.189] | -1.695 [-1.910, -1.509] | -1.796 [-1.985, -1.629] |
| resize_only | 38 | 27 | mapped | +0.022 [-0.121, +0.152] | +0.031 [-0.110, +0.160] | -1.501 [-1.823, -1.220] | -1.532 [-1.746, -1.348] |
| resize_only | 38 | 27 | nbhd | +0.156 [+0.060, +0.245] | +0.167 [+0.074, +0.254] | -0.179 [-0.384, +0.046] | -0.346 [-0.536, -0.151] |
| neither | 68 | 48 | success | +6.2 [+1.2, +12.0] | +7.4 [+2.1, +13.3] | +10.8 [+4.6, +18.1] | +3.4 [+1.3, +6.1] |
| neither | 68 | 48 | fixed | +0.013 [-0.091, +0.106] | +0.011 [-0.091, +0.103] | -2.074 [-2.280, -1.896] | -2.085 [-2.245, -1.942] |
| neither | 68 | 48 | mapped | -0.066 [-0.191, +0.046] | -0.067 [-0.190, +0.044] | -1.945 [-2.206, -1.716] | -1.878 [-2.058, -1.720] |
| neither | 68 | 48 | nbhd | +0.001 [-0.139, +0.117] | -0.002 [-0.141, +0.113] | -0.889 [-1.058, -0.726] | -0.887 [-1.045, -0.726] |

Recovery in percentage points. `fixed` = person logits at the original candidate cells; `mapped` = their transformed cells; `nbhd` = maximum over 3×3 neighborhoods of mapped cells. The nine-offset column includes the zero-shift pair, whose 1.00x arm is unresampled.

Per offset (dx, dy), 1.20x − 1.00x with 95% intervals:

| Cohort | Measure | -8,-8 | +0,-8 | +8,-8 | -8,+0 | +0,+0 | +8,+0 | -8,+8 | +0,+8 | +8,+8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | success | +28.9 [+10.3, +45.5] | +44.7 [+27.8, +61.8] | +34.2 [+14.9, +50.0] | +28.9 [+13.3, +43.9] | +57.9 [+44.4, +72.4] | +23.7 [+6.1, +40.5] | +31.6 [+12.1, +47.5] | +36.8 [+20.6, +52.9] | +21.1 [+5.0, +36.0] |
| resize_only | fixed | +0.092 [-0.028, +0.214] | +0.125 [+0.004, +0.238] | +0.096 [-0.027, +0.213] | +0.080 [-0.068, +0.217] | +0.191 [+0.050, +0.329] | +0.114 [-0.020, +0.238] | +0.059 [-0.029, +0.145] | +0.109 [+0.003, +0.208] | +0.044 [-0.041, +0.127] |
| resize_only | mapped | +0.032 [-0.143, +0.197] | +0.034 [-0.106, +0.159] | +0.039 [-0.123, +0.186] | +0.027 [-0.161, +0.200] | +0.102 [-0.056, +0.255] | +0.064 [-0.124, +0.241] | +0.001 [-0.152, +0.143] | +0.001 [-0.136, +0.127] | -0.026 [-0.160, +0.102] |
| resize_only | nbhd | +0.125 [-0.034, +0.281] | +0.144 [+0.031, +0.244] | +0.197 [+0.056, +0.333] | +0.197 [+0.053, +0.335] | +0.258 [+0.127, +0.390] | +0.265 [+0.122, +0.424] | +0.143 [+0.009, +0.263] | +0.093 [-0.042, +0.222] | +0.082 [-0.011, +0.185] |
| neither | success | +5.9 [-1.6, +13.4] | +8.8 [+2.0, +16.9] | +8.8 [+1.8, +16.9] | +11.8 [+3.9, +20.9] | +16.2 [+7.5, +26.5] | +5.9 [-2.6, +15.5] | +1.5 [-4.8, +7.8] | +5.9 [+0.0, +13.3] | +1.5 [-6.8, +10.1] |
| neither | fixed | -0.004 [-0.140, +0.118] | +0.012 [-0.098, +0.116] | +0.015 [-0.120, +0.146] | -0.004 [-0.135, +0.115] | -0.010 [-0.130, +0.102] | -0.002 [-0.130, +0.105] | +0.055 [-0.063, +0.159] | +0.044 [-0.081, +0.161] | -0.011 [-0.134, +0.107] |
| neither | mapped | -0.096 [-0.242, +0.034] | -0.085 [-0.202, +0.024] | -0.060 [-0.201, +0.069] | -0.048 [-0.201, +0.091] | -0.073 [-0.200, +0.046] | -0.052 [-0.185, +0.064] | -0.040 [-0.187, +0.096] | -0.052 [-0.193, +0.081] | -0.094 [-0.233, +0.031] |
| neither | nbhd | -0.045 [-0.210, +0.098] | -0.058 [-0.201, +0.067] | -0.030 [-0.198, +0.117] | +0.037 [-0.133, +0.179] | -0.025 [-0.181, +0.105] | +0.019 [-0.155, +0.162] | +0.054 [-0.086, +0.179] | +0.029 [-0.119, +0.169] | -0.001 [-0.160, +0.148] |

People by number of offsets (of 9) where only 1.20x recovers or the mapped logit rises (most ≥ 5):

- resize_only: recovery gain {"few": 23, "none": 4, "most": 11}; recovery loss {"none": 30, "few": 8}; mapped logit up {"most": 22, "few": 7, "none": 9}.
- neither: recovery gain {"none": 51, "most": 5, "few": 12}; recovery loss {"none": 61, "few": 7}; mapped logit up {"none": 19, "most": 30, "few": 19}.

## Candidate changes

- resize_only: 130 offset pairs where only 1.20x recovers. Winner in the mapped neighborhood 130, its highest-logit cell 65, an original fixed cell 106, same level as the 1.00x winner 107 (1.00x matched in 126). Successes with winner in neighborhood: 1.20x 197/197, 1.00x 80/80.
- neither: 54 offset pairs where only 1.20x recovers. Winner in the mapped neighborhood 54, its highest-logit cell 26, an original fixed cell 44, same level as the 1.00x winner 48 (1.00x matched in 52). Successes with winner in neighborhood: 1.20x 66/66, 1.00x 19/21.

## Translation variation (descriptive)

| Cohort | Measure | Mean S | Translation SD | Interaction RMS | Wald p |
| --- | --- | ---: | ---: | ---: | ---: |
| resize_only | success | +0.342 [+0.257, +0.422] | +0.329 [+0.295, +0.364] | +0.455 [+0.407, +0.509] | 0.000 |
| resize_only | fixed | +0.101 [+0.012, +0.189] | +0.438 [+0.349, +0.520] | +0.239 [+0.192, +0.291] | 0.342 |
| resize_only | mapped | +0.031 [-0.110, +0.160] | +0.199 [+0.166, +0.235] | +0.237 [+0.185, +0.296] | 0.655 |
| resize_only | nbhd | +0.167 [+0.074, +0.254] | +0.235 [+0.195, +0.280] | +0.293 [+0.241, +0.355] | 0.029 |
| neither | success | +0.074 [+0.021, +0.133] | +0.182 [+0.138, +0.223] | +0.244 [+0.184, +0.297] | 0.039 |
| neither | fixed | +0.011 [-0.091, +0.103] | +0.396 [+0.322, +0.471] | +0.266 [+0.230, +0.302] | 0.482 |
| neither | mapped | -0.067 [-0.190, +0.044] | +0.268 [+0.192, +0.354] | +0.244 [+0.208, +0.281] | 0.621 |
| neither | nbhd | -0.002 [-0.141, +0.113] | +0.307 [+0.229, +0.402] | +0.300 [+0.261, +0.342] | 0.291 |

## Zero-shift reference

- 1.00x zero shift versus the source records' baseline: 131/131 same candidate and outcome; max |Δscore| 0.00e+00; 0 discrepancies listed in score.json.
- 1.20x zero shift: no existing fixed-canvas 1.20x render for these images; the zero-shift render is checked bit for bit against the fixed-canvas runner's zoom code and annotation transform.

## Checks

`{"native_replays_exact": 1495, "grid_checks": 1418, "render_repeat_exact": 1418, "zoom_render_equal_v1_code": 106, "zoom_anns_equal_v1_code": 106, "v1_compared": 0, "v1_same_target": 0, "forward_repeat_runs": 58, "forward_repeat_exact": 58, "identity_untouched": 58, "stride_C4_runs": 77, "stride_C4_pass": 77, "stride_P3_runs": 77, "stride_P3_pass": 77, "stride_P4_runs": 77, "stride_P4_pass": 77, "stride_P5_runs": 77, "stride_P5_pass": 77, "render_shift_runs": 232, "render_shift_pass": 232, "v1_max_abs_diff": 0.0, "stride_failures": [], "render_shift_failures": [], "stride_rel_rms_max": {"P3": 0.5731764425606749, "P4": 0.8328937904818996, "P5": 0.970086911313745, "C4": 0.049800141287476854}}`

Limits: the images were scored in earlier FCOS work, and the cohorts come from those records. Whole-scene zoom changes context as well as person scale. Translation changes resampling and candidate assignment.
