# FCOS scale × translation: locked retrospective follow-up on previously scored images

**Development-fixture smoke of the locked evaluation path.** Not a result.

## Primary endpoint

Primary: 1.20x − 1.00x recovery at score >= 0.50 and IoU >= 0.50, averaged within person over the eight nonzero offsets (one resampling per arm), then over eligible people; unmatched targets count as failures; paired 95% percentile image bootstrap.

- Resize-only eligible people: 6 on 4 images. Effect: **+16.7 [-5.0, +46.9]** percentage points.

## Eligibility and sample sizes

| Cohort | Source people | Eligible | Excluded people by reason |
| --- | ---: | ---: | --- |
| resize_only | 6 | 6 | {} |
| neither | 8 | 4 | {"already_cropped_in_zoom_v1": 4, "fixed_cell_support": 2, "mapped_neighborhood_support": 4, "target_crop": 4} |

Reasons are counted per person, and a person can have several; eligibility was fixed from the baseline run before any new arm.

## Recovery and logits, 1.20x − 1.00x

| Cohort | People | Images | Measure | Eight nonzero offsets | Nine offsets | Mean at 1.20x | Mean at 1.00x |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| resize_only | 6 | 4 | success | +16.7 [-5.0, +46.9] | +20.4 [+0.0, +50.0] | +37.0 [+15.6, +58.5] | +16.7 [+2.8, +33.3] |
| resize_only | 6 | 4 | fixed | +0.019 [-0.392, +0.490] | +0.034 [-0.355, +0.506] | -1.639 [-2.117, -1.232] | -1.673 [-2.012, -1.420] |
| resize_only | 6 | 4 | mapped | -0.051 [-0.588, +0.355] | -0.034 [-0.533, +0.365] | -1.560 [-2.141, -1.058] | -1.526 [-1.763, -1.331] |
| resize_only | 6 | 4 | nbhd | +0.207 [-0.021, +0.755] | +0.225 [-0.008, +0.746] | -0.622 [-0.802, -0.488] | -0.846 [-1.331, -0.599] |
| neither | 4 | 3 | success | -3.1 [-25.0, +12.5] | +0.0 [-22.2, +22.2] | +16.7 [+0.0, +66.7] | +16.7 [+0.0, +44.4] |
| neither | 4 | 3 | fixed | -0.201 [-0.430, +0.018] | -0.180 [-0.419, +0.070] | -1.958 [-2.446, -1.715] | -1.779 [-2.027, -1.651] |
| neither | 4 | 3 | mapped | -0.331 [-0.758, -0.120] | -0.305 [-0.721, -0.075] | -1.958 [-2.631, -1.694] | -1.653 [-1.910, -1.541] |
| neither | 4 | 3 | nbhd | -0.158 [-0.330, +0.089] | -0.122 [-0.317, +0.112] | -0.868 [-1.172, -0.539] | -0.747 [-0.855, -0.625] |

Recovery in percentage points. `fixed` = person logits at the original candidate cells; `mapped` = their transformed cells; `nbhd` = maximum over 3×3 neighborhoods of mapped cells. The nine-offset column includes the zero-shift pair, whose 1.00x arm is unresampled.

Per offset (dx, dy), 1.20x − 1.00x with 95% intervals:

| Cohort | Measure | -8,-8 | +0,-8 | +8,-8 | -8,+0 | +0,+0 | +8,+0 | -8,+8 | +0,+8 | +8,+8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | success | +50.0 [+0.0, +100.0] | +16.7 [+0.0, +66.7] | +16.7 [-40.0, +75.0] | +0.0 [+0.0, +0.0] | +50.0 [+20.0, +75.5] | -16.7 [-42.9, +0.0] | +33.3 [+0.0, +75.0] | +16.7 [+0.0, +66.7] | +16.7 [+0.0, +42.9] |
| resize_only | fixed | +0.031 [-0.654, +0.899] | +0.044 [-0.479, +0.763] | -0.078 [-0.510, +0.339] | +0.102 [-0.236, +0.486] | +0.160 [-0.102, +0.637] | +0.154 [-0.015, +0.498] | -0.097 [-0.630, +0.410] | +0.110 [-0.399, +0.972] | -0.116 [-0.393, +0.185] |
| resize_only | mapped | +0.017 [-0.777, +0.799] | -0.019 [-0.546, +0.607] | -0.145 [-0.802, +0.401] | +0.015 [-0.312, +0.315] | +0.100 [-0.111, +0.442] | +0.110 [-0.099, +0.409] | -0.200 [-0.899, +0.452] | -0.027 [-0.508, +0.621] | -0.157 [-0.765, +0.403] |
| resize_only | nbhd | +0.293 [-0.177, +1.126] | +0.265 [-0.082, +0.964] | +0.103 [-0.268, +0.654] | +0.295 [-0.044, +0.868] | +0.368 [-0.043, +0.683] | +0.126 [-0.221, +0.850] | +0.235 [+0.173, +0.304] | +0.296 [-0.180, +1.077] | +0.040 [-0.144, +0.401] |
| neither | success | +0.0 [+0.0, +0.0] | +25.0 [+0.0, +100.0] | -25.0 [-100.0, +0.0] | +0.0 [+0.0, +0.0] | +25.0 [+0.0, +100.0] | +0.0 [-100.0, +100.0] | -25.0 [-100.0, +0.0] | +25.0 [+0.0, +100.0] | -25.0 [-100.0, +0.0] |
| neither | fixed | -0.249 [-0.485, -0.035] | +0.173 [+0.125, +0.265] | -0.255 [-0.447, -0.165] | -0.164 [-0.446, +0.310] | -0.012 [-0.337, +0.482] | -0.258 [-0.883, +0.168] | -0.194 [-0.344, -0.007] | -0.213 [-0.294, -0.014] | -0.447 [-0.977, -0.216] |
| neither | mapped | -0.394 [-0.805, -0.256] | -0.024 [-0.061, +0.080] | -0.464 [-0.937, -0.303] | -0.287 [-0.784, +0.079] | -0.096 [-0.425, +0.287] | -0.378 [-1.124, +0.052] | -0.400 [-0.704, -0.254] | -0.201 [-0.474, +0.098] | -0.499 [-1.185, -0.182] |
| neither | nbhd | -0.297 [-0.535, +0.050] | +0.178 [-0.044, +0.505] | -0.376 [-0.551, +0.076] | -0.108 [-0.311, +0.173] | +0.165 [-0.214, +0.793] | -0.317 [-0.471, -0.020] | -0.118 [-0.341, +0.374] | +0.150 [+0.037, +0.331] | -0.373 [-0.449, -0.197] |

People by number of offsets (of 9) where only 1.20x recovers or the mapped logit rises (most ≥ 5):

- resize_only: recovery gain {"most": 3, "none": 2, "few": 1}; recovery loss {"none": 4, "most": 1, "few": 1}; mapped logit up {"few": 1, "none": 1, "most": 4}.
- neither: recovery gain {"none": 3, "few": 1}; recovery loss {"few": 2, "none": 2}; mapped logit up {"none": 2, "most": 1, "few": 1}.

## Candidate changes

- resize_only: 17 offset pairs where only 1.20x recovers. Winner in the mapped neighborhood 17, its highest-logit cell 2, an original fixed cell 15, same level as the 1.00x winner 15 (1.00x matched in 16). Successes with winner in neighborhood: 1.20x 20/20, 1.00x 9/9.
- neither: 4 offset pairs where only 1.20x recovers. Winner in the mapped neighborhood 4, its highest-logit cell 1, an original fixed cell 4, same level as the 1.00x winner 4 (1.00x matched in 4). Successes with winner in neighborhood: 1.20x 6/6, 1.00x 6/6.

## Translation variation (descriptive)

| Cohort | Measure | Mean S | Translation SD | Interaction RMS | Wald p |
| --- | --- | ---: | ---: | ---: | ---: |
| resize_only | success | +0.204 [+0.000, +0.500] | +0.330 [+0.211, +0.382] | +0.463 [+0.272, +0.521] | 0.014 |
| resize_only | fixed | +0.034 [-0.355, +0.506] | +0.296 [+0.165, +0.391] | +0.294 [+0.146, +0.416] | 0.565 |
| resize_only | mapped | -0.034 [-0.533, +0.365] | +0.272 [+0.133, +0.386] | +0.303 [+0.136, +0.415] | 0.993 |
| resize_only | nbhd | +0.225 [-0.008, +0.746] | +0.277 [+0.143, +0.370] | +0.356 [+0.188, +0.469] | 0.956 |
| neither | success | +0.000 [-0.222, +0.222] | +0.283 [+0.000, +0.484] | +0.444 [+0.000, +0.786] | 0.972 |
| neither | fixed | -0.180 [-0.419, +0.070] | +0.267 [+0.227, +0.316] | +0.254 [+0.202, +0.337] | 0.985 |
| neither | mapped | -0.305 [-0.721, -0.075] | +0.191 [+0.152, +0.261] | +0.226 [+0.135, +0.339] | 0.890 |
| neither | nbhd | -0.122 [-0.317, +0.112] | +0.239 [+0.216, +0.254] | +0.286 [+0.244, +0.384] | 0.946 |

## Zero-shift reference

- 1.00x zero shift versus the source records' baseline: 14/14 same candidate and outcome; max |Δscore| 0.00e+00; 0 discrepancies listed in score.json.
- 1.20x zero shift: compared with fixed-canvas zoom v1 in 10 people.

## Checks

`{"native_replays_exact": 127, "grid_checks": 122, "render_repeat_exact": 122, "zoom_render_equal_v1_code": 10, "zoom_anns_equal_v1_code": 10, "v1_compared": 10, "v1_same_target": 10, "forward_repeat_runs": 4, "forward_repeat_exact": 4, "identity_untouched": 4, "stride_C4_runs": 5, "stride_C4_pass": 5, "stride_P3_runs": 5, "stride_P3_pass": 5, "stride_P4_runs": 5, "stride_P4_pass": 5, "stride_P5_runs": 5, "stride_P5_pass": 5, "render_shift_runs": 16, "render_shift_pass": 16, "v1_max_abs_diff": 0.0, "stride_failures": [], "render_shift_failures": [], "stride_rel_rms_max": {"P3": 0.23589991520325673, "P4": 0.604083706431647, "P5": 0.6367652103011254, "C4": 0.010927318822099295}}`; development shards identical: `{"images_compared": 5, "identical": 5}`

Limits: the images were scored in earlier FCOS work, and the cohorts come from those records. Whole-scene zoom changes context as well as person scale. Translation changes resampling and candidate assignment.
