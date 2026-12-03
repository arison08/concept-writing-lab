# FCOS fixed-canvas scale x translation grid

Development test of robustness across nearby placements on 5 images. Scales 1.00x, 1.20x are crossed with offsets (-8, 0, 8) px per axis in resized input coordinates. Each arm is one bilinear affine resampling of the original with border fill; the 1.00x zero-shift arm is the untouched image. Input, padding, grids and anchors are identical in every arm. Eligibility uses baseline geometry only and the same rule in all 18 arms.

## Eligibility

| Cohort | Cases | Eligible | Exclusion reasons (people) |
| --- | ---: | ---: | --- |
| resize_only | 6 | 6 | {} |
| neither | 8 | 4 | {"target_crop": 4, "mapped_neighborhood_support": 4, "fixed_cell_support": 2, "already_cropped_in_zoom_v1": 4} |

## 1. Paired 1.20x − 1.00x effect, averaged over nine offsets per person

Recovery is in percentage points. Logits are raw person logits: `fixed` = original candidate cells, `mapped` = their transformed cells, `nbhd` = maximum over 3×3 neighborhoods of mapped cells. The shifted-only column drops the untouched zero-shift pair, whose 1.00x arm has no resampling.

| Cohort | People | Measure | Effect, 95% CI | Shifted-only | Mean at 1.20x | Mean at 1.00x |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| resize_only | 6 | success | +20.4 [+0.0, +50.0] | +16.7 [-5.0, +46.9] | +37.0 [+15.6, +58.5] | +16.7 [+2.8, +33.3] |
| resize_only | 6 | fixed | +0.034 [-0.355, +0.506] | +0.019 [-0.392, +0.490] | -1.639 [-2.117, -1.232] | -1.673 [-2.012, -1.420] |
| resize_only | 6 | mapped | -0.034 [-0.533, +0.365] | -0.051 [-0.588, +0.355] | -1.560 [-2.141, -1.058] | -1.526 [-1.763, -1.331] |
| resize_only | 6 | nbhd | +0.225 [-0.008, +0.746] | +0.207 [-0.021, +0.755] | -0.622 [-0.802, -0.488] | -0.846 [-1.331, -0.599] |
| neither | 4 | success | +0.0 [-22.2, +22.2] | -3.1 [-25.0, +12.5] | +16.7 [+0.0, +66.7] | +16.7 [+0.0, +44.4] |
| neither | 4 | fixed | -0.180 [-0.419, +0.070] | -0.201 [-0.430, +0.018] | -1.958 [-2.446, -1.715] | -1.779 [-2.027, -1.651] |
| neither | 4 | mapped | -0.305 [-0.721, -0.075] | -0.331 [-0.758, -0.120] | -1.958 [-2.631, -1.694] | -1.653 [-1.910, -1.541] |
| neither | 4 | nbhd | -0.122 [-0.317, +0.112] | -0.158 [-0.330, +0.089] | -0.868 [-1.172, -0.539] | -0.747 [-0.855, -0.625] |

Per offset (dx, dy), recovery difference and mapped logit difference:

| Cohort | -8,-8 | +0,-8 | +8,-8 | -8,+0 | +0,+0 | +8,+0 | -8,+8 | +0,+8 | +8,+8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only success | +50 | +17 | +17 | +0 | +50 | -17 | +33 | +17 | +17 |
| resize_only mapped | +0.02 | -0.02 | -0.15 | +0.01 | +0.10 | +0.11 | -0.20 | -0.03 | -0.16 |
| resize_only fixed | +0.03 | +0.04 | -0.08 | +0.10 | +0.16 | +0.15 | -0.10 | +0.11 | -0.12 |
| neither success | +0 | +25 | -25 | +0 | +25 | +0 | -25 | +25 | -25 |
| neither mapped | -0.39 | -0.02 | -0.46 | -0.29 | -0.10 | -0.38 | -0.40 | -0.20 | -0.50 |
| neither fixed | -0.25 | +0.17 | -0.26 | -0.16 | -0.01 | -0.26 | -0.19 | -0.21 | -0.45 |

People by number of offsets with a 1.20x-only recovery (most ≥ 5/9):

- resize_only: recovery gain {"most": 3, "none": 2, "few": 1}, recovery loss {"none": 4, "most": 1, "few": 1}, mapped logit up {"few": 1, "none": 1, "most": 4}.
- neither: recovery gain {"none": 3, "few": 1}, recovery loss {"few": 2, "none": 2}, mapped logit up {"none": 2, "most": 1, "few": 1}.

## 2. Winning candidates

- resize_only: 17 offset-pairs where only 1.20x recovers; winner inside the mapped neighborhood 17, the neighborhood's highest-logit cell 2, an original fixed cell 15; neighborhood max logit higher at 1.20x in 16. Successes with winner in neighborhood: 1.20x 20/20, 1.00x 9/9.
- neither: 4 offset-pairs where only 1.20x recovers; winner inside the mapped neighborhood 4, the neighborhood's highest-logit cell 1, an original fixed cell 4; neighborhood max logit higher at 1.20x in 3. Successes with winner in neighborhood: 1.20x 6/6, 1.00x 6/6.

## 3. Translation variation, scale effect and interaction

Per person: scale effect S = mean over offsets of Δ; interaction RMS = RMS over offsets of Δ − S; translation SD = RMS deviation across offsets within each scale. Pooled across people. The systematic test asks whether the mean Δ profile varies by offset (bootstrap-covariance Wald, 8 df).

| Cohort | Measure | Mean S | Translation SD | Interaction RMS | Interaction / abs(S) | Wald p | Non-constant Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | success | +0.204 [+0.000, +0.500] | +0.330 [+0.211, +0.382] | +0.463 [+0.272, +0.521] | +2.271 [+0.866, +6.350] | 0.014 | 5/6 |
| resize_only | fixed | +0.034 [-0.355, +0.506] | +0.296 [+0.165, +0.391] | +0.294 [+0.146, +0.416] | +8.533 [+0.584, +29.709] | 0.565 | 6/6 |
| resize_only | mapped | -0.034 [-0.533, +0.365] | +0.272 [+0.133, +0.386] | +0.303 [+0.136, +0.415] | +8.874 [+0.421, +187.872] | 0.993 | 6/6 |
| resize_only | nbhd | +0.225 [-0.008, +0.746] | +0.277 [+0.143, +0.370] | +0.356 [+0.188, +0.469] | +1.585 [+0.541, +27.782] | 0.956 | 6/6 |
| neither | success | +0.000 [-0.222, +0.222] | +0.283 [+0.000, +0.484] | +0.444 [+0.000, +0.786] | — | 0.972 | 2/4 |
| neither | fixed | -0.180 [-0.419, +0.070] | +0.267 [+0.227, +0.316] | +0.254 [+0.202, +0.337] | +1.411 [+0.804, +5.191] | 0.985 | 4/4 |
| neither | mapped | -0.305 [-0.721, -0.075] | +0.191 [+0.152, +0.261] | +0.226 [+0.135, +0.339] | +0.742 [+0.469, +3.090] | 0.890 | 4/4 |
| neither | nbhd | -0.122 [-0.317, +0.112] | +0.239 [+0.216, +0.254] | +0.286 [+0.244, +0.384] | +2.350 [+0.769, +10.994] | 0.946 | 4/4 |

C4 replay gate (prespecified): resize_only mapped interaction/|S| ≥ 0.5: ratio 8.874, sizeable = True.

## Checks

`{"native_replays_exact": 127, "grid_checks": 122, "render_repeat_exact": 122, "zoom_render_equal_v1_code": 10, "zoom_anns_equal_v1_code": 10, "v1_compared": 10, "v1_same_target": 10, "forward_repeat_runs": 4, "forward_repeat_exact": 4, "identity_untouched": 4, "stride_P3_runs": 5, "stride_P3_pass": 5, "stride_P4_runs": 5, "stride_P4_pass": 5, "stride_P5_runs": 5, "stride_P5_pass": 5, "stride_C4_runs": 5, "stride_C4_pass": 5, "render_shift_runs": 16, "render_shift_pass": 16, "v1_max_abs_diff": 0.0, "stride_failures": [], "render_shift_failures": [], "stride_rel_rms_max": {"P3": 0.23589991520325673, "P4": 0.604083706431647, "P5": 0.6367652103011254, "C4": 0.010927318822099295}}`

Interpretation limit: small translations change image resampling and candidate assignment, so an interaction alone does not identify one internal grid as its cause. Whole-scene zoom also changes context. These are development images used for earlier FCOS diagnostics.
