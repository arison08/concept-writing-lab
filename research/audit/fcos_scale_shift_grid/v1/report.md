# FCOS fixed-canvas scale x translation grid

Development test of robustness across nearby placements on 93 images. Scales 1.00x, 1.20x are crossed with offsets (-8, 0, 8) px per axis in resized input coordinates. Each arm is one bilinear affine resampling of the original with border fill; the 1.00x zero-shift arm is the untouched image. Input, padding, grids and anchors are identical in every arm. Eligibility uses baseline geometry only and the same rule in all 18 arms.

## Eligibility

| Cohort | Cases | Eligible | Exclusion reasons (people) |
| --- | ---: | ---: | --- |
| resize_only | 19 | 16 | {"target_crop": 3, "already_cropped_in_zoom_v1": 2, "mapped_neighborhood_support": 3, "fixed_cell_support": 1} |
| neither | 37 | 25 | {"target_crop": 11, "mapped_neighborhood_support": 11, "fixed_cell_support": 6, "already_cropped_in_zoom_v1": 11} |

## 1. Paired 1.20x − 1.00x effect, averaged over nine offsets per person

Recovery is in percentage points. Logits are raw person logits: `fixed` = original candidate cells, `mapped` = their transformed cells, `nbhd` = maximum over 3×3 neighborhoods of mapped cells. The shifted-only column drops the untouched zero-shift pair, whose 1.00x arm has no resampling.

| Cohort | People | Measure | Effect, 95% CI | Shifted-only | Mean at 1.20x | Mean at 1.00x |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| resize_only | 16 | success | +31.2 [+16.2, +43.4] | +27.3 [+10.4, +41.3] | +53.5 [+34.8, +70.1] | +22.2 [+7.4, +38.9] |
| resize_only | 16 | fixed | +0.110 [-0.093, +0.272] | +0.090 [-0.120, +0.251] | -1.583 [-1.818, -1.375] | -1.693 [-1.833, -1.540] |
| resize_only | 16 | mapped | +0.083 [-0.171, +0.276] | +0.068 [-0.202, +0.266] | -1.455 [-1.750, -1.180] | -1.538 [-1.671, -1.379] |
| resize_only | 16 | nbhd | +0.198 [+0.080, +0.358] | +0.177 [+0.057, +0.345] | -0.534 [-0.678, -0.383] | -0.732 [-0.961, -0.541] |
| neither | 25 | success | +9.3 [+2.2, +20.9] | +8.5 [+1.4, +19.4] | +14.7 [+6.1, +31.7] | +5.3 [+0.5, +15.3] |
| neither | 25 | fixed | -0.040 [-0.138, +0.026] | -0.052 [-0.153, +0.015] | -2.064 [-2.449, -1.706] | -2.025 [-2.411, -1.665] |
| neither | 25 | mapped | -0.106 [-0.255, -0.017] | -0.120 [-0.281, -0.027] | -1.887 [-2.183, -1.556] | -1.780 [-1.988, -1.480] |
| neither | 25 | nbhd | +0.009 [-0.089, +0.142] | +0.001 [-0.101, +0.133] | -0.799 [-1.011, -0.397] | -0.808 [-1.025, -0.440] |

Per offset (dx, dy), recovery difference and mapped logit difference:

| Cohort | -8,-8 | +0,-8 | +8,-8 | -8,+0 | +0,+0 | +8,+0 | -8,+8 | +0,+8 | +8,+8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only success | +44 | +19 | +25 | +19 | +62 | +12 | +44 | +31 | +25 |
| resize_only mapped | +0.04 | +0.08 | -0.01 | +0.08 | +0.21 | +0.15 | +0.03 | +0.14 | +0.03 |
| resize_only fixed | +0.07 | +0.12 | +0.04 | +0.13 | +0.27 | +0.16 | +0.03 | +0.19 | -0.01 |
| neither success | +12 | +16 | +0 | +12 | +16 | +8 | +4 | +16 | +0 |
| neither mapped | -0.18 | -0.05 | -0.19 | -0.09 | +0.00 | -0.13 | -0.13 | -0.04 | -0.15 |
| neither fixed | -0.10 | -0.00 | -0.15 | +0.02 | +0.06 | -0.09 | -0.03 | -0.00 | -0.05 |

People by number of offsets with a 1.20x-only recovery (most ≥ 5/9):

- resize_only: recovery gain {"most": 5, "none": 3, "few": 8}, recovery loss {"none": 13, "most": 1, "few": 2}, mapped logit up {"few": 4, "none": 2, "most": 10}.
- neither: recovery gain {"none": 16, "few": 7, "most": 2}, recovery loss {"few": 3, "none": 22}, mapped logit up {"none": 7, "most": 10, "few": 8}.

## 2. Winning candidates

- resize_only: 52 offset-pairs where only 1.20x recovers; winner inside the mapped neighborhood 52, the neighborhood's highest-logit cell 13, an original fixed cell 48; neighborhood max logit higher at 1.20x in 43. Successes with winner in neighborhood: 1.20x 77/77, 1.00x 32/32.
- neither: 26 offset-pairs where only 1.20x recovers; winner inside the mapped neighborhood 26, the neighborhood's highest-logit cell 10, an original fixed cell 21; neighborhood max logit higher at 1.20x in 17. Successes with winner in neighborhood: 1.20x 33/33, 1.00x 12/12.

## 3. Translation variation, scale effect and interaction

Per person: scale effect S = mean over offsets of Δ; interaction RMS = RMS over offsets of Δ − S; translation SD = RMS deviation across offsets within each scale. Pooled across people. The systematic test asks whether the mean Δ profile varies by offset (bootstrap-covariance Wald, 8 df).

| Cohort | Measure | Mean S | Translation SD | Interaction RMS | Interaction / abs(S) | Wald p | Non-constant Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | success | +0.312 [+0.162, +0.434] | +0.331 [+0.276, +0.382] | +0.446 [+0.382, +0.502] | +1.428 [+0.983, +2.791] | 0.000 | 14/16 |
| resize_only | fixed | +0.110 [-0.093, +0.272] | +0.274 [+0.193, +0.340] | +0.219 [+0.133, +0.301] | +1.993 [+0.788, +30.841] | 0.000 | 16/16 |
| resize_only | mapped | +0.083 [-0.171, +0.276] | +0.188 [+0.100, +0.270] | +0.216 [+0.106, +0.306] | +2.600 [+0.575, +41.053] | 0.039 | 16/16 |
| resize_only | nbhd | +0.198 [+0.080, +0.358] | +0.208 [+0.143, +0.276] | +0.269 [+0.182, +0.357] | +1.357 [+0.779, +3.434] | 0.000 | 16/16 |
| neither | success | +0.093 [+0.022, +0.209] | +0.218 [+0.155, +0.308] | +0.301 [+0.214, +0.432] | +3.230 [+1.751, +10.291] | 0.151 | 11/25 |
| neither | fixed | -0.040 [-0.138, +0.026] | +0.377 [+0.196, +0.625] | +0.200 [+0.160, +0.253] | +5.055 [+1.590, +103.871] | 0.001 | 25/25 |
| neither | mapped | -0.106 [-0.255, -0.017] | +0.140 [+0.113, +0.175] | +0.176 [+0.130, +0.229] | +1.653 [+0.814, +8.392] | 0.117 | 25/25 |
| neither | nbhd | +0.009 [-0.089, +0.142] | +0.181 [+0.149, +0.226] | +0.231 [+0.198, +0.281] | +24.340 [+1.759, +170.341] | 0.435 | 25/25 |

C4 replay gate (prespecified): resize_only mapped interaction/|S| ≥ 0.5: ratio 2.6, sizeable = True.

## Checks

`{"native_replays_exact": 538, "grid_checks": 513, "render_repeat_exact": 513, "zoom_render_equal_v1_code": 41, "zoom_anns_equal_v1_code": 41, "v1_compared": 41, "v1_same_target": 41, "forward_repeat_runs": 18, "forward_repeat_exact": 18, "identity_untouched": 18, "stride_P3_runs": 25, "stride_P3_pass": 25, "stride_P4_runs": 25, "stride_P4_pass": 25, "stride_P5_runs": 25, "stride_P5_pass": 25, "stride_C4_runs": 25, "stride_C4_pass": 25, "render_shift_runs": 72, "render_shift_pass": 72, "v1_max_abs_diff": 0.0, "stride_failures": [], "render_shift_failures": [], "stride_rel_rms_max": {"P3": 0.49517592642072317, "P4": 0.604083706431647, "P5": 0.7067679422107408, "C4": 0.022561292383781087}}`

Interpretation limit: small translations change image resampling and candidate assignment, so an interaction alone does not identify one internal grid as its cause. Whole-scene zoom also changes context. These are development images used for earlier FCOS diagnostics.
