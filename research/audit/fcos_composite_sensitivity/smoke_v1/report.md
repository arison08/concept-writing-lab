# FCOS compositing sensitivity

4 smoke images and their 7 eligible cases from `research/audit/fcos_person_context/smoke_v1`. Target, 1.20× scale, push-pull fill and eligibility are unchanged. Variants cross the removal ring (3 or 1 px) with the paste edge (Gaussian feather σ = 1 px, radius 3, or a hard mask). `ring3_feather` is the existing pipeline; `ring1_feather` and `ring3_hard` are the prespecified sensitivity arms; `ring1_hard` completes the factorial. Every variant keeps its own unscaled cut-and-paste identity composite. The anchor is the candidate matched at baseline. Mean logit averages the region members fixed from the untouched run. Small sample, so no intervals; per-case rows are in score.json.

## Identity versus untouched and combined versus native zoom

Flags use the factorial runner's rule: logit RMS ≥ 0.5 × joint-effect RMS (both − identity, same variant) or ≥ 20% threshold flips.

| Cases | Variant | Comparison | Recovered (a / b) | Flips | Δ anchor logit | Anchor RMS | Δ mean logit | Mean-logit RMS | Joint RMS | Δ centerness | Δ IoU | Large |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| all | ring3_feather | identity − untouched | 4/7 vs 0/7 | 4/7 | +0.322 | 0.513 | +0.194 | 0.346 | 0.360 | +0.164 | +0.047 | yes |
| all | ring3_feather | both − native zoom | 5/7 vs 4/7 | 3/7 | +0.108 | 0.342 | +0.161 | 0.367 | 0.360 | +0.177 | +0.040 | yes |
| all | ring1_feather | identity − untouched | 1/7 vs 0/7 | 1/7 | +0.056 | 0.477 | +0.013 | 0.313 | 0.356 | -0.108 | -0.079 | yes |
| all | ring1_feather | both − native zoom | 3/7 vs 4/7 | 1/7 | +0.014 | 0.145 | +0.009 | 0.103 | 0.356 | -0.085 | -0.031 | no |
| all | ring3_hard | identity − untouched | 5/7 vs 0/7 | 5/7 | +0.639 | 0.730 | +0.449 | 0.514 | 0.375 | +0.291 | +0.086 | yes |
| all | ring3_hard | both − native zoom | 5/7 vs 4/7 | 3/7 | +0.221 | 0.397 | +0.229 | 0.404 | 0.375 | +0.255 | +0.083 | yes |
| all | ring1_hard | identity − untouched | 2/7 vs 0/7 | 2/7 | +0.208 | 0.562 | +0.135 | 0.367 | 0.329 | +0.005 | +0.001 | yes |
| all | ring1_hard | both − native zoom | 5/7 vs 4/7 | 1/7 | +0.178 | 0.300 | +0.168 | 0.263 | 0.329 | +0.107 | +0.010 | yes |
| resize_only | ring3_feather | identity − untouched | 2/5 vs 0/5 | 2/5 | +0.275 | 0.530 | +0.088 | 0.288 | 0.405 | +0.071 | -0.009 | yes |
| resize_only | ring3_feather | both − native zoom | 3/5 vs 3/5 | 2/5 | +0.045 | 0.357 | +0.084 | 0.349 | 0.405 | +0.167 | +0.009 | yes |
| resize_only | ring1_feather | identity − untouched | 1/5 vs 0/5 | 1/5 | +0.162 | 0.539 | +0.076 | 0.350 | 0.362 | -0.115 | -0.108 | yes |
| resize_only | ring1_feather | both − native zoom | 2/5 vs 3/5 | 1/5 | +0.011 | 0.165 | +0.030 | 0.119 | 0.362 | -0.107 | -0.038 | yes |
| resize_only | ring3_hard | identity − untouched | 3/5 vs 0/5 | 3/5 | +0.607 | 0.722 | +0.379 | 0.464 | 0.423 | +0.220 | +0.036 | yes |
| resize_only | ring3_hard | both − native zoom | 3/5 vs 3/5 | 2/5 | +0.242 | 0.408 | +0.181 | 0.371 | 0.423 | +0.235 | +0.061 | yes |
| resize_only | ring1_hard | identity − untouched | 2/5 vs 0/5 | 2/5 | +0.269 | 0.656 | +0.145 | 0.427 | 0.375 | -0.018 | -0.047 | yes |
| resize_only | ring1_hard | both − native zoom | 4/5 vs 3/5 | 1/5 | +0.204 | 0.295 | +0.181 | 0.265 | 0.375 | +0.166 | +0.017 | yes |
| neither | ring3_feather | identity − untouched | 2/2 vs 0/2 | 2/2 | +0.440 | 0.468 | +0.459 | 0.459 | 0.209 | +0.397 | +0.187 | yes |
| neither | ring3_feather | both − native zoom | 2/2 vs 1/2 | 1/2 | +0.264 | 0.303 | +0.352 | 0.407 | 0.209 | +0.201 | +0.118 | yes |
| neither | ring1_feather | identity − untouched | 0/2 vs 0/2 | 0/2 | -0.208 | 0.262 | -0.143 | 0.191 | 0.342 | -0.091 | -0.007 | yes |
| neither | ring1_feather | both − native zoom | 1/2 vs 1/2 | 0/2 | +0.022 | 0.075 | -0.044 | 0.046 | 0.342 | -0.032 | -0.012 | no |
| neither | ring3_hard | identity − untouched | 2/2 vs 0/2 | 2/2 | +0.721 | 0.751 | +0.622 | 0.622 | 0.216 | +0.469 | +0.211 | yes |
| neither | ring3_hard | both − native zoom | 2/2 vs 1/2 | 1/2 | +0.168 | 0.367 | +0.350 | 0.475 | 0.216 | +0.304 | +0.137 | yes |
| neither | ring1_hard | identity − untouched | 0/2 vs 0/2 | 0/2 | +0.056 | 0.163 | +0.111 | 0.125 | 0.165 | +0.062 | +0.122 | yes |
| neither | ring1_hard | both − native zoom | 1/2 vs 1/2 | 0/2 | +0.112 | 0.310 | +0.138 | 0.260 | 0.165 | -0.040 | -0.007 | yes |

## What moves the identity composite

Within each feathered variant the identity change is split into exact pixel components of identity − untouched: removal-ring fill with a hard edge, the feather tail that restores original pixels over that ring, and fill bleeding into the mask edge. Pixels outside these regions are unchanged, so the identity perturbation is visible fill and these rows locate it. The chain adds components in that order; 'bleed alone' adds only the inside-mask component.

| Cases | Variant | Component | Status flips | Δ anchor logit | Δ centerness | Δ IoU | Δ mean logit |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| all | ring3_feather | ring fill, hard edge | 5/7 | +0.639 | +0.291 | +0.086 | +0.449 |
| all | ring3_feather | feather tail outside mask | 1/7 | -0.101 | -0.010 | -0.009 | -0.081 |
| all | ring3_feather | feather bleed, after ring | 0/7 | -0.216 | -0.118 | -0.030 | -0.174 |
| all | ring3_feather | feather bleed alone | 1/7 | -0.075 | -0.006 | -0.022 | -0.082 |
| all | ring3_feather | total identity | 4/7 | +0.322 | +0.164 | +0.047 | +0.194 |
| all | ring1_feather | ring fill, hard edge | 2/7 | +0.208 | +0.005 | +0.001 | +0.136 |
| all | ring1_feather | feather tail outside mask | 1/7 | -0.072 | -0.027 | -0.024 | -0.048 |
| all | ring1_feather | feather bleed, after ring | 0/7 | -0.080 | -0.086 | -0.056 | -0.075 |
| all | ring1_feather | feather bleed alone | 0/7 | -0.175 | -0.046 | -0.055 | -0.143 |
| all | ring1_feather | total identity | 1/7 | +0.056 | -0.108 | -0.079 | +0.013 |
| resize_only | ring3_feather | ring fill, hard edge | 3/5 | +0.607 | +0.220 | +0.036 | +0.379 |
| resize_only | ring3_feather | feather tail outside mask | 1/5 | -0.102 | -0.030 | -0.007 | -0.093 |
| resize_only | ring3_feather | feather bleed, after ring | 0/5 | -0.229 | -0.120 | -0.039 | -0.199 |
| resize_only | ring3_feather | feather bleed alone | 1/5 | -0.040 | -0.059 | -0.054 | -0.077 |
| resize_only | ring3_feather | total identity | 2/5 | +0.275 | +0.071 | -0.009 | +0.088 |
| resize_only | ring1_feather | ring fill, hard edge | 2/5 | +0.269 | -0.018 | -0.047 | +0.145 |
| resize_only | ring1_feather | feather tail outside mask | 1/5 | -0.058 | -0.030 | -0.005 | -0.026 |
| resize_only | ring1_feather | feather bleed, after ring | 0/5 | -0.049 | -0.067 | -0.056 | -0.044 |
| resize_only | ring1_feather | feather bleed alone | 0/5 | -0.151 | -0.104 | -0.093 | -0.133 |
| resize_only | ring1_feather | total identity | 1/5 | +0.162 | -0.115 | -0.108 | +0.076 |
| neither | ring3_feather | ring fill, hard edge | 2/2 | +0.721 | +0.469 | +0.211 | +0.622 |
| neither | ring3_feather | feather tail outside mask | 0/2 | -0.098 | +0.041 | -0.014 | -0.051 |
| neither | ring3_feather | feather bleed, after ring | 0/2 | -0.183 | -0.112 | -0.009 | -0.113 |
| neither | ring3_feather | feather bleed alone | 0/2 | -0.163 | +0.127 | +0.058 | -0.093 |
| neither | ring3_feather | total identity | 2/2 | +0.440 | +0.397 | +0.187 | +0.459 |
| neither | ring1_feather | ring fill, hard edge | 0/2 | +0.056 | +0.063 | +0.122 | +0.111 |
| neither | ring1_feather | feather tail outside mask | 0/2 | -0.104 | -0.021 | -0.071 | -0.103 |
| neither | ring1_feather | feather bleed, after ring | 0/2 | -0.160 | -0.132 | -0.058 | -0.151 |
| neither | ring1_feather | feather bleed alone | 0/2 | -0.236 | +0.098 | +0.040 | -0.166 |
| neither | ring1_feather | total identity | 0/2 | -0.208 | -0.091 | -0.007 | -0.143 |

## Visible fill and halo exposure (all cases)

| Variant | Median identity fill / mask | Median context fill / mask | Median ring fill px | Median inside-mask fill px | Halo-band px exposed in context |
| --- | ---: | ---: | ---: | ---: | ---: |
| ring3_feather | 0.73 | 1.47 | 358 | 53 | 0 |
| ring1_feather | 0.26 | 0.81 | 102 | 53 | 2510 |
| ring3_hard | 0.70 | 1.46 | 404 | 0 | 0 |
| ring1_hard | 0.23 | 0.81 | 140 | 0 | 2521 |

Halo-band exposure counts pixels within 3 px of the mask that the ring keeps (not protected neighbours) and that remain visible after the background zoom in the context arm. It is an upper bound on a possible partial outline from polygon underestimation, not a detected copy. Every variant passed the structural single-copy checks: no target-mask pixel survives in the plate and the context arm differs from the zoomed plate only under the original-scale alpha.

## Person and context contrasts by variant (descriptive)

| Cases | Variant | Contrast | Recovered (a / b) | Δ anchor logit | Δ mean logit |
| --- | --- | --- | ---: | ---: | ---: |
| all | ring3_feather | person | 3/7 vs 4/7 | -0.008 | +0.142 |
| all | ring3_feather | context | 4/7 vs 4/7 | -0.326 | -0.188 |
| all | ring3_feather | joint | 5/7 vs 4/7 | -0.113 | +0.178 |
| all | ring1_feather | person | 2/7 vs 1/7 | +0.103 | +0.238 |
| all | ring1_feather | context | 3/7 vs 1/7 | -0.247 | -0.164 |
| all | ring1_feather | joint | 3/7 vs 1/7 | +0.060 | +0.207 |
| all | ring3_hard | person | 6/7 vs 5/7 | -0.119 | +0.060 |
| all | ring3_hard | context | 4/7 vs 5/7 | -0.438 | -0.290 |
| all | ring3_hard | joint | 5/7 vs 5/7 | -0.316 | -0.009 |
| all | ring1_hard | person | 5/7 vs 2/7 | +0.276 | +0.340 |
| all | ring1_hard | context | 3/7 vs 2/7 | -0.115 | -0.033 |
| all | ring1_hard | joint | 5/7 vs 2/7 | +0.072 | +0.244 |

## Per-case anchor-logit changes

| Image | Annotation | Cohort | ring3_feather id−untouched | ring1_feather id−untouched | ring3_hard id−untouched | ring1_hard id−untouched | ring3_feather both−native | ring1_feather both−native | ring3_hard both−native | ring1_hard both−native |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 504000 | 1264605 | resize_only | -0.420 (0→0) | -0.099 (0→0) | +0.267 (0→0) | -0.414 (0→0) | +0.062 (0→0) | +0.054 (0→0) | +0.148 (0→0) | +0.177 (0→0) |
| 82085 | 1747014 | resize_only | +0.988 (0→0) | +1.189 (0→1) | +1.336 (0→1) | +1.374 (0→1) | -0.446 (1→0) | +0.256 (1→0) | +0.046 (1→0) | +0.411 (1→1) |
| 82085 | 2011151 | neither | +0.279 (0→1) | -0.368 (0→0) | +0.508 (0→1) | -0.097 (0→0) | +0.413 (0→1) | +0.093 (0→0) | +0.494 (0→1) | +0.402 (0→0) |
| 342128 | 1293270 | neither | +0.601 (0→1) | -0.048 (0→0) | +0.933 (0→1) | +0.209 (0→0) | +0.115 (1→1) | -0.050 (1→1) | -0.159 (1→1) | -0.177 (1→1) |
| 342128 | 1700785 | resize_only | +0.330 (0→0) | -0.071 (0→0) | +0.650 (0→0) | +0.227 (0→0) | +0.652 (0→1) | +0.088 (0→0) | +0.890 (0→1) | +0.469 (0→1) |
| 398028 | 1213999 | resize_only | +0.120 (0→1) | -0.139 (0→0) | +0.290 (0→1) | -0.047 (0→0) | +0.042 (1→1) | -0.172 (1→1) | -0.001 (1→1) | -0.103 (1→1) |
| 398028 | 2031134 | resize_only | +0.359 (0→1) | -0.072 (0→0) | +0.489 (0→1) | +0.203 (0→1) | -0.083 (1→1) | -0.173 (1→1) | +0.129 (1→1) | +0.066 (1→1) |

Status is untouched→identity (or native→both) recovery at 0.50.

## Reading

Every revised variant still has a flagged identity or combined-versus-native discrepancy. Prioritise the native scale × translation result and treat person versus context as exploratory.

Checks: `{"grid_equal": 161, "render_checks": 28, "hard_equals_ring_component": 7, "reference_arms_equal": 42}`. Failures abort.
