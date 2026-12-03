# FCOS person versus context on a fixed canvas

Development replay on 4 images from the 93-image FCOS split, frozen pretrained weights, 1.20× about the target box center. Composites remove the target with a 3-px dilated COCO mask, fill the hole with `push_pull_bilinear`, and paste the person with a Gaussian feather (σ = 1.0 px, radius 3). Recovery is the same annotation matched at score ≥ 0.50 and IoU ≥ 0.50; missing matches stay in the denominator. Logits are means over candidate locations fixed from the untouched run. Intervals are paired 95% image bootstraps.

## Cohort and exclusions

| Cohort | Saved | Eligible | Missing mask | Crop | Crowd | Overlap | Low-fill subgroup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 6 | 5 | 0 | 0 | 0 | 1 | 2 |
| neither | 4 | 2 | 0 | 2 | 0 | 0 | 2 |

Exclusions count the first failing rule in the order shown. Overlap means another non-crowd object (any category) has ≥ 10% and ≥ 10 px of its mask shared with the target or newly covered by the 1.20× target mask. Crowd means ≥ 10% of the target mask lies inside a crowd region. These thresholds were set from mask geometry before any new detector output. The removal ring never erases another object's pixels. The context arm necessarily reveals a band of fill around the original-size person, so the low-fill subgroup bounds fill revealed beyond the identity composite at ≤ 75% of the target mask area in every stimulus.

## Arms

| Cohort | Arm | Recovered | Matched | Mean logit | Median visible fill |
| --- | --- | ---: | ---: | ---: | ---: |
| resize_only | untouched | 0/5 | 5/5 | -1.600 | — |
| resize_only | identity | 2/5 | 5/5 | -1.512 | 0.81 |
| resize_only | person | 2/5 | 5/5 | -1.205 | 0.46 |
| resize_only | context | 2/5 | 5/5 | -1.770 | 1.59 |
| resize_only | both | 3/5 | 5/5 | -1.249 | 1.17 |
| resize_only | native_zoom | 3/5 | 5/5 | -1.333 | — |
| resize_only | roundtrip_native | 0/5 | 5/5 | -1.771 | — |
| resize_only | roundtrip_composite | 1/5 | 5/5 | -1.719 | — |
| neither | untouched | 0/2 | 2/2 | -1.821 | — |
| neither | identity | 2/2 | 2/2 | -1.362 | 0.54 |
| neither | person | 1/2 | 2/2 | -1.633 | 0.23 |
| neither | context | 2/2 | 2/2 | -1.374 | 1.21 |
| neither | both | 2/2 | 2/2 | -1.397 | 0.77 |
| neither | native_zoom | 1/2 | 2/2 | -1.749 | — |
| neither | roundtrip_native | 0/2 | 2/2 | -1.755 | — |
| neither | roundtrip_composite | 1/2 | 2/2 | -1.398 | — |

## 2×2 contrasts (all eligible cases)

| Cohort | Contrast | n | Recovery | Mean logit | Anchor logit | Centerness | Box IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | person (context original) | 5 | +0.0% [-42.9%, +75.0%] | +0.307 [+0.153, +0.534] | +0.233 [+0.020, +0.588] | +0.302 [+0.243, +0.389] | +0.043 [+0.010, +0.070] |
| resize_only | person (context zoomed) | 5 | +20.0% [+0.0%, +75.0%] | +0.521 [+0.206, +0.993] | +0.536 [+0.189, +1.057] | +0.269 [+0.176, +0.425] | +0.051 [+0.014, +0.077] |
| resize_only | context (person original) | 5 | +0.0% [+0.0%, +0.0%] | -0.258 [-0.984, +0.226] | -0.432 [-1.446, +0.211] | +0.036 [-0.046, +0.085] | -0.022 [-0.033, -0.010] |
| resize_only | context (person enlarged) | 5 | +20.0% [-50.0%, +75.0%] | -0.044 [-0.489, +0.298] | -0.130 [-0.797, +0.315] | +0.003 [-0.017, +0.017] | -0.013 [-0.023, -0.001] |
| resize_only | joint | 5 | +20.0% [+0.0%, +75.0%] | +0.263 [-0.013, +0.567] | +0.104 [-0.421, +0.546] | +0.305 [+0.253, +0.376] | +0.029 [+0.003, +0.053] |
| resize_only | interaction | 5 | +20.0% [-50.0%, +75.0%] | +0.214 [+0.022, +0.503] | +0.303 [+0.104, +0.803] | -0.033 [-0.079, +0.036] | +0.009 [-0.003, +0.020] |
| neither | person (context original) | 2 | -50.0% [-100.0%, +0.0%] | -0.271 [-0.503, -0.039] | -0.613 [-1.189, -0.036] | +0.082 [+0.020, +0.144] | -0.140 [-0.187, -0.093] |
| neither | person (context zoomed) | 2 | +0.0% [+0.0%, +0.0%] | -0.023 [-0.063, +0.018] | -0.593 [-1.282, +0.097] | +0.187 [+0.185, +0.190] | -0.039 [-0.056, -0.022] |
| neither | context (person original) | 2 | +0.0% [+0.0%, +0.0%] | -0.012 [-0.177, +0.153] | -0.060 [-0.286, +0.165] | +0.079 [+0.071, +0.088] | +0.017 [-0.001, +0.035] |
| neither | context (person enlarged) | 2 | +50.0% [+0.0%, +100.0%] | +0.236 [+0.210, +0.262] | -0.040 [-0.379, +0.299] | +0.184 [+0.129, +0.240] | +0.117 [+0.069, +0.165] |
| neither | joint | 2 | +0.0% [+0.0%, +0.0%] | -0.035 [-0.241, +0.171] | -0.653 [-1.568, +0.262] | +0.267 [+0.261, +0.273] | -0.023 [-0.024, -0.022] |
| neither | interaction | 2 | +50.0% [+0.0%, +100.0%] | +0.248 [+0.057, +0.440] | +0.020 [-0.093, +0.133] | +0.105 [+0.041, +0.169] | +0.100 [+0.070, +0.131] |

Control discrepancies on the same cases:

| Cohort | Discrepancy | Recovery | Flips | Mean logit | Logit RMS | Joint-effect RMS | Large |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| resize_only | identity − untouched | +40.0% [+0.0%, +85.7%] | 2/5 | +0.088 [-0.198, +0.368] | 0.288 | 0.405 | yes |
| resize_only | both composite − native zoom | +0.0% [-60.0%, +60.0%] | 2/5 | +0.084 [-0.269, +0.426] | 0.349 | 0.405 | yes |
| resize_only | composite round trip − identity | -20.0% [-42.9%, +0.0%] | 1/5 | -0.207 [-0.535, -0.006] | 0.348 | 0.405 | yes |
| resize_only | native round trip − untouched | +0.0% [+0.0%, +0.0%] | 0/5 | -0.171 [-0.689, +0.131] | 0.461 | 0.405 | yes |
| neither | identity − untouched | +100.0% [+100.0%, +100.0%] | 2/2 | +0.459 [+0.458, +0.460] | 0.459 | 0.209 | yes |
| neither | both composite − native zoom | +50.0% [+0.0%, +100.0%] | 1/2 | +0.352 [+0.148, +0.556] | 0.407 | 0.209 | yes |
| neither | composite round trip − identity | -50.0% [-100.0%, +0.0%] | 1/2 | -0.036 [-0.128, +0.057] | 0.099 | 0.209 | yes |
| neither | native round trip − untouched | +0.0% [+0.0%, +0.0%] | 0/2 | +0.066 [+0.015, +0.118] | 0.084 | 0.209 | no |

## 2×2 contrasts (low-fill sensitivity)

| Cohort | Contrast | n | Recovery | Mean logit | Anchor logit | Centerness | Box IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | person (context original) | 2 | -50.0% [-50.0%, -50.0%] | +0.116 [+0.116, +0.116] | -0.029 [-0.029, -0.029] | +0.227 [+0.227, +0.227] | +0.078 [+0.078, +0.078] |
| resize_only | person (context zoomed) | 2 | +0.0% [+0.0%, +0.0%] | +0.121 [+0.121, +0.121] | +0.079 [+0.079, +0.079] | +0.155 [+0.155, +0.155] | +0.085 [+0.085, +0.085] |
| resize_only | context (person original) | 2 | +0.0% [+0.0%, +0.0%] | +0.142 [+0.142, +0.142] | +0.139 [+0.139, +0.139] | +0.085 [+0.085, +0.085] | -0.025 [-0.025, -0.025] |
| resize_only | context (person enlarged) | 2 | +50.0% [+50.0%, +50.0%] | +0.147 [+0.147, +0.147] | +0.247 [+0.247, +0.247] | +0.013 [+0.013, +0.013] | -0.018 [-0.018, -0.018] |
| resize_only | joint | 2 | +0.0% [+0.0%, +0.0%] | +0.262 [+0.262, +0.262] | +0.218 [+0.218, +0.218] | +0.240 [+0.240, +0.240] | +0.060 [+0.060, +0.060] |
| resize_only | interaction | 2 | +50.0% [+50.0%, +50.0%] | +0.005 [+0.005, +0.005] | +0.108 [+0.108, +0.108] | -0.072 [-0.072, -0.072] | +0.007 [+0.007, +0.007] |
| neither | person (context original) | 2 | -50.0% [-100.0%, +0.0%] | -0.271 [-0.503, -0.039] | -0.613 [-1.189, -0.036] | +0.082 [+0.020, +0.144] | -0.140 [-0.187, -0.093] |
| neither | person (context zoomed) | 2 | +0.0% [+0.0%, +0.0%] | -0.023 [-0.063, +0.018] | -0.593 [-1.282, +0.097] | +0.187 [+0.185, +0.190] | -0.039 [-0.056, -0.022] |
| neither | context (person original) | 2 | +0.0% [+0.0%, +0.0%] | -0.012 [-0.177, +0.153] | -0.060 [-0.286, +0.165] | +0.079 [+0.071, +0.088] | +0.017 [-0.001, +0.035] |
| neither | context (person enlarged) | 2 | +50.0% [+0.0%, +100.0%] | +0.236 [+0.210, +0.262] | -0.040 [-0.379, +0.299] | +0.184 [+0.129, +0.240] | +0.117 [+0.069, +0.165] |
| neither | joint | 2 | +0.0% [+0.0%, +0.0%] | -0.035 [-0.241, +0.171] | -0.653 [-1.568, +0.262] | +0.267 [+0.261, +0.273] | -0.023 [-0.024, -0.022] |
| neither | interaction | 2 | +50.0% [+0.0%, +100.0%] | +0.248 [+0.057, +0.440] | +0.020 [-0.093, +0.133] | +0.105 [+0.041, +0.169] | +0.100 [+0.070, +0.131] |

Control discrepancies on the same cases:

| Cohort | Discrepancy | Recovery | Flips | Mean logit | Logit RMS | Joint-effect RMS | Large |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| resize_only | identity − untouched | +100.0% [+100.0%, +100.0%] | 2/2 | +0.031 [+0.031, +0.031] | 0.040 | 0.265 | yes |
| resize_only | both composite − native zoom | +0.0% [+0.0%, +0.0%] | 0/2 | +0.012 [+0.012, +0.012] | 0.013 | 0.265 | no |
| resize_only | composite round trip − identity | -50.0% [-50.0%, -50.0%] | 1/2 | -0.017 [-0.017, -0.017] | 0.021 | 0.265 | yes |
| resize_only | native round trip − untouched | +0.0% [+0.0%, +0.0%] | 0/2 | -0.022 [-0.022, -0.022] | 0.079 | 0.265 | no |
| neither | identity − untouched | +100.0% [+100.0%, +100.0%] | 2/2 | +0.459 [+0.458, +0.460] | 0.459 | 0.209 | yes |
| neither | both composite − native zoom | +50.0% [+0.0%, +100.0%] | 1/2 | +0.352 [+0.148, +0.556] | 0.407 | 0.209 | yes |
| neither | composite round trip − identity | -50.0% [-100.0%, +0.0%] | 1/2 | -0.036 [-0.128, +0.057] | 0.099 | 0.209 | yes |
| neither | native round trip − untouched | +0.0% [+0.0%, +0.0%] | 0/2 | +0.066 [+0.015, +0.118] | 0.084 | 0.209 | no |

A discrepancy is flagged large when its case RMS is ≥ 0.5 × the joint-effect RMS or it flips ≥ 20% of threshold outcomes. A large identity discrepancy means the composite baseline is itself an intervention; a large composite-versus-native gap means the 2×2 does not reproduce native zoom, so its person/context split describes the composite stimulus only.

## Backbone trace

Native-index transplants on the unchanged grid. Forward: identity composite recipient, stimulus donor. Reverse: stimulus recipient, identity donor. B0 is the local C4 input to layer4; B1–B3 are local block outputs; C5 full is the reference. Recipient GroupNorm moments, boxes, centerness and nonselected logits stay fixed. Only P3/P4 candidates are replayed. R² is relative to the stimulus's own full C5 transfer; the bar is 0.8. C5 → native is the full transfer's fidelity to the stimulus's native logit change on the same candidates.

Changes list threshold-outcome changes for B0/B1/B2/B3/C5 full. Pooled R² for B1–B3 is shown without intervals; score.json holds every interval.

**All eligible cases with P3/P4 candidates.**

| Cohort | Stimulus | Direction | n | B0 R² | B0 within-case | B1 | B2 | B3 | Changes | Teacher RMS | C5 → native R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| resize_only | person | forward | 5 | +0.999 [+0.998, +1.000] | +1.000 | +1.000 | +1.000 | +1.000 | 2/2/2/2/2 | 0.327 | +0.648 [+0.485, +0.723] |
| resize_only | person | reverse | 5 | +0.999 [+0.970, +1.000] | +0.999 | +1.000 | +1.000 | +1.000 | 1/1/1/1/1 | 0.272 | +0.463 [-0.055, +0.769] |
| resize_only | context | forward | 5 | +0.958 [+0.901, +0.987] | +0.936 | +0.928 | +0.973 | +0.994 | 1/1/1/0/0 | 0.365 | +0.655 [+0.463, +0.770] |
| resize_only | context | reverse | 5 | +0.839 [+0.811, +0.929] | +0.836 | +0.923 | +0.969 | +0.992 | 0/0/0/0/0 | 0.391 | +0.688 [+0.379, +0.795] |
| resize_only | both | forward | 5 | +0.923 [+0.583, +0.971] | +0.939 | +0.916 | +0.981 | +0.992 | 1/1/1/1/1 | 0.310 | +0.419 [-0.157, +0.625] |
| resize_only | both | reverse | 5 | +0.855 [-0.048, +0.987] | +0.950 | +0.886 | +0.978 | +0.992 | 0/0/0/0/0 | 0.339 | +0.463 [+0.048, +0.657] |
| neither | person | forward | 2 | +0.999 [+0.996, +1.000] | +0.999 | +0.999 | +0.999 | +1.000 | 1/1/1/1/1 | 0.247 | +0.502 [+0.353, +0.576] |
| neither | person | reverse | 2 | +0.998 [+0.994, +1.000] | +0.997 | +0.999 | +0.999 | +1.000 | 1/1/1/1/1 | 0.320 | +0.649 [+0.588, +0.679] |
| neither | context | forward | 2 | +0.964 [+0.947, +0.972] | +0.964 | +0.956 | +0.961 | +0.997 | 0/0/0/0/0 | 0.189 | +0.615 [+0.600, +0.621] |
| neither | context | reverse | 2 | +0.878 [+0.844, +0.921] | +0.923 | +0.906 | +0.956 | +0.994 | 1/1/0/0/0 | 0.194 | +0.582 [+0.433, +0.641] |
| neither | both | forward | 2 | +0.989 [+0.984, +0.991] | +0.989 | +0.991 | +0.996 | +1.000 | 0/0/0/0/0 | 0.351 | +0.673 [+0.649, +0.679] |
| neither | both | reverse | 2 | +0.977 [+0.975, +0.978] | +0.983 | +0.980 | +0.990 | +0.998 | 0/0/0/0/0 | 0.368 | +0.663 [+0.539, +0.695] |

**Conditional subgroup: cases the stimulus itself recovered.**

| Cohort | Stimulus | Direction | n | B0 R² | B0 within-case | B1 | B2 | B3 | Changes | Teacher RMS | C5 → native R² |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| resize_only | person | forward | 2 | +1.000 [+1.000, +1.000] | +1.000 | +1.000 | +1.000 | +1.000 | 1/1/1/1/1 | 0.380 | +0.682 [+0.513, +0.775] |
| resize_only | person | reverse | 2 | +1.000 [+0.999, +1.000] | +1.000 | +1.000 | +1.000 | +1.000 | 0/0/0/0/0 | 0.360 | +0.579 [+0.110, +0.836] |
| resize_only | context | forward | 2 | +0.903 [+0.903, +0.903] | +0.890 | +0.873 | +0.955 | +0.962 | 1/1/1/0/0 | 0.189 | +0.507 [+0.507, +0.507] |
| resize_only | context | reverse | 2 | +0.932 [+0.932, +0.932] | +0.933 | +0.940 | +0.966 | +0.954 | 0/0/0/0/0 | 0.202 | +0.433 [+0.433, +0.433] |
| resize_only | both | forward | 3 | +0.971 [+0.920, +0.972] | +0.970 | +0.968 | +0.993 | +0.991 | 1/1/1/1/1 | 0.341 | +0.401 [-0.201, +0.641] |
| resize_only | both | reverse | 3 | +0.987 [+0.940, +0.988] | +0.988 | +0.980 | +0.992 | +0.989 | 0/0/0/0/0 | 0.353 | +0.467 [-0.054, +0.676] |
| neither | person | forward | 1 | +0.996 [+0.996, +0.996] | +0.996 | +0.999 | +1.000 | +1.000 | 0/0/0/0/0 | 0.164 | +0.353 [+0.353, +0.353] |
| neither | person | reverse | 1 | +0.994 [+0.994, +0.994] | +0.995 | +0.999 | +1.000 | +1.000 | 0/0/0/0/0 | 0.232 | +0.588 [+0.588, +0.588] |
| neither | context | forward | 2 | +0.964 [+0.947, +0.972] | +0.964 | +0.956 | +0.961 | +0.997 | 0/0/0/0/0 | 0.189 | +0.615 [+0.600, +0.621] |
| neither | context | reverse | 2 | +0.878 [+0.844, +0.921] | +0.923 | +0.906 | +0.956 | +0.994 | 1/1/0/0/0 | 0.194 | +0.582 [+0.433, +0.641] |
| neither | both | forward | 2 | +0.989 [+0.984, +0.991] | +0.989 | +0.991 | +0.996 | +1.000 | 0/0/0/0/0 | 0.351 | +0.673 [+0.649, +0.679] |
| neither | both | reverse | 2 | +0.977 [+0.975, +0.978] | +0.983 | +0.980 | +0.990 | +0.998 | 0/0/0/0/0 | 0.368 | +0.663 [+0.539, +0.695] |


## Answers

- **resize_only, person enlargement alone:** recovery +0.0% [-42.9%, +75.0%] (inconclusive); logit +0.307 [+0.153, +0.534] (positive).
- **resize_only, context alone and interaction:** context recovery +0.0% [+0.0%, +0.0%], logit -0.258 [-0.984, +0.226] (inconclusive); interaction logit +0.214 [+0.022, +0.503] (positive), interaction recovery +20.0% [-50.0%, +75.0%]; context with the person enlarged: recovery +20.0% [-50.0%, +75.0%], logit -0.044 [-0.489, +0.298]; joint logit +0.263 [-0.013, +0.567].
- **resize_only, person in local C4 replay:** forward B0 R² +0.999 (within-case +1.000, meets 0.8), C5 → native +0.648, teacher RMS 0.327; reverse B0 R² +0.999 (within-case +0.999, meets 0.8), C5 → native +0.463, teacher RMS 0.272.
- **resize_only, context in local C4 replay:** forward B0 R² +0.958 (within-case +0.936, meets 0.8), C5 → native +0.655, teacher RMS 0.365; reverse B0 R² +0.839 (within-case +0.836, meets 0.8), C5 → native +0.688, teacher RMS 0.391.
- **resize_only, both in local C4 replay:** forward B0 R² +0.923 (within-case +0.939, meets 0.8), C5 → native +0.419, teacher RMS 0.310; reverse B0 R² +0.855 (within-case +0.950, meets 0.8), C5 → native +0.463, teacher RMS 0.339.
- **neither, person enlargement alone:** recovery -50.0% [-100.0%, +0.0%] (inconclusive); logit -0.271 [-0.503, -0.039] (negative).
- **neither, context alone and interaction:** context recovery +0.0% [+0.0%, +0.0%], logit -0.012 [-0.177, +0.153] (inconclusive); interaction logit +0.248 [+0.057, +0.440] (positive), interaction recovery +50.0% [+0.0%, +100.0%]; context with the person enlarged: recovery +50.0% [+0.0%, +100.0%], logit +0.236 [+0.210, +0.262]; joint logit -0.035 [-0.241, +0.171].
- **neither, person in local C4 replay:** forward B0 R² +0.999 (within-case +0.999, meets 0.8), C5 → native +0.502, teacher RMS 0.247; reverse B0 R² +0.998 (within-case +0.997, meets 0.8), C5 → native +0.649, teacher RMS 0.320.
- **neither, context in local C4 replay:** forward B0 R² +0.964 (within-case +0.964, meets 0.8), C5 → native +0.615, teacher RMS 0.189; reverse B0 R² +0.878 (within-case +0.923, meets 0.8), C5 → native +0.582, teacher RMS 0.194.
- **neither, both in local C4 replay:** forward B0 R² +0.989 (within-case +0.989, meets 0.8), C5 → native +0.673, teacher RMS 0.351; reverse B0 R² +0.977 (within-case +0.983, meets 0.8), C5 → native +0.663, teacher RMS 0.368.

Verdicts are mechanical readings of the 95% intervals. A B0 fit is only interpretable when the stimulus moves the logits (teacher RMS) and the full C5 transfer reproduces the native change.

Image-level false positives are descriptive: Image-level false positives use each arm's transformed person annotations with the pilot greedy matcher and crowd rule. Edited occlusion and clipped boxes make them descriptive only. Totals over cases by arm: `{"untouched": 16, "identity": 18, "person": 17, "context": 17, "both": 17, "native_zoom": 19, "roundtrip_native": 17, "roundtrip_composite": 17}`.
Checks: `{"render_deterministic": 7, "box_transform": 7, "grid_equal": 49, "v1_native_compared": 7, "v1_native_equal": 7, "stage_rows": 210}`.
