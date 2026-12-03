# FCOS tower localization of the C3 × C4 interaction

Development replay on the 93-image split: 93 images. Contrast C = (C5+C3+C4) − (C5+C3) − (C5+C4) + C5 with recipient GroupNorm moments frozen; sums of squares over each point's dependency region (candidate cells within 5, 4, 3, 2, 1 cells for the input and ReLUs 1–4).

## Checks: PASS

- Float32 arm logits equal the saved development route-gap arms bit for bit on 342/342 level replays (342 level rows; 0 saved rows not replayed).
- P4 structural zero: contrast exactly 0 at every point and at the logits on 114/114 P4 level replays, in float32 and float64.
- Expected zeros on P3 (input and pre-ReLU 1): float64 max |C| 2.42e-14 (tolerance 1e-09); float32 native-path floor 7.80e-04, versus max |C| 1.95 after ReLU 1.
- Logit reconstruction from the post-ReLU-4 contrast: float32 path max error 7.01e-04 against the saved interaction (tolerance 0.002); float64 identity 1.57e-14. Float64 versus native logits differ by at most 1.09e-03 (interaction 1.52e-03).
- Gate-class identities (all-on units pass C unchanged, all-off units output 0): hold in both paths.
- Frozen-gate replay: all-frozen P3 logit contrast max |L_0| 2.18e-14 in float64 (tolerance 1e-09) and 1.07e-03 on the float32 path (tolerance 0.002). All-released arms equal the native arms bit for bit: yes. The C5 arm is unchanged at every step: yes. Increments sum to the saved interaction within 1.07e-03. P4 exactly zero at every step: 114/114.

## Frozen-gate release (P3)

Every ReLU gate starts fixed to the C5 arm's native pattern in all four arms; ReLUs 1–4 are then released in forward order with downstream activations recomputed. Increment s is the signed change in the four-arm logit contrast when ReLU s is released. Increments depend on this release order and are contributions under this intervention. Their RMS values do not add; the signed alignments Σ Δ_s · I / Σ I² do, to 1 minus the all-frozen alignment. Cosine is Σ Δ_s · I / √(Σ Δ_s² · Σ I²). Float64 columns repeat the replay on the crop with float64 gates; the last column is the RMS difference between the float32 and float64 increments. Intervals: 95% percentile bootstrap over images (5000 draws, seed 17); candidates are pooled within each resample.

### all P3: 4050 candidates, 228 level rows, 38 people, 15 images

Full interaction RMS 0.0851 [0.0750, 0.0937]; all-frozen RMS 2.29e-04 [2.14e-04, 2.49e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0497 [0.0417, 0.0599] | +0.321 [+0.260, +0.386] | +0.550 [+0.491, +0.596] | 0.0497 | +0.321 | 5.46e-04 |
| ReLU 2 | 0.0454 [0.0411, 0.0522] | +0.267 [+0.230, +0.322] | +0.501 [+0.445, +0.543] | 0.0454 | +0.267 | 5.90e-04 |
| ReLU 3 | 0.0403 [0.0350, 0.0467] | +0.219 [+0.178, +0.248] | +0.463 [+0.356, +0.532] | 0.0403 | +0.219 | 5.69e-04 |
| ReLU 4 | 0.0441 [0.0364, 0.0539] | +0.193 [+0.134, +0.244] | +0.373 [+0.272, +0.453] | 0.0441 | +0.193 | 3.41e-04 |

### resize_only P3: 1656 candidates, 96 level rows, 16 people, 10 images

Full interaction RMS 0.0914 [0.0732, 0.1042]; all-frozen RMS 2.40e-04 [2.15e-04, 2.64e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0484 [0.0384, 0.0601] | +0.320 [+0.257, +0.417] | +0.604 [+0.532, +0.656] | 0.0484 | +0.320 | 4.51e-04 |
| ReLU 2 | 0.0440 [0.0380, 0.0503] | +0.244 [+0.199, +0.319] | +0.506 [+0.399, +0.602] | 0.0440 | +0.244 | 3.97e-04 |
| ReLU 3 | 0.0404 [0.0307, 0.0471] | +0.207 [+0.142, +0.250] | +0.468 [+0.306, +0.585] | 0.0404 | +0.207 | 4.09e-04 |
| ReLU 4 | 0.0487 [0.0337, 0.0642] | +0.229 [+0.173, +0.264] | +0.431 [+0.333, +0.539] | 0.0487 | +0.230 | 4.85e-04 |

### resize_only P3, 1.00x recipient: 828 candidates, 48 level rows, 16 people, 10 images

Full interaction RMS 0.0990 [0.0753, 0.1155]; all-frozen RMS 2.50e-04 [2.15e-04, 2.86e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0526 [0.0359, 0.0683] | +0.328 [+0.236, +0.453] | +0.618 [+0.505, +0.674] | 0.0525 | +0.328 | 5.16e-04 |
| ReLU 2 | 0.0463 [0.0393, 0.0535] | +0.228 [+0.146, +0.347] | +0.487 [+0.313, +0.632] | 0.0462 | +0.228 | 3.80e-04 |
| ReLU 3 | 0.0443 [0.0344, 0.0518] | +0.234 [+0.169, +0.284] | +0.524 [+0.389, +0.615] | 0.0443 | +0.234 | 4.45e-04 |
| ReLU 4 | 0.0516 [0.0329, 0.0727] | +0.210 [+0.144, +0.250] | +0.402 [+0.276, +0.521] | 0.0516 | +0.210 | 5.63e-04 |

### resize_only P3, 1.20x recipient: 828 candidates, 48 level rows, 16 people, 10 images

Full interaction RMS 0.0831 [0.0708, 0.0918]; all-frozen RMS 2.30e-04 [2.07e-04, 2.47e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0439 [0.0381, 0.0510] | +0.308 [+0.249, +0.386] | +0.583 [+0.527, +0.654] | 0.0440 | +0.308 | 3.74e-04 |
| ReLU 2 | 0.0417 [0.0353, 0.0485] | +0.266 [+0.233, +0.315] | +0.531 [+0.464, +0.584] | 0.0416 | +0.266 | 4.14e-04 |
| ReLU 3 | 0.0361 [0.0260, 0.0454] | +0.168 [+0.106, +0.213] | +0.386 [+0.208, +0.551] | 0.0361 | +0.168 | 3.69e-04 |
| ReLU 4 | 0.0455 [0.0335, 0.0572] | +0.258 [+0.191, +0.304] | +0.471 [+0.339, +0.614] | 0.0455 | +0.258 | 3.91e-04 |

### neither P3: 2394 candidates, 132 level rows, 22 people, 11 images

Full interaction RMS 0.0805 [0.0666, 0.0944]; all-frozen RMS 2.21e-04 [2.03e-04, 2.41e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0506 [0.0398, 0.0653] | +0.322 [+0.245, +0.387] | +0.513 [+0.387, +0.572] | 0.0506 | +0.322 | 6.03e-04 |
| ReLU 2 | 0.0463 [0.0400, 0.0580] | +0.288 [+0.244, +0.362] | +0.500 [+0.425, +0.551] | 0.0463 | +0.288 | 6.92e-04 |
| ReLU 3 | 0.0402 [0.0349, 0.0497] | +0.230 [+0.180, +0.264] | +0.461 [+0.338, +0.534] | 0.0402 | +0.230 | 6.57e-04 |
| ReLU 4 | 0.0406 [0.0358, 0.0471] | +0.161 [+0.093, +0.237] | +0.318 [+0.193, +0.390] | 0.0406 | +0.161 | 1.86e-04 |

### neither P3, 1.00x recipient: 1197 candidates, 66 level rows, 22 people, 11 images

Full interaction RMS 0.0824 [0.0677, 0.0926]; all-frozen RMS 2.29e-04 [2.01e-04, 2.49e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0502 [0.0407, 0.0622] | +0.283 [+0.266, +0.318] | +0.465 [+0.433, +0.499] | 0.0502 | +0.283 | 7.66e-04 |
| ReLU 2 | 0.0472 [0.0419, 0.0562] | +0.278 [+0.226, +0.330] | +0.485 [+0.387, +0.541] | 0.0472 | +0.278 | 7.19e-04 |
| ReLU 3 | 0.0424 [0.0353, 0.0546] | +0.244 [+0.202, +0.274] | +0.474 [+0.362, +0.542] | 0.0424 | +0.244 | 5.77e-04 |
| ReLU 4 | 0.0420 [0.0363, 0.0496] | +0.195 [+0.156, +0.232] | +0.383 [+0.286, +0.434] | 0.0420 | +0.195 | 1.68e-04 |

### neither P3, 1.20x recipient: 1197 candidates, 66 level rows, 22 people, 11 images

Full interaction RMS 0.0786 [0.0647, 0.0975]; all-frozen RMS 2.12e-04 [2.01e-04, 2.35e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0511 [0.0380, 0.0684] | +0.365 [+0.198, +0.459] | +0.562 [+0.305, +0.668] | 0.0510 | +0.365 | 3.77e-04 |
| ReLU 2 | 0.0454 [0.0376, 0.0601] | +0.298 [+0.227, +0.417] | +0.516 [+0.412, +0.635] | 0.0454 | +0.298 | 6.65e-04 |
| ReLU 3 | 0.0378 [0.0330, 0.0454] | +0.214 [+0.146, +0.272] | +0.445 [+0.304, +0.539] | 0.0378 | +0.214 | 7.29e-04 |
| ReLU 4 | 0.0392 [0.0346, 0.0454] | +0.123 [+0.015, +0.267] | +0.246 [+0.037, +0.419] | 0.0392 | +0.123 | 2.02e-04 |

## Instrument tables (P3)

### all P3: 228 level rows, 4050 candidates, logit interaction RMS 0.0851

| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| input | 12297728 | 4.015e-09 | 0.000e+00 | 8.496e-02 | 4.726e-08 |
| pre1 | 9128448 | 5.866e-05 | 1.048e-15 | 2.097e-01 | 2.798e-04 |
| post1 | 9128448 | 3.515e-02 | 3.515e-02 | 1.083e-01 | 3.245e-01 |
| pre2 | 6409728 | 4.846e-02 | 4.846e-02 | 1.892e-01 | 2.561e-01 |
| post2 | 6409728 | 3.398e-02 | 3.398e-02 | 9.422e-02 | 3.607e-01 |
| pre3 | 4151808 | 5.092e-02 | 5.092e-02 | 1.656e-01 | 3.076e-01 |
| post3 | 4151808 | 2.958e-02 | 2.958e-02 | 8.059e-02 | 3.671e-01 |
| pre4 | 2360832 | 4.786e-02 | 4.786e-02 | 1.463e-01 | 3.271e-01 |
| post4 | 2360832 | 3.088e-02 | 3.088e-02 | 8.057e-02 | 3.833e-01 |

| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | on | 2309140 | 0.2530 | 6.4936e-03 | 6.4936e-03 | 0.0000e+00 |
| 1 | off | 5270722 | 0.5774 | 1.9056e-02 | 0.0000e+00 | 1.9056e-02 |
| 1 | switch | 1548586 | 0.1696 | 5.8659e-03 | 1.1275e+04 | 1.1275e+04 |
| 2 | on | 1567988 | 0.2446 | 2.1326e+03 | 2.1326e+03 | 0.0000e+00 |
| 2 | off | 3930218 | 0.6132 | 9.6649e+03 | 0.0000e+00 | 9.6649e+03 |
| 2 | switch | 911522 | 0.1422 | 3.2550e+03 | 5.2691e+03 | 5.9250e+03 |
| 3 | on | 1116724 | 0.2690 | 1.6226e+03 | 1.6226e+03 | 0.0000e+00 |
| 3 | off | 2518097 | 0.6065 | 7.3913e+03 | 0.0000e+00 | 7.3913e+03 |
| 3 | switch | 516987 | 0.1245 | 1.7503e+03 | 2.0111e+03 | 2.1526e+03 |
| 4 | on | 989594 | 0.4192 | 1.4571e+03 | 1.4571e+03 | 0.0000e+00 |
| 4 | off | 1143931 | 0.4845 | 3.0886e+03 | 0.0000e+00 | 3.0886e+03 |
| 4 | switch | 227307 | 0.0963 | 8.6095e+02 | 7.9466e+02 | 8.7507e+02 |

Units whose gate in any arm differs between float32 and float64: ReLU 1: 1107, ReLU 2: 1048, ReLU 3: 759, ReLU 4: 426.

### resize_only P3: 96 level rows, 1656 candidates, logit interaction RMS 0.0914

| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| input | 5095424 | 3.827e-09 | 0.000e+00 | 7.827e-02 | 4.889e-08 |
| pre1 | 3784704 | 5.778e-05 | 1.035e-15 | 1.933e-01 | 2.989e-04 |
| post1 | 3784704 | 3.141e-02 | 3.141e-02 | 1.015e-01 | 3.096e-01 |
| pre2 | 2654208 | 4.299e-02 | 4.299e-02 | 1.754e-01 | 2.451e-01 |
| post2 | 2654208 | 3.069e-02 | 3.069e-02 | 8.794e-02 | 3.489e-01 |
| pre3 | 1714176 | 4.652e-02 | 4.652e-02 | 1.547e-01 | 3.007e-01 |
| post3 | 1714176 | 2.743e-02 | 2.743e-02 | 7.717e-02 | 3.554e-01 |
| pre4 | 970752 | 4.497e-02 | 4.497e-02 | 1.446e-01 | 3.110e-01 |
| post4 | 970752 | 2.931e-02 | 2.931e-02 | 7.942e-02 | 3.690e-01 |

| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | on | 984558 | 0.2601 | 2.7068e-03 | 2.7068e-03 | 0.0000e+00 |
| 1 | off | 2194299 | 0.5798 | 7.7247e-03 | 0.0000e+00 | 7.7247e-03 |
| 1 | switch | 605847 | 0.1601 | 2.2046e-03 | 3.7329e+03 | 3.7329e+03 |
| 2 | on | 651654 | 0.2455 | 7.1535e+02 | 7.1535e+02 | 0.0000e+00 |
| 2 | off | 1643201 | 0.6191 | 3.2147e+03 | 0.0000e+00 | 3.2147e+03 |
| 2 | switch | 359353 | 0.1354 | 9.7536e+02 | 1.7838e+03 | 1.9495e+03 |
| 3 | on | 464659 | 0.2711 | 5.7617e+02 | 5.7617e+02 | 0.0000e+00 |
| 3 | off | 1040439 | 0.6070 | 2.5606e+03 | 0.0000e+00 | 2.5606e+03 |
| 3 | switch | 209078 | 0.1220 | 5.7302e+02 | 7.1347e+02 | 7.6791e+02 |
| 4 | on | 410949 | 0.4233 | 5.5342e+02 | 5.5342e+02 | 0.0000e+00 |
| 4 | off | 466973 | 0.4810 | 1.1126e+03 | 0.0000e+00 | 1.1126e+03 |
| 4 | switch | 92830 | 0.0956 | 2.9694e+02 | 2.8053e+02 | 3.3638e+02 |

Units whose gate in any arm differs between float32 and float64: ReLU 1: 460, ReLU 2: 428, ReLU 3: 316, ReLU 4: 190.

### neither P3: 132 level rows, 2394 candidates, logit interaction RMS 0.0805

| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| input | 7202304 | 4.144e-09 | 0.000e+00 | 8.939e-02 | 4.635e-08 |
| pre1 | 5343744 | 5.928e-05 | 1.057e-15 | 2.206e-01 | 2.688e-04 |
| post1 | 5343744 | 3.757e-02 | 3.757e-02 | 1.129e-01 | 3.327e-01 |
| pre2 | 3755520 | 5.198e-02 | 5.198e-02 | 1.984e-01 | 2.620e-01 |
| post2 | 3755520 | 3.613e-02 | 3.613e-02 | 9.841e-02 | 3.671e-01 |
| pre3 | 2437632 | 5.380e-02 | 5.380e-02 | 1.728e-01 | 3.114e-01 |
| post3 | 2437632 | 3.101e-02 | 3.101e-02 | 8.290e-02 | 3.740e-01 |
| pre4 | 1390080 | 4.977e-02 | 4.977e-02 | 1.475e-01 | 3.375e-01 |
| post4 | 1390080 | 3.194e-02 | 3.194e-02 | 8.137e-02 | 3.925e-01 |

| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | on | 1324582 | 0.2479 | 3.7867e-03 | 3.7867e-03 | 0.0000e+00 |
| 1 | off | 3076423 | 0.5757 | 1.1331e-02 | 0.0000e+00 | 1.1331e-02 |
| 1 | switch | 942739 | 0.1764 | 3.6614e-03 | 7.5425e+03 | 7.5425e+03 |
| 2 | on | 916334 | 0.2440 | 1.4172e+03 | 1.4172e+03 | 0.0000e+00 |
| 2 | off | 2287017 | 0.6090 | 6.4502e+03 | 0.0000e+00 | 6.4502e+03 |
| 2 | switch | 552169 | 0.1470 | 2.2797e+03 | 3.4852e+03 | 3.9755e+03 |
| 3 | on | 652065 | 0.2675 | 1.0464e+03 | 1.0464e+03 | 0.0000e+00 |
| 3 | off | 1477658 | 0.6062 | 4.8307e+03 | 0.0000e+00 | 4.8307e+03 |
| 3 | switch | 307909 | 0.1263 | 1.1773e+03 | 1.2977e+03 | 1.3847e+03 |
| 4 | on | 578645 | 0.4163 | 9.0367e+02 | 9.0367e+02 | 0.0000e+00 |
| 4 | off | 676958 | 0.4870 | 1.9760e+03 | 0.0000e+00 | 1.9760e+03 |
| 4 | switch | 134477 | 0.0967 | 5.6401e+02 | 5.1413e+02 | 5.3869e+02 |

Units whose gate in any arm differs between float32 and float64: ReLU 1: 647, ReLU 2: 620, ReLU 3: 443, ReLU 4: 236.
