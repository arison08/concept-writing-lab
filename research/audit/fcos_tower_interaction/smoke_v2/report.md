# FCOS tower localization of the C3 × C4 interaction (smoke)

Development smoke; not interpreted: 5 images (504000, 82085, 342128, 5586, 507223). Numbers below verify the instrument and are not interpreted. Contrast C = (C5+C3+C4) − (C5+C3) − (C5+C4) + C5 with recipient GroupNorm moments frozen; sums of squares over each point's dependency region (candidate cells within 5, 4, 3, 2, 1 cells for the input and ReLUs 1–4).

## Checks: PASS

- Float32 arm logits equal the saved development route-gap arms bit for bit on 78/78 level replays (78 level rows; 0 saved rows not replayed).
- P4 structural zero: contrast exactly 0 at every point and at the logits on 18/18 P4 level replays, in float32 and float64.
- Expected zeros on P3 (input and pre-ReLU 1): float64 max |C| 1.87e-14 (tolerance 1e-09); float32 native-path floor 5.52e-04, versus max |C| 0.927 after ReLU 1.
- Logit reconstruction from the post-ReLU-4 contrast: float32 path max error 7.01e-04 against the saved interaction (tolerance 0.002); float64 identity 1.40e-14. Float64 versus native logits differ by at most 1.09e-03 (interaction 1.52e-03).
- Gate-class identities (all-on units pass C unchanged, all-off units output 0): hold in both paths.
- Frozen-gate replay: all-frozen P3 logit contrast max |L_0| 2.18e-14 in float64 (tolerance 1e-09) and 9.46e-04 on the float32 path (tolerance 0.002). All-released arms equal the native arms bit for bit: yes. The C5 arm is unchanged at every step: yes. Increments sum to the saved interaction within 9.46e-04. P4 exactly zero at every step: 18/18.

## Frozen-gate release (P3)

Every ReLU gate starts fixed to the C5 arm's native pattern in all four arms; ReLUs 1–4 are then released in forward order with downstream activations recomputed. Increment s is the signed change in the four-arm logit contrast when ReLU s is released. Increments depend on this release order and are contributions under this intervention. Their RMS values do not add; the signed alignments Σ Δ_s · I / Σ I² do, to 1 minus the all-frozen alignment. Cosine is Σ Δ_s · I / √(Σ Δ_s² · Σ I²). Float64 columns repeat the replay on the crop with float64 gates; the last column is the RMS difference between the float32 and float64 increments. Intervals: 95% percentile bootstrap over images (5000 draws, seed 17); candidates are pooled within each resample.

### all P3: 954 candidates, 60 level rows, 10 people, 4 images

Full interaction RMS 0.0862 [0.0667, 0.1085]; all-frozen RMS 2.28e-04 [1.85e-04, 2.78e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0555 [0.0378, 0.0740] | +0.348 [+0.254, +0.468] | +0.540 [+0.421, +0.660] | 0.0555 | +0.347 | 4.79e-04 |
| ReLU 2 | 0.0504 [0.0467, 0.0572] | +0.234 [+0.172, +0.340] | +0.400 [+0.348, +0.481] | 0.0504 | +0.234 | 5.77e-04 |
| ReLU 3 | 0.0453 [0.0319, 0.0595] | +0.181 [+0.125, +0.243] | +0.344 [+0.243, +0.445] | 0.0453 | +0.181 | 6.28e-04 |
| ReLU 4 | 0.0558 [0.0349, 0.0790] | +0.237 [+0.180, +0.283] | +0.367 [+0.320, +0.439] | 0.0558 | +0.238 | 5.28e-04 |

### resize_only P3: 504 candidates, 36 level rows, 6 people, 4 images

Full interaction RMS 0.0984 [0.0732, 0.1123]; all-frozen RMS 2.52e-04 [2.06e-04, 2.85e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0612 [0.0381, 0.0774] | +0.387 [+0.255, +0.481] | +0.623 [+0.480, +0.690] | 0.0612 | +0.387 | 5.57e-04 |
| ReLU 2 | 0.0538 [0.0428, 0.0640] | +0.214 [+0.156, +0.413] | +0.390 [+0.293, +0.608] | 0.0538 | +0.214 | 3.45e-04 |
| ReLU 3 | 0.0467 [0.0258, 0.0566] | +0.158 [+0.115, +0.232] | +0.333 [+0.231, +0.537] | 0.0467 | +0.158 | 4.37e-04 |
| ReLU 4 | 0.0661 [0.0315, 0.0943] | +0.241 [+0.159, +0.312] | +0.359 [+0.315, +0.440] | 0.0661 | +0.241 | 7.07e-04 |

### resize_only P3, 1.00x recipient: 252 candidates, 18 level rows, 6 people, 4 images

Full interaction RMS 0.1057 [0.0726, 0.1233]; all-frozen RMS 2.59e-04 [1.72e-04, 3.05e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0686 [0.0322, 0.0916] | +0.427 [+0.173, +0.552] | +0.658 [+0.391, +0.733] | 0.0686 | +0.426 | 6.61e-04 |
| ReLU 2 | 0.0540 [0.0415, 0.0697] | +0.152 [+0.062, +0.472] | +0.297 [+0.166, +0.681] | 0.0540 | +0.152 | 3.70e-04 |
| ReLU 3 | 0.0463 [0.0256, 0.0610] | +0.181 [+0.143, +0.248] | +0.413 [+0.354, +0.576] | 0.0463 | +0.180 | 5.45e-04 |
| ReLU 4 | 0.0698 [0.0229, 0.1111] | +0.240 [+0.152, +0.313] | +0.363 [+0.292, +0.529] | 0.0698 | +0.241 | 9.86e-04 |

### resize_only P3, 1.20x recipient: 252 candidates, 18 level rows, 6 people, 4 images

Full interaction RMS 0.0905 [0.0739, 0.1005]; all-frozen RMS 2.44e-04 [2.10e-04, 2.63e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0527 [0.0392, 0.0594] | +0.333 [+0.261, +0.375] | +0.572 [+0.511, +0.632] | 0.0528 | +0.334 | 4.29e-04 |
| ReLU 2 | 0.0537 [0.0418, 0.0584] | +0.298 [+0.216, +0.356] | +0.502 [+0.389, +0.585] | 0.0536 | +0.298 | 3.18e-04 |
| ReLU 3 | 0.0471 [0.0261, 0.0601] | +0.126 [+0.073, +0.211] | +0.243 [+0.119, +0.550] | 0.0471 | +0.127 | 2.92e-04 |
| ReLU 4 | 0.0622 [0.0382, 0.0742] | +0.242 [+0.165, +0.311] | +0.352 [+0.283, +0.453] | 0.0622 | +0.242 | 1.64e-04 |

### neither P3: 450 candidates, 24 level rows, 4 people, 3 images

Full interaction RMS 0.0702 [0.0556, 0.0944]; all-frozen RMS 1.98e-04 [1.63e-04, 2.78e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0484 [0.0373, 0.0781] | +0.260 [+0.240, +0.305] | +0.377 [+0.291, +0.460] | 0.0483 | +0.260 | 3.73e-04 |
| ReLU 2 | 0.0462 [0.0376, 0.0547] | +0.278 [+0.263, +0.300] | +0.422 [+0.388, +0.521] | 0.0463 | +0.279 | 7.57e-04 |
| ReLU 3 | 0.0436 [0.0258, 0.0683] | +0.231 [+0.157, +0.278] | +0.372 [+0.252, +0.562] | 0.0437 | +0.232 | 7.88e-04 |
| ReLU 4 | 0.0413 [0.0291, 0.0561] | +0.230 [+0.170, +0.300] | +0.391 [+0.325, +0.475] | 0.0413 | +0.230 | 1.75e-04 |

### neither P3, 1.00x recipient: 225 candidates, 12 level rows, 4 people, 3 images

Full interaction RMS 0.0749 [0.0554, 0.1121]; all-frozen RMS 1.81e-04 [1.44e-04, 2.61e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0475 [0.0294, 0.0773] | +0.263 [+0.188, +0.308] | +0.415 [+0.415, +0.452] | 0.0475 | +0.262 | 3.63e-04 |
| ReLU 2 | 0.0447 [0.0400, 0.0492] | +0.200 [+0.148, +0.248] | +0.335 [+0.301, +0.416] | 0.0447 | +0.201 | 5.35e-04 |
| ReLU 3 | 0.0500 [0.0284, 0.0858] | +0.284 [+0.177, +0.356] | +0.425 [+0.283, +0.546] | 0.0500 | +0.284 | 5.71e-04 |
| ReLU 4 | 0.0396 [0.0254, 0.0544] | +0.254 [+0.176, +0.386] | +0.480 [+0.385, +0.606] | 0.0396 | +0.254 | 1.14e-04 |

### neither P3, 1.20x recipient: 225 candidates, 12 level rows, 4 people, 3 images

Full interaction RMS 0.0650 [0.0557, 0.0726]; all-frozen RMS 2.14e-04 [1.80e-04, 2.95e-04].

| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | RMS float32 − float64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ReLU 1 | 0.0492 [0.0335, 0.0789] | +0.256 [+0.130, +0.302] | +0.339 [+0.119, +0.502] | 0.0491 | +0.256 | 3.83e-04 |
| ReLU 2 | 0.0477 [0.0310, 0.0596] | +0.382 [+0.291, +0.560] | +0.521 [+0.423, +0.720] | 0.0478 | +0.382 | 9.27e-04 |
| ReLU 3 | 0.0361 [0.0228, 0.0449] | +0.162 [+0.092, +0.242] | +0.292 [+0.150, +0.590] | 0.0362 | +0.163 | 9.58e-04 |
| ReLU 4 | 0.0429 [0.0324, 0.0578] | +0.199 [+0.164, +0.217] | +0.302 [+0.272, +0.347] | 0.0429 | +0.198 | 2.19e-04 |

## Instrument tables (P3)

### all P3: 60 level rows, 954 candidates, logit interaction RMS 0.0862

| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| input | 3125760 | 3.317e-09 | 0.000e+00 | 6.809e-02 | 4.872e-08 |
| pre1 | 2314752 | 5.303e-05 | 9.439e-16 | 1.748e-01 | 3.034e-04 |
| post1 | 2314752 | 2.740e-02 | 2.740e-02 | 9.020e-02 | 3.038e-01 |
| pre2 | 1617408 | 3.876e-02 | 3.876e-02 | 1.587e-01 | 2.443e-01 |
| post2 | 1617408 | 2.778e-02 | 2.778e-02 | 7.752e-02 | 3.584e-01 |
| pre3 | 1036800 | 4.336e-02 | 4.336e-02 | 1.412e-01 | 3.072e-01 |
| post3 | 1036800 | 2.685e-02 | 2.685e-02 | 7.056e-02 | 3.805e-01 |
| pre4 | 579072 | 4.447e-02 | 4.447e-02 | 1.340e-01 | 3.319e-01 |
| post4 | 579072 | 3.065e-02 | 3.065e-02 | 7.942e-02 | 3.860e-01 |

| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | on | 590062 | 0.2549 | 1.3522e-03 | 1.3522e-03 | 0.0000e+00 |
| 1 | off | 1355082 | 0.5854 | 4.0540e-03 | 0.0000e+00 | 4.0540e-03 |
| 1 | switch | 369608 | 0.1597 | 1.1040e-03 | 1.7383e+03 | 1.7383e+03 |
| 2 | on | 403770 | 0.2496 | 3.4775e+02 | 3.4775e+02 | 0.0000e+00 |
| 2 | off | 991445 | 0.6130 | 1.6034e+03 | 0.0000e+00 | 1.6034e+03 |
| 2 | switch | 222193 | 0.1374 | 4.7879e+02 | 9.0065e+02 | 1.0050e+03 |
| 3 | on | 312283 | 0.3012 | 3.3613e+02 | 3.3613e+02 | 0.0000e+00 |
| 3 | off | 585574 | 0.5648 | 1.2622e+03 | 0.0000e+00 | 1.2622e+03 |
| 3 | switch | 138943 | 0.1340 | 3.5108e+02 | 4.1144e+02 | 4.4558e+02 |
| 4 | on | 266151 | 0.4596 | 3.5689e+02 | 3.5689e+02 | 0.0000e+00 |
| 4 | off | 252021 | 0.4352 | 5.7652e+02 | 0.0000e+00 | 5.7652e+02 |
| 4 | switch | 60900 | 0.1052 | 2.1171e+02 | 1.8720e+02 | 2.1905e+02 |

Units whose gate in any arm differs between float32 and float64: ReLU 1: 305, ReLU 2: 286, ReLU 3: 230, ReLU 4: 116.

### resize_only P3: 36 level rows, 504 candidates, logit interaction RMS 0.0984

| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| input | 1766400 | 3.550e-09 | 0.000e+00 | 7.146e-02 | 4.968e-08 |
| pre1 | 1302528 | 5.701e-05 | 1.019e-15 | 1.812e-01 | 3.146e-04 |
| post1 | 1302528 | 2.791e-02 | 2.791e-02 | 9.557e-02 | 2.921e-01 |
| pre2 | 903168 | 3.689e-02 | 3.689e-02 | 1.628e-01 | 2.266e-01 |
| post2 | 903168 | 2.761e-02 | 2.761e-02 | 7.887e-02 | 3.500e-01 |
| pre3 | 571392 | 4.203e-02 | 4.203e-02 | 1.400e-01 | 3.001e-01 |
| post3 | 571392 | 2.600e-02 | 2.600e-02 | 7.004e-02 | 3.713e-01 |
| pre4 | 313344 | 4.242e-02 | 4.242e-02 | 1.346e-01 | 3.152e-01 |
| post4 | 313344 | 3.024e-02 | 3.024e-02 | 7.817e-02 | 3.869e-01 |

| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | on | 353962 | 0.2718 | 9.1949e-04 | 9.1949e-04 | 0.0000e+00 |
| 1 | off | 744926 | 0.5719 | 2.6117e-03 | 0.0000e+00 | 2.6117e-03 |
| 1 | switch | 203640 | 0.1563 | 7.0274e-04 | 1.0148e+03 | 1.0148e+03 |
| 2 | on | 217330 | 0.2406 | 1.8086e+02 | 1.8086e+02 | 0.0000e+00 |
| 2 | off | 568427 | 0.6294 | 8.2516e+02 | 0.0000e+00 | 8.2516e+02 |
| 2 | switch | 117411 | 0.1300 | 2.2305e+02 | 5.0762e+02 | 5.3257e+02 |
| 3 | on | 163094 | 0.2854 | 1.7455e+02 | 1.7455e+02 | 0.0000e+00 |
| 3 | off | 335006 | 0.5863 | 6.6416e+02 | 0.0000e+00 | 6.6416e+02 |
| 3 | switch | 73292 | 0.1283 | 1.7063e+02 | 2.1175e+02 | 2.3749e+02 |
| 4 | on | 150255 | 0.4795 | 1.9212e+02 | 1.9212e+02 | 0.0000e+00 |
| 4 | off | 129868 | 0.4145 | 2.7051e+02 | 0.0000e+00 | 2.7051e+02 |
| 4 | switch | 33221 | 0.1060 | 1.0124e+02 | 9.4508e+01 | 1.2217e+02 |

Units whose gate in any arm differs between float32 and float64: ReLU 1: 177, ReLU 2: 134, ReLU 3: 118, ReLU 4: 69.

### neither P3: 24 level rows, 450 candidates, logit interaction RMS 0.0702

| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |
| --- | ---: | ---: | ---: | ---: | ---: |
| input | 1359360 | 2.988e-09 | 0.000e+00 | 6.345e-02 | 4.709e-08 |
| pre1 | 1012224 | 4.742e-05 | 8.368e-16 | 1.662e-01 | 2.852e-04 |
| post1 | 1012224 | 2.673e-02 | 2.673e-02 | 8.279e-02 | 3.229e-01 |
| pre2 | 714240 | 4.100e-02 | 4.101e-02 | 1.533e-01 | 2.675e-01 |
| post2 | 714240 | 2.800e-02 | 2.800e-02 | 7.576e-02 | 3.696e-01 |
| pre3 | 465408 | 4.494e-02 | 4.494e-02 | 1.425e-01 | 3.153e-01 |
| post3 | 465408 | 2.786e-02 | 2.786e-02 | 7.121e-02 | 3.913e-01 |
| pre4 | 265728 | 4.677e-02 | 4.677e-02 | 1.333e-01 | 3.509e-01 |
| post4 | 265728 | 3.113e-02 | 3.113e-02 | 8.086e-02 | 3.849e-01 |

| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | on | 236100 | 0.2332 | 4.3268e-04 | 4.3268e-04 | 0.0000e+00 |
| 1 | off | 610156 | 0.6028 | 1.4423e-03 | 0.0000e+00 | 1.4423e-03 |
| 1 | switch | 165968 | 0.1640 | 4.0123e-04 | 7.2349e+02 | 7.2349e+02 |
| 2 | on | 186440 | 0.2610 | 1.6689e+02 | 1.6689e+02 | 0.0000e+00 |
| 2 | off | 423018 | 0.5923 | 7.7827e+02 | 0.0000e+00 | 7.7827e+02 |
| 2 | switch | 104782 | 0.1467 | 2.5575e+02 | 3.9303e+02 | 4.7239e+02 |
| 3 | on | 149189 | 0.3206 | 1.6159e+02 | 1.6159e+02 | 0.0000e+00 |
| 3 | off | 250568 | 0.5384 | 5.9808e+02 | 0.0000e+00 | 5.9808e+02 |
| 3 | switch | 65651 | 0.1411 | 1.8045e+02 | 1.9969e+02 | 2.0809e+02 |
| 4 | on | 115896 | 0.4361 | 1.6477e+02 | 1.6477e+02 | 0.0000e+00 |
| 4 | off | 122153 | 0.4597 | 3.0601e+02 | 0.0000e+00 | 3.0601e+02 |
| 4 | switch | 27679 | 0.1042 | 1.1047e+02 | 9.2696e+01 | 9.6880e+01 |

Units whose gate in any arm differs between float32 and float64: ReLU 1: 128, ReLU 2: 152, ReLU 3: 112, ReLU 4: 47.
