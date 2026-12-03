# FCOS C5 residual-block replay

Descriptive replay on 5 development images with primary alignment and fixed recipient routing. B0 is the C4 input to layer4. B1–B3 are the outputs of its three residual blocks. B3 is the logit reference. Branch swaps occur before the final block ReLU. GroupNorm, geometry and centerness stay fixed.

| Cohort | Recipient | Feature transplant | Outcomes changed | Logit R² versus zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | b0 | 1/1 | -0.314 | [-0.314, -0.314] |
| resize_only | orig | b0_roundtrip | 0/1 | -0.170 | [-0.170, -0.170] |
| resize_only | orig | b1 | 0/1 | -6.093 | [-6.093, -6.093] |
| resize_only | orig | b1_both_pre_relu | 0/1 | +0.032 | [+0.032, +0.032] |
| resize_only | orig | b1_main | 0/1 | -2.812 | [-2.812, -2.812] |
| resize_only | orig | b1_roundtrip | 0/1 | -7.690 | [-7.690, -7.690] |
| resize_only | orig | b1_skip | 0/1 | -0.153 | [-0.153, -0.153] |
| resize_only | orig | b2 | 0/1 | -0.299 | [-0.299, -0.299] |
| resize_only | orig | b2_both_pre_relu | 0/1 | -0.739 | [-0.739, -0.739] |
| resize_only | orig | b2_main | 0/1 | +0.142 | [+0.142, +0.142] |
| resize_only | orig | b2_roundtrip | 0/1 | +0.073 | [+0.073, +0.073] |
| resize_only | orig | b2_skip | 0/1 | +0.105 | [+0.105, +0.105] |
| resize_only | orig | b3 | 0/1 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | b3_both_pre_relu | 0/1 | +0.869 | [+0.869, +0.869] |
| resize_only | orig | b3_main | 1/1 | -1.424 | [-1.424, -1.424] |
| resize_only | orig | b3_roundtrip | 0/1 | -0.127 | [-0.127, -0.127] |
| resize_only | orig | b3_skip | 0/1 | -1.232 | [-1.232, -1.232] |
| resize_only | resize | b0 | 0/1 | +0.107 | [+0.107, +0.107] |
| resize_only | resize | b0_roundtrip | 0/1 | +0.136 | [+0.136, +0.136] |
| resize_only | resize | b1 | 1/1 | -0.154 | [-0.154, -0.154] |
| resize_only | resize | b1_both_pre_relu | 0/1 | +0.769 | [+0.769, +0.769] |
| resize_only | resize | b1_main | 0/1 | +0.382 | [+0.382, +0.382] |
| resize_only | resize | b1_roundtrip | 1/1 | -4.166 | [-4.166, -4.166] |
| resize_only | resize | b1_skip | 0/1 | +0.666 | [+0.666, +0.666] |
| resize_only | resize | b2 | 0/1 | +0.923 | [+0.923, +0.923] |
| resize_only | resize | b2_both_pre_relu | 0/1 | +0.828 | [+0.828, +0.828] |
| resize_only | resize | b2_main | 0/1 | +0.260 | [+0.260, +0.260] |
| resize_only | resize | b2_roundtrip | 0/1 | +0.431 | [+0.431, +0.431] |
| resize_only | resize | b2_skip | 0/1 | +0.659 | [+0.659, +0.659] |
| resize_only | resize | b3 | 0/1 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | b3_both_pre_relu | 0/1 | +0.950 | [+0.950, +0.950] |
| resize_only | resize | b3_main | 0/1 | +0.438 | [+0.438, +0.438] |
| resize_only | resize | b3_roundtrip | 0/1 | +0.830 | [+0.830, +0.830] |
| resize_only | resize | b3_skip | 0/1 | +0.444 | [+0.444, +0.444] |

Native replay checks: `{"backbone_runs": 2, "native_suffix_runs": 2}`.
Shared patch support: 568/1367 cells. Case-directions with no support: 2.
