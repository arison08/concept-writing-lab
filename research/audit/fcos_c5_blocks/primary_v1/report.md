# FCOS C5 residual-block replay

Descriptive replay on 93 development images with primary alignment and fixed recipient routing. B0 is the C4 input to layer4. B1–B3 are the outputs of its three residual blocks. B3 is the logit reference. Branch swaps occur before the final block ReLU. GroupNorm, geometry and centerness stay fixed.

| Cohort | Recipient | Feature transplant | Outcomes changed | Logit R² versus zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | b0 | 0/31 | +0.617 | [+0.315, +0.775] |
| neither | orig | b0_roundtrip | 0/31 | +0.313 | [-0.050, +0.561] |
| neither | orig | b1 | 0/31 | +0.687 | [+0.479, +0.829] |
| neither | orig | b1_both_pre_relu | 0/31 | +0.480 | [+0.324, +0.605] |
| neither | orig | b1_main | 0/31 | +0.506 | [+0.343, +0.660] |
| neither | orig | b1_roundtrip | 0/31 | +0.197 | [-0.397, +0.554] |
| neither | orig | b1_skip | 0/31 | +0.244 | [+0.072, +0.441] |
| neither | orig | b2 | 0/31 | +0.874 | [+0.771, +0.931] |
| neither | orig | b2_both_pre_relu | 0/31 | +0.794 | [+0.591, +0.902] |
| neither | orig | b2_main | 0/31 | +0.475 | [+0.214, +0.633] |
| neither | orig | b2_roundtrip | 0/31 | +0.111 | [-0.332, +0.477] |
| neither | orig | b2_skip | 0/31 | +0.327 | [+0.083, +0.510] |
| neither | orig | b3 | 0/31 | +1.000 | [+1.000, +1.000] |
| neither | orig | b3_both_pre_relu | 0/31 | +0.929 | [+0.861, +0.965] |
| neither | orig | b3_main | 0/31 | +0.065 | [-0.535, +0.433] |
| neither | orig | b3_roundtrip | 0/31 | +0.249 | [-0.040, +0.515] |
| neither | orig | b3_skip | 0/31 | +0.643 | [+0.416, +0.796] |
| neither | resize | b0 | 5/31 | +0.619 | [+0.486, +0.799] |
| neither | resize | b0_roundtrip | 3/31 | -0.179 | [-0.543, +0.321] |
| neither | resize | b1 | 4/31 | +0.808 | [+0.623, +0.889] |
| neither | resize | b1_both_pre_relu | 4/31 | +0.716 | [+0.158, +0.905] |
| neither | resize | b1_main | 3/31 | +0.657 | [+0.411, +0.779] |
| neither | resize | b1_roundtrip | 1/31 | -0.442 | [-1.348, +0.199] |
| neither | resize | b1_skip | 3/31 | +0.514 | [+0.173, +0.693] |
| neither | resize | b2 | 3/31 | +0.911 | [+0.805, +0.956] |
| neither | resize | b2_both_pre_relu | 4/31 | +0.799 | [+0.524, +0.903] |
| neither | resize | b2_main | 3/31 | +0.483 | [+0.134, +0.695] |
| neither | resize | b2_roundtrip | 1/31 | +0.055 | [-0.281, +0.433] |
| neither | resize | b2_skip | 4/31 | +0.592 | [+0.352, +0.815] |
| neither | resize | b3 | 3/31 | +1.000 | [+1.000, +1.000] |
| neither | resize | b3_both_pre_relu | 3/31 | +0.960 | [+0.909, +0.982] |
| neither | resize | b3_main | 0/31 | +0.345 | [+0.080, +0.498] |
| neither | resize | b3_roundtrip | 1/31 | +0.196 | [-0.004, +0.439] |
| neither | resize | b3_skip | 2/31 | +0.769 | [+0.455, +0.903] |
| resize_only | orig | b0 | 2/15 | +0.189 | [-0.726, +0.580] |
| resize_only | orig | b0_roundtrip | 0/15 | -2.069 | [-10.451, -0.186] |
| resize_only | orig | b1 | 1/15 | -0.897 | [-4.486, +0.824] |
| resize_only | orig | b1_both_pre_relu | 2/15 | -0.667 | [-6.682, +0.763] |
| resize_only | orig | b1_main | 1/15 | -0.158 | [-1.596, +0.552] |
| resize_only | orig | b1_roundtrip | 0/15 | -5.314 | [-21.279, -0.658] |
| resize_only | orig | b1_skip | 1/15 | -0.489 | [-4.826, +0.645] |
| resize_only | orig | b2 | 1/15 | +0.610 | [+0.027, +0.877] |
| resize_only | orig | b2_both_pre_relu | 2/15 | +0.550 | [-0.229, +0.882] |
| resize_only | orig | b2_main | 0/15 | +0.202 | [-0.359, +0.383] |
| resize_only | orig | b2_roundtrip | 0/15 | -1.531 | [-4.902, -0.332] |
| resize_only | orig | b2_skip | 0/15 | +0.409 | [-0.090, +0.646] |
| resize_only | orig | b3 | 2/15 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | b3_both_pre_relu | 1/15 | +0.906 | [+0.766, +0.957] |
| resize_only | orig | b3_main | 1/15 | -0.027 | [-0.813, +0.426] |
| resize_only | orig | b3_roundtrip | 0/15 | -1.217 | [-5.407, -0.119] |
| resize_only | orig | b3_skip | 0/15 | +0.189 | [-0.864, +0.703] |
| resize_only | resize | b0 | 2/16 | +0.632 | [+0.386, +0.846] |
| resize_only | resize | b0_roundtrip | 2/16 | +0.531 | [+0.220, +0.754] |
| resize_only | resize | b1 | 6/16 | +0.392 | [-0.090, +0.894] |
| resize_only | resize | b1_both_pre_relu | 2/16 | +0.337 | [-0.284, +0.842] |
| resize_only | resize | b1_main | 3/16 | +0.728 | [+0.426, +0.878] |
| resize_only | resize | b1_roundtrip | 4/16 | -0.324 | [-1.948, +0.631] |
| resize_only | resize | b1_skip | 2/16 | +0.636 | [+0.261, +0.840] |
| resize_only | resize | b2 | 5/16 | +0.926 | [+0.886, +0.952] |
| resize_only | resize | b2_both_pre_relu | 4/16 | +0.900 | [+0.770, +0.945] |
| resize_only | resize | b2_main | 1/16 | +0.456 | [+0.311, +0.516] |
| resize_only | resize | b2_roundtrip | 3/16 | +0.725 | [+0.528, +0.840] |
| resize_only | resize | b2_skip | 1/16 | +0.772 | [+0.630, +0.835] |
| resize_only | resize | b3 | 5/16 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | b3_both_pre_relu | 5/16 | +0.969 | [+0.929, +0.982] |
| resize_only | resize | b3_main | 1/16 | +0.157 | [-0.176, +0.503] |
| resize_only | resize | b3_roundtrip | 2/16 | +0.707 | [+0.467, +0.922] |
| resize_only | resize | b3_skip | 4/16 | +0.861 | [+0.631, +0.962] |

Native replay checks: `{"backbone_runs": 50, "native_suffix_runs": 50}`.
Shared patch support: 20102/29617 cells. Case-directions with no support: 17.
