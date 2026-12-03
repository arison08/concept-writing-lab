# FCOS C5 residual-block replay

Descriptive replay on 93 development images with sensitivity alignment and fixed recipient routing. B0 is the C4 input to layer4. B1–B3 are the outputs of its three residual blocks. B3 is the logit reference. Branch swaps occur before the final block ReLU. GroupNorm, geometry and centerness stay fixed.

| Cohort | Recipient | Feature transplant | Outcomes changed | Logit R² versus zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | b0 | 0/22 | +0.715 | [+0.487, +0.820] |
| neither | orig | b0_roundtrip | 0/22 | +0.312 | [-0.079, +0.589] |
| neither | orig | b1 | 0/22 | +0.749 | [+0.486, +0.876] |
| neither | orig | b1_both_pre_relu | 0/22 | +0.473 | [+0.304, +0.608] |
| neither | orig | b1_main | 0/22 | +0.508 | [+0.318, +0.668] |
| neither | orig | b1_roundtrip | 0/22 | +0.276 | [-0.305, +0.575] |
| neither | orig | b1_skip | 0/22 | +0.213 | [+0.063, +0.490] |
| neither | orig | b2 | 0/22 | +0.898 | [+0.801, +0.942] |
| neither | orig | b2_both_pre_relu | 0/22 | +0.875 | [+0.726, +0.951] |
| neither | orig | b2_main | 0/22 | +0.593 | [+0.316, +0.775] |
| neither | orig | b2_roundtrip | 0/22 | +0.187 | [-0.256, +0.585] |
| neither | orig | b2_skip | 0/22 | +0.299 | [+0.077, +0.462] |
| neither | orig | b3 | 0/22 | +1.000 | [+1.000, +1.000] |
| neither | orig | b3_both_pre_relu | 0/22 | +0.950 | [+0.883, +0.983] |
| neither | orig | b3_main | 0/22 | +0.156 | [-0.611, +0.561] |
| neither | orig | b3_roundtrip | 0/22 | +0.267 | [-0.053, +0.573] |
| neither | orig | b3_skip | 0/22 | +0.639 | [+0.407, +0.807] |
| neither | resize | b0 | 4/22 | +0.594 | [+0.430, +0.807] |
| neither | resize | b0_roundtrip | 2/22 | -0.312 | [-0.667, +0.199] |
| neither | resize | b1 | 2/22 | +0.823 | [+0.592, +0.908] |
| neither | resize | b1_both_pre_relu | 2/22 | +0.693 | [-0.080, +0.915] |
| neither | resize | b1_main | 2/22 | +0.657 | [+0.304, +0.791] |
| neither | resize | b1_roundtrip | 0/22 | -0.575 | [-1.786, +0.158] |
| neither | resize | b1_skip | 2/22 | +0.493 | [-0.008, +0.692] |
| neither | resize | b2 | 2/22 | +0.933 | [+0.857, +0.964] |
| neither | resize | b2_both_pre_relu | 2/22 | +0.814 | [+0.472, +0.927] |
| neither | resize | b2_main | 2/22 | +0.509 | [+0.039, +0.731] |
| neither | resize | b2_roundtrip | 0/22 | +0.025 | [-0.343, +0.465] |
| neither | resize | b2_skip | 2/22 | +0.588 | [+0.323, +0.845] |
| neither | resize | b3 | 2/22 | +1.000 | [+1.000, +1.000] |
| neither | resize | b3_both_pre_relu | 2/22 | +0.959 | [+0.881, +0.984] |
| neither | resize | b3_main | 0/22 | +0.416 | [+0.144, +0.562] |
| neither | resize | b3_roundtrip | 0/22 | +0.207 | [+0.052, +0.487] |
| neither | resize | b3_skip | 1/22 | +0.780 | [+0.385, +0.922] |
| resize_only | orig | b0 | 0/9 | +0.254 | [-1.307, +0.777] |
| resize_only | orig | b0_roundtrip | 0/9 | -0.184 | [-0.985, +0.150] |
| resize_only | orig | b1 | 0/9 | +0.707 | [+0.125, +0.947] |
| resize_only | orig | b1_both_pre_relu | 1/9 | +0.591 | [+0.186, +0.756] |
| resize_only | orig | b1_main | 1/9 | +0.395 | [+0.151, +0.737] |
| resize_only | orig | b1_roundtrip | 0/9 | -0.670 | [-1.533, -0.153] |
| resize_only | orig | b1_skip | 0/9 | +0.480 | [-0.553, +0.777] |
| resize_only | orig | b2 | 0/9 | +0.844 | [+0.570, +0.930] |
| resize_only | orig | b2_both_pre_relu | 1/9 | +0.800 | [+0.462, +0.914] |
| resize_only | orig | b2_main | 0/9 | +0.138 | [-0.091, +0.451] |
| resize_only | orig | b2_roundtrip | 0/9 | -0.722 | [-1.291, -0.178] |
| resize_only | orig | b2_skip | 0/9 | +0.688 | [+0.104, +0.897] |
| resize_only | orig | b3 | 1/9 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | b3_both_pre_relu | 0/9 | +0.906 | [+0.700, +0.973] |
| resize_only | orig | b3_main | 0/9 | +0.278 | [+0.073, +0.578] |
| resize_only | orig | b3_roundtrip | 0/9 | -0.331 | [-0.938, +0.159] |
| resize_only | orig | b3_skip | 0/9 | +0.606 | [-0.189, +0.847] |
| resize_only | resize | b0 | 0/10 | +0.795 | [+0.442, +0.865] |
| resize_only | resize | b0_roundtrip | 0/10 | +0.364 | [-0.064, +0.570] |
| resize_only | resize | b1 | 2/10 | +0.778 | [-0.257, +0.941] |
| resize_only | resize | b1_both_pre_relu | 0/10 | +0.682 | [+0.145, +0.887] |
| resize_only | resize | b1_main | 1/10 | +0.664 | [-0.053, +0.834] |
| resize_only | resize | b1_roundtrip | 1/10 | +0.382 | [-1.705, +0.696] |
| resize_only | resize | b1_skip | 0/10 | +0.396 | [-0.224, +0.647] |
| resize_only | resize | b2 | 1/10 | +0.938 | [+0.718, +0.975] |
| resize_only | resize | b2_both_pre_relu | 1/10 | +0.907 | [+0.642, +0.968] |
| resize_only | resize | b2_main | 1/10 | +0.425 | [+0.149, +0.570] |
| resize_only | resize | b2_roundtrip | 1/10 | +0.638 | [+0.252, +0.865] |
| resize_only | resize | b2_skip | 0/10 | +0.774 | [+0.530, +0.840] |
| resize_only | resize | b3 | 1/10 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | b3_both_pre_relu | 1/10 | +0.958 | [+0.810, +0.980] |
| resize_only | resize | b3_main | 1/10 | +0.398 | [+0.032, +0.575] |
| resize_only | resize | b3_roundtrip | 0/10 | +0.457 | [+0.376, +0.725] |
| resize_only | resize | b3_skip | 1/10 | +0.862 | [+0.685, +0.941] |

Native replay checks: `{"backbone_runs": 46, "native_suffix_runs": 46}`.
Shared patch support: 13806/20232 cells. Case-directions with no support: 17.
