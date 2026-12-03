# FCOS C5 values and FPN routing

Development replay on 5 images, primary alignment and bilinear cross-grid sampling. P3/P4 only. GroupNorm, boxes and centerness are fixed.
R² targets the joint presmoothing swap. The output reference is the aligned post-smoothing C5 component on the same patch support.

| Cohort | Recipient | Intervention | Outcomes changed | Logit R² | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | both | 2/2 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | output_reference | 2/2 | +0.997 | [+0.997, +0.997] |
| resize_only | orig | roundtrip | 0/2 | -0.336 | [-0.336, -0.336] |
| resize_only | orig | routing | 0/2 | -0.203 | [-0.203, -0.203] |
| resize_only | orig | values | 1/2 | +0.685 | [+0.685, +0.685] |
| resize_only | resize | both | 0/2 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | output_reference | 0/2 | +0.997 | [+0.997, +0.997] |
| resize_only | resize | roundtrip | 1/2 | +0.800 | [+0.800, +0.800] |
| resize_only | resize | routing | 1/2 | +0.780 | [+0.780, +0.780] |
| resize_only | resize | values | 1/2 | +0.934 | [+0.934, +0.934] |

## Checks and paired comparisons

`{"native_pyramids": 2, "sum_max": 5.960464477539063e-08}`

`{"orig": {"n": 2, "values_minus_routing_r2": 0.8877747699554963, "values_minus_routing_ci": [0.8877747699554963, 0.8877747699554963], "joint_r2_vs_output_reference": 0.9973314473949696, "interaction_rms_fraction_of_joint": 0.8953461494928382}, "resize": {"n": 2, "values_minus_routing_r2": 0.153971488780263, "values_minus_routing_ci": [0.153971488780263, 0.153971488780263], "joint_r2_vs_output_reference": 0.9964308138568347, "interaction_rms_fraction_of_joint": 1.1348805048614603}}`

Patch support by recipient and level (P3=0, P4=1): `{"orig": {"0": {"kept": 330, "available": 372}, "1": {"kept": 180, "available": 194}}, "resize": {"0": {"kept": 339, "available": 483}, "1": {"kept": 226, "available": 318}}}`.
Case-directions without valid support 0. Of these, 0 had no P3/P4 member.
