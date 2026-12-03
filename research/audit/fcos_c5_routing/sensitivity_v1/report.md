# FCOS C5 values and FPN routing

Development replay on 93 images, sensitivity alignment and bilinear cross-grid sampling. P3/P4 only. GroupNorm, boxes and centerness are fixed.
R² targets the joint presmoothing swap. The output reference is the aligned post-smoothing C5 component on the same patch support.

| Cohort | Recipient | Intervention | Outcomes changed | Logit R² | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | both | 0/24 | +1.000 | [+1.000, +1.000] |
| neither | orig | output_reference | 0/24 | +0.987 | [+0.967, +0.997] |
| neither | orig | roundtrip | 0/24 | +0.158 | [-0.063, +0.411] |
| neither | orig | routing | 0/24 | +0.240 | [+0.054, +0.446] |
| neither | orig | values | 0/24 | +0.810 | [+0.622, +0.924] |
| neither | resize | both | 1/23 | +1.000 | [+1.000, +1.000] |
| neither | resize | output_reference | 2/23 | +0.991 | [+0.977, +0.998] |
| neither | resize | roundtrip | 0/23 | -0.116 | [-0.634, +0.266] |
| neither | resize | routing | 0/23 | +0.056 | [-0.160, +0.418] |
| neither | resize | values | 2/23 | +0.872 | [+0.712, +0.957] |
| resize_only | orig | both | 4/12 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | output_reference | 4/12 | +0.996 | [+0.991, +0.999] |
| resize_only | orig | roundtrip | 0/12 | +0.027 | [-0.389, +0.231] |
| resize_only | orig | routing | 0/12 | +0.119 | [-0.251, +0.319] |
| resize_only | orig | values | 1/12 | +0.835 | [+0.647, +0.948] |
| resize_only | resize | both | 3/12 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | output_reference | 3/12 | +0.996 | [+0.990, +0.999] |
| resize_only | resize | roundtrip | 2/12 | +0.379 | [+0.245, +0.616] |
| resize_only | resize | routing | 2/12 | +0.404 | [+0.313, +0.637] |
| resize_only | resize | values | 3/12 | +0.922 | [+0.732, +0.971] |

## Checks and paired comparisons

`{"native_pyramids": 46, "sum_max": 5.960464477539063e-08}`

`{"orig": {"n": 12, "values_minus_routing_r2": 0.7165084802142025, "values_minus_routing_ci": [0.3986902377239711, 1.0742537988782632], "joint_r2_vs_output_reference": 0.9961658478135511, "interaction_rms_fraction_of_joint": 0.49018010821717567}, "resize": {"n": 12, "values_minus_routing_r2": 0.5183320827122507, "values_minus_routing_ci": [0.0994482345927143, 0.6424807692344819], "joint_r2_vs_output_reference": 0.9957881119533197, "interaction_rms_fraction_of_joint": 0.4556375435858647}}`

Patch support by recipient and level (P3=0, P4=1): `{"orig": {"0": {"kept": 6180, "available": 6434}, "1": {"kept": 2965, "available": 3161}}, "resize": {"0": {"kept": 6446, "available": 6746}, "1": {"kept": 3686, "available": 3891}}}`.
Case-directions without valid support 9. Of these, 9 had no P3/P4 member.
