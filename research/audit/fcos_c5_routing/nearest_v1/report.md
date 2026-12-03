# FCOS C5 values and FPN routing

Development replay on 93 images, primary alignment and nearest cross-grid sampling. P3/P4 only. GroupNorm, boxes and centerness are fixed.
R² targets the joint presmoothing swap. The output reference is the aligned post-smoothing C5 component on the same patch support.

| Cohort | Recipient | Intervention | Outcomes changed | Logit R² | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | both | 0/33 | +1.000 | [+1.000, +1.000] |
| neither | orig | output_reference | 0/33 | +0.899 | [+0.825, +0.957] |
| neither | orig | roundtrip | 0/33 | +0.000 | [+0.000, +0.000] |
| neither | orig | routing | 0/33 | +0.129 | [-0.214, +0.375] |
| neither | orig | values | 0/33 | +0.532 | [+0.245, +0.763] |
| neither | resize | both | 2/32 | +1.000 | [+1.000, +1.000] |
| neither | resize | output_reference | 3/32 | +0.936 | [+0.893, +0.964] |
| neither | resize | roundtrip | 2/32 | -0.257 | [-0.481, -0.012] |
| neither | resize | routing | 1/32 | -0.244 | [-0.540, +0.145] |
| neither | resize | values | 3/32 | +0.576 | [+0.224, +0.802] |
| resize_only | orig | both | 8/18 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | output_reference | 8/18 | +0.953 | [+0.938, +0.975] |
| resize_only | orig | roundtrip | 0/18 | +0.000 | [+0.000, +0.000] |
| resize_only | orig | routing | 0/18 | -0.277 | [-1.216, +0.164] |
| resize_only | orig | values | 4/18 | -0.177 | [-0.781, +0.689] |
| resize_only | resize | both | 7/18 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | output_reference | 6/18 | +0.963 | [+0.912, +0.989] |
| resize_only | resize | roundtrip | 5/18 | -0.323 | [-0.937, +0.069] |
| resize_only | resize | routing | 6/18 | +0.112 | [-0.196, +0.367] |
| resize_only | resize | values | 9/18 | +0.690 | [+0.305, +0.856] |

## Checks and paired comparisons

`{"native_pyramids": 50, "sum_max": 5.960464477539063e-08}`

`{"orig": {"n": 18, "values_minus_routing_r2": 0.0999515241440061, "values_minus_routing_ci": [-0.6236020802923155, 1.1610683000801332], "joint_r2_vs_output_reference": 0.9482231772803448, "interaction_rms_fraction_of_joint": 1.303452421481563}, "resize": {"n": 18, "values_minus_routing_r2": 0.5788035462270703, "values_minus_routing_ci": [0.0704999449165546, 0.9263129183327843], "joint_r2_vs_output_reference": 0.9635096966754804, "interaction_rms_fraction_of_joint": 1.0855883773008177}}`

Patch support by recipient and level (P3=0, P4=1): `{"orig": {"0": {"kept": 9032, "available": 9366}, "1": {"kept": 4310, "available": 4695}}, "resize": {"0": {"kept": 9602, "available": 9886}, "1": {"kept": 5370, "available": 5670}}}`.
Case-directions without valid support 9. Of these, 9 had no P3/P4 member.
