# FCOS C5 values and FPN routing

Development replay on 93 images, primary alignment and bilinear cross-grid sampling. P3/P4 only. GroupNorm, boxes and centerness are fixed.
R² targets the joint presmoothing swap. The output reference is the aligned post-smoothing C5 component on the same patch support.

| Cohort | Recipient | Intervention | Outcomes changed | Logit R² | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | both | 0/33 | +1.000 | [+1.000, +1.000] |
| neither | orig | output_reference | 0/33 | +0.987 | [+0.969, +0.996] |
| neither | orig | roundtrip | 0/33 | +0.099 | [-0.118, +0.348] |
| neither | orig | routing | 0/33 | +0.204 | [+0.030, +0.395] |
| neither | orig | values | 0/33 | +0.789 | [+0.626, +0.898] |
| neither | resize | both | 2/32 | +1.000 | [+1.000, +1.000] |
| neither | resize | output_reference | 3/32 | +0.990 | [+0.978, +0.997] |
| neither | resize | roundtrip | 1/32 | -0.152 | [-0.668, +0.225] |
| neither | resize | routing | 1/32 | +0.057 | [-0.166, +0.360] |
| neither | resize | values | 3/32 | +0.856 | [+0.716, +0.940] |
| resize_only | orig | both | 8/18 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | output_reference | 8/18 | +0.994 | [+0.990, +0.997] |
| resize_only | orig | roundtrip | 0/18 | -0.666 | [-1.966, -0.019] |
| resize_only | orig | routing | 1/18 | -0.352 | [-1.121, +0.101] |
| resize_only | orig | values | 3/18 | +0.645 | [+0.368, +0.822] |
| resize_only | resize | both | 5/18 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | output_reference | 5/18 | +0.996 | [+0.993, +0.999] |
| resize_only | resize | roundtrip | 5/18 | +0.512 | [+0.348, +0.729] |
| resize_only | resize | routing | 4/18 | +0.529 | [+0.379, +0.745] |
| resize_only | resize | values | 8/18 | +0.897 | [+0.773, +0.958] |

## Checks and paired comparisons

`{"native_pyramids": 50, "sum_max": 5.960464477539063e-08}`

`{"orig": {"n": 18, "values_minus_routing_r2": 0.9972249698395703, "values_minus_routing_ci": [0.6074982663732749, 1.5278382703077862], "joint_r2_vs_output_reference": 0.9940642666704886, "interaction_rms_fraction_of_joint": 0.9485479366060261}, "resize": {"n": 18, "values_minus_routing_r2": 0.36803313920442016, "values_minus_routing_ci": [0.04701683433575323, 0.5652951229928759], "joint_r2_vs_output_reference": 0.9962795799484504, "interaction_rms_fraction_of_joint": 0.746642725651422}}`

Patch support by recipient and level (P3=0, P4=1): `{"orig": {"0": {"kept": 9032, "available": 9366}, "1": {"kept": 4310, "available": 4695}}, "resize": {"0": {"kept": 9538, "available": 9886}, "1": {"kept": 5314, "available": 5670}}}`.
Case-directions without valid support 9. Of these, 9 had no P3/P4 member.
