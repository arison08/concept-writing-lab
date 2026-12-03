# FCOS classification tower spatial replay

Descriptive replay on 5 development images with primary alignment.
B0 is tower input. B1–B4 are outputs after each Conv–GroupNorm–ReLU block. All recipient GroupNorm moments are fixed. The teacher is the full FPN feature patch.

| Cohort | Recipient | Replay | Outcomes changed | Logit R² vs zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | b0_centers_add | 1/2 | +0.691 | [+0.691, +0.691] |
| resize_only | orig | b0_centers_remove | 1/2 | +0.655 | [+0.655, +0.655] |
| resize_only | orig | b0_neighbors_add | 2/2 | +0.815 | [+0.815, +0.815] |
| resize_only | orig | b0_neighbors_remove | 0/2 | +0.259 | [+0.259, +0.259] |
| resize_only | orig | b1_centers_add | 1/2 | +0.639 | [+0.639, +0.639] |
| resize_only | orig | b1_centers_remove | 1/2 | +0.656 | [+0.656, +0.656] |
| resize_only | orig | b1_neighbors_add | 1/2 | +0.797 | [+0.797, +0.797] |
| resize_only | orig | b1_neighbors_remove | 0/2 | +0.306 | [+0.306, +0.306] |
| resize_only | orig | b2_centers_add | 1/2 | +0.680 | [+0.680, +0.680] |
| resize_only | orig | b2_centers_remove | 0/2 | +0.509 | [+0.509, +0.509] |
| resize_only | orig | b2_neighbors_add | 1/2 | +0.915 | [+0.915, +0.915] |
| resize_only | orig | b2_neighbors_remove | 0/2 | +0.308 | [+0.308, +0.308] |
| resize_only | orig | b3_centers_add | 1/2 | +0.804 | [+0.804, +0.804] |
| resize_only | orig | b3_centers_remove | 0/2 | +0.477 | [+0.477, +0.477] |
| resize_only | orig | b3_neighbors_add | 2/2 | +0.952 | [+0.952, +0.952] |
| resize_only | orig | b3_neighbors_remove | 0/2 | +0.199 | [+0.199, +0.199] |
| resize_only | orig | b4_centers_add | 2/2 | +0.876 | [+0.876, +0.876] |
| resize_only | orig | b4_centers_remove | 0/2 | +0.330 | [+0.330, +0.330] |
| resize_only | orig | b4_neighbors_add | 2/2 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | b4_neighbors_remove | 0/2 | +0.000 | [+0.000, +0.000] |
| resize_only | orig | tap_center_add | 0/2 | +0.239 | [+0.239, +0.239] |
| resize_only | orig | tap_ring_add | 1/2 | +0.976 | [+0.976, +0.976] |
| resize_only | orig | teacher | 2/2 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | b0_centers_add | 1/2 | +0.827 | [+0.827, +0.827] |
| resize_only | resize | b0_centers_remove | 0/2 | +0.242 | [+0.242, +0.242] |
| resize_only | resize | b0_neighbors_add | 2/2 | +0.968 | [+0.968, +0.968] |
| resize_only | resize | b0_neighbors_remove | 0/2 | +0.063 | [+0.063, +0.063] |
| resize_only | resize | b1_centers_add | 1/2 | +0.852 | [+0.852, +0.852] |
| resize_only | resize | b1_centers_remove | 0/2 | +0.256 | [+0.256, +0.256] |
| resize_only | resize | b1_neighbors_add | 2/2 | +0.975 | [+0.975, +0.975] |
| resize_only | resize | b1_neighbors_remove | 0/2 | +0.038 | [+0.038, +0.038] |
| resize_only | resize | b2_centers_add | 1/2 | +0.842 | [+0.842, +0.842] |
| resize_only | resize | b2_centers_remove | 1/2 | +0.256 | [+0.256, +0.256] |
| resize_only | resize | b2_neighbors_add | 2/2 | +0.963 | [+0.963, +0.963] |
| resize_only | resize | b2_neighbors_remove | 0/2 | +0.051 | [+0.051, +0.051] |
| resize_only | resize | b3_centers_add | 1/2 | +0.869 | [+0.869, +0.869] |
| resize_only | resize | b3_centers_remove | 1/2 | +0.247 | [+0.247, +0.247] |
| resize_only | resize | b3_neighbors_add | 2/2 | +0.985 | [+0.985, +0.985] |
| resize_only | resize | b3_neighbors_remove | 0/2 | +0.046 | [+0.046, +0.046] |
| resize_only | resize | b4_centers_add | 2/2 | +0.913 | [+0.913, +0.913] |
| resize_only | resize | b4_centers_remove | 0/2 | +0.247 | [+0.247, +0.247] |
| resize_only | resize | b4_neighbors_add | 2/2 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | b4_neighbors_remove | 0/2 | +0.000 | [+0.000, +0.000] |
| resize_only | resize | tap_center_add | 1/2 | +0.241 | [+0.241, +0.241] |
| resize_only | resize | tap_ring_add | 1/2 | +0.977 | [+0.977, +0.977] |
| resize_only | resize | teacher | 2/2 | +1.000 | [+1.000, +1.000] |

Checks: `{"levels": 40, "full_support_max": 0.0, "outside_support_max": 0.0, "tap_sum_max": 5.551115123125783e-16, "native_tap_difference_max": 0.0003680367094243131}`.
