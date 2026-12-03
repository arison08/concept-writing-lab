# FCOS pyramid source replay

Descriptive classification-only replay on 93 development images (primary alignment). GroupNorm, centerness and box geometry stayed fixed. P6/P7 are reported together as coarse extra levels.

| Cohort | Recipient | Path patched | Outcomes changed | Logit R² vs zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | c3 | 0/36 | +0.190 | [+0.026, +0.445] |
| neither | orig | c4 | 1/36 | +0.266 | [+0.181, +0.343] |
| neither | orig | c4_or_c5 | 0/36 | +0.797 | [+0.546, +0.952] |
| neither | orig | c5 | 0/36 | +0.608 | [+0.330, +0.799] |
| neither | orig | coarse_extra | 0/36 | +0.032 | [+0.003, +0.080] |
| neither | orig | full | 0/36 | +1.000 | [+1.000, +1.000] |
| neither | orig | lateral | 0/36 | +0.305 | [+0.114, +0.543] |
| neither | orig | top_down | 0/36 | +0.703 | [+0.465, +0.880] |
| neither | resize | c3 | 2/36 | +0.064 | [-0.010, +0.190] |
| neither | resize | c4 | 0/36 | +0.247 | [+0.075, +0.384] |
| neither | resize | c4_or_c5 | 2/36 | +0.893 | [+0.751, +0.972] |
| neither | resize | c5 | 3/36 | +0.675 | [+0.443, +0.801] |
| neither | resize | coarse_extra | 0/36 | +0.038 | [+0.005, +0.093] |
| neither | resize | full | 3/36 | +1.000 | [+1.000, +1.000] |
| neither | resize | lateral | 2/36 | +0.238 | [+0.121, +0.395] |
| neither | resize | top_down | 2/36 | +0.704 | [+0.508, +0.840] |
| resize_only | orig | c3 | 0/19 | -0.191 | [-0.351, -0.054] |
| resize_only | orig | c4 | 0/19 | +0.271 | [+0.124, +0.458] |
| resize_only | orig | c4_or_c5 | 9/19 | +0.910 | [+0.805, +0.962] |
| resize_only | orig | c5 | 9/19 | +0.757 | [+0.634, +0.838] |
| resize_only | orig | coarse_extra | 0/19 | +0.012 | [+0.000, +0.044] |
| resize_only | orig | full | 8/19 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | lateral | 1/19 | -0.110 | [-0.331, +0.168] |
| resize_only | orig | top_down | 8/19 | +0.797 | [+0.593, +0.920] |
| resize_only | resize | c3 | 0/19 | +0.036 | [+0.004, +0.071] |
| resize_only | resize | c4 | 7/19 | +0.402 | [+0.272, +0.500] |
| resize_only | resize | c4_or_c5 | 10/19 | +0.965 | [+0.942, +0.977] |
| resize_only | resize | c5 | 6/19 | +0.765 | [+0.668, +0.856] |
| resize_only | resize | coarse_extra | 0/19 | +0.008 | [+0.000, +0.028] |
| resize_only | resize | full | 10/19 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | lateral | 0/19 | +0.153 | [+0.058, +0.271] |
| resize_only | resize | top_down | 9/19 | +0.911 | [+0.809, +0.963] |

## Paired R² contrasts for resize-only cases

- orig · lateral minus top_down · -0.907 [-1.235, -0.437].
- orig · c3 minus c4_or_c5 · -1.101 [-1.288, -0.897].
- resize · lateral minus top_down · -0.757 [-0.898, -0.555].
- resize · c3 minus c4_or_c5 · -0.929 [-0.962, -0.881].

Replay checks: `{"native_pyramids": 50, "sum_max": 5.960464477539063e-08, "aligned_sum_max": 1.043081283569336e-07}`.
Candidate coverage by level: `{"resize_only|orig|0": 286, "resize_only|orig|1": 74, "resize_only|resize|0": 384, "resize_only|resize|1": 126, "resize_only|resize|2": 61, "neither|orig|0": 569, "neither|orig|1": 251, "neither|resize|0": 636, "neither|resize|1": 315, "neither|resize|2": 159, "neither|orig|2": 143, "resize_only|orig|2": 60, "resize_only|orig|3": 31, "resize_only|orig|4": 5, "resize_only|resize|3": 39, "resize_only|resize|4": 7, "neither|orig|3": 74, "neither|orig|4": 6, "neither|resize|3": 71, "neither|resize|4": 9}`.
