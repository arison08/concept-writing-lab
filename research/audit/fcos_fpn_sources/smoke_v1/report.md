# FCOS pyramid source replay

Descriptive classification-only replay on 5 development images (primary alignment). GroupNorm, centerness and box geometry stayed fixed. P6/P7 are reported together as coarse extra levels.

| Cohort | Recipient | Path patched | Outcomes changed | Logit R² vs zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | c3 | 0/2 | -0.033 | [-0.033, -0.033] |
| resize_only | orig | c4 | 0/2 | +0.079 | [+0.079, +0.079] |
| resize_only | orig | c4_or_c5 | 2/2 | +0.924 | [+0.924, +0.924] |
| resize_only | orig | c5 | 2/2 | +0.832 | [+0.832, +0.832] |
| resize_only | orig | coarse_extra | 0/2 | +0.000 | [+0.000, +0.000] |
| resize_only | orig | full | 2/2 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | lateral | 0/2 | -0.110 | [-0.110, -0.110] |
| resize_only | orig | top_down | 2/2 | +0.899 | [+0.899, +0.899] |
| resize_only | resize | c3 | 0/2 | -0.008 | [-0.008, -0.008] |
| resize_only | resize | c4 | 1/2 | +0.135 | [+0.135, +0.135] |
| resize_only | resize | c4_or_c5 | 2/2 | +0.970 | [+0.970, +0.970] |
| resize_only | resize | c5 | 1/2 | +0.875 | [+0.875, +0.875] |
| resize_only | resize | coarse_extra | 0/2 | +0.000 | [+0.000, +0.000] |
| resize_only | resize | full | 2/2 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | lateral | 0/2 | +0.116 | [+0.116, +0.116] |
| resize_only | resize | top_down | 1/2 | +0.945 | [+0.945, +0.945] |

## Paired R² contrasts for resize-only cases

- orig · lateral minus top_down · -1.009 [-1.009, -1.009].
- orig · c3 minus c4_or_c5 · -0.956 [-0.956, -0.956].
- resize · lateral minus top_down · -0.830 [-0.830, -0.830].
- resize · c3 minus c4_or_c5 · -0.978 [-0.978, -0.978].

Replay checks: `{"native_pyramids": 2, "sum_max": 5.960464477539063e-08, "aligned_sum_max": 5.960464477539063e-08}`.
Candidate coverage by level: `{"resize_only|orig|0": 34, "resize_only|orig|1": 14, "resize_only|resize|0": 57, "resize_only|resize|1": 24, "resize_only|resize|2": 3}`.
