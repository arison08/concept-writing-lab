# FCOS pyramid source replay

Descriptive classification-only replay on 93 development images (sensitivity alignment). GroupNorm, centerness and box geometry stayed fixed. P6/P7 are reported together as coarse extra levels.

| Cohort | Recipient | Path patched | Outcomes changed | Logit R² vs zero | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | c3 | 0/27 | +0.184 | [-0.004, +0.469] |
| neither | orig | c4 | 1/27 | +0.261 | [+0.168, +0.336] |
| neither | orig | c4_or_c5 | 0/27 | +0.786 | [+0.509, +0.958] |
| neither | orig | c5 | 0/27 | +0.617 | [+0.309, +0.821] |
| neither | orig | coarse_extra | 0/27 | +0.032 | [+0.001, +0.084] |
| neither | orig | full | 0/27 | +1.000 | [+1.000, +1.000] |
| neither | orig | lateral | 0/27 | +0.307 | [+0.084, +0.566] |
| neither | orig | top_down | 0/27 | +0.676 | [+0.413, +0.880] |
| neither | resize | c3 | 1/27 | +0.058 | [-0.028, +0.206] |
| neither | resize | c4 | 0/27 | +0.241 | [+0.057, +0.394] |
| neither | resize | c4_or_c5 | 1/27 | +0.882 | [+0.718, +0.973] |
| neither | resize | c5 | 2/27 | +0.671 | [+0.397, +0.814] |
| neither | resize | coarse_extra | 0/27 | +0.044 | [+0.006, +0.109] |
| neither | resize | full | 2/27 | +1.000 | [+1.000, +1.000] |
| neither | resize | lateral | 1/27 | +0.213 | [+0.082, +0.389] |
| neither | resize | top_down | 1/27 | +0.694 | [+0.470, +0.849] |
| resize_only | orig | c3 | 0/13 | -0.174 | [-0.339, -0.022] |
| resize_only | orig | c4 | 0/13 | +0.255 | [+0.139, +0.380] |
| resize_only | orig | c4_or_c5 | 5/13 | +0.880 | [+0.717, +0.970] |
| resize_only | orig | c5 | 5/13 | +0.767 | [+0.581, +0.882] |
| resize_only | orig | coarse_extra | 0/13 | +0.018 | [+0.000, +0.065] |
| resize_only | orig | full | 4/13 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | lateral | 1/13 | +0.004 | [-0.324, +0.362] |
| resize_only | orig | top_down | 4/13 | +0.713 | [+0.438, +0.917] |
| resize_only | resize | c3 | 0/13 | +0.044 | [-0.008, +0.104] |
| resize_only | resize | c4 | 6/13 | +0.386 | [+0.212, +0.509] |
| resize_only | resize | c4_or_c5 | 5/13 | +0.958 | [+0.918, +0.977] |
| resize_only | resize | c5 | 4/13 | +0.783 | [+0.627, +0.888] |
| resize_only | resize | coarse_extra | 0/13 | +0.014 | [+0.000, +0.045] |
| resize_only | resize | full | 5/13 | +1.000 | [+1.000, +1.000] |
| resize_only | resize | lateral | 0/13 | +0.171 | [+0.039, +0.342] |
| resize_only | resize | top_down | 5/13 | +0.884 | [+0.726, +0.966] |

## Paired R² contrasts for resize-only cases

- orig · lateral minus top_down · -0.709 [-1.223, -0.107].
- orig · c3 minus c4_or_c5 · -1.054 [-1.283, -0.763].
- resize · lateral minus top_down · -0.712 [-0.922, -0.399].
- resize · c3 minus c4_or_c5 · -0.914 [-0.972, -0.829].

Replay checks: `{"native_pyramids": 46, "sum_max": 5.960464477539063e-08, "aligned_sum_max": 1.043081283569336e-07}`.
Candidate coverage by level: `{"resize_only|orig|0": 173, "resize_only|resize|0": 228, "resize_only|resize|1": 65, "neither|orig|0": 426, "neither|orig|1": 168, "neither|resize|0": 458, "neither|resize|1": 248, "neither|resize|2": 143, "neither|orig|2": 140, "resize_only|orig|1": 37, "resize_only|orig|2": 62, "resize_only|resize|2": 58, "resize_only|resize|3": 39, "resize_only|resize|4": 7, "neither|orig|3": 69, "neither|orig|4": 5, "neither|resize|3": 71, "neither|resize|4": 9, "resize_only|orig|3": 27, "resize_only|orig|4": 2}`.
