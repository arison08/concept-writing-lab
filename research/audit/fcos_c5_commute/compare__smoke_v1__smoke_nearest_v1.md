# Interpolation agreement: `smoke_v1` (bilinear) vs `smoke_nearest_v1` (nearest)

Both runs use identical shared support and candidates. Agreement counts are per case.

| Cohort | Recipient | Cases | Patch cells | Same better order | Same A outcome | Same B outcome | Order diff smoke_v1 | Order diff smoke_nearest_v1 | Difference | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | orig | 1 | 273 | 1 | 1 | 1 | +5.794 | +0.049 | +5.745 | [+5.745, +5.745] |
| resize_only | resize | 1 | 295 | 1 | 0 | 1 | +1.076 | +0.125 | +0.951 | [+0.951, +0.951] |
