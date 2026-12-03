# Interpolation agreement: `primary_v1` (bilinear) vs `nearest_v1` (nearest)

Both runs use identical shared support and candidates. Agreement counts are per case.

| Cohort | Recipient | Cases | Patch cells | Same better order | Same A outcome | Same B outcome | Order diff primary_v1 | Order diff nearest_v1 | Difference | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| neither | orig | 33 | 6666 | 22 | 33 | 33 | +0.233 | +0.179 | +0.054 | [-0.127, +0.264] |
| neither | resize | 31 | 7445 | 21 | 29 | 30 | +0.094 | +0.085 | +0.009 | [-0.049, +0.106] |
| resize_only | orig | 17 | 3391 | 10 | 14 | 16 | +1.395 | +0.133 | +1.262 | [-0.083, +4.059] |
| resize_only | resize | 16 | 3569 | 10 | 11 | 15 | +0.473 | +0.002 | +0.470 | [-0.008, +1.045] |
