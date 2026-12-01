# Early circuit search comparison

Saved 48/24 px joint targets on 46 validation images.
Lower image-weighted phase MSE is better.

| Site | Channels | Pruned set | Pruned MSE | Solo rank | Magnitude | Random mean |
|---|---:|---|---:|---:|---:|---:|
| stem | 1 | 15 | 0.000124 | 0.000124 | 0.000124 | 0.000535 |
| stem | 2 | 14, 15 | 0.000085 | 0.000114 | 0.000109 | 0.000390 |
| stem | 4 | 5, 6, 14, 15 | 0.000044 | 0.000041 | 0.000050 | 0.000432 |
| stem | 8 | 1, 2, 3, 5, 6, 9, 14, 15 | 0.000000 | 0.000040 | 0.000000 | 0.000320 |
| block1 | 1 | 15 | 0.001322 | 0.001322 | 0.001322 | 0.002562 |
| block1 | 2 | 3, 15 | 0.000667 | 0.001291 | 0.000667 | 0.002513 |
| block1 | 4 | 3, 6, 7, 15 | 0.000584 | 0.001284 | 0.000604 | 0.002169 |
| block1 | 8 | 1, 3, 4, 5, 6, 7, 14, 15 | 0.000564 | 0.001287 | 0.000568 | 0.001607 |

The JSON includes paired image-bootstrap intervals for each comparison.
