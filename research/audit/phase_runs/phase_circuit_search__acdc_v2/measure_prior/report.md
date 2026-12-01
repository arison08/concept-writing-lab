# Early circuit search comparison

Saved 32/16 px joint targets on 46 validation images.
Lower image-weighted phase MSE is better.

| Site | Channels | Pruned set | Pruned MSE | Solo rank | Magnitude | Random mean |
|---|---:|---|---:|---:|---:|---:|
| stem | 1 | 15 | 0.000141 | 0.000141 | 0.000141 | 0.001449 |
| stem | 2 | 14, 15 | 0.000097 | 0.000123 | 0.000124 | 0.001011 |
| stem | 4 | 5, 6, 14, 15 | 0.000050 | 0.000050 | 0.000063 | 0.001189 |
| stem | 8 | 1, 2, 3, 5, 6, 9, 14, 15 | 0.000001 | 0.000048 | 0.000001 | 0.000902 |
| block1 | 1 | 15 | 0.003221 | 0.003221 | 0.003221 | 0.004373 |
| block1 | 2 | 3, 15 | 0.001636 | 0.003206 | 0.001636 | 0.004271 |
| block1 | 4 | 3, 6, 7, 15 | 0.001558 | 0.003210 | 0.001565 | 0.003950 |
| block1 | 8 | 1, 3, 4, 5, 6, 7, 14, 15 | 0.001537 | 0.003204 | 0.001535 | 0.003282 |

The JSON includes paired image-bootstrap intervals for each comparison.
