# Input 53 interaction after independent boundary resets

Discovery-only comparison on 368 cells from 46 images. Every arm starts from the full-receptive-field additive block 3 replay, with the same five fixed SE gain vectors. Each reset restores additivity at one later boundary and leaves the subsequent computation intact. Intervals are pointwise image-bootstrap intervals.

Maximum baseline replay error 0. Maximum absolute input-53 interaction after block 12 reset 3.87e-07.

Unmodified additive replay -1.1603 [-1.2222, -1.0985]. Negative interactions indicate suppression.

| Reset | Input 53 interaction | Change from baseline | Fraction of baseline |
|---|---:|---:|---:|
| b4 | -1.1194 [-1.1745, -1.0629] | +0.0409 [+0.0168, +0.0646] | +0.9648 [+0.9453, +0.9852] |
| b5 | -1.0515 [-1.1099, -0.9925] | +0.1088 [+0.0800, +0.1374] | +0.9062 [+0.8831, +0.9298] |
| b6 | -0.5294 [-0.6048, -0.4530] | +0.6309 [+0.5604, +0.7003] | +0.4563 [+0.4013, +0.5127] |
| b7 | -0.9722 [-1.0326, -0.9088] | +0.1881 [+0.1431, +0.2330] | +0.8379 [+0.8017, +0.8746] |
| b8 | -0.5290 [-0.5882, -0.4690] | +0.6313 [+0.5633, +0.6990] | +0.4559 [+0.4078, +0.5035] |
| b9 | +0.2596 [+0.2021, +0.3144] | +1.4199 [+1.3533, +1.4887] | -0.2237 [-0.2788, -0.1708] |
| b10 | +0.7502 [+0.6935, +0.8056] | +1.9105 [+1.8415, +1.9830] | -0.6466 [-0.7165, -0.5807] |
| b11 | +0.3888 [+0.3317, +0.4460] | +1.5491 [+1.4840, +1.6158] | -0.3351 [-0.3960, -0.2783] |
| b12 | +0.0000 [-0.0000, +0.0000] | +1.1603 [+1.0985, +1.2222] | -0.0000 [-0.0000, +0.0000] |

## Paired contrasts between independent resets

- b7 minus b6 -0.4428 [-0.5046, -0.3828].
- b9 minus b8 +0.7886 [+0.7481, +0.8302].
- b11 minus b9 +0.1293 [+0.0730, +0.1852].

The adjacent comparisons are descriptive. They compare distinct interventions at distinct boundaries. The receptive-field geometry targets the input-53 3×3 readout. The saved head readouts are exploratory.
