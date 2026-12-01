# Input-72 intervention choice at the fixed type-5 anchor

**Development evidence for choosing a fixed-anchor width edit (333 previously used cells, records only). End-to-end detection evaluation is pending.**

7,992 frozen candidate pairs over 333 cells (four recipient windows each) in 46 images. Each pair offers two input-72 patterns from other held-out donor images, rescaled to the same RMS (a quarter of the training-fold median change: 0.102, 0.099, 0.101, 0.104, 0.104 by fold). Responses are exact changes in the type-5 width offset from the local float64 head. Intervals resample recipient images and are conditional on the fixed donor bank. The pairs, scale and seed were frozen before scoring ([frozen manifest](../frozen__v1.json)). The final cohort was read only as an ID list, and [4000:5000] was not read.

Replay against the saved crossed results (max abs difference): crossed_exact 0.0e+00, crossed_average 0.0e+00, crossed_gate_only 0.0e+00, crossed_full_linear 0.0e+00, single_window_exact 5.1e-16. The run regenerated the frozen pairs from the rule and confirmed they were identical before computing any choice response.

Reading notes:

- With two candidates and linear predictors, picking the better edit for widening is the same event as picking the better edit for narrowing, so regret is identical in both directions by construction. The directions differ in whether the chosen edit moves width the intended way, and in the no-edit comparison.
- `gate_only` predicts zero for both candidates when all eight shortlist gates are closed. That happened in 41.7% of pairs (image-weighted). Those pairs are scored as a random pick, and the no-edit variant declines them.
- Regret is in encoded type-5 width units. A pair's regret is the absolute difference between its candidates when the method picks the worse one, and zero otherwise.

## Widen

| Choice | Regret (primary) | Moves width as intended | Moves width the wrong way |
|---|---:|---:|---:|
| random | 0.0267 [0.0221, 0.0317] | 36.0% [33.8%, 38.3%] | 64.0% [61.7%, 66.2%] |
| average | 0.0029 [0.0024, 0.0036] | 46.3% [43.4%, 49.4%] | 53.7% [50.6%, 56.6%] |
| gate_only | 0.0030 [0.0026, 0.0034] | 47.5% [45.0%, 50.4%] | 52.5% [49.6%, 55.0%] |
| full_linear | 0.0003 [0.0002, 0.0003] | 56.8% [54.3%, 59.6%] | 43.2% [40.4%, 45.7%] |
| better candidate (oracle) | 0 | 57.3% [54.7%, 60.0%] | — |

| Paired difference | Regret | Moves as intended |
|---|---:|---:|
| average − random | -0.0238 [-0.0290, -0.0189] | +10.3% [+8.2%, +12.2%] |
| gate_only − random | -0.0237 [-0.0289, -0.0189] | +11.5% [+10.0%, +13.0%] |
| full_linear − random | -0.0265 [-0.0314, -0.0219] | +20.8% [+20.1%, +21.6%] |
| gate_only − average | +0.0001 [-0.0004, +0.0005] | +1.3% [+0.2%, +2.4%] |
| full_linear − gate_only | -0.0027 [-0.0031, -0.0023] | +9.3% [+8.0%, +10.7%] |

With a no-edit option (edit only when the chosen candidate is predicted to help). Regret is measured against the best of the two candidates and no edit.

| Policy | Regret | Moves as intended | Moves the wrong way | Declines |
|---|---:|---:|---:|---:|
| never edit | 0.0202 [0.0162, 0.0250] | 0% | 0% | 100% |
| random, always edit | 0.0431 [0.0349, 0.0515] | 36.0% [33.8%, 38.3%] | 64.0% [61.7%, 66.2%] | 0% |
| average | 0.0037 [0.0030, 0.0045] | 38.2% [34.6%, 42.1%] | 20.6% [16.7%, 24.9%] | 41.2% [36.3%, 45.8%] |
| gate_only | 0.0030 [0.0025, 0.0035] | 29.8% [25.6%, 33.9%] | 4.4% [3.5%, 5.5%] | 65.8% [61.5%, 70.2%] |
| full_linear | 0.0003 [0.0002, 0.0005] | 55.7% [53.2%, 58.6%] | 2.2% [1.7%, 2.7%] | 42.1% [39.2%, 44.7%] |

| Paired difference (no-edit option) | Regret |
|---|---:|
| average − never_edit | -0.0165 [-0.0216, -0.0121] |
| gate_only − never_edit | -0.0172 [-0.0222, -0.0130] |
| full_linear − never_edit | -0.0198 [-0.0247, -0.0158] |
| gate_only − average | -0.0007 [-0.0013, -0.0003] |
| full_linear − gate_only | -0.0026 [-0.0031, -0.0022] |

**Neither candidate helps** in 42.7% [40.0%, 45.3%] of pairs (image-weighted): 3,416 pairs in 46 images, 0 with both responses exactly zero. On these pairs the no-edit variants declined average 70.0%, gate_only 91.6%, full_linear 95.7% and moved width the wrong way average 30.0%, gate_only 8.4%, full_linear 4.3%.

Most adverse examples (signed responses; open shortlist gates out of eight):

| Image | Cell | Recipient/arm | Donors | Exact | full_linear | gate_only | Open gates |
|---|---|---|---|---|---|---|---:|
| 95155 | (8, 11) | nat/S | [223182, 512648] | -0.6100, -0.5980 | -0.6124, -0.5997 | -0.4199, -0.4071 | 7 |
| 286507 | (14, 14) | nat/S | [223182, 457884] | -0.4616, -0.4653 | -0.4631, -0.4665 | -0.4199, -0.4197 | 7 |
| 336309 | (8, 8) | nat/S | [180135, 525083] | -0.4363, -0.5142 | -0.4395, -0.5169 | -0.3559, -0.4370 | 7 |
| 512648 | (11, 8) | nat/S | [223182, 457884] | -0.4310, -0.4347 | -0.3958, -0.3973 | -0.3011, -0.2993 | 5 |
| 525083 | (5, 14) | nat/S | [180135, 336309] | -0.4091, -0.4531 | -0.4412, -0.4888 | -0.3559, -0.4189 | 7 |
| 286507 | (14, 14) | nat/S | [1993, 311392] | -0.4166, -0.4045 | -0.4181, -0.4061 | -0.3580, -0.3521 | 7 |
| 286507 | (14, 14) | nat/S | [311392, 457884] | -0.4045, -0.4653 | -0.4061, -0.4665 | -0.3521, -0.4197 | 7 |
| 286507 | (14, 14) | nat/S | [311392, 512648] | -0.4045, -0.4463 | -0.4061, -0.4473 | -0.3521, -0.4071 | 7 |

## Narrow

| Choice | Regret (primary) | Moves width as intended | Moves width the wrong way |
|---|---:|---:|---:|
| random | 0.0267 [0.0221, 0.0317] | 64.0% [61.7%, 66.2%] | 36.0% [33.8%, 38.3%] |
| average | 0.0029 [0.0024, 0.0036] | 74.3% [71.2%, 77.2%] | 25.7% [22.8%, 28.8%] |
| gate_only | 0.0030 [0.0026, 0.0034] | 75.5% [72.8%, 78.3%] | 24.5% [21.7%, 27.2%] |
| full_linear | 0.0003 [0.0002, 0.0003] | 84.8% [82.7%, 86.9%] | 15.2% [13.1%, 17.3%] |
| better candidate (oracle) | 0 | 85.3% [83.2%, 87.3%] | — |

| Paired difference | Regret | Moves as intended |
|---|---:|---:|
| average − random | -0.0238 [-0.0290, -0.0189] | +10.3% [+8.2%, +12.2%] |
| gate_only − random | -0.0237 [-0.0289, -0.0189] | +11.5% [+10.0%, +13.0%] |
| full_linear − random | -0.0265 [-0.0314, -0.0219] | +20.8% [+20.1%, +21.6%] |
| gate_only − average | +0.0001 [-0.0004, +0.0005] | +1.3% [+0.2%, +2.4%] |
| full_linear − gate_only | -0.0027 [-0.0031, -0.0023] | +9.3% [+8.0%, +10.7%] |

With a no-edit option (edit only when the chosen candidate is predicted to help). Regret is measured against the best of the two candidates and no edit.

| Policy | Regret | Moves as intended | Moves the wrong way | Declines |
|---|---:|---:|---:|---:|
| never edit | 0.0524 [0.0423, 0.0627] | 0% | 0% | 100% |
| random, always edit | 0.0294 [0.0243, 0.0351] | 64.0% [61.7%, 66.2%] | 36.0% [33.8%, 38.3%] | 0% |
| average | 0.0037 [0.0030, 0.0045] | 68.3% [63.8%, 72.6%] | 17.8% [15.1%, 20.8%] | 13.8% [10.4%, 17.7%] |
| gate_only | 0.0052 [0.0045, 0.0059] | 47.8% [41.2%, 54.0%] | 2.2% [1.5%, 3.1%] | 50.0% [43.5%, 56.7%] |
| full_linear | 0.0003 [0.0002, 0.0004] | 84.0% [81.9%, 86.1%] | 0.8% [0.5%, 1.2%] | 15.1% [13.0%, 17.3%] |

| Paired difference (no-edit option) | Regret |
|---|---:|
| average − never_edit | -0.0487 [-0.0594, -0.0383] |
| gate_only − never_edit | -0.0472 [-0.0578, -0.0367] |
| full_linear − never_edit | -0.0520 [-0.0624, -0.0419] |
| gate_only − average | +0.0015 [+0.0007, +0.0022] |
| full_linear − gate_only | -0.0049 [-0.0056, -0.0042] |

**Neither candidate helps** in 14.7% [12.7%, 16.8%] of pairs (image-weighted): 1,176 pairs in 46 images, 0 with both responses exactly zero. On these pairs the no-edit variants declined average 47.4%, gate_only 90.6%, full_linear 95.3% and moved width the wrong way average 52.6%, gate_only 9.4%, full_linear 4.7%.

Most adverse examples (signed responses; open shortlist gates out of eight):

| Image | Cell | Recipient/arm | Donors | Exact | full_linear | gate_only | Open gates |
|---|---|---|---|---|---|---|---:|
| 384670 | (14, 14) | nat/S | [185409, 360943] | +0.3667, +0.3567 | +0.3758, +0.3650 | +0.3116, +0.3043 | 6 |
| 86755 | (14, 5) | nat/S | [185409, 360943] | +0.2815, +0.2818 | +0.3184, +0.3156 | +0.2481, +0.2451 | 4 |
| 525083 | (8, 8) | nat/CS | [189436, 417632] | +0.2389, +0.2218 | +0.2370, +0.2198 | +0.2222, +0.2096 | 5 |
| 185409 | (8, 11) | shuf/CS | [360943, 463618] | +0.3126, +0.2112 | +0.3302, +0.2149 | +0.2405, +0.1454 | 6 |
| 384670 | (8, 8) | nat/S | [185409, 360943] | +0.1936, +0.1860 | +0.1969, +0.1851 | +0.1921, +0.1835 | 4 |
| 185409 | (5, 14) | nat/CS | [360943, 463618] | +0.2942, +0.1844 | +0.2971, +0.1835 | +0.2476, +0.1536 | 6 |
| 185409 | (8, 11) | shuf/CS | [463618, 498463] | +0.2112, +0.1751 | +0.2149, +0.1752 | +0.1454, +0.1279 | 6 |
| 185409 | (14, 14) | shuf/CS | [384670, 463618] | +0.1685, +0.1917 | +0.1684, +0.1913 | +0.1283, +0.1454 | 6 |
