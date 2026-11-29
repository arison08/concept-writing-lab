# Channel 229 combined-then-ReLU6 test: discovery smoke (discovery_smoke)

46 discovery images, 3524 pair-directions; no evaluation image read.
Result: **PASS**.

- replay vs `upstream_swap_pilot.json`: g0 max abs 3.46e-06; by field d_gate 0.00e+00, route_dw 1.22e-07, total_dw 3.81e-06, route_dh 8.77e-08, total_dh 5.72e-06
- selection uses only the baseline and single swaps: identical with joint values hidden and shuffled in every condition: True; replayed and saved informative sets identical: True
- protocol discovery values reproduced: informative_pairs 478, informative_images 46, mae_combined 0.0071, mae_plain 0.1295, D -0.1223, Q 0.0552

These are discovery numbers. They check the code and the protocol's stated values, not generalization.

## Primary: into_inactive:dw (active donor, inactive recipient), informative pairs

- informative pairs 478 in 46 images (of 1762 pairs in 46 images; 0 images without an informative pair)
- MAE combined-then-ReLU6 +0.0071 [+0.0055, +0.0090]
- MAE plain addition +0.1295 [+0.1116, +0.1486]
- D = MAE_combined_then_ReLU6 − MAE_plain_addition = **-0.1223 [-0.1399, -0.1057]**
- Q = MAE ratio +0.055 [+0.046, +0.065]
- pre-ReLU6 interaction ε on informative pairs: signed +0.0040 [+0.0023, +0.0057], absolute +0.0071 [+0.0057, +0.0087]
- **Verdict: combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.055 <= 0.15)**

## Gate tolerance (separate check)

| configs | direction | mean ε | mean \|ε\| | mean joint gate change | \|ε\|/\|joint\| | share \|ε\|>0.05 | pass |
|---|---|---|---|---|---:|---:|---|
| target | into_inactive | +0.0044 [+0.0033, +0.0057] | +0.0064 [+0.0053, +0.0076] | +0.255 [+0.208, +0.304] | 0.017 | 0.0054 | yes |
| target | into_active | +0.0039 [+0.0029, +0.0051] | +0.0057 [+0.0047, +0.0069] | -0.374 [-0.419, -0.333] | 0.011 | 0.0054 | yes |
| control | into_inactive | +0.0004 [+0.0001, +0.0007] | +0.0016 [+0.0013, +0.0019] | +0.113 [+0.093, +0.134] | 0.003 | 0.0000 | yes |
| control | into_active | +0.0007 [+0.0004, +0.0010] | +0.0014 [+0.0012, +0.0017] | -0.123 [-0.148, -0.101] | 0.005 | 0.0000 | yes |

Gate tolerance for 53/72 (both directions, |mean ε| ≤ 0.02 and ≤ 10% of |mean joint gate change|): **passed**.

## All conditions

| configs:direction:offset | informative pairs / images | MAE combined | MAE plain | D | Q | verdict |
|---|---|---|---|---|---|---|
| target:into_inactive:dw | 478 / 46 | 0.0071 | 0.1295 | -0.1223 [-0.1399, -0.1057] | 0.055 | combined-then-ReLU6 performed better |
| target:into_inactive:dh | 478 / 46 | 0.0053 | 0.0959 | -0.0906 [-0.1036, -0.0783] | 0.055 | combined-then-ReLU6 performed better |
| target:into_active:dw | 710 / 44 | 0.0004 | 0.1562 | -0.1558 [-0.1810, -0.1344] | 0.003 | combined-then-ReLU6 performed better |
| target:into_active:dh | 710 / 44 | 0.0003 | 0.1158 | -0.1154 [-0.1341, -0.0996] | 0.003 | combined-then-ReLU6 performed better |
| control:into_inactive:dw | 245 / 40 | 0.0014 | 0.0676 | -0.0661 [-0.0768, -0.0563] | 0.021 | combined-then-ReLU6 performed better |
| control:into_inactive:dh | 245 / 40 | 0.0011 | 0.0501 | -0.0490 [-0.0569, -0.0417] | 0.021 | combined-then-ReLU6 performed better |
| control:into_active:dw | 278 / 43 | 0.0004 | 0.0658 | -0.0654 [-0.0754, -0.0557] | 0.006 | combined-then-ReLU6 performed better |
| control:into_active:dh | 278 / 43 | 0.0003 | 0.0487 | -0.0485 [-0.0559, -0.0413] | 0.006 | combined-then-ReLU6 performed better |

## Total width interaction I = joint − 53-only − 72-only (all pairs)

A small signed mean with a large absolute mean means effects that cancel across pairs.

| configs:direction:offset | mean signed I | mean \|I\| | mean joint | mean \|joint\| | ReLU6-hinge part (signed) | pre-ReLU6 residual part (signed) |
|---|---|---|---|---|---|---|
| target:into_inactive:dw | +0.0068 [-0.0113, +0.0268] | +0.1240 [+0.1098, +0.1395] | -0.852 [-1.033, -0.682] | +1.381 [+1.240, +1.533] | -0.0455 [-0.0680, -0.0243] | +0.0523 [+0.0392, +0.0679] |
| target:into_inactive:dh | +0.0138 [-0.0146, +0.0446] | +0.1756 [+0.1548, +0.1989] | -1.038 [-1.266, -0.827] | +1.686 [+1.501, +1.881] | -0.0825 [-0.1194, -0.0470] | +0.0963 [+0.0710, +0.1259] |
| target:into_active:dw | +0.0347 [+0.0110, +0.0594] | +0.1127 [+0.0951, +0.1328] | +1.212 [+1.090, +1.348] | +1.363 [+1.240, +1.494] | -0.0055 [-0.0246, +0.0115] | +0.0402 [+0.0285, +0.0555] |
| target:into_active:dh | +0.0314 [-0.0105, +0.0732] | +0.1583 [+0.1299, +0.1934] | +1.501 [+1.346, +1.665] | +1.711 [+1.557, +1.870] | -0.0421 [-0.0747, -0.0161] | +0.0734 [+0.0513, +0.1030] |
| control:into_inactive:dw | -0.0066 [-0.0184, +0.0013] | +0.0409 [+0.0331, +0.0518] | -0.226 [-0.276, -0.179] | +0.374 [+0.339, +0.413] | -0.0106 [-0.0247, -0.0016] | +0.0040 [+0.0008, +0.0077] |
| control:into_inactive:dh | -0.0136 [-0.0316, -0.0021] | +0.0531 [+0.0423, +0.0696] | -0.494 [-0.604, -0.394] | +0.842 [+0.765, +0.932] | -0.0205 [-0.0435, -0.0056] | +0.0069 [+0.0014, +0.0131] |
| control:into_active:dw | +0.0115 [+0.0066, +0.0168] | +0.0332 [+0.0276, +0.0401] | +0.172 [+0.137, +0.211] | +0.254 [+0.227, +0.284] | +0.0047 [+0.0019, +0.0077] | +0.0068 [+0.0036, +0.0107] |
| control:into_active:dh | +0.0120 [+0.0066, +0.0182] | +0.0388 [+0.0333, +0.0452] | +0.539 [+0.426, +0.663] | +0.818 [+0.730, +0.914] | +0.0013 [-0.0007, +0.0032] | +0.0107 [+0.0054, +0.0167] |

## Sign rule (informative pairs with |predicted I| ≥ 0.05)

- target:into_inactive:dw: 326 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 28, 'failures': 0}, '0.05-0.2': {'pairs': 93, 'failures': 0}, '>=0.2': {'pairs': 205, 'failures': 0}}
- target:into_inactive:dh: 301 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 24, 'failures': 0}, '0.05-0.2': {'pairs': 84, 'failures': 0}, '>=0.2': {'pairs': 193, 'failures': 0}}
- target:into_active:dw: 542 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 35, 'failures': 0}, '0.05-0.2': {'pairs': 175, 'failures': 0}, '>=0.2': {'pairs': 332, 'failures': 0}}
- target:into_active:dh: 498 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 26, 'failures': 0}, '0.05-0.2': {'pairs': 155, 'failures': 0}, '>=0.2': {'pairs': 317, 'failures': 0}}
- control:into_inactive:dw: 121 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 26, 'failures': 0}, '0.05-0.2': {'pairs': 60, 'failures': 0}, '>=0.2': {'pairs': 35, 'failures': 0}}
- control:into_inactive:dh: 95 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 20, 'failures': 0}, '0.05-0.2': {'pairs': 44, 'failures': 0}, '>=0.2': {'pairs': 31, 'failures': 0}}
- control:into_active:dw: 138 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 16, 'failures': 0}, '0.05-0.2': {'pairs': 75, 'failures': 0}, '>=0.2': {'pairs': 47, 'failures': 0}}
- control:into_active:dh: 111 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 9, 'failures': 0}, '0.05-0.2': {'pairs': 60, 'failures': 0}, '>=0.2': {'pairs': 42, 'failures': 0}}

## Checks (max abs)

- features0_explicit_vs_real: 6.20e-06
- features0_last_layer_vs_full_block: 0.00e+00
- baseline_head_explicit_vs_real: 9.54e-06
- identity_swap: 0.00e+00
- explicit_vs_real_head_change: 1.14e-05
- interaction_from_posts_vs_head: 9.73e-06
