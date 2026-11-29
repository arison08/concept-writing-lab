# Channel 229 combined-then-ReLU6 test: evaluation (v1)

COCO val2017 [3000:3200]: previously exposed for joint 53+72 swaps (scored in shortlist_fresh_v1 and, records only, in cancellation_frozen_v1). The 53-only, 72-only and control 40/74 swaps are new measurements, made only after this manifest freezes the protocol.
Protocol `research/channel229_causal_protocol.md` frozen in `research/audit/channel229_hinge_manifest_v1.json` (sha256 ec3f3d6e4bcf). [4000:5000] sealed: not read, and its IDs are never computed by this script.

193 images, 15338 pair-directions. Joint replay vs saved rows (max abs): gate_base 0.00e+00, gate_swap 0.00e+00, contrib_229 0.00e+00, measured 0.00e+00.
Selection unchanged with joint values hidden and shuffled: True.

## Primary: into_inactive:dw (active donor, inactive recipient), informative pairs

- informative pairs 1905 in 178 images (of 7669 pairs in 193 images; 15 images without an informative pair)
- MAE combined-then-ReLU6 +0.0075 [+0.0066, +0.0086]
- MAE plain addition +0.1254 [+0.1165, +0.1345]
- D = MAE_combined_then_ReLU6 − MAE_plain_addition = **-0.1178 [-0.1262, -0.1097]**
- Q = MAE ratio +0.060 [+0.055, +0.066]
- pre-ReLU6 interaction ε on informative pairs: signed +0.0049 [+0.0040, +0.0059], absolute +0.0072 [+0.0064, +0.0081]
- **Verdict: combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.060 <= 0.15)**

## Gate tolerance (separate check)

| configs | direction | mean ε | mean \|ε\| | mean joint gate change | \|ε\|/\|joint\| | share \|ε\|>0.05 | pass |
|---|---|---|---|---|---:|---:|---|
| target | into_inactive | +0.0046 [+0.0041, +0.0052] | +0.0062 [+0.0057, +0.0068] | +0.224 [+0.202, +0.248] | 0.021 | 0.0050 | yes |
| target | into_active | +0.0041 [+0.0035, +0.0047] | +0.0056 [+0.0050, +0.0062] | -0.351 [-0.374, -0.330] | 0.012 | 0.0049 | yes |
| control | into_inactive | +0.0002 [+0.0000, +0.0004] | +0.0016 [+0.0014, +0.0017] | +0.113 [+0.104, +0.122] | 0.002 | 0.0000 | yes |
| control | into_active | +0.0005 [+0.0003, +0.0006] | +0.0014 [+0.0013, +0.0015] | -0.114 [-0.124, -0.104] | 0.004 | 0.0000 | yes |

Gate tolerance for 53/72 (both directions, |mean ε| ≤ 0.02 and ≤ 10% of |mean joint gate change|): **passed**.

## All conditions

| configs:direction:offset | informative pairs / images | MAE combined | MAE plain | D | Q | verdict |
|---|---|---|---|---|---|---|
| target:into_inactive:dw | 1905 / 178 | 0.0075 | 0.1254 | -0.1178 [-0.1262, -0.1097] | 0.060 | combined-then-ReLU6 performed better |
| target:into_inactive:dh | 1905 / 178 | 0.0056 | 0.0929 | -0.0873 [-0.0936, -0.0813] | 0.060 | combined-then-ReLU6 performed better |
| target:into_active:dw | 2983 / 188 | 0.0006 | 0.1485 | -0.1479 [-0.1576, -0.1389] | 0.004 | combined-then-ReLU6 performed better |
| target:into_active:dh | 2983 / 188 | 0.0004 | 0.1101 | -0.1096 [-0.1168, -0.1029] | 0.004 | combined-then-ReLU6 performed better |
| control:into_inactive:dw | 1054 / 167 | 0.0017 | 0.0676 | -0.0659 [-0.0722, -0.0597] | 0.025 | combined-then-ReLU6 performed better |
| control:into_inactive:dh | 1054 / 167 | 0.0013 | 0.0501 | -0.0488 [-0.0535, -0.0443] | 0.025 | combined-then-ReLU6 performed better |
| control:into_active:dw | 1302 / 177 | 0.0005 | 0.0670 | -0.0665 [-0.0721, -0.0610] | 0.008 | combined-then-ReLU6 performed better |
| control:into_active:dh | 1302 / 177 | 0.0004 | 0.0497 | -0.0493 [-0.0534, -0.0452] | 0.008 | combined-then-ReLU6 performed better |

## Total width interaction I = joint − 53-only − 72-only (all pairs)

A small signed mean with a large absolute mean means effects that cancel across pairs.

| configs:direction:offset | mean signed I | mean \|I\| | mean joint | mean \|joint\| | ReLU6-hinge part (signed) | pre-ReLU6 residual part (signed) |
|---|---|---|---|---|---|---|
| target:into_inactive:dw | -0.0156 [-0.0267, -0.0058] | +0.1287 [+0.1184, +0.1406] | -0.811 [-0.896, -0.725] | +1.412 [+1.341, +1.485] | -0.0692 [-0.0862, -0.0540] | +0.0535 [+0.0462, +0.0625] |
| target:into_inactive:dh | -0.0149 [-0.0327, +0.0012] | +0.1820 [+0.1677, +0.1978] | -0.984 [-1.090, -0.875] | +1.704 [+1.609, +1.801] | -0.1152 [-0.1448, -0.0899] | +0.1003 [+0.0872, +0.1156] |
| target:into_active:dw | +0.0222 [+0.0091, +0.0324] | +0.1020 [+0.0930, +0.1128] | +1.225 [+1.165, +1.284] | +1.387 [+1.331, +1.443] | -0.0156 [-0.0297, -0.0057] | +0.0379 [+0.0331, +0.0428] |
| target:into_active:dh | +0.0082 [-0.0091, +0.0228] | +0.1430 [+0.1310, +0.1579] | +1.498 [+1.422, +1.571] | +1.719 [+1.650, +1.788] | -0.0602 [-0.0799, -0.0455] | +0.0684 [+0.0593, +0.0778] |
| control:into_inactive:dw | +0.0006 [-0.0027, +0.0039] | +0.0363 [+0.0333, +0.0393] | -0.221 [-0.249, -0.195] | +0.373 [+0.353, +0.396] | -0.0009 [-0.0048, +0.0031] | +0.0015 [-0.0002, +0.0030] |
| control:into_inactive:dh | -0.0018 [-0.0060, +0.0021] | +0.0477 [+0.0440, +0.0515] | -0.522 [-0.585, -0.464] | +0.883 [+0.838, +0.933] | -0.0040 [-0.0094, +0.0014] | +0.0022 [-0.0005, +0.0047] |
| control:into_active:dw | +0.0083 [+0.0049, +0.0111] | +0.0315 [+0.0288, +0.0345] | +0.182 [+0.164, +0.201] | +0.264 [+0.250, +0.280] | +0.0044 [+0.0030, +0.0057] | +0.0039 [+0.0015, +0.0060] |
| control:into_active:dh | +0.0098 [+0.0071, +0.0126] | +0.0355 [+0.0332, +0.0379] | +0.570 [+0.512, +0.632] | +0.856 [+0.809, +0.905] | +0.0036 [+0.0015, +0.0059] | +0.0062 [+0.0024, +0.0095] |

## Sign rule (informative pairs with |predicted I| ≥ 0.05)

- target:into_inactive:dw: 1250 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 128, 'failures': 0}, '0.05-0.2': {'pairs': 449, 'failures': 0}, '>=0.2': {'pairs': 673, 'failures': 0}}
- target:into_inactive:dh: 1104 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 98, 'failures': 0}, '0.05-0.2': {'pairs': 387, 'failures': 0}, '>=0.2': {'pairs': 619, 'failures': 0}}
- target:into_active:dw: 2178 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 132, 'failures': 0}, '0.05-0.2': {'pairs': 667, 'failures': 0}, '>=0.2': {'pairs': 1379, 'failures': 0}}
- target:into_active:dh: 1962 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 95, 'failures': 0}, '0.05-0.2': {'pairs': 573, 'failures': 0}, '>=0.2': {'pairs': 1294, 'failures': 0}}
- control:into_inactive:dw: 489 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 96, 'failures': 0}, '0.05-0.2': {'pairs': 270, 'failures': 0}, '>=0.2': {'pairs': 123, 'failures': 0}}
- control:into_inactive:dh: 378 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 60, 'failures': 0}, '0.05-0.2': {'pairs': 212, 'failures': 0}, '>=0.2': {'pairs': 106, 'failures': 0}}
- control:into_active:dw: 608 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 111, 'failures': 0}, '0.05-0.2': {'pairs': 337, 'failures': 0}, '>=0.2': {'pairs': 160, 'failures': 0}}
- control:into_active:dh: 465 pairs, 0 failures, image-weighted agreement 1.0000; by |g0+a+b|: {'<0.05': {'pairs': 70, 'failures': 0}, '0.05-0.2': {'pairs': 257, 'failures': 0}, '>=0.2': {'pairs': 138, 'failures': 0}}

## Checks (max abs)

- features0_explicit_vs_real: 6.68e-06
- features0_last_layer_vs_full_block: 0.00e+00
- baseline_head_explicit_vs_real: 8.58e-06
- identity_swap: 0.00e+00
- explicit_vs_real_head_change: 1.34e-05
- interaction_from_posts_vs_head: 1.16e-05
