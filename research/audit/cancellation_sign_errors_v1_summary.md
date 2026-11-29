# Cancellation as a sign-error flag, into_active:dw, discovery only (v1)

Rows `research/audit/cancellation_discovery_rows_v1.json`. 1762 pairs in 46 images. Sign errors: 340 {'opposite_sign': 67, 'zero_pred_moved': 260, 'moved_pred_zero': 13}. Shortlist categories {1: 1290, 0: 285, -1: 187}, measured categories {1: 1466, -1: 258, 0: 38}. All-zero contributions: 0 (0 with a sign error). Pairs with mixed contribution signs: 1751. Flag rate 20%. Ties: fractional sharing of the remaining slots at the cutoff (expected value of random tie-break).

Discovery only. These numbers guide the protocol and do not test it. Errors with a zero prediction (|S| < 0.05) are caught by abs_sum by construction. The nonzero-prediction subset (1477 pairs, errors {'opposite_sign': 67, 'moved_pred_zero': 13}) removes that advantage.

## All pairs (all-zero r := 0)

| flag | error type | caught / errors | fraction [95% image CI] | vs abs_sum [95% CI] | tied at cutoff |
|---|---|---:|---|---|---:|
| abs_sum | any | 269.0 / 340 | 0.791 [0.748, 0.838] | – | 1 |
| abs_sum | opposite_sign | 5.0 / 67 | 0.075 [0.000, 0.208] | – | 1 |
| abs_sum | zero_involved | 264.0 / 273 | 0.967 [0.946, 0.985] | – | 1 |
| abs_sum | zero_pred_moved | 260.0 / 260 | 1.000 [1.000, 1.000] | – | 1 |
| abs_sum | moved_pred_zero | 4.0 / 13 | 0.308 [0.000, 0.500] | – | 1 |
| abs_sum | error rate among flagged | | 0.763 | | |
| cancellation | any | 207.0 / 340 | 0.609 [0.559, 0.658] | -0.182 [-0.245, -0.126] | 1 |
| cancellation | opposite_sign | 36.0 / 67 | 0.537 [0.404, 0.661] | +0.463 [+0.321, +0.600] | 1 |
| cancellation | zero_involved | 171.0 / 273 | 0.626 [0.569, 0.681] | -0.341 [-0.395, -0.287] | 1 |
| cancellation | zero_pred_moved | 167.0 / 260 | 0.642 [0.585, 0.697] | -0.358 [-0.415, -0.303] | 1 |
| cancellation | moved_pred_zero | 4.0 / 13 | 0.308 [0.067, 0.545] | +0.000 [-0.300, +0.364] | 1 |
| cancellation | error rate among flagged | | 0.587 | | |
| cancellation_2grp | any | 198.0 / 340 | 0.582 [0.545, 0.637] | -0.209 [-0.262, -0.143] | 1 |
| cancellation_2grp | opposite_sign | 37.0 / 67 | 0.552 [0.421, 0.667] | +0.478 [+0.333, +0.606] | 1 |
| cancellation_2grp | zero_involved | 161.0 / 273 | 0.590 [0.548, 0.654] | -0.377 [-0.416, -0.315] | 1 |
| cancellation_2grp | zero_pred_moved | 157.0 / 260 | 0.604 [0.563, 0.668] | -0.396 [-0.437, -0.332] | 1 |
| cancellation_2grp | moved_pred_zero | 4.0 / 13 | 0.308 [0.077, 0.556] | +0.000 [-0.286, +0.387] | 1 |
| cancellation_2grp | error rate among flagged | | 0.562 | | |

## All pairs, sensitivity (all-zero r := 1)

| flag | error type | caught / errors | fraction [95% image CI] | vs abs_sum [95% CI] | tied at cutoff |
|---|---|---:|---|---|---:|
| abs_sum | any | 269.0 / 340 | 0.791 [0.748, 0.838] | – | 1 |
| abs_sum | opposite_sign | 5.0 / 67 | 0.075 [0.000, 0.208] | – | 1 |
| abs_sum | zero_involved | 264.0 / 273 | 0.967 [0.946, 0.985] | – | 1 |
| abs_sum | zero_pred_moved | 260.0 / 260 | 1.000 [1.000, 1.000] | – | 1 |
| abs_sum | moved_pred_zero | 4.0 / 13 | 0.308 [0.000, 0.500] | – | 1 |
| abs_sum | error rate among flagged | | 0.763 | | |
| cancellation | any | 207.0 / 340 | 0.609 [0.559, 0.658] | -0.182 [-0.245, -0.126] | 1 |
| cancellation | opposite_sign | 36.0 / 67 | 0.537 [0.404, 0.661] | +0.463 [+0.321, +0.600] | 1 |
| cancellation | zero_involved | 171.0 / 273 | 0.626 [0.569, 0.681] | -0.341 [-0.395, -0.287] | 1 |
| cancellation | zero_pred_moved | 167.0 / 260 | 0.642 [0.585, 0.697] | -0.358 [-0.415, -0.303] | 1 |
| cancellation | moved_pred_zero | 4.0 / 13 | 0.308 [0.067, 0.545] | +0.000 [-0.300, +0.364] | 1 |
| cancellation | error rate among flagged | | 0.587 | | |
| cancellation_2grp | any | 198.0 / 340 | 0.582 [0.545, 0.637] | -0.209 [-0.262, -0.143] | 1 |
| cancellation_2grp | opposite_sign | 37.0 / 67 | 0.552 [0.421, 0.667] | +0.478 [+0.333, +0.606] | 1 |
| cancellation_2grp | zero_involved | 161.0 / 273 | 0.590 [0.548, 0.654] | -0.377 [-0.416, -0.315] | 1 |
| cancellation_2grp | zero_pred_moved | 157.0 / 260 | 0.604 [0.563, 0.668] | -0.396 [-0.437, -0.332] | 1 |
| cancellation_2grp | moved_pred_zero | 4.0 / 13 | 0.308 [0.077, 0.556] | +0.000 [-0.286, +0.387] | 1 |
| cancellation_2grp | error rate among flagged | | 0.562 | | |

## Nonzero predictions only (|S| >= 0.05), proposed frozen endpoint

| flag | error type | caught / errors | fraction [95% image CI] | vs abs_sum [95% CI] | tied at cutoff |
|---|---|---:|---|---|---:|
| abs_sum | any | 43.0 / 80 | 0.537 [0.432, 0.660] | – | 1 |
| abs_sum | opposite_sign | 32.0 / 67 | 0.478 [0.377, 0.625] | – | 1 |
| abs_sum | zero_involved | 11.0 / 13 | 0.846 [0.500, 1.000] | – | 1 |
| abs_sum | zero_pred_moved | 0.0 / 0 | – | – | 1 |
| abs_sum | moved_pred_zero | 11.0 / 13 | 0.846 [0.500, 1.000] | – | 1 |
| abs_sum | error rate among flagged | | 0.146 | | |
| cancellation | any | 49.0 / 80 | 0.613 [0.488, 0.721] | +0.075 [-0.123, +0.232] | 1 |
| cancellation | opposite_sign | 43.0 / 67 | 0.642 [0.494, 0.762] | +0.164 [-0.071, +0.322] | 1 |
| cancellation | zero_involved | 6.0 / 13 | 0.462 [0.200, 0.636] | -0.385 [-0.700, -0.077] | 1 |
| cancellation | zero_pred_moved | 0.0 / 0 | – | – | 1 |
| cancellation | moved_pred_zero | 6.0 / 13 | 0.462 [0.200, 0.636] | -0.385 [-0.700, -0.077] | 1 |
| cancellation | error rate among flagged | | 0.166 | | |
| cancellation_2grp | any | 48.0 / 80 | 0.600 [0.474, 0.710] | +0.062 [-0.132, +0.221] | 1 |
| cancellation_2grp | opposite_sign | 42.0 / 67 | 0.627 [0.480, 0.750] | +0.149 [-0.083, +0.308] | 1 |
| cancellation_2grp | zero_involved | 6.0 / 13 | 0.462 [0.200, 0.637] | -0.385 [-0.684, -0.071] | 1 |
| cancellation_2grp | zero_pred_moved | 0.0 / 0 | – | – | 1 |
| cancellation_2grp | moved_pred_zero | 6.0 / 13 | 0.462 [0.200, 0.637] | -0.385 [-0.684, -0.071] | 1 |
| cancellation_2grp | error rate among flagged | | 0.162 | | |

## Curve (primary rule): fraction of all sign errors caught

| flag rate | random | abs_sum | cancellation | cancellation_2grp |
|---:|---:|---:|---:|---:|
| 5% | 0.050 | 0.227 | 0.239 | 0.233 |
| 10% | 0.100 | 0.471 | 0.397 | 0.391 |
| 20% | 0.200 | 0.791 | 0.609 | 0.582 |
| 30% | 0.300 | 0.876 | 0.721 | 0.697 |
| 50% | 0.500 | 0.974 | 0.821 | 0.791 |
