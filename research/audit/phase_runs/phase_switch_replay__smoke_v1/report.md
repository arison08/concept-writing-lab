# Block 1 ReLU switching on the partial stem (exploratory)

1 images, 200 arms, saved 24/48 px targets reused. Intervals are 97.5% paired image bootstraps. Endpoint: image-weighted phase-centered pre-ReLU6 gate MSE. Every condition uses the stem with channels [1, 3, 14, 15] restored. The switching mask is defined by the depthwise conv + BN preactivations of the control, the two isolated arms (native stems) and the superposed partial stem: a position switches when their four ReLU states are not all equal.

## Replay agreement

Recomputed gates against the saved v1 combined replay (`combined` = pair_full, `stem_only`), against the saved validation predictions (`source_*`), and native block 1 rebuilt channel by channel.

| comparison | max abs difference |
|---|---|
| v1 combined | 0 |
| v1 stem_only | 0 |
| native_decomposed_vs_native | 0 |
| source_full | 0 |
| source_isolated_gates | 0 |
| source_native | 0 |

## Engineering checks

| check | worst value |
|---|---|
| all_off_correction | 0 |
| all_on_linear_residual | 0 |
| gradient_tail_vs_from_b1 | 0 |
| mask_all_false_vs_stem_only | 0 |
| mask_all_true_vs_pair_full | 0 |
| relu_isolated_vs_additive | 0 |
| relu_superposed_vs_block1 | 0 |
| squeeze_excitation_modules_skipped | 5 |
| torch_where_vs_partial_gate | 0 |
| undriven_isolated_preact | 0 |
| undriven_superposed_preact | 0 |
| undriven_switching_positions | 0 |
| window_gradient_share_pair | 0.9377 |
| driven_outside_window | 0 |

Window (inclusive rows, cols at the 160 × 160 block 1 map) and driven positions per cell: [8, 8] rows [0, 139], cols [0, 139], 3616 driven of 19600; [8, 11] rows [0, 139], cols [13, 159], 3616 driven of 20580; [11, 8] rows [13, 159], cols [0, 139], 3616 driven of 20580; [11, 11] rows [13, 159], cols [13, 159], 3616 driven of 21609.

## Conditions

| condition | MSE | fraction of pair gain | fraction of full-stem gain |
|---|---|---|---|
| stem_only | 0.003893 [0.003893, 0.003893] | 0 (reference) | 0.1136 [0.1136, 0.1136] |
| pair_nonswitch | 0.003329 [0.003329, 0.003329] | 0.1516 [0.1516, 0.1516] | 0.2421 [0.2421, 0.2421] |
| pair_switch | 0.0004274 [0.0004274, 0.0004274] | 0.931 [0.931, 0.931] | 0.9027 [0.9027, 0.9027] |
| pair_full | 0.0001705 [0.0001705, 0.0001705] | 1 [1, 1] | 0.9612 [0.9612, 0.9612] |
| native | 5.458e-05 [5.458e-05, 5.458e-05] | 1.031 [1.031, 1.031] | 0.9876 [0.9876, 0.9876] |

Switch-only beats non-switch-only by 0.002901 [0.002901, 0.002901] MSE. Partition interaction (full pair gain minus the two parts): -0.0003076 [-0.0003076, -0.0003076].

## Remaining gap to native block 1

| condition | MSE | fraction of pair → native gap closed |
|---|---|---|
| pair_rest_switch | 5.709e-05 | 0.9783 [0.9783, 0.9783] |
| pair_rest_nonswitch | 0.0001791 | -0.07454 [-0.07454, -0.07454] |
| native | 5.458e-05 | 1 [1, 1] |

| condition | fraction of stem_only → native gain |
|---|---|
| all_switch | 0.94 [0.94, 0.94] |
| all_nonswitch | 0.1373 [0.1373, 0.1373] |
| pair_full | 0.9698 [0.9698, 0.9698] |
| native | 1 [1, 1] |

## Switching in the driven window

| channels | switching fraction | correction energy at switching positions |
|---|---|---|
| 3 | 0.1299 [0.1299, 0.1299] | 0.9135 [0.9135, 0.9135] |
| 15 | 0.1242 [0.1242, 0.1242] | 0.8682 [0.8682, 0.8682] |
| pair | 0.1271 [0.1271, 0.1271] | 0.8803 [0.8803, 0.8803] |
| rest | 0.01983 [0.01983, 0.01983] | 0.9 [0.9, 0.9] |

## Phase profile (pooled over phase A and cells)

| contrast | rel8 | switch 3 | switch 15 | energy share | stem_only | switch | nonswitch | pair | native | switch recovered |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.06 | 0.0 | 0.0909 | 0.0853 | 0.919 | 0.00095 | 8.88e-05 | 0.000815 | 1.77e-05 | 7.37e-06 | 0.924 |
| 0.06 | 1.6 | 0.0895 | 0.086 | 0.965 | 0.00154 | 0.000164 | 0.00105 | 3.29e-05 | 7.61e-06 | 0.913 |
| 0.06 | 3.2 | 0.0889 | 0.0847 | 0.95 | 0.000608 | 9.07e-05 | 0.000566 | 1.81e-05 | 5.02e-06 | 0.877 |
| 0.06 | 4.8 | 0.0921 | 0.0832 | 0.876 | 0.00122 | 0.000138 | 0.000974 | 2.83e-05 | 7.66e-06 | 0.908 |
| 0.06 | 6.4 | 0.092 | 0.0851 | 0.815 | 0.000612 | 0.000123 | 0.000473 | 2.59e-05 | 6.33e-06 | 0.835 |
| 0.12 | 0.0 | 0.169 | 0.164 | 0.872 | 0.00491 | 0.00092 | 0.00383 | 0.000339 | 0.000112 | 0.873 |
| 0.12 | 1.6 | 0.176 | 0.158 | 0.956 | 0.0101 | 0.000674 | 0.00923 | 0.000325 | 6.77e-05 | 0.964 |
| 0.12 | 3.2 | 0.171 | 0.159 | 0.922 | 0.00682 | 0.000522 | 0.00601 | 0.000286 | 0.000141 | 0.964 |
| 0.12 | 4.8 | 0.165 | 0.166 | 0.789 | 0.00649 | 0.000827 | 0.00554 | 0.000327 | 9.52e-05 | 0.919 |
| 0.12 | 6.4 | 0.165 | 0.171 | 0.739 | 0.00569 | 0.000726 | 0.0048 | 0.000305 | 9.58e-05 | 0.922 |

Spearman over 50 contrast × phase A × relative-phase bins: pair gain vs pair switching fraction 0.666, vs switch-only gain 0.992, vs non-switch gain 0.508.
