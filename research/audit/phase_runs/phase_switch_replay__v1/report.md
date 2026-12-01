# Block 1 ReLU switching on the partial stem (exploratory)

46 images, 9200 arms, saved 24/48 px targets reused. Intervals are 97.5% paired image bootstraps. Endpoint: image-weighted phase-centered pre-ReLU6 gate MSE. Every condition uses the stem with channels [1, 3, 14, 15] restored. The switching mask is defined by the depthwise conv + BN preactivations of the control, the two isolated arms (native stems) and the superposed partial stem: a position switches when their four ReLU states are not all equal.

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
| relu_isolated_vs_additive | 0 |
| relu_superposed_vs_block1 | 0 |
| undriven_isolated_preact | 0 |
| undriven_superposed_preact | 0 |
| undriven_switching_positions | 0 |
| driven_outside_window | 0 |

Window (inclusive rows, cols at the 160 × 160 block 1 map) and driven positions per cell: [8, 8] rows [0, 139], cols [0, 139], 3616 driven of 19600; [8, 11] rows [0, 139], cols [13, 159], 3616 driven of 20580; [11, 8] rows [13, 159], cols [0, 139], 3616 driven of 20580; [11, 11] rows [13, 159], cols [13, 159], 3616 driven of 21609.

## Conditions

| condition | MSE | fraction of pair gain | fraction of full-stem gain |
|---|---|---|---|
| stem_only | 0.002603 [0.00196, 0.003458] | 0 (reference) | 0.02197 [-0.0004858, 0.04318] |
| pair_nonswitch | 0.002033 [0.001606, 0.002568] | 0.2314 [0.1674, 0.2897] | 0.236 [0.1731, 0.2918] |
| pair_switch | 0.0003639 [0.0002602, 0.0005064] | 0.9095 [0.8941, 0.9232] | 0.8633 [0.8463, 0.8777] |
| pair_full | 0.000141 [0.0001035, 0.0001906] | 1 [1, 1] | 0.947 [0.9415, 0.9523] |
| native | 4.105e-05 [3.166e-05, 5.271e-05] | 1.041 [1.036, 1.046] | 0.9846 [0.9826, 0.9865] |

Switch-only beats non-switch-only by 0.001669 [0.001331, 0.002089] MSE. Partition interaction (full pair gain minus the two parts): -0.0003466 [-0.0006131, -0.0001656].

## Remaining gap to native block 1

| condition | MSE | fraction of pair → native gap closed |
|---|---|---|
| pair_rest_switch | 6.634e-05 | 0.7469 [0.7136, 0.7911] |
| pair_rest_nonswitch | 0.0001227 | 0.1832 [0.1027, 0.2418] |
| native | 4.105e-05 | 1 [1, 1] |

| condition | fraction of stem_only → native gain |
|---|---|
| all_switch | 0.9095 [0.9004, 0.9172] |
| all_nonswitch | 0.2172 [0.152, 0.2759] |
| pair_full | 0.961 [0.9562, 0.9654] |
| native | 1 [1, 1] |

## Switching in the driven window

| channels | switching fraction | correction energy at switching positions |
|---|---|---|
| 3 | 0.1136 [0.1084, 0.1183] | 0.9241 [0.9161, 0.9306] |
| 15 | 0.1251 [0.1197, 0.1306] | 0.8693 [0.8629, 0.8751] |
| pair | 0.1194 [0.1156, 0.123] | 0.8872 [0.8828, 0.8911] |
| rest | 0.01955 [0.01839, 0.02085] | 0.857 [0.8456, 0.8681] |

## Phase profile (pooled over phase A and cells)

| contrast | rel8 | switch 3 | switch 15 | energy share | stem_only | switch | nonswitch | pair | native | switch recovered |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.06 | 0.0 | 0.0766 | 0.087 | 0.923 | 0.000705 | 8.08e-05 | 0.000558 | 2.32e-05 | 4.88e-06 | 0.915 |
| 0.06 | 1.6 | 0.0741 | 0.0884 | 0.961 | 0.000974 | 0.000103 | 0.000777 | 2.52e-05 | 5.54e-06 | 0.918 |
| 0.06 | 3.2 | 0.0748 | 0.0879 | 0.948 | 0.000805 | 8.68e-05 | 0.000655 | 2.27e-05 | 5.14e-06 | 0.918 |
| 0.06 | 4.8 | 0.0778 | 0.0863 | 0.883 | 0.000756 | 9.94e-05 | 0.000583 | 2.37e-05 | 5.21e-06 | 0.897 |
| 0.06 | 6.4 | 0.0782 | 0.0859 | 0.843 | 0.000792 | 0.000102 | 0.000605 | 2.34e-05 | 5.13e-06 | 0.897 |
| 0.12 | 0.0 | 0.15 | 0.162 | 0.873 | 0.00408 | 0.000593 | 0.00307 | 0.000256 | 7.77e-05 | 0.912 |
| 0.12 | 1.6 | 0.157 | 0.158 | 0.951 | 0.00545 | 0.000605 | 0.00448 | 0.000251 | 7.8e-05 | 0.932 |
| 0.12 | 3.2 | 0.153 | 0.16 | 0.921 | 0.00413 | 0.000696 | 0.0032 | 0.000296 | 8.46e-05 | 0.896 |
| 0.12 | 4.8 | 0.148 | 0.166 | 0.807 | 0.00388 | 0.000614 | 0.003 | 0.000245 | 7.42e-05 | 0.898 |
| 0.12 | 6.4 | 0.146 | 0.17 | 0.763 | 0.00445 | 0.000659 | 0.0034 | 0.000242 | 7.01e-05 | 0.901 |

Spearman over 50 contrast × phase A × relative-phase bins: pair gain vs pair switching fraction 0.762, vs switch-only gain 0.997, vs non-switch gain 0.895.
