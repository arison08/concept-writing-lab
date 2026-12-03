# Fresh-image transfer of the six-channel replay and block 1 switching (SMOKE)

1 images, 200 arms, overlapping 24/48 px pair, channel 229 pre-ReLU6 gate. Image-weighted phase-centered MSE; 97.5% paired image bootstraps.

**Verdict: transfers**

| test | estimate | interval | bar | pass |
|---|---|---|---|---|
| H1_compact_fraction | 0.9408 | [0.9408, 0.9408] | 0.8 | True |
| H2_switch_fraction | 0.935 | [0.935, 0.935] | 0.75 | True |
| H3_nonswitch_minus_switch_mse | 0.001016 | [0.001016, 0.001016] | 0.0 | True |

Validity: V1_full_vs_joint True, V2_masks True, V3_native_decomposed True, V4_sealed_predictions True, V5_complete True. Informative: I1_full_stem_gain True, I2_pair_gain True.

| check | worst |
|---|---|
| all_off_correction | 0 |
| all_on_linear_residual | 0 |
| full_vs_joint | 4.5e-06 |
| mask_all_false_vs_partial_gate_none | 0 |
| mask_all_true_vs_partial_gate_pair | 0 |
| native_decomposed_vs_native | 0 |
| relu_isolated_vs_additive | 0 |
| relu_superposed_vs_block1 | 0 |
| undriven_isolated_preact | 0 |
| undriven_superposed_preact | 0 |
| undriven_switching_positions | 0 |

## Raw MSE

| condition | MSE | R² | fraction of full-stem gain |
|---|---|---|---|
| additive | 0.001564 [0.001564, 0.001564] | 0.9083 |  |
| full | 1.065e-12 [1.065e-12, 1.065e-12] | 1 |  |
| native | 3.11e-05 [3.11e-05, 3.11e-05] | 0.9982 | 0.9801 [0.9801, 0.9801] |
| native_decomposed | 3.11e-05 [3.11e-05, 3.11e-05] | 0.9982 |  |
| pair_full | 9.259e-05 [9.259e-05, 9.259e-05] | 0.9946 | 0.9408 [0.9408, 0.9408] |
| pair_nonswitch | 0.001197 [0.001197, 0.001197] | 0.9298 | 0.2346 [0.2346, 0.2346] |
| pair_rest_nonswitch | 9.609e-05 [9.609e-05, 9.609e-05] | 0.9944 |  |
| pair_rest_switch | 3.56e-05 [3.56e-05, 3.56e-05] | 0.9979 |  |
| pair_switch | 0.0001811 [0.0001811, 0.0001811] | 0.9894 | 0.8842 [0.8842, 0.8842] |
| stem_only | 0.001454 [0.001454, 0.001454] | 0.9148 | 0.07034 [0.07034, 0.07034] |

## Pair gain and the remaining gap (descriptive)

| quantity | estimate |
|---|---|
| pair_switch fraction of pair gain | 0.935 [0.935, 0.935] |
| pair_nonswitch fraction of pair gain | 0.1887 [0.1887, 0.1887] |
| native fraction of pair gain | 1.045 [1.045, 1.045] |
| pair gain minus switch and non-switch gains | -0.0001683 [-0.0001683, -0.0001683] |
| pair_rest_switch fraction of pair → native gap | 0.9269 [0.9269, 0.9269] |
| pair_rest_nonswitch fraction of pair → native gap | -0.05698 [-0.05698, -0.05698] |

## Switching in the driven window

| channels | switching fraction | correction energy at switching positions |
|---|---|---|
| 3 | 0.1057 [0.1057, 0.1057] | 0.9215 [0.9215, 0.9215] |
| 15 | 0.1119 [0.1119, 0.1119] | 0.8683 [0.8683, 0.8683] |
| pair | 0.1088 [0.1088, 0.1088] | 0.8816 [0.8816, 0.8816] |
| rest | 0.01822 [0.01822, 0.01822] | 0.8433 [0.8433, 0.8433] |

## Phase profile (pooled over phase A and cells)

| contrast | rel8 | switch 3 | switch 15 | energy share | stem_only | switch | nonswitch | pair | native | switch recovered |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.06 | 0.0 | 0.0713 | 0.0777 | 0.919 | 0.000375 | 5.41e-05 | 0.000328 | 1.87e-05 | 2.72e-06 | 0.901 |
| 0.06 | 1.6 | 0.0691 | 0.0777 | 0.954 | 0.0007 | 5.53e-05 | 0.000539 | 1.81e-05 | 3.75e-06 | 0.945 |
| 0.06 | 3.2 | 0.069 | 0.0775 | 0.939 | 0.000498 | 7.23e-05 | 0.000476 | 1.88e-05 | 2.59e-06 | 0.888 |
| 0.06 | 4.8 | 0.0722 | 0.0755 | 0.883 | 0.000478 | 3.77e-05 | 0.000393 | 1.76e-05 | 3.28e-06 | 0.956 |
| 0.06 | 6.4 | 0.0727 | 0.075 | 0.857 | 0.000755 | 7.18e-05 | 0.000578 | 2.6e-05 | 6.97e-06 | 0.937 |
| 0.12 | 0.0 | 0.139 | 0.146 | 0.863 | 0.00269 | 0.000316 | 0.00222 | 0.000202 | 8.31e-05 | 0.954 |
| 0.12 | 1.6 | 0.145 | 0.143 | 0.936 | 0.0022 | 0.000246 | 0.00202 | 0.000161 | 4.78e-05 | 0.958 |
| 0.12 | 3.2 | 0.143 | 0.146 | 0.905 | 0.00281 | 0.000271 | 0.00243 | 0.000122 | 3.1e-05 | 0.945 |
| 0.12 | 4.8 | 0.139 | 0.149 | 0.799 | 0.00189 | 0.000271 | 0.00167 | 0.000193 | 5.58e-05 | 0.954 |
| 0.12 | 6.4 | 0.137 | 0.152 | 0.76 | 0.00214 | 0.000416 | 0.00131 | 0.000149 | 7.41e-05 | 0.866 |
