# Channel-229 fixed-anchor width route on the saved 24/48 px replay

46 images, 9200 arms, records only (CPU). Width route = 1.164602 × ReLU6(gate) at the level-0 type-5 anchor, as a response to the measured control arm. 95% paired image bootstraps. Open means pre-ReLU6 gate > 0.

Measured gate open in 0.3542 [0.26, 0.453] of arms (control 0.3478); saturated arms 0. Full stem vs measured gate max abs 6.6e-06.

## Width response

| condition | mean response | bias vs measured | MAE | phase-centered MSE | fraction of full gain |
|---|---|---|---|---|---|
| measured | 0.023 [-0.004819, 0.05286] | | | | |
| additive | 0.02479 | 0.001794 [-0.0004665, 0.004186] | 0.01774 [0.01294, 0.02289] | 0.001063 | 0 [0, 0] |
| stem_only | 0.02508 | 0.002087 [-0.0001324, 0.00448] | 0.01769 [0.0129, 0.02289] | 0.001044 | 0.01778 [-0.003158, 0.03909] |
| compact | 0.02205 | -0.0009469 [-0.001637, -0.0003242] | 0.003994 [0.002838, 0.005304] | 6.486e-05 | 0.939 [0.9305, 0.9475] |
| native | 0.02251 | -0.0004918 [-0.0008055, -0.0002065] | 0.002115 [0.001509, 0.002796] | 1.814e-05 | 0.9829 [0.9806, 0.9849] |
| full | 0.023 | 9.696e-09 [-6.094e-09, 2.695e-08] | 3.76e-07 [2.762e-07, 4.807e-07] | 5.092e-13 | 1 [1, 1] |

Paired MAE differences (compact minus reference): additive -0.01374 [-0.01766, -0.01008]; stem_only -0.0137 [-0.01765, -0.01003]; native 0.001879 [0.0013, 0.002532]. Compact MAE recovers 0.7748 [0.7583, 0.793] of the additive-to-full MAE gain. Phase-centered MSE, compact minus native: 4.673e-05 [2.762e-05, 7.208e-05].

## Gate open/closed agreement with the measured joint gate

| condition | agreement | open/open | open/closed | closed/open | closed/closed | crossings detected | false crossings |
|---|---|---|---|---|---|---|---|
| additive | 0.9839 [0.978, 0.9893] | 3210 | 99 | 49 | 5842 | 751 / 809 | 90 |
| stem_only | 0.9841 [0.9783, 0.9895] | 3210 | 97 | 49 | 5844 | 753 / 809 | 90 |
| compact | 0.9968 [0.9952, 0.9983] | 3238 | 8 | 21 | 5933 | 796 / 809 | 16 |
| native | 0.9983 [0.9973, 0.9991] | 3248 | 5 | 11 | 5936 | 802 / 809 | 9 |
| full | 1 [1, 1] | 3259 | 0 | 0 | 5941 | 809 / 809 | 0 |

Rows are predicted state by measured state. A crossing is an arm whose measured state differs from its control.

Compact width error by gate state: both_closed 5933 arms, 0 of squared error; both_open 3238 arms, 0.9909 of squared error; state_disagrees 29 arms, 0.009072 of squared error.

## Phase profile (pooled over phase A and cells)

| contrast | rel8 | open measured | open compact | response measured | response compact | centered sq additive | compact | native |
|---|---|---|---|---|---|---|---|---|
| 0.06 | 0.0 | 0.335 | 0.335 | 0.0169 | 0.017 | 0.000309 | 9.24e-06 | 2.11e-06 |
| 0.06 | 1.6 | 0.347 | 0.347 | 0.0183 | 0.0182 | 0.000351 | 1.12e-05 | 2.29e-06 |
| 0.06 | 3.2 | 0.338 | 0.338 | 0.0157 | 0.0155 | 0.000321 | 9.34e-06 | 2.12e-06 |
| 0.06 | 4.8 | 0.35 | 0.35 | 0.0192 | 0.0189 | 0.00033 | 9.47e-06 | 2.05e-06 |
| 0.06 | 6.4 | 0.349 | 0.347 | 0.023 | 0.0228 | 0.000354 | 9.07e-06 | 1.83e-06 |
| 0.12 | 0.0 | 0.365 | 0.363 | 0.0288 | 0.0274 | 0.0016 | 0.000118 | 3.29e-05 |
| 0.12 | 1.6 | 0.359 | 0.355 | 0.0248 | 0.0236 | 0.00233 | 0.000108 | 3.45e-05 |
| 0.12 | 3.2 | 0.357 | 0.355 | 0.0188 | 0.0174 | 0.00146 | 0.000133 | 4.11e-05 |
| 0.12 | 4.8 | 0.367 | 0.365 | 0.0264 | 0.0241 | 0.00183 | 0.000126 | 3.03e-05 |
| 0.12 | 6.4 | 0.376 | 0.373 | 0.0381 | 0.0356 | 0.00174 | 0.000114 | 3.21e-05 |

## Full-head encoded width audit

650 saved records name the 24/48 px pair; box-offset fields found in: none. The same search finds ['readout_keys', 'L0t5:dw', 'route229', 'dw"'] in the 32/16 px record `research/audit/phase_runs/phase_block2_image_transfer__validation__unseen_v1`. Full-head width for these 24/48 px arms is not saved.

## Sister arms: 32/16 px, same images, cells, contrasts and phase grid (not the 24/48 px arms)

9200 arms. Saved route reproduces w × ReLU6(gate) within 1.863e-07; joint gates match the saved 32/16 px targets within 0.

- Full-head type-5 dw response 0.04218 [-0.1617, 0.2368]; channel-229 route 0.00529 [-0.03628, 0.04891]; other 671 channels 0.03689 [-0.1801, 0.2527].
- Raw variance of the full-head response accounted for by the route: -0.1708.
- Phase-centered RMS: full head 0.3525, route 0.09132, other channels 0.3875; route R² for the full-head phase profile -0.2087 [-0.3249, -0.1121], correlation -0.2732.
