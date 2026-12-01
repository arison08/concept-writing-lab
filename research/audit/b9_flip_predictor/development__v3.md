# Block 8–9 flip predictor: development (records only)

Records: `research/audit/spatial_trace_runs/block89_transfer__evaluation__v1` (score sha256 e9a27a97cd28), 46 validation images, 368 cells, grating conditions replay, a45, a135, p16, p48, ph90, ph180 only. Natural and shuffled rows were not loaded. No detector forward was run.

Each fold holds out one whole stimulus condition; the models are fitted to the other six condition means (ridge strength by inner leave-one-condition-out). Every cell of the held-out condition receives the model's condition-mean prediction; `+offset` adds the cell's mean deviation from the fitted conditions' means (no held-out data). Errors and sign agreement are image-weighted over held-out cells; intervals are 5,000-replicate image bootstraps, pointwise, and folds share images, so they are descriptive.

## Features per condition

| Condition | angle | period | phase | c_card | c_obl | log period | q_even | q_odd | dominant filter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| replay | 0 | 32 | 0 | +0.516 | +0.000 | +0.059 | +0.449 | -0.000 | 0°, 32 px |
| a45 | 45 | 32 | 0 | -0.000 | +0.514 | +0.058 | +0.449 | +0.000 | 45°, 32 px |
| a135 | 135 | 32 | 0 | +0.000 | -0.514 | +0.058 | +0.449 | +0.000 | 135°, 32 px |
| p16 | 0 | 16 | 0 | +0.629 | +0.000 | -0.833 | +0.015 | -0.000 | 0°, 16 px |
| p48 | 0 | 48 | 0 | +0.503 | +0.000 | +0.576 | +1.063 | -0.000 | 0°, 48 px |
| ph90 | 0 | 32 | 90 | +0.528 | +0.000 | +0.047 | -0.000 | -0.484 | 0°, 32 px |
| ph180 | 0 | 32 | 180 | +0.516 | +0.000 | +0.059 | -0.449 | +0.000 | 0°, 32 px |

## Target: block 9 reset interaction (input 53)

| Held-out condition | observed mean | positive cells | constant | params | pixels |
|---|---:|---:|---:|---:|---:|
| replay | +0.275 | 89% | +0.104 | +0.110 (λ 10.0) | +0.104 (λ 1000.0) |
| a45 | -0.065 | 40% | +0.161 | +0.161 (λ 1000.0) | +0.161 (λ 1000.0) |
| a135 | +0.044 | 57% | +0.143 | +0.146 (λ 100.0) | +0.143 (λ 1000.0) |
| p16 | +0.121 | 69% | +0.130 | +0.129 (λ 100.0) | +0.130 (λ 1000.0) |
| p48 | +0.157 | 80% | +0.124 | +0.126 (λ 100.0) | +0.124 (λ 1000.0) |
| ph90 | +0.212 | 83% | +0.115 | +0.141 (λ 10.0) | +0.115 (λ 1000.0) |
| ph180 | +0.157 | 74% | +0.124 | +0.183 (λ 10.0) | +0.124 (λ 1000.0) |

Condition level: mean |predicted − observed| and held-out conditions with the correct mean sign — constant 0.095, 6/7; params 0.090, 6/7; pixels 0.095, 6/7.

| Model | cell MAE | Δ MAE vs constant | cell sign agreement | Δ sign vs constant |
|---|---:|---:|---:|---:|
| constant | +0.190 [+0.170, +0.212] | — | +70.303% [+61.801, +78.068] | — |
| params | +0.189 [+0.170, +0.211] | -0.001 [-0.004, +0.002] | +70.303% [+61.801, +78.068] | +0.000% [+0.000, +0.000] |
| pixels | +0.190 [+0.170, +0.212] | +0.000 [+0.000, +0.000] | +70.303% [+61.801, +78.068] | +0.000% [+0.000, +0.000] |
| constant+offset | +0.121 [+0.107, +0.136] | -0.070 [-0.088, -0.053] | +79.154% [+73.718, +84.511] | +8.851% [+2.833, +16.188] |
| params+offset | +0.117 [+0.105, +0.131] | -0.073 [-0.091, -0.056] | +80.202% [+75.271, +85.016] | +9.899% [+3.998, +16.926] |
| pixels+offset | +0.121 [+0.107, +0.136] | -0.070 [-0.088, -0.053] | +79.154% [+73.718, +84.511] | +8.851% [+2.833, +16.188] |

Ceiling for any condition-level model (each condition's own observed mean): cell MAE 0.168.

Descriptive: held-out cell MAE at each fixed λ, without inner selection (unweighted over cells) — params: λ 0.01 0.232, λ 0.1 0.227, λ 1.0 0.205, λ 10.0 0.192, λ 100.0 0.190, λ 1000.0 0.190; pixels: λ 0.01 0.898, λ 0.1 0.359, λ 1.0 0.219, λ 10.0 0.193, λ 100.0 0.191, λ 1000.0 0.190.


## Target: block 9 minus block 8 (input 53)

| Held-out condition | observed mean | positive cells | constant | params | pixels |
|---|---:|---:|---:|---:|---:|
| replay | +0.756 | 100% | +0.534 | +0.534 (λ 1000.0) | +0.534 (λ 1000.0) |
| a45 | +0.395 | 100% | +0.595 | +0.598 (λ 100.0) | +0.595 (λ 1000.0) |
| a135 | +0.432 | 100% | +0.588 | +0.614 (λ 10.0) | +0.589 (λ 1000.0) |
| p16 | +0.627 | 100% | +0.556 | +0.556 (λ 100.0) | +0.556 (λ 1000.0) |
| p48 | +0.584 | 100% | +0.563 | +0.563 (λ 1000.0) | +0.562 (λ 1000.0) |
| ph90 | +0.607 | 100% | +0.559 | +0.560 (λ 1000.0) | +0.560 (λ 1000.0) |
| ph180 | +0.561 | 100% | +0.567 | +0.601 (λ 10.0) | +0.593 (λ 10.0) |

Condition level: mean |predicted − observed| and held-out conditions with the correct mean sign — constant 0.103, 7/7; params 0.113, 7/7; pixels 0.107, 7/7.

| Model | cell MAE | Δ MAE vs constant | cell sign agreement | Δ sign vs constant |
|---|---:|---:|---:|---:|
| constant | +0.158 [+0.147, +0.170] | — | +100.000% [+100.000, +100.000] | — |
| params | +0.162 [+0.151, +0.174] | +0.004 [+0.003, +0.005] | +100.000% [+100.000, +100.000] | +0.000% [+0.000, +0.000] |
| pixels | +0.158 [+0.147, +0.170] | +0.000 [-0.001, +0.001] | +100.000% [+100.000, +100.000] | +0.000% [+0.000, +0.000] |
| constant+offset | +0.122 [+0.114, +0.131] | -0.036 [-0.049, -0.023] | +100.000% [+100.000, +100.000] | +0.000% [+0.000, +0.000] |
| params+offset | +0.127 [+0.119, +0.136] | -0.030 [-0.044, -0.018] | +100.000% [+100.000, +100.000] | +0.000% [+0.000, +0.000] |
| pixels+offset | +0.123 [+0.115, +0.131] | -0.035 [-0.048, -0.022] | +100.000% [+100.000, +100.000] | +0.000% [+0.000, +0.000] |

Ceiling for any condition-level model (each condition's own observed mean): cell MAE 0.112.

Descriptive: held-out cell MAE at each fixed λ, without inner selection (unweighted over cells) — params: λ 0.01 0.224, λ 0.1 0.217, λ 1.0 0.178, λ 10.0 0.160, λ 100.0 0.158, λ 1000.0 0.158; pixels: λ 0.01 1.102, λ 0.1 0.414, λ 1.0 0.201, λ 10.0 0.160, λ 100.0 0.158, λ 1000.0 0.158.

## Reading

Under leave-one-condition-out, neither stimulus model beat the constant for either target. Inner selection chose heavy shrinkage in almost every fold, and weaker shrinkage was worse at every fixed λ. The suppressive 45° block 9 result was not predicted by any model, because in that fold the only oblique training condition is 135°, a single point. Cell-level variation within a condition (SD about 0.2) follows the image more than the stimulus: offsets learned from the other conditions lowered block 9 cell MAE by about 0.07 and raised sign agreement by about 9 points. All cells kept b9 − b8 positive, so that target's sign is trivially predicted. These seven one-factor conditions cannot validate a between-condition orientation effect; the new grid tests the frozen fits on nine unseen conditions. Intervals share images across folds and are descriptive. The v1 record contains a constant-feature bug (FFT noise standardised in the ph90 fold); v2 and v3 are identical in numbers, v3 adds the revised primary in the script.
