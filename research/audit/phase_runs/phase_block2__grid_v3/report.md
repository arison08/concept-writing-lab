# Block 2 replay on the independent 5×5 phase grid

46 reused discovery images, four cells per image and 18,400 joint arms at contrasts 0.06 and 0.12. The first three conditions predict the channel 229 pre-ReLU6 gate from the isolated grating responses. The last condition uses the measured joint block 1 state to verify where the remaining prediction error enters.

| Computation | Phase-profile R² | Orientation pair R² | Spatial-frequency pair R² | MSE change from preceding row [95% CI] |
|---|---:|---:|---:|---:|
| Additive block 2 output | 0.673 | 0.914 | 0.432 | — |
| Exact depthwise ReLU after additive expansion | 0.804 | 0.954 | 0.654 | −0.00286 [−0.00350, −0.00230] |
| Both ReLUs exact after additive block 1 | 0.898 | 0.986 | 0.811 | −0.00206 [−0.00243, −0.00171] |
| Both ReLUs exact after measured joint block 1 | 1.000 | 1.000 | 1.000 | −0.00222 [−0.00255, −0.00191] |

The depthwise step delivered 58% of the improvement from restoring both ReLUs in this order. With the block 2 computation fixed, the joint-input replay eliminated the remaining error, identifying what the additive approximation at block 1 leaves out. Earlier layers are still unresolved. The pair breakdown is descriptive. Intervals use a paired image bootstrap.

The replay from joint block 1 reproduced the full forward exactly. The isolated and joint readouts agreed with the frozen run within 2.4e−7. The block 2 affine projection check was within 7.2e−6. The independent grid saved fewer taps, so the earlier b1/b2 prediction-file comparisons were available only on the original grid.

[Manifest](manifest.json) · [Results](result.json) · [Per-arm records](rows.json.gz)
