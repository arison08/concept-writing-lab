# Block 2 spatial-frequency transfer to separate images

The frozen protocol ran the 32 px and 16 px horizontal grating pair on the 5×5 phase grid, at contrasts 0.06 and 0.12. The test covered 9,200 joint stimuli at four fixed cells on 46 validation images with zero overlap with development. The images had been used in earlier detector studies.

| Computation | Pre-ReLU6 phase-profile R² | Phase MSE | Paired MSE change [95% CI] |
|---|---:|---:|---:|
| Add isolated responses at block 2 output | 0.199 | 0.01508 | — |
| Compute the depthwise ReLU exactly | 0.565 | 0.00820 | −0.00688 [−0.00875, −0.00535] |
| Compute both block 2 ReLUs exactly | 0.765 | 0.00443 | −0.00378 [−0.00516, −0.00280] |
| Replay from measured joint block 1 | 1.000 | <1e−15 | Accounting check |

Both ReLU steps lowered phase MSE according to the frozen paired image-bootstrap tests. Together they reduced it by 71%. The both-ReLU model missed the frozen R² bar of 0.80, so the composite verdict did not pass. On the same spatial-frequency pair in development, both ReLUs reached 0.811.

The prediction uses the summed response at block 1. Replacing it with the measured joint state removes the remaining error, locating the residual at or before block 1. This is a check on the fixed-cell gate computation. All replay checks passed, with maximum absolute error 7.16e−6.

[Protocol](../../../phase_protocols/phase_block2_image_transfer.toml) · [Run manifest](manifest.json) · [Numerical results](result.json)
