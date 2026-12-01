# Early-layer replay of spatial-frequency phase mixing

This post hoc analysis reused the 46 boundary-validation images and 9,200 grating measurements from the completed transfer test. It rendered only the isolated arms and used saved joint gates as targets. Each step moves the point of superposition earlier, then runs the real detector from there.

| Where the isolated responses are added | Computation restored relative to previous row | Gate phase-profile R² | Phase MSE change [95% image bootstrap CI] |
|---|---|---:|---:|
| After block 1 | — | 0.765 | — |
| After stem Hardswish | Block 1 depthwise ReLU and its surrounding affine operations | 0.919 | −0.00289 [−0.00379, −0.00217] |
| Before stem Hardswish | Stem Hardswish | 1.000 | −0.00153 [−0.00184, −0.00127] |

The block 1 step accounted for 65% of the phase MSE reduction in this order. At contrast 0.06 its share was 82%, compared with 61% at 0.12. Those shares are descriptive and depend on the order of restoration. Block 1's convolutions, BatchNorms and residual addition are affine in inference. Its ReLU is the nonlinearity within that block.

The pre-Hardswish stem is affine, so adding the isolated responses there reconstructs the joint input up to floating-point rounding. The final row verifies that identity and the subsequent replay. The isolated gate and previously saved tap predictions match within 2.4e−7. The measured response is the fixed-cell channel 229 gate before ReLU6. The frozen block 2 transfer verdict is unchanged.

[Results](result.json) · [Manifest](manifest.json) · [Per-arm records](rows.json.gz)
