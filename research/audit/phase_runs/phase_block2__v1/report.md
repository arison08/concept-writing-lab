# Block 2 ReLUs and two-grating phase prediction

This CUDA replay used the same 46 discovery images, eight cells per image and 5,888 joint grating arms as the stage audit that nominated block 2. Predictions use the isolated grating arms. The jointly stimulated arm supplies the target.

| Block 2 computation | Pre-ReLU6 phase-profile R² | Phase MSE | Paired MSE change from previous row [95% CI] |
|---|---:|---:|---:|
| Additive block output | 0.576 | 0.01008 | — |
| Exact depthwise ReLU after additive expansion | 0.758 | 0.00574 | −0.00434 [−0.00524, −0.00354] |
| Exact expansion and depthwise ReLUs after additive block 1 | 0.852 | 0.00351 | −0.00222 [−0.00280, −0.00167] |

MSE differences weight images equally and resample images. In this order, the depthwise step recovers 66% of the total MSE reduction. The fraction depends on which computation is restored first. The final row reconstructs the earlier b1 prediction by design.

The grating families differ. The orientation pair gives R² 0.868 → 0.929 → 0.977. The spatial-frequency pair gives 0.268 → 0.579 → 0.721. This breakdown is descriptive.

The joint and isolated gates and the b1 and b2 predictions reproduced their saved counterparts within 2.4e−7. The affine projection accounted for the additive block output within 6.7e−6. Both nonlinearities in block 2 are ordinary ReLUs. The measured target is channel 229 before the later ReLU6. This study tests fixed cells on the exposed grid where block 2 was nominated.

[Run manifest](manifest.json) · [Numerical results](result.json) · [Per-arm records](rows.json.gz)
