# Where two-grating phase predictions lose accuracy

Post hoc audit of 5,888 unclipped joint arms across 46 discovery images. Every prediction is the saved sum of isolated responses at a tap, propagated through the remaining detector. Errors are centered within image, cell, grating pair, contrast and absolute A phase.

| Tap | Phase-profile R² | Change in phase MSE from preceding tap [95% CI] |
|---|---:|---:|
| input | 1.000 | — |
| stem_bn | 1.000 | +0.00000 [+0.00000, +0.00000] |
| b0 | 0.943 | +0.00134 [+0.00115, +0.00156] |
| b1 | 0.852 | +0.00217 [+0.00182, +0.00254] |
| b2 | 0.576 | +0.00657 [+0.00559, +0.00766] |
| b3 | 0.484 | +0.00218 [+0.00165, +0.00275] |
| b4 | 0.491 | -0.00017 [-0.00127, +0.00088] |
| b5 | 0.450 | +0.00097 [+0.00035, +0.00160] |
| b6 | 0.368 | +0.00194 [+0.00143, +0.00245] |
| b7 | 0.362 | +0.00014 [-0.00059, +0.00088] |
| b8 | 0.359 | +0.00008 [-0.00034, +0.00053] |
| b9 | 0.353 | +0.00015 [-0.00012, +0.00042] |
| b10 | 0.286 | +0.00158 [+0.00092, +0.00235] |
| b11 | 0.352 | -0.00155 [-0.00218, -0.00097] |
| b12 | 0.364 | -0.00030 [-0.00074, +0.00013] |
| proj_bn | 0.364 | -0.00000 [-0.00000, +0.00000] |

Differences are image-weighted with paired image bootstraps. Intervals are pointwise. Each difference includes interactions with errors already present at the preceding tap. It measures the cost of imposing additivity at a later stage and does not isolate a block's causal effect.

Source shard and prediction digest `be53e4e9580f72f9df98db0e2f138ebbd021953e97a4dec7b80132da3c1557d6`.
