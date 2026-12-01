# Where two-grating phase predictions lose accuracy

Post hoc audit of 18,400 unclipped joint arms across 46 discovery images. Every prediction is the saved sum of isolated responses at a tap, propagated through the remaining detector. Errors are centered within image, cell, grating pair, contrast and absolute A phase.

| Tap | Phase-profile R² | Change in phase MSE from preceding tap [95% CI] |
|---|---:|---:|
| input | 1.000 | — |
| stem_bn | 1.000 | +0.00000 [+0.00000, +0.00000] |
| b3 | 0.603 | +0.00868 [+0.00753, +0.00990] |
| b6 | 0.519 | +0.00182 [+0.00125, +0.00248] |
| b9 | 0.489 | +0.00067 [+0.00018, +0.00117] |
| b12 | 0.495 | -0.00014 [-0.00060, +0.00034] |
| proj_bn | 0.495 | +0.00000 [-0.00000, +0.00000] |

Differences are image-weighted with paired image bootstraps. Intervals are pointwise. Each difference includes interactions with errors already present at the preceding tap. It measures the cost of imposing additivity at a later stage and does not isolate a block's causal effect.

Source shard and prediction digest `64f6594ac30d2410e62c7e7c97ce19899aed579a03103e4565f05a845b03f57c`.
