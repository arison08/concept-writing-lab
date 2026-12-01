# Pixel estimates of the eight starting gates

Development-only test on 333 saved cells from 46 images. Ridge models predicted probabilities for the eight initial ReLU6 linear regimes in each of four recipient–arm combinations. Five outer folds held out images and four inner image folds tuned the penalty on Brier loss. Both sensitivity estimates use training-average Hardswish slopes and the same readout weights. Width comparisons reuse the crossed donor bank and both swap directions. Intervals resample recipient images conditional on that bank. No images were opened.

| Model | Gate Brier loss | Quarter-strength width MAE |
|---|---:|---:|
| Training gate frequencies | +0.13438 [+0.11535, +0.15634] | +0.05965 [+0.05380, +0.06621] |
| Full pixel features | +0.13336 [+0.11508, +0.15437] | +0.05956 [+0.05373, +0.06600] |
| Spectral and RMS features | +0.13231 [+0.11414, +0.15340] | +0.05925 [+0.05332, +0.06565] |
| Measured gates | — | +0.02257 [+0.02011, +0.02526] |
| Zero width change | — | +0.05879 [+0.04932, +0.06873] |

Paired differences against training gate frequencies on the primary quarter-strength width readout.

- Full pixel features -0.00010 [-0.00073, +0.00055].
- Spectral and RMS features -0.00040 [-0.00180, +0.00120].
- Measured gates -0.03709 [-0.04149, -0.03305].

Measured-gate widths matched the crossed replay within 5.51e-09. Gate probability improvements under the tested pixel features did not recover the measured-gate width advantage.
