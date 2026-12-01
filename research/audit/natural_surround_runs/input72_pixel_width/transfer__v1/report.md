# Pixel-to-width transfer on the previously scored cohort

Models were fitted on 46 boundary development images. This run regenerated the gated renders for 723 cells on the 100 already-scored shortlist images and used their saved widths. The proposed final cohort was outside this run. No detector forwards were needed.

| Model | Image-weighted MAE | Paired difference vs constant (95% interval) |
|---|---:|---:|
| constant | 0.2627 | — |
| zero | 0.2654 | — |
| original ridge | 0.3559 | +0.0932 [+0.0747, +0.1115] |
| strong ridge | 0.2770 | +0.0144 [+0.0064, +0.0227] |
| spectral ridge | 0.2752 | +0.0126 [+0.0053, +0.0201] |

All pixel models had greater error than the training-image median. The stronger penalty and smaller feature set narrowed the gap. Neither earned a frozen final evaluation.
