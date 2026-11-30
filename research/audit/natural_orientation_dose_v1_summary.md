# Matched natural orientation dose sweep (v1)

184 top-quartile cells from 38 previously evaluated images.
Cell selection used only the available matched pixel RMS. This is a follow-up on the same image records.
Each edit arm has matched RMS. The 2× dose is capped at the shared no-clipping limit.
Primary contrast is horizontal minus vertical input-53 activation. Negative favors the orientation-removal hypothesis.
[4000:5000] stayed sealed.

| Dose | Mean RMS | Horizontal / vertical target energy change | Input 53 | Width via 229 | Full width, direct |
|---|---:|---:|---:|---:|---:|
| 0.5 | 0.00416 | -30.7% / -27.1% | -0.0000 [-0.0064, +0.0073] | +0.0014 [-0.0049, +0.0093] | +0.0118 [-0.0302, +0.0530] |
| 1.0 | 0.00832 | -53.3% / -47.7% | +0.0073 [-0.0058, +0.0214] | +0.0078 [-0.0033, +0.0232] | -0.0131 [-0.0929, +0.0612] |
| 2.0 | 0.01513 | -72.4% / -67.9% | +0.0334 [+0.0067, +0.0620] | +0.0257 [+0.0034, +0.0549] | -0.0606 [-0.1871, +0.0588] |

Intervals use paired bootstrap resampling by image.
Saved 1× response check 0.00e+00 maximum absolute error.
Mean achieved fraction of the nominal 2× edit 93.4%.
