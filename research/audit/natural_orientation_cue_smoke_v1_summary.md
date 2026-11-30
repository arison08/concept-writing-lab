# Natural orientation cue for input 53 (smoke_v1)

Fit on 4 discovery images and scored on 3 disjoint validation images from the prior boundary pilot.
Photos were resized normally and contained no inserted stimuli. The validation images were used for other detector analyses.
Each image contributes 16 fixed interior cells. The outcome is mean input-53 activation over its 3×3 feature window, centered within image.

Baseline fits location, mean luminance, luminance RMS and total spectral energy at 24–48 px wavelength.
The orientation model adds one feature, (horizontal energy − vertical energy) / (horizontal energy + vertical energy).
The directional bands are within 22.5° of the corresponding stripe orientation, measured through a tapered circular aperture.
Coefficients are fitted on discovery only. MAE compares within-image activation differences, with the observed image mean removed.
This is an observational association test. [4000:5000] stayed sealed.

| Validation metric | Value |
|---|---:|
| Baseline image-weighted MAE | 0.55877 |
| Orientation image-weighted MAE | 0.46623 |
| Orientation minus baseline (95% paired image bootstrap) | -0.09254 [-0.18005, -0.00237] |
| Images with lower MAE | 3/3 |
| Fitted directional-balance slope | +0.27706 |
