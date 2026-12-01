# Pixel-to-input-72 and pixel-to-width development

The 333 previously scored headroom cells on 46 boundary validation images were reused for development. Five outer folds held out entire images. Four inner image folds chose ridge regularization, computing feature scaling within each fit. The primary width target is the raw encoded change under the isolated input-72 swap, scored separately in the two oriented directions. The activation target includes all nine positions for each of the surround-only and combined arms. The scores average absolute errors within each image, then equally across images. Intervals are descriptive paired image bootstraps.

Measured activation-window replay reconstructed the width labels within 3.28e-07.

| Target | Zero | Fold constant | Pixel ridge |
|---|---:|---:|---:|
| Input 72 window MAE | 0.3724 [0.3488, 0.3993] | 0.3313 [0.3089, 0.3562] | 0.4062 [0.3842, 0.4291] |
| Type-5 width MAE | 0.2551 [0.2091, 0.3066] | 0.2528 [0.2081, 0.3029] | 0.3799 [0.3452, 0.4206] |

## Width with measured recipient activations

A predicted window from pixels gave MAE 0.2916 [0.2413, 0.3483]. Using a fold-constant window change with the same measured recipient activations gave 0.2309 [0.1822, 0.2869]. This is conditional on measured internal state.

## Regularization follow-up

Every original fold chose the strongest penalty offered. The records-only check extended the penalty grid and repeated the analysis with pooled spectra, RMS and location alone. Both models again chose the strongest penalty in every fold.

| Features | Window MAE | Width MAE |
|---|---:|---:|
| all features | 0.3326 [0.3108, 0.3575] | 0.2716 [0.2300, 0.3197] |
| spectral and rms | 0.3312 [0.3089, 0.3560] | 0.2682 [0.2275, 0.3145] |

The pixel models did not show a consistent advantage over the fold constants. These comparisons are development evidence. No separate evaluation images were opened.
