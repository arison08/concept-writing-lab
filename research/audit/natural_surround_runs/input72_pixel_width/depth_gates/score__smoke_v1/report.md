# How early can the eight width gates be estimated?

**Smoke.** The capture covered two development images and passed its replay checks. Depth scoring below uses the saved development x windows as a code-path check only; it is not a depth result.

Development records only: 333 saved cells in 46 previously used boundary validation images. Five outer image folds match `pixel_gates__v1` and the crossed donor bank. Depth models use one row per unperturbed recipient-arm window (shuffle and natural recipients, S and CS arms), with the geometry-matched core window of that render at each tap predicting its own eight starting gates. Pixel models keep their saved per-cell form. Each predictor uses the same image-weighted ridge with a Brier-tuned penalty over four inner image folds. `_wide` extends the penalty grid to 1e6. All estimates use training-average Hardswish slopes. The final cohort was read only as an ID list, and [4000:5000] stayed sealed.

Saved pixel-gate estimates reproduced within 0.0e+00; measured-gate widths matched the crossed replay within 5.5e-09.

## Quarter-strength width (primary)

| Gate source | Width MAE | minus training frequencies | minus measured gates | share of measured advantage |
|---|---:|---:|---:|---:|
| prior | 0.05965 [0.05380, 0.06621] | — | — | — |
| pixel_full | 0.05956 [0.05373, 0.06600] | -0.00010 [-0.00073, +0.00055] | — | +0.00256 [-0.01489, +0.01946] |
| pixel_spectral | 0.05925 [0.05332, 0.06565] | -0.00040 [-0.00180, +0.00120] | — | +0.01086 [-0.03291, +0.04922] |
| x_saved | 0.04377 [0.03881, 0.04922] | -0.01588 [-0.01844, -0.01348] | +0.02121 [+0.01832, +0.02428] | +0.42818 [+0.38196, +0.47334] |
| x_saved_wide | 0.04377 [0.03881, 0.04922] | -0.01588 [-0.01844, -0.01348] | +0.02121 [+0.01832, +0.02428] | +0.42818 [+0.38196, +0.47334] |
| measured | 0.02257 [0.02011, 0.02526] | -0.03709 [-0.04149, -0.03305] | — | — |
| zero | 0.05879 [0.04932, 0.06873] | — | — | — |

## Gate accuracy

| Gate source | Brier | minus frequencies | Misclassified | minus frequencies |
|---|---:|---:|---:|---:|
| prior | 0.13438 [0.11535, 0.15634] | — | 0.18799 [0.15648, 0.22300] | — |
| pixel_full | 0.13336 [0.11508, 0.15437] | -0.00103 [-0.00296, +0.00075] | 0.18620 [0.15633, 0.21957] | -0.00180 [-0.00681, +0.00332] |
| pixel_spectral | 0.13231 [0.11414, 0.15340] | -0.00208 [-0.00490, +0.00082] | 0.19014 [0.15952, 0.22418] | +0.00214 [-0.00315, +0.00818] |
| x_saved | 0.07507 [0.06531, 0.08562] | -0.05931 [-0.07227, -0.04849] | 0.09562 [0.07873, 0.11397] | -0.09237 [-0.11149, -0.07594] |
| x_saved_wide | 0.07507 [0.06531, 0.08562] | -0.05931 [-0.07227, -0.04849] | 0.09562 [0.07873, 0.11397] | -0.09237 [-0.11149, -0.07594] |

## Larger changes (secondary)

| Gate source | 1× MAE | 2× MAE |
|---|---:|---:|
| prior | 0.23572 [0.21226, 0.26168] | 0.47044 [0.42267, 0.52305] |
| pixel_spectral | 0.23516 [0.21139, 0.26155] | 0.47038 [0.42315, 0.52380] |
| x_saved | 0.17355 [0.15414, 0.19569] | 0.35591 [0.31547, 0.40036] |
| x_saved_wide | 0.17355 [0.15414, 0.19569] | 0.35591 [0.31547, 0.40036] |
| measured | 0.11757 [0.10419, 0.13129] | 0.30909 [0.27342, 0.34614] |

## Cost of each activation set

Per render at 320×320, 2 CPU threads. The detector's backbone and heads total 583.2M MACs. full_map_macs is the cost of reaching the tap in an ordinary forward. window_macs_fixed_se is the cost of the core window alone when the SE gains are fixed, as in this replay; with natural SE gains, taps at or after b4 also need the full-map pooled input of every earlier SE block.

| Source | Map | Features | Full-map MACs | of x | Window MACs (fixed SE) | ms per 4 renders |
|---|---|---:|---:|---:|---:|---:|
| input | 3×320×320 (stride 1) | 6912 | 0.0M | 0.0% | 0.00M | 0.0 |
| b1 | 16×160×160 (stride 2) | 9216 | 21.3M | 6.9% | 0.52M | 8.1 |
| b3 | 24×80×80 (stride 4) | 3456 | 87.3M | 28.2% | 2.71M | 40.7 |
| b6 | 40×40×40 (stride 8) | 1440 | 146.2M | 47.1% | 19.97M | 51.7 |
| b10 | 80×20×20 (stride 16) | 720 | 208.5M | 67.2% | 78.59M | 58.5 |
| b12 | 112×20×20 (stride 16) | 1008 | 310.0M | 100.0% | 137.90M | 66.2 |
| measured gates | x + head window | 8 | 310.7M | 100.2% | 138.57M | 65.9 |
| pixel features | render crops | 1256 per cell | 0 | 0% | 0 | 3.2 per cell |

Selected penalties by fold:

```
{"1": {"pixel_full": 10000.0, "pixel_spectral": 10000.0, "x_saved": 1000.0, "x_saved_wide": 1000.0}, "2": {"pixel_full": 10000.0, "pixel_spectral": 1000.0, "x_saved": 1000.0, "x_saved_wide": 1000.0}, "3": {"pixel_full": 10000.0, "pixel_spectral": 1000.0, "x_saved": 1000.0, "x_saved_wide": 1000.0}, "4": {"pixel_full": 10000.0, "pixel_spectral": 1000.0, "x_saved": 1000.0, "x_saved_wide": 1000.0}, "5": {"pixel_full": 10000.0, "pixel_spectral": 10000.0, "x_saved": 1000.0, "x_saved_wide": 1000.0}}
```
