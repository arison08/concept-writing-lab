# FCOS fixed-canvas zoom

Development replay on 93 images. Zoom enlarges the entire image around the target person inside the unchanged canvas. The cycle restores original scale with two resamplings. All grids and anchors are exact across arms.

| Cohort | Zoom rescued | Cycle rescued | Difference, 95% CI |
| --- | ---: | ---: | ---: |
| resize_only | 10/17 | 0/17 | +58.8% [+40.0%, +81.3%] |
| neither | 4/26 | 0/26 | +15.4% [+3.2%, +35.7%] |

Native mean person-logit changes on original candidate locations:

- resize_only: zoom +0.248, cycle -0.136.
- neither: zoom +0.046, cycle +0.009.

The resize-only stage rows include cases independently rescued by fixed-canvas zoom. B0 is the C4 input to layer4. The local arms share approximately the same image footprint. R² is relative to the full C5 transfer on selected P3/P4 logits, with recipient GroupNorm, centerness and geometry held fixed.

| Cohort | Recipient | Stage | Threshold changes | Logit R² | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| neither | orig | b0_local | 0/25 | +0.630 | [+0.288, +0.942] |
| neither | orig | b1_local | 0/25 | +0.673 | [+0.308, +0.966] |
| neither | orig | b2_local | 0/25 | +0.747 | [+0.429, +0.987] |
| neither | orig | b3_local | 0/25 | +0.801 | [+0.501, +0.993] |
| neither | orig | c5_full | 0/25 | +1.000 | [+1.000, +1.000] |
| neither | zoom | b0_local | 1/25 | +0.663 | [+0.273, +0.959] |
| neither | zoom | b1_local | 0/25 | +0.732 | [+0.297, +0.974] |
| neither | zoom | b2_local | 0/25 | +0.782 | [+0.423, +0.990] |
| neither | zoom | b3_local | 0/25 | +0.878 | [+0.655, +0.996] |
| neither | zoom | c5_full | 0/25 | +1.000 | [+1.000, +1.000] |
| resize_only | orig | b0_local | 3/10 | +0.953 | [+0.936, +0.965] |
| resize_only | orig | b1_local | 3/10 | +0.953 | [+0.926, +0.975] |
| resize_only | orig | b2_local | 3/10 | +0.991 | [+0.983, +0.998] |
| resize_only | orig | b3_local | 3/10 | +0.997 | [+0.993, +1.000] |
| resize_only | orig | c5_full | 3/10 | +1.000 | [+1.000, +1.000] |
| resize_only | zoom | b0_local | 7/10 | +0.891 | [+0.821, +0.978] |
| resize_only | zoom | b1_local | 5/10 | +0.919 | [+0.808, +0.980] |
| resize_only | zoom | b2_local | 7/10 | +0.989 | [+0.970, +0.995] |
| resize_only | zoom | b3_local | 7/10 | +0.998 | [+0.994, +1.000] |
| resize_only | zoom | c5_full | 7/10 | +1.000 | [+1.000, +1.000] |

C5 transfer fidelity versus native zoom logit changes: `{"orig": {"cases": 10, "r2": 0.67378952737524, "ci": [0.45266647439903995, 0.8194924108890581]}, "zoom": {"cases": 10, "r2": 0.5938535933286657, "ci": [0.3478983963528972, 0.8132530690931543]}}`.
Grid equality checks: 86. Target boxes cropped: 13.
