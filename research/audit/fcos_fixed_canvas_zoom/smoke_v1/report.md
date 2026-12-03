# FCOS fixed-canvas zoom

Development replay on 5 images. Zoom enlarges the entire image around the target person inside the unchanged canvas. The cycle restores original scale with two resamplings. All grids and anchors are exact across arms.

| Cohort | Zoom rescued | Cycle rescued | Difference, 95% CI |
| --- | ---: | ---: | ---: |
| resize_only | 1/2 | 0/2 | +50.0% [+50.0%, +50.0%] |

Native mean person-logit changes on original candidate locations:

- resize_only: zoom -0.187, cycle -0.533.

The resize-only stage rows include cases independently rescued by fixed-canvas zoom. B0 is the C4 input to layer4. The local arms share approximately the same image footprint. R² is relative to the full C5 transfer on selected P3/P4 logits, with recipient GroupNorm, centerness and geometry held fixed.

| Cohort | Recipient | Stage | Threshold changes | Logit R² | 95% interval |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | orig | b0_local | 1/1 | +0.946 | [+0.946, +0.946] |
| resize_only | orig | b1_local | 1/1 | +0.958 | [+0.958, +0.958] |
| resize_only | orig | b2_local | 1/1 | +0.988 | [+0.988, +0.988] |
| resize_only | orig | b3_local | 1/1 | +0.993 | [+0.993, +0.993] |
| resize_only | orig | c5_full | 1/1 | +1.000 | [+1.000, +1.000] |
| resize_only | zoom | b0_local | 1/1 | +0.880 | [+0.880, +0.880] |
| resize_only | zoom | b1_local | 0/1 | +0.967 | [+0.967, +0.967] |
| resize_only | zoom | b2_local | 1/1 | +0.988 | [+0.988, +0.988] |
| resize_only | zoom | b3_local | 1/1 | +0.995 | [+0.995, +0.995] |
| resize_only | zoom | c5_full | 1/1 | +1.000 | [+1.000, +1.000] |

C5 transfer fidelity versus native zoom logit changes: `{"orig": {"cases": 1, "r2": 0.6624996232519575, "ci": [0.6624996232519575, 0.6624996232519575]}, "zoom": {"cases": 1, "r2": 0.5441097156059177, "ci": [0.5441097156059177, 0.5441097156059177]}}`.
Grid equality checks: 4. Target boxes cropped: 0.
