# Regression channels carrying input 72’s matched-texture width effect

Exploratory replay of 333 previously scored natural–shuffle cells across 46 images. Only input 72’s window is transplanted. Directions are oriented as natural minus shuffle. Channel contributions are the per-channel post-ReLU6 interaction changes times the fixed type-5 width readout weights.

Maximum width or reconstruction error across checks 1.89e-06. Intervals are pointwise image bootstraps.

| Readout | Into shuffle | Into natural | Reciprocal mean |
|---|---:|---:|---:|
| total | +0.0966 [+0.0531, +0.1394] | +0.1407 [+0.0863, +0.1979] | +0.1186 [+0.0733, +0.1637] |
| 229 | -0.0111 [-0.0296, +0.0052] | +0.0012 [-0.0103, +0.0131] | -0.0050 [-0.0169, +0.0069] |
| other_than_229 | +0.1077 [+0.0604, +0.1549] | +0.1396 [+0.0819, +0.2002] | +0.1236 [+0.0749, +0.1730] |
| shortlist | +0.0901 [+0.0558, +0.1242] | +0.1283 [+0.0830, +0.1768] | +0.1092 [+0.0723, +0.1463] |
| magnitude_control | +0.0687 [+0.0421, +0.0970] | +0.0880 [+0.0523, +0.1261] | +0.0784 [+0.0501, +0.1083] |
| shortlist_minus_control | +0.0214 [+0.0069, +0.0364] | +0.0403 [+0.0184, +0.0622] | +0.0309 [+0.0151, +0.0468] |

## Recurring contributions in this replay

Ranks use the reciprocal image-weighted signed mean and are descriptive.

| Rank | Positive channel | Contribution | Negative channel | Contribution |
|---:|---:|---:|---:|---:|
| 1 | 173 | +0.0469 | 653 | -0.0180 |
| 2 | 484 | +0.0266 | 577 | -0.0053 |
| 3 | 43 | +0.0233 | 229 | -0.0050 |
| 4 | 596 | +0.0197 | 53 | -0.0045 |
| 5 | 101 | +0.0122 | 353 | -0.0039 |
| 6 | 255 | +0.0092 | 250 | -0.0038 |
| 7 | 285 | +0.0074 | 222 | -0.0036 |
| 8 | 621 | +0.0062 | 409 | -0.0034 |
