# Frozen-shortlist validation: residual_fit_v1

Shortlist (frozen before validation): [229, 173, 43]. Near-zero rule: |x| < 0.05 counts as zero.
Discovery: 46 far-background images, 1762 matched pairs.
Full 672-channel reconstruction: max abs error 8.22e-06.

| Condition | Direction-only baseline | Shortlist residual correction |
|---|---:|---:|
| into_inactive:dw | -0.7941 | -0.5174 |
| into_inactive:dh | -0.8399 | -0.5398 |
| into_active:dw | +1.0624 | +0.8632 |
| into_active:dh | +1.3366 | +0.8442 |

## into_inactive, dw

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.381 | 0.02 | -0.852 [-1.025, -0.681] |
| 229_alone | 1.462 | 0.02 | -0.934 [-1.118, -0.751] |
| shortlist_229_173_43 | 0.971 | 0.82 | -0.595 [-0.714, -0.477] |
- paired error difference (shortlist minus 229 alone): -0.492 [-0.565, -0.423] over 46 images

## into_inactive, dh

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.686 | 0.02 | -1.038 [-1.255, -0.818] |
| 229_alone | 1.746 | 0.02 | -1.098 [-1.324, -0.875] |
| shortlist_229_173_43 | 1.080 | 0.85 | -0.656 [-0.792, -0.520] |
- paired error difference (shortlist minus 229 alone): -0.666 [-0.768, -0.572] over 46 images

## into_active, dw

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.363 | 0.02 | +1.212 [+1.090, +1.351] |
| 229_alone | 1.715 | 0.03 | +1.513 [+1.362, +1.683] |
| shortlist_229_173_43 | 1.075 | 0.80 | +0.937 [+0.840, +1.044] |
- paired error difference (shortlist minus 229 alone): -0.640 [-0.702, -0.581] over 46 images

## into_active, dh

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.711 | 0.02 | +1.501 [+1.350, +1.667] |
| 229_alone | 1.969 | 0.03 | +1.724 [+1.550, +1.915] |
| shortlist_229_173_43 | 1.130 | 0.93 | +0.963 [+0.864, +1.073] |
- paired error difference (shortlist minus 229 alone): -0.840 [-0.926, -0.761] over 46 images

Image-level intervals: 2000 cluster bootstrap resamples over images. A prediction that fails here is reported as failing.
