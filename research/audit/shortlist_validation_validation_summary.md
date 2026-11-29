# Frozen-shortlist validation: validation

Shortlist (frozen before validation): [229, 173, 43]. Near-zero rule: |x| < 0.05 counts as zero.
Validation: 46 reserved far-background images, 1883 matched pairs.
Full 672-channel reconstruction: max abs error 6.63e-06.

## into_inactive, dw

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.391 | 0.02 | -0.893 [-1.041, -0.748] |
| 229_alone | 1.456 | 0.02 | -0.959 [-1.113, -0.805] |
| shortlist_229_173_43 | 0.972 | 0.82 | -0.627 [-0.729, -0.529] |
- paired error difference (shortlist minus 229 alone): -0.484 [-0.545, -0.426] over 46 images

## into_inactive, dh

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.722 | 0.02 | -1.113 [-1.316, -0.918] |
| 229_alone | 1.770 | 0.02 | -1.162 [-1.373, -0.959] |
| shortlist_229_173_43 | 1.117 | 0.85 | -0.723 [-0.851, -0.602] |
- paired error difference (shortlist minus 229 alone): -0.654 [-0.736, -0.574] over 46 images

## into_active, dw

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.377 | 0.03 | +1.213 [+1.086, +1.344] |
| 229_alone | 1.717 | 0.04 | +1.501 [+1.355, +1.655] |
| shortlist_229_173_43 | 1.081 | 0.81 | +0.931 [+0.825, +1.035] |
- paired error difference (shortlist minus 229 alone): -0.636 [-0.697, -0.579] over 46 images

## into_active, dh

| prediction | abs error | sign agreement | omitted (measured - prediction) |
|---|---|---|---|
| zero | 1.743 | 0.02 | +1.517 [+1.358, +1.689] |
| 229_alone | 1.993 | 0.04 | +1.731 [+1.553, +1.920] |
| shortlist_229_173_43 | 1.161 | 0.92 | +0.980 [+0.864, +1.104] |
- paired error difference (shortlist minus 229 alone): -0.832 [-0.911, -0.758] over 46 images

Image-level intervals: 2000 cluster bootstrap resamples over images. A prediction that fails here is reported as failing.
