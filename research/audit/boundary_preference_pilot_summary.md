# Boundary preference of channel 229: _pilot

Images: 100 (val2017, ids[2900:3000], no overlap with earlier IDs).

## Bands (pixels from the nearest annotated boundary)

| band | cells | images | mean pre | fraction pre > 0 |
|---|---|---|---|---|
| near_boundary | 6669 | 97 | -0.735 | 0.325 |
| transition | 8397 | 97 | -0.827 | 0.290 |
| deep_interior | 5649 | 72 | -0.937 | 0.220 |
| far_background | 18085 | 92 | -0.347 | 0.412 |
| no_mask | 1200 | 3 | -0.368 | 0.368 |

## Profile by 8-pixel bin of signed distance (positive = inside)

| bin (px) | cells | images | mean pre | fraction pre > 0 |
|---|---|---|---|---|
| -48 to -40 | 1566 | 90 | -0.346 | 0.418 |
| -40 to -32 | 1741 | 91 | -0.409 | 0.386 |
| -32 to -24 | 1957 | 92 | -0.358 | 0.411 |
| -24 to -16 | 2131 | 93 | -0.470 | 0.376 |
| -16 to -8 | 2365 | 92 | -0.497 | 0.379 |
| -8 to 0 | 2815 | 95 | -0.707 | 0.318 |
| 0 to 8 | 3633 | 96 | -0.764 | 0.330 |
| 8 to 16 | 2229 | 91 | -1.168 | 0.209 |
| 16 to 24 | 1940 | 84 | -1.201 | 0.186 |
| 24 to 32 | 1145 | 72 | -0.992 | 0.225 |
| 32 to 40 | 1094 | 64 | -0.886 | 0.250 |
| 40 to 48 | 579 | 57 | -0.798 | 0.235 |
| tail: d < -48 (clipped range) | 12774 | 85 | -0.337 | 0.416 |
| tail: d >= 48 (clipped range) | 2831 | 45 | -0.963 | 0.202 |

## Window types (cross-check)

| window | cells | images | mean pre | fraction pre > 0 |
|---|---|---|---|---|
| interior | 9217 | 89 | -1.049 | 0.207 |
| crossing | 7324 | 97 | -0.755 | 0.317 |
| background | 23459 | 96 | -0.370 | 0.405 |

## Paired within-image contrasts (mean difference in pre, 95% cluster bootstrap)

- near_minus_deep_interior: +0.419 [+0.229, +0.619] over 72 images (47 with the first band higher)
- near_minus_far_background: -0.334 [-0.482, -0.192] over 92 images (28 with the first band higher)
- deep_interior_minus_far_background: -0.644 [-0.898, -0.396] over 67 images (22 with the first band higher)

## Sanity checks before scaling up

- Crops: red outline = annotated mask edge; the cell is the centre of each 64 px tile.
- Cells in the no-mask band should be the only ones with d = NaN.
- Fully interior windows should have d > 0 at their centre; fully background windows d < 0.
- Band counts per image: a band with very few cells makes its mean unreliable.
- Crops: check that near-boundary crops straddle an edge, and that counterexamples are real.

Crops: /home/aryan/Repos/wsp-replication/research/audit/boundary_crops
