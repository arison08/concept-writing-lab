# Boundary preference of channel 229: _smoke2

Images: 3 (val2017, ids[2900:3000], no overlap with earlier IDs).

## Bands (pixels from the nearest annotated boundary)

| band | cells | images | mean pre | fraction pre > 0 |
|---|---|---|---|---|
| near_boundary | 177 | 2 | -1.644 | 0.169 |
| transition | 187 | 2 | -1.514 | 0.214 |
| deep_interior | 10 | 1 | -2.183 | 0.100 |
| far_background | 426 | 2 | -0.418 | 0.380 |
| no_mask | 400 | 1 | -0.490 | 0.338 |

## Profile by 8-pixel bin of signed distance (positive = inside)

| bin (px) | cells | images | mean pre | fraction pre > 0 |
|---|---|---|---|---|
| -48 to -40 | 23 | 2 | +0.134 | 0.609 |
| -40 to -32 | 27 | 2 | -0.207 | 0.444 |
| -32 to -24 | 38 | 2 | -0.464 | 0.421 |
| -24 to -16 | 64 | 2 | -1.137 | 0.297 |
| -16 to -8 | 74 | 2 | -1.176 | 0.243 |
| -8 to 0 | 93 | 2 | -1.488 | 0.215 |
| 0 to 8 | 83 | 2 | -1.815 | 0.120 |
| 8 to 16 | 33 | 2 | -2.206 | 0.061 |
| 16 to 24 | 17 | 2 | -3.089 | 0.059 |
| 24 to 32 | 8 | 1 | -2.175 | 0.125 |
| 32 to 40 | 2 | 1 | -2.216 | 0.000 |
| tail: d < -48 (clipped range) | 338 | 2 | -0.467 | 0.355 |

## Window types (cross-check)

| window | cells | images | mean pre | fraction pre > 0 |
|---|---|---|---|---|
| interior | 53 | 2 | -2.665 | 0.057 |
| crossing | 190 | 2 | -1.613 | 0.168 |
| background | 957 | 3 | -0.546 | 0.348 |

## Paired within-image contrasts (mean difference in pre, 95% cluster bootstrap)

- near_minus_deep_interior: +0.440 [+0.440, +0.440] over 1 images (1 with the first band higher)
- near_minus_far_background: -1.201 [-1.837, -0.564] over 2 images (0 with the first band higher)
- deep_interior_minus_far_background: -2.277 [-2.277, -2.277] over 1 images (0 with the first band higher)

## Sanity checks before scaling up

- Crops: red outline = annotated mask edge; the cell is the centre of each 64 px tile.
- Cells in the no-mask band should be the only ones with d = NaN.
- Fully interior windows should have d > 0 at their centre; fully background windows d < 0.
- Band counts per image: a band with very few cells makes its mean unreliable.
- Crops: check that near-boundary crops straddle an edge, and that counterexamples are real.

Crops: /home/aryan/Repos/wsp-replication/research/audit/boundary_crops
