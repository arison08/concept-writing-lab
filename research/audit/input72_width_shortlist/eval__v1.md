# Input 72 width effect: fixed eight-channel shortlist (exploratory, records only)

**Exploratory.** These 333 natural/shuffle texture pairs on 46 previously used validation images were already scored for the headroom detector test, the width-route replay and the width-channel decomposition. Nothing was refitted, no image or model was loaded, and both channel lists are the frozen ones.

Source `research/audit/natural_surround_runs/headroom_width_channels__v1` (manifest sha256 0cc830fa15ec).

## Checks before scoring

- Coverage: 333 unique cells across 46 images; missing shards none; 672 channels per direction: True.
- Lists equal the frozen lists: shortlist True, control True.
- 672-channel sum minus measured width change: max |Δ| 1.89e-06 (bar 1e-5); producer replay error 1.89e-06.
- Producer's saved set means recomputed: max |Δ| 2.8e-17.
- **All checks passed.**

## Primary readout

Per cell, the mean of the absolute errors in the two reciprocal directions (natural minus shuffle orientation). Image-weighted, 95% paired image bootstrap (5,000 replicates).

| Predictor | MAE | Sign agreement (abs < 0.05 counts as 0) |
|---|---:|---:|
| shortlist | +0.0696 [+0.0612, +0.0785] | +81.9 [+78.1, +85.0]% |
| control | +0.1094 [+0.0838, +0.1407] | +80.8 [+77.7, +83.9]% |
| zero | +0.2551 [+0.2086, +0.3058] | +30.8 [+25.1, +36.7]% |
| constant | +0.2526 [+0.2071, +0.3030] | +30.8 [+25.1, +36.7]% |

| Difference | MAE | Sign agreement (points) |
|---|---:|---:|
| shortlist-control | -0.0398 [-0.0652, -0.0196] | +1.1 [-3.0, +5.0] |
| shortlist-zero | -0.1855 [-0.2293, -0.1445] | +51.2 [+43.9, +58.2] |
| shortlist-constant | -0.1829 [-0.2260, -0.1436] | +51.2 [+43.9, +58.2] |
| control-zero | -0.1457 [-0.1725, -0.1192] | +50.1 [+43.4, +56.7] |
| control-constant | -0.1431 [-0.1693, -0.1181] | +50.1 [+43.4, +56.7] |
| constant-zero | -0.0025 [-0.0061, +0.0014] | +0.0 [+0.0, +0.0] |

## By direction (secondary)

| Direction | measured mean | predictor | MAE | sign agreement | mean signed error |
|---|---:|---|---:|---:|---:|
| into_shuffle | +0.0966 [+0.0528, +0.1375] | shortlist | +0.0669 [+0.0585, +0.0756] | +81.4 [+76.8, +85.6]% | -0.0065 [-0.0205, +0.0082] |
| into_shuffle | +0.0966 [+0.0528, +0.1375] | control | +0.0900 [+0.0659, +0.1201] | +81.9 [+77.3, +86.4]% | -0.0279 [-0.0471, -0.0068] |
| into_shuffle | +0.0966 [+0.0528, +0.1375] | zero | +0.2222 [+0.1803, +0.2674] | +28.6 [+22.4, +35.3]% | -0.0966 [-0.1375, -0.0528] |
| into_shuffle | +0.0966 [+0.0528, +0.1375] | constant | +0.2203 [+0.1800, +0.2648] | +28.6 [+22.4, +35.3]% | -0.0632 [-0.1047, -0.0185] |
| into_natural | +0.1407 [+0.0837, +0.2004] | shortlist | +0.0723 [+0.0620, +0.0837] | +82.5 [+77.6, +86.8]% | -0.0124 [-0.0256, +0.0017] |
| into_natural | +0.1407 [+0.0837, +0.2004] | control | +0.1288 [+0.0963, +0.1687] | +79.8 [+74.5, +84.8]% | -0.0527 [-0.0792, -0.0274] |
| into_natural | +0.1407 [+0.0837, +0.2004] | zero | +0.2880 [+0.2267, +0.3597] | +32.9 [+26.4, +39.9]% | -0.1407 [-0.2004, -0.0837] |
| into_natural | +0.1407 [+0.0837, +0.2004] | constant | +0.2848 [+0.2238, +0.3554] | +32.9 [+26.4, +39.9]% | -0.1110 [-0.1707, -0.0539] |

Measured sign categories (−, 0, +): into_shuffle {'-1': 78, '0': 95, '1': 160}, into_natural {'-1': 67, '0': 109, '1': 157}. Cells whose two directions have opposite nonzero signs: 39.

## Largest shortlist misses

| Image | cell | shortlist err | control err | constant err | into_shuffle measured / shortlist | into_natural measured / shortlist |
|---:|---|---:|---:|---:|---:|---:|
| 170955 | (11, 8) | 0.479 | 0.426 | 1.368 | +0.867 / +0.480 | +1.928 / +1.358 |
| 185409 | (8, 8) | 0.433 | 0.675 | 1.449 | -1.482 / -1.079 | -1.347 / -0.885 |
| 95155 | (8, 11) | 0.424 | 1.467 | 2.448 | +1.578 / +1.447 | +3.380 / +2.663 |
| 525083 | (5, 14) | 0.421 | 1.057 | 1.428 | +1.287 / +0.908 | +1.630 / +1.166 |
| 180135 | (5, 5) | 0.273 | 0.140 | 0.641 | +0.561 / +0.410 | +0.781 / +0.385 |
| 185409 | (8, 11) | 0.241 | 0.568 | 0.996 | -1.222 / -0.889 | -0.701 / -0.551 |
| 50145 | (8, 8) | 0.229 | 0.443 | 1.581 | +1.440 / +1.352 | +1.783 / +1.414 |
| 225757 | (11, 11) | 0.228 | 0.368 | 0.921 | +0.727 / +0.588 | +1.177 / +0.859 |
| 471087 | (5, 14) | 0.228 | 0.098 | 0.526 | +1.003 / +0.698 | -0.052 / +0.098 |
| 471087 | (8, 11) | 0.209 | 0.179 | 0.690 | +0.504 / +0.320 | +0.938 / +0.703 |

## Reading

Exploratory. On 333 previously scored cells in 46 images, the fixed eight-channel sum had a reciprocal-mean MAE of 0.070, against 0.109 for the frozen magnitude control, 0.255 for zero and 0.253 for the leave-one-image-out constant. Shortlist minus control was -0.040 [-0.065, -0.020]. The shortlist did not detectably beat the control on three-way sign agreement (81.9% vs 80.8%, difference +1.1 points [-3.0, +5.0]). The constant is a median near +0.03, inside the 0.05 zero band, so it is effectively zero: the effect is skewed, with many near-zero cells and a tail of large ones (measured means +0.097 into shuffle and +0.141 into natural). Mean signed error was small for the shortlist (-0.007 and -0.012) and larger for the control (-0.028 and -0.053). The largest misses are large-effect cells where the shortlist has the right sign but recovers roughly 50-90% of the magnitude, consistently undershooting. 39 cells had opposite nonzero signs in the two reciprocal directions, which the reciprocal-mean error keeps from cancelling. The shortlist sum is a subset of the same measured 672-channel vector, so its error is the omitted-channel remainder. This is an accounting of how much of the measured effect the fixed channels carry, not a forecast from pixels or activations elsewhere. These pairs were already scored, so the comparison is exploratory.

## Proposed decision rule for a new audited image group

Proposed, not frozen. Apply it only to an image group that is disjoint from these 46, has passed
the same frozen shared-headroom pixel gate, and has its own audit of prior exposure.

1. **Preconditions (before any scoring).** At least 40 images and 250 pixel-eligible cells. Every cell's
   672-channel sum must reconstruct the measured width change within 1e-5 in both directions. Both lists stay exactly
   as frozen here. The constant is the leave-one-image-out, image-weighted median within the new group.
2. **Primary.** The same reciprocal-mean absolute error. Image-weighted, 5,000-replicate paired image bootstrap.
   The shortlist **beats the magnitude control** if the upper 95% bound of shortlist − control is below 0. It is
   **no better** if the lower bound is at or above 0. Otherwise the result is **inconclusive**.
3. **Gate on usefulness.** The claim "the shortlist tracks input 72's width effect better than the control" holds
   only if the shortlist also beats zero and the leave-one-image-out constant, each with an upper 95% bound below 0.
   Requiring all three to pass is an intersection-union test, so no multiplicity correction is needed. Passing
   all three means the sum carries per-cell information beyond the average effect.
4. **Secondary, reported regardless.** Per-direction MAE and mean signed error, three-way sign agreement with the
   0.05 band, and the largest misses with their omitted-channel remainder.

No result here was used to choose these lists, so the lists can be carried over unchanged. The 0.05 sign band, the
error definition and the control were all fixed before scoring here.
