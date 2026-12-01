# Reciprocal projection-input swaps on matched natural surrounds

Post hoc on the 333 pixel-qualified cells from 46 scored images. Both reciprocal swaps are oriented as natural minus shuffle. The transplant replaces the selected 3×3 window in the surround-only and combined arms. The other arms are unchanged and all SE gains are fixed. Intervals are pointwise paired image bootstraps.

| Patch | Into shuffle, width | Into natural, width | Reciprocal mean width | Reciprocal mean channel-229 width route |
|---|---:|---:|---:|---:|
| 53 | +0.0478 [-0.0092, +0.1084] | +0.0111 [-0.0601, +0.0828] | +0.0295 [-0.0269, +0.0897] | -0.0426 [-0.0696, -0.0191] |
| 72 | +0.0966 [+0.0531, +0.1394] | +0.1407 [+0.0863, +0.1979] | +0.1186 [+0.0733, +0.1637] | -0.0050 [-0.0169, +0.0069] |
| 53+72 | +0.1167 [+0.0440, +0.1939] | +0.2046 [+0.1055, +0.3092] | +0.1606 [+0.0801, +0.2466] | -0.0442 [-0.0751, -0.0153] |
| other111 | +0.2090 [+0.0642, +0.3544] | +0.1724 [+0.0473, +0.3030] | +0.1907 [+0.0606, +0.3251] | -0.0474 [-0.1018, +0.0003] |
| other110 | +0.0156 [-0.1082, +0.1394] | +0.1034 [-0.0121, +0.2230] | +0.0595 [-0.0551, +0.1767] | -0.0458 [-0.0939, -0.0032] |
| all | +0.2202 [+0.0640, +0.3819] | +0.2202 [+0.0640, +0.3819] | +0.2202 [+0.0640, +0.3819] | -0.0900 [-0.1639, -0.0231] |
| interaction:53 | -0.0367 [-0.1026, +0.0264] | +0.0367 [-0.0264, +0.1026] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| interaction:53+72 | +0.0878 [+0.0213, +0.1555] | -0.0878 [-0.1555, -0.0213] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

## Full width minus channel 229

For each cell, subtract the channel 229 width route from the full width interaction contrast before bootstrapping.

| Patch | Reciprocal mean remainder |
|---|---:|
| 53 | +0.0720 [+0.0147, +0.1358] |
| 72 | +0.1236 [+0.0749, +0.1730] |
| 53+72 | +0.2048 [+0.1155, +0.3062] |
| other111 | +0.2381 [+0.0992, +0.3856] |
| other110 | +0.1053 [-0.0098, +0.2244] |
| all | +0.3102 [+0.1446, +0.4800] |

An interaction row is all − isolated group − complement in the same donor direction. Full-window patches reproduced the donor readouts, identity patches were exact, and the clamp and frozen pixel checks passed in every measured cell.

With exact complementary swaps on this local readout, the two oriented partition interactions have opposite signs by construction. Their reciprocal mean is therefore zero. The directional interaction rows show the dependence on recipient context.
