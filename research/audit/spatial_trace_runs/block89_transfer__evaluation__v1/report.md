# Block 8–9 transfer: frozen evaluation

Protocol `research/spatial_trace_protocols/block89_transfer.toml` (sha256 7de6ea0a6af6). Split `evaluation`, 46 images, 368 cells. Every four-arm comparison uses the matched control's natural gains at all five SE blocks. Each condition starts from the full-receptive-field additive block 3 patch; b8 and b9 are reset independently. Intervals are image-bootstrap 95% intervals, pointwise.

Exposure: 46 boundary-pilot validation images, previously used: far-background cue validation, natural texture attenuation, dose, signed and phase-control edits, the long orientation context sweep, the visual pilot's evaluation (which rendered the replay surround and an iso-oriented surround at contrasts 0.06-0.24, and from which the replay setting was selected), and the frozen block 3 window patch test under the same SE clamp. No additive block 3 replay, no boundary reset at any block, and none of the six grid surrounds or the natural surround has been run on them. Not fresh.

## Checks

- Per-cell checks passed: 368/368.
- Replay-grating render identical to the pilot family: max |Δ| 0.0e+00.
- Identity resets at b8/b9 equal the baseline: max 0.0e+00; unpatched arms unchanged: max 0.0e+00.
- Terminal b12 reset |I53|: max 4.71e-07.
- Clamped vs natural control arm: max 0.0e+00; sentinel 0.0e+00; hooks left 0.

## Frozen prediction (input 53)

Pooled grid verdict: **transfer holds** (I_b8: holds, I_b9: holds, D: holds). Grid conditions meeting all three pointwise: 4/6.

| Condition | Intact clamped I | Additive baseline I | I after b8 reset | I after b9 reset | b9 − b8 |
|---|---:|---:|---:|---:|---:|
| replay | -1.2141 [-1.2976, -1.1252] | -1.1016 [-1.1771, -1.0223] | -0.4811 [-0.5501, -0.4076] | +0.2748 [+0.2169, +0.3347] | +0.7559 [+0.7156, +0.7948] |
| a45 | -1.1252 [-1.2268, -1.0187] | -1.0427 [-1.1268, -0.9554] | -0.4597 [-0.5117, -0.4043] | -0.0652 [-0.1129, -0.0152] | +0.3946 [+0.3617, +0.4280] |
| a135 | -1.1869 [-1.2922, -1.0749] | -1.0417 [-1.1230, -0.9525] | -0.3889 [-0.4373, -0.3351] | +0.0435 [-0.0051, +0.0939] | +0.4325 [+0.3976, +0.4670] |
| p16 | -1.2747 [-1.3639, -1.1752] | -1.1179 [-1.1939, -1.0358] | -0.5054 [-0.5675, -0.4382] | +0.1214 [+0.0657, +0.1812] | +0.6268 [+0.5904, +0.6617] |
| p48 | -1.1588 [-1.2345, -1.0757] | -1.0454 [-1.1119, -0.9758] | -0.4278 [-0.4941, -0.3542] | +0.1567 [+0.1080, +0.2099] | +0.5844 [+0.5342, +0.6297] |
| ph90 | -1.1947 [-1.2808, -1.1026] | -1.0845 [-1.1598, -1.0045] | -0.3948 [-0.4591, -0.3252] | +0.2121 [+0.1566, +0.2703] | +0.6070 [+0.5668, +0.6463] |
| ph180 | -1.2006 [-1.2878, -1.1084] | -1.0497 [-1.1208, -0.9759] | -0.4036 [-0.4687, -0.3346] | +0.1571 [+0.1036, +0.2147] | +0.5606 [+0.5258, +0.5923] |
| pooled_grid | -1.1902 [-1.2785, -1.0952] | -1.0636 [-1.1373, -0.9855] | -0.4300 [-0.4862, -0.3682] | +0.1043 [+0.0568, +0.1547] | +0.5343 [+0.5001, +0.5660] |
| nat | -0.8267 [-0.8950, -0.7564] | -0.8271 [-0.8907, -0.7622] | -0.4060 [-0.4539, -0.3561] | +0.0205 [-0.0258, +0.0670] | +0.4265 [+0.3915, +0.4620] |
| shuf | -0.7790 [-0.8424, -0.7119] | -0.8195 [-0.8824, -0.7535] | -0.4386 [-0.4992, -0.3713] | +0.2785 [+0.2232, +0.3371] | +0.7171 [+0.6719, +0.7577] |

The natural rows above are unconditional descriptions. Natural matched controls passed in 206/368 cells (56%, 45 images); failures by criterion {'native_rms': 1, 'clipping': 28, 'rms_match': 18, 'band_ratio': 141}. Included in the report: **no** (bar 90%).

## Pixels (detector input, clipped; luminance delta from the control)

| Condition | arm | annulus RMS | aperture RMS | power/px | in-band fraction | cells clipped | max clip fraction | max excursion |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| replay | C | 0.0000 | 0.0729 | 0.00418 | 0.427 | 0 | 0.00e+00 | 0.000 |
| replay | S | 0.2360 | 0.2190 | 0.03787 | 0.739 | 0 | 0.00e+00 | 0.000 |
| replay | CS | 0.2360 | 0.2308 | 0.04205 | 0.681 | 0 | 0.00e+00 | 0.000 |
| a45 | C | 0.0000 | 0.0729 | 0.00418 | 0.427 | 0 | 0.00e+00 | 0.000 |
| a45 | S | 0.2359 | 0.2189 | 0.03785 | 0.768 | 0 | 0.00e+00 | 0.000 |
| a45 | CS | 0.2359 | 0.2307 | 0.04203 | 0.749 | 0 | 0.00e+00 | 0.000 |
| a135 | C | 0.0000 | 0.0729 | 0.00418 | 0.427 | 0 | 0.00e+00 | 0.000 |
| a135 | S | 0.2359 | 0.2189 | 0.03785 | 0.768 | 0 | 0.00e+00 | 0.000 |
| a135 | CS | 0.2359 | 0.2307 | 0.04203 | 0.749 | 0 | 0.00e+00 | 0.000 |
| p16 | C | 0.0000 | 0.0729 | 0.00418 | 0.061 | 0 | 0.00e+00 | 0.000 |
| p16 | S | 0.2359 | 0.2189 | 0.03783 | 0.913 | 0 | 0.00e+00 | 0.000 |
| p16 | CS | 0.2359 | 0.2307 | 0.04201 | 0.836 | 0 | 0.00e+00 | 0.000 |
| p48 | C | 0.0000 | 0.0729 | 0.00418 | 0.201 | 0 | 0.00e+00 | 0.000 |
| p48 | S | 0.2363 | 0.2193 | 0.03795 | 0.492 | 0 | 0.00e+00 | 0.000 |
| p48 | CS | 0.2363 | 0.2311 | 0.04213 | 0.442 | 0 | 0.00e+00 | 0.000 |
| ph90 | C | 0.0000 | 0.0729 | 0.00418 | 0.427 | 0 | 0.00e+00 | 0.000 |
| ph90 | S | 0.2361 | 0.2192 | 0.03791 | 0.757 | 0 | 0.00e+00 | 0.000 |
| ph90 | CS | 0.2361 | 0.2310 | 0.04209 | 0.724 | 0 | 0.00e+00 | 0.000 |
| ph180 | C | 0.0000 | 0.0729 | 0.00418 | 0.427 | 0 | 0.00e+00 | 0.000 |
| ph180 | S | 0.2360 | 0.2190 | 0.03787 | 0.739 | 0 | 0.00e+00 | 0.000 |
| ph180 | CS | 0.2360 | 0.2308 | 0.04205 | 0.734 | 0 | 0.00e+00 | 0.000 |
| nat | C | 0.0000 | 0.0729 | 0.00418 | 0.706 | 0 | 0.00e+00 | 0.000 |
| nat | S | 0.1168 | 0.1084 | 0.00930 | 0.206 | 62 | 2.26e-02 | 1.324 |
| nat | CS | 0.1168 | 0.1307 | 0.01348 | 0.361 | 62 | 2.26e-02 | 1.324 |
| shuf | C | 0.0000 | 0.0729 | 0.00418 | 0.706 | 0 | 0.00e+00 | 0.000 |
| shuf | S | 0.1180 | 0.1095 | 0.00946 | 0.219 | 14 | 3.05e-04 | 0.054 |
| shuf | CS | 0.1180 | 0.1315 | 0.01364 | 0.370 | 14 | 3.05e-04 | 0.054 |

Annulus RMS is over the surround mask > 0.5 and includes the centre grating's edge only where masks overlap; aperture RMS is the pilot's whole-disk statistic. In-band fraction uses each condition's surround period ±25% (24–48 px for natural). Secondary readouts are in score.json and are descriptive.
