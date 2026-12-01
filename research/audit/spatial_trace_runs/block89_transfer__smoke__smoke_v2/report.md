# Block 8–9 transfer: discovery smoke

Protocol `research/spatial_trace_protocols/block89_transfer.toml` (sha256 7de6ea0a6af6). Split `discovery`, 2 images, 16 cells. Every four-arm comparison uses the matched control's natural gains at all five SE blocks. Each condition starts from the full-receptive-field additive block 3 patch; b8 and b9 are reset independently. Intervals are image-bootstrap 95% intervals, pointwise.

Exposure: 46 boundary-pilot discovery images; the block boundary reset that nominated b8-b9 ran on them with the replay grating.

## Checks

- Per-cell checks passed: 16/16.
- Replay-grating render identical to the pilot family: max |Δ| 0.0e+00.
- Identity resets at b8/b9 equal the baseline: max 0.0e+00; unpatched arms unchanged: max 0.0e+00.
- Terminal b12 reset |I53|: max 2.98e-07.
- Clamped vs natural control arm: max 0.0e+00; sentinel 0.0e+00; hooks left 0.
- Discovery replay vs saved `block_boundary_reset__discovery_v1` rows (baseline, b8, b9, b12; all readouts): max |Δ| 0.0e+00; vs `reset_cell` recomputed: 0.0e+00; control gains vs fine3 shards: 0.0e+00; classes equal True; windows equal True.
- Patch geometry at b8/b9: noise outside input 53's rf moved x53 by at most 0.0e+00; noise on the rf's outer ring moved it by at least 4.88e-03. Windows (cell [5, 5]): {'b3': [0, 56, 0, 56], 'b8': [0, 10, 0, 10], 'b9': [1, 9, 1, 9], 'b12': [4, 6, 4, 6]}.

## Frozen prediction (input 53)

Pooled grid verdict: **no interval (smoke)** (I_b8: no interval, I_b9: no interval, D: no interval). Grid conditions meeting all three pointwise: 0/6.

| Condition | Intact clamped I | Additive baseline I | I after b8 reset | I after b9 reset | b9 − b8 |
|---|---:|---:|---:|---:|---:|
| replay | -1.3495 | -1.2446 | -0.5599 | +0.4143 | +0.9742 |
| a45 | -1.2328 | -1.1287 | -0.5320 | +0.0005 | +0.5325 |
| a135 | -1.2797 | -1.0900 | -0.3560 | +0.2057 | +0.5617 |
| p16 | -1.2755 | -1.1492 | -0.4311 | +0.4525 | +0.8836 |
| p48 | -1.1548 | -1.0702 | -0.3812 | +0.2566 | +0.6378 |
| ph90 | -1.2815 | -1.1769 | -0.4346 | +0.3474 | +0.7820 |
| ph180 | -1.2938 | -1.1462 | -0.4587 | +0.3208 | +0.7795 |
| pooled_grid | -1.2530 | -1.1269 | -0.4323 | +0.2639 | +0.6962 |
| nat | -0.9954 | -0.9694 | -0.4497 | +0.0615 | +0.5112 |
| shuf | -0.8734 | -0.8842 | -0.2719 | +0.6440 | +0.9159 |

The natural rows above are unconditional descriptions. Natural matched controls passed in 10/16 cells (62%, 2 images); failures by criterion {'native_rms': 0, 'clipping': 0, 'rms_match': 0, 'band_ratio': 6}. Included in the report: **no** (bar 90%).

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
| nat | S | 0.1180 | 0.1095 | 0.00947 | 0.222 | 1 | 5.49e-04 | 0.097 |
| nat | CS | 0.1180 | 0.1315 | 0.01365 | 0.368 | 1 | 5.49e-04 | 0.097 |
| shuf | C | 0.0000 | 0.0729 | 0.00418 | 0.706 | 0 | 0.00e+00 | 0.000 |
| shuf | S | 0.1180 | 0.1095 | 0.00947 | 0.235 | 0 | 0.00e+00 | 0.000 |
| shuf | CS | 0.1180 | 0.1316 | 0.01365 | 0.375 | 0 | 0.00e+00 | 0.000 |

Annulus RMS is over the surround mask > 0.5 and includes the centre grating's edge only where masks overlap; aperture RMS is the pilot's whole-disk statistic. In-band fraction uses each condition's surround period ±25% (24–48 px for natural). Secondary readouts are in score.json and are descriptive.

Smoke on two discovery images. Intervals need at least five images, so none are reported and no prediction is scored. The rows check that every condition runs and show the magnitudes involved.
