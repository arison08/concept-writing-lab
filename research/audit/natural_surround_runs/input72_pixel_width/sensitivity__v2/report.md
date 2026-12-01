# Local sensitivity engine for the SSDLite box head (development records)

Records only: 333 cells in 46 previously used images from `research/audit/natural_surround_runs/input72_pixel_width/development_v1`. No image opened, no detector forward. The proposed final cohort was read only as an ID list to assert that it is disjoint; [4000:5000] stays sealed.

## Checks

- Exact response (float64) vs saved input-72 swap widths: max |Δ| 2.07e-06; vs `input72_recipient_state` exact composition: 1.47e-06.
- Local linear response vs that script's saved `both_local` composition (fixed ReLU6 regime, linear Hardswish): 1.10e-06.
- Fixed set + complement = all channels: 6.7e-16 (measured change), 1.1e-16 (fixed change).
- Finite differences (ε 1e-05, inputs [72, 53], all four type-5 offsets, 384 recipient windows): 17218728 channel × position entries at least 0.01 from every ReLU6 and Hardswish boundary; max abs error 7.4e-11, max relative error 3.6e-06. 1360728 entries near a boundary were not compared.
- `input72_recipient_shortlist` reproduced from the saved windows: predictions max |Δ| 1.5e-06; scores 5.6e-09; paired summaries 1.7e-08.
- **All checks passed.**

## Reproduced full-versus-eight-channel fixed-change result

Fold-median input-72 change through the measured recipient: MAE full 0.2309, shortlist 0.2324, control 0.2348, constant 0.2528. Shortlist − full 0.0015 [-0.0025, 0.0052]; shortlist − control -0.0025 [-0.0096, 0.0057].

## Local linear approximation

| Change | Channels | exact MAE vs width | linear MAE vs width | linear vs exact (mean abs) |
|---|---|---:|---:|---:|
| measured change | all | 0.0000 [0.0000, 0.0000] | 0.0964 [0.0770, 0.1177] | 0.0964 [0.0770, 0.1177] |
| measured change | shortlist | 0.0696 [0.0614, 0.0786] | 0.1176 [0.0975, 0.1395] | 0.0802 [0.0614, 0.1011] |
| measured change | control | 0.1094 [0.0847, 0.1403] | 0.1413 [0.1150, 0.1711] | 0.0648 [0.0523, 0.0783] |
| fixed change | full | 0.2309 [0.1822, 0.2869] | 0.2326 [0.1839, 0.2891] | 0.0150 [0.0129, 0.0173] |
| fixed change | shortlist | 0.2324 [0.1853, 0.2878] | 0.2335 [0.1861, 0.2886] | 0.0093 [0.0075, 0.0113] |
| fixed change | control | 0.2348 [0.1892, 0.2879] | 0.2372 [0.1910, 0.2903] | 0.0110 [0.0091, 0.0130] |

Starting regimes, mean channels per window (off, linear, saturated): [337.4, 334.6, 0.0].

## Saved targets

`targets.npz`: (cell, recipient [shuf, nat], arm [S, CS], offset [dx, dy, dw, dh], input [72, 53], position 0-8 row-major) for S_*; per_channel adds the 8 shortlist channels before input; g0 and slope are the shortlist channels' starting gate and Hardswish slopes. Also saved: exact and linear oriented effects of the measured swap (all channels and shortlist), the input-72 change, widths, IDs and cells.

The sensitivities describe the head at the measured recipient state; a pixel model that predicts them, or the input-72 change, still needs its own held-out test.
