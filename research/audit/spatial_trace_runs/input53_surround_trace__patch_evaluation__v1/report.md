# Frozen window patch test of input 53's surround suppression

Protocol `research/spatial_trace_protocols/input53_surround_trace.toml` (sha256 76c759940428), v1. Primary surround: angle 0, contrast 0.24. Clamp: every arm gets the matched control's natural gain vectors at 4.block.2, 5.block.2, 6.block.2, 11.block.2, 12.block.2. Images 46 images; cells [[5, 5], [5, 14], [14, 5], [14, 14], [8, 8], [8, 11], [11, 8], [11, 11]].

Split role: frozen patch test (disjoint from discovery). Exposure: 46 boundary-pilot validation images: cue validation, attenuation/dose/signed/phase-control edits, the long context sweep, and the visual pilot's evaluation, which measured these surround stimuli on them. The primary surround setting (angle 0, contrast 0.24) was selected from that evaluation report, so the setting is not independent of these images. No SE clamp, spatial trace or activation patch has been run on them. Not fresh.. Sealed: [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read.

Frozen manifest `research/audit/spatial_trace_runs/input53_surround_trace__frozen__v1.json` (sha256 c4568eca3b01): tap `b3`, channels all, window {'kind': 'core', 'rings': 2}.

Exposure of the evaluation images: 46 boundary-pilot validation images: cue validation, attenuation/dose/signed/phase-control edits, the long context sweep, and the visual pilot's evaluation, which measured these surround stimuli on them. The primary surround setting (angle 0, contrast 0.24) was selected from that evaluation report, so the setting is not independent of these images. No SE clamp, spatial trace or activation patch has been run on them. Not fresh.

## Checks

- Per-cell checks passed: 368/368.
- Identity patch vs clamped intact: 0.0e+00; unpatched arms 0.0e+00; inside = donor 0.0e+00; outside = original 0.0e+00.
- Gain replacement exact: 0.0e+00; hooks left 0; sentinel 0.0e+00.
- Natural arms vs the visual pilot's saved validation rows: 4.7e-07 (pixel 0.0e+00); pass yes.
- Off-centre control available in 368/368 units; overlapping the candidate in 0.

## Primary reading (input 53)

**carries_and_recreates**. removal_clears_bar: True; recreation_clears_bar: True; off_centre_specific: {'removal': True, 'recreation': True}

Bars (frozen): ratios only if I is separated from zero (interval excludes 0 and |mean| ≥ 2.0 × half-width); removed share lower bound ≥ 0.5; recreated share lower bound ≥ 0.5.

## Interactions and paired changes (image-weighted, 95% image bootstrap)

| readout | I natural | I clamped | identity Δ | I after removal | removal Δ | recreated G | I after recreation | off-centre removal Δ | off-centre G | removal Δ − off | G − off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input 53, 3×3 mean (primary) | -1.2601 [-1.3395, -1.1784] | -1.2141 [-1.3047, -1.1230] | +0.0000 [+0.0000, +0.0000] | -0.4007 [-0.4614, -0.3413] | +0.8134 [+0.7581, +0.8696] | -1.0136 [-1.0814, -0.9469] | -0.2005 [-0.2334, -0.1665] | +0.1524 [+0.1343, +0.1707] | -0.2152 [-0.2334, -0.1969] | +0.6610 [+0.6176, +0.7050] | -0.7984 [-0.8547, -0.7426] |
| input 72, 3×3 mean | -0.6458 [-0.7279, -0.5625] | -0.7059 [-0.8025, -0.6148] | +0.0000 [+0.0000, +0.0000] | -0.3412 [-0.4009, -0.2835] | +0.3648 [+0.3128, +0.4166] | -0.5331 [-0.6064, -0.4617] | -0.1729 [-0.2268, -0.1236] | -0.0031 [-0.0173, +0.0108] | -0.0683 [-0.0885, -0.0487] | +0.3678 [+0.3239, +0.4120] | -0.4648 [-0.5265, -0.4042] |
| channel 229 before ReLU6 | -0.3777 [-0.5767, -0.1719] | +0.1258 [-0.0481, +0.3086] | +0.0000 [+0.0000, +0.0000] | -0.2375 [-0.3720, -0.1026] | -0.3634 [-0.5174, -0.2144] | +0.0717 [-0.0589, +0.2059] | +0.0542 [-0.0403, +0.1514] | +0.0303 [-0.0184, +0.0776] | +0.0721 [+0.0280, +0.1128] | -0.3937 [-0.5176, -0.2733] | -0.0004 [-0.1195, +0.1257] |
| channel 229 after ReLU6 | -0.1204 [-0.2343, -0.0148] | -0.0759 [-0.1807, +0.0224] | +0.0000 [+0.0000, +0.0000] | -0.0675 [-0.1745, +0.0333] | +0.0085 [-0.0019, +0.0241] | -0.0756 [-0.1792, +0.0220] | -0.0003 [-0.0051, +0.0047] | +0.0000 [+0.0000, +0.0000] | -0.0288 [-0.0914, +0.0355] | +0.0085 [-0.0019, +0.0241] | -0.0469 [-0.1061, -0.0029] |
| channel 229 raw type-5 width contribution | -0.1403 [-0.2728, -0.0173] | -0.0884 [-0.2104, +0.0261] | +0.0000 [+0.0000, +0.0000] | -0.0786 [-0.2033, +0.0388] | +0.0099 [-0.0023, +0.0280] | -0.0881 [-0.2086, +0.0256] | -0.0004 [-0.0059, +0.0054] | +0.0000 [+0.0000, +0.0000] | -0.0335 [-0.1065, +0.0413] | +0.0099 [-0.0023, +0.0280] | -0.0546 [-0.1235, -0.0034] |
| full raw type-5 width (level 0) | -1.4641 [-1.8788, -1.0487] | -1.5254 [-1.9406, -1.1199] | +0.0000 [+0.0000, +0.0000] | -0.9711 [-1.3173, -0.6183] | +0.5543 [+0.3140, +0.8034] | -1.6359 [-2.0173, -1.2458] | +0.1105 [+0.0435, +0.1723] | -0.1025 [-0.1376, -0.0722] | -0.7323 [-0.8747, -0.5928] | +0.6569 [+0.4174, +0.9081] | -0.9037 [-1.2668, -0.5571] |
| type-5 person − background | +2.4100 [+2.0753, +2.7529] | +2.1518 [+1.7654, +2.5390] | +0.0000 [+0.0000, +0.0000] | +1.1847 [+0.8641, +1.4980] | -0.9670 [-1.2785, -0.6293] | +2.2543 [+1.8829, +2.6354] | -0.1025 [-0.3243, +0.1113] | +0.1377 [+0.0280, +0.2534] | +0.2280 [+0.1092, +0.3511] | -1.1048 [-1.3837, -0.8007] | +2.0263 [+1.6964, +2.3676] |


## Ratios (only for separated interactions)

| readout | separated | removed share | recreated share | off-centre removed | off-centre recreated | clamped / natural I |
|---|---|---:|---:|---:|---:|---:|
| input 53, 3×3 mean (primary) | yes | +0.67 [+0.64, +0.70] | +0.83 [+0.82, +0.86] | +0.13 [+0.11, +0.14] | +0.18 [+0.17, +0.19] | +0.96 [+0.94, +0.99] |
| input 72, 3×3 mean | yes | +0.52 [+0.47, +0.56] | +0.76 [+0.70, +0.82] | -4.4e-03 [-0.03, +0.01] | +0.10 [+0.07, +0.12] | +1.09 [+1.02, +1.18] |
| channel 229 before ReLU6 | no | – | – | – | – | – |
| channel 229 after ReLU6 | no | – | – | – | – | – |
| channel 229 raw type-5 width contribution | no | – | – | – | – | – |
| full raw type-5 width (level 0) | yes | +0.36 [+0.23, +0.51] | +1.07 [+1.03, +1.14] | -0.07 [-0.10, -0.04] | +0.48 [+0.37, +0.64] | +1.04 [+1.01, +1.09] |
| type-5 person − background | yes | +0.45 [+0.32, +0.57] | +1.05 [+0.95, +1.16] | -0.06 [-0.13, -0.01] | +0.11 [+0.05, +0.16] | +0.89 [+0.81, +0.97] |


## Trace on the evaluation images (descriptive replication, same clamped forwards)

| tap | map (C×H×W) | core | RMS I core | RMS (C−ctrl) core | RMS (S−ctrl) core | ρ core | Δρ | core share of rf energy | rings to 80% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| input | 3×320×320 | 48×48 | 0.0e+00 | 3.2e-01 | 2.9e-01 | +0.000 | – | – | – |
| b0 | 16×160×160 | 24×24 | 7.9e-03 | 4.8e-01 | 4.8e-01 | +0.008 | +0.008 | +0.616 | 1 |
| b1 | 16×160×160 | 24×24 | 3.0e-02 | 5.7e-01 | 5.3e-01 | +0.027 | +0.019 | +0.390 | 3 |
| b2 | 24×80×80 | 12×12 | 7.4e-02 | 5.3e-01 | 4.7e-01 | +0.074 | +0.047 | +0.504 | 2 |
| b3 | 24×80×80 | 12×12 | 4.4e-01 | 8.5e-01 | 8.4e-01 | +0.259 | +0.185 | +0.494 | 2 |
| b4 | 40×40×40 | 6×6 | 4.9e-01 | 7.5e-01 | 6.4e-01 | +0.355 | +0.096 | +0.554 | 1 |
| b5 | 40×40×40 | 6×6 | 8.4e-01 | 1.1e+00 | 9.3e-01 | +0.420 | +0.065 | +0.583 | 1 |
| b6 | 40×40×40 | 6×6 | 1.2e+00 | 1.4e+00 | 1.2e+00 | +0.464 | +0.044 | +0.580 | 1 |
| b7 | 80×20×20 | 3×3 | 8.1e-01 | 8.6e-01 | 6.9e-01 | +0.524 | +0.059 | +0.780 | 1 |
| b8 | 80×20×20 | 3×3 | 1.0e+00 | 1.0e+00 | 8.4e-01 | +0.540 | +0.016 | +0.723 | 1 |
| b9 | 80×20×20 | 3×3 | 1.2e+00 | 1.2e+00 | 9.7e-01 | +0.541 | +0.001 | +0.685 | 1 |
| b10 | 80×20×20 | 3×3 | 1.4e+00 | 1.4e+00 | 1.1e+00 | +0.540 | -6.8e-04 | +0.652 | 1 |
| b11 | 112×20×20 | 3×3 | 4.6e-01 | 4.4e-01 | 3.7e-01 | +0.572 | +0.032 | +0.757 | 1 |
| b12 | 112×20×20 | 3×3 | 1.1e+00 | 1.0e+00 | 8.3e-01 | +0.594 | +0.022 | +1.000 | 0 |

ρ core = RMS of the interaction CS − S − C + ctrl over all channels of the core footprint divided by the summed RMS of the two main effects there. Δρ is the change from the preceding block boundary; for fine taps inside block i it is the change from the block input b(i−1), and fine taps never enter the nomination. With every SE gain fixed, each block is affine except its ReLU/Hardswish activations, so the interaction can only be created at activations and is otherwise transported linearly. Core = positions whose geometric centre lies in the three target cells' 48 px tiles; rf = all positions the target 3×3 window can read. Rings count positions outward from the core.
