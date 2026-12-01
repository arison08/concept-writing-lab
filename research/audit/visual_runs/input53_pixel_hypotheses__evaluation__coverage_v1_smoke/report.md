# Pixel-feature hypotheses for input 53 (and 72): held-out evaluation

Frozen model `research/audit/visual_runs/input53_pixel_hypotheses__frozen__coverage_v1_smoke.json` (sha256 584f87c03726), fitted on 2 discovery images (52 edit rows, 4 photo rows; aperture gratings at phases [0, 2] only). Evaluated on 1 held-out images. previously used images (cue validation, attenuation/dose/signed/phase-control edits, context sweep); held out from fitting here, not fresh

Anchor coverage (level, type): (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5).
The phase control uses one deterministic shuffle per image, cell, and orientation.

Primary predictive comparison: C versus B on signed natural edits. The center-by-surround interaction tests what the added normalization feature captures.

Sets: A cue predictor; B + quadrature energy; C + surround-normalized energy; L A + signed cosine/sine responses; CL C + L. Edits are edit − matched control; photos are unedited cells centred within image. MAE is image-weighted with a percentile image bootstrap; differences are paired by image.

Selected λ: A: x53 0.1, x72 1; B: x53 0.0001, x72 10; C: x53 0.001, x72 10; L: x53 0.1, x72 0.0001; CL: x53 1, x72 10

## Target `x53`

| group | points / images | mean abs target | MAE A | B | C | L | CL | R² A / B / C / L / CL | B − A | C − B | L − A | CL − C |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| photos | 2 / 1 | 0.1310 | 0.5086 | 1.0495 | 1.2372 | 0.8720 | 0.4526 | -14.06 / -63.14 / -88.13 / -43.28 / -10.93 | +0.5409 [+0.5409, +0.5409] | +0.1877 [+0.1877, +0.1877] | +0.3634 [+0.3634, +0.3634] | -0.7846 [-0.7846, -0.7846] |
| natural_signed_texture | 8 / 1 | 0.0086 | 0.0161 | 0.0183 | 0.0148 | 0.0124 | 0.0152 | -1.43 / -1.51 / -0.97 / -0.41 / -1.26 | +0.0022 [+0.0022, +0.0022] | -0.0035 [-0.0035, -0.0035] | -0.0037 [-0.0037, -0.0037] | +0.0004 [+0.0004, +0.0004] |
| phase_shuffle | 8 / 1 | 0.0037 | 0.0148 | 0.0210 | 0.0165 | 0.0129 | 0.0115 | -10.62 / -16.18 / -10.07 / -6.14 / -5.81 | +0.0062 [+0.0062, +0.0062] | -0.0045 [-0.0045, -0.0045] | -0.0019 [-0.0019, -0.0019] | -0.0050 [-0.0050, -0.0050] |
| aperture_grating | 8 / 1 | 0.1758 | 0.3761 | 0.3616 | 0.2707 | 0.2929 | 0.2491 | -4.16 / -4.31 / -1.84 / -2.43 / -1.45 | -0.0145 [-0.0145, -0.0145] | -0.0909 [-0.0909, -0.0909] | -0.0831 [-0.0831, -0.0831] | -0.0216 [-0.0216, -0.0216] |
| aperture_grating_heldout_phases | 4 / 1 | 0.1758 | 0.3635 | 0.3417 | 0.2592 | 0.2295 | 0.2250 | -3.44 / -3.53 / -1.43 / -1.10 / -1.22 | -0.0219 [-0.0219, -0.0219] | -0.0825 [-0.0825, -0.0825] | -0.1341 [-0.1341, -0.1341] | -0.0342 [-0.0342, -0.0342] |
| across_phase | 8 / 1 | 0.0207 | 0.0206 | 0.0342 | 0.0270 | 0.0881 | 0.1080 | -0.09 / -1.35 / -0.41 / -21.16 / -17.69 | +0.0136 [+0.0136, +0.0136] | -0.0072 [-0.0072, -0.0072] | +0.0674 [+0.0674, +0.0674] | +0.0810 [+0.0810, +0.0810] |
| aligned_minus_shuffled | 4 / 1 | 0.0074 | 0.0233 | 0.0066 | 0.0066 | 0.0259 | 0.0229 | -7.98 / +0.07 / -0.12 / -10.13 / -8.52 | -0.0167 [-0.0167, -0.0167] | -0.0000 [-0.0000, -0.0000] | +0.0026 [+0.0026, +0.0026] | +0.0163 [+0.0163, +0.0163] |
| reversal_odd | 8 / 1 | 0.0059 | 0.0152 | 0.0196 | 0.0156 | 0.0127 | 0.0133 | -3.84 / -5.18 / -3.34 / -1.85 / -2.66 | +0.0045 [+0.0045, +0.0045] | -0.0040 [-0.0040, -0.0040] | -0.0025 [-0.0025, -0.0025] | -0.0023 [-0.0023, -0.0023] |
| reversal_even | 8 / 1 | 0.0027 | 0.0022 | 0.0017 | 0.0018 | 0.0018 | 0.0028 | -0.35 / +0.33 / +0.35 / -0.11 / -0.27 | -0.0005 [-0.0005, -0.0005] | +0.0000 [+0.0000, +0.0000] | -0.0004 [-0.0004, -0.0004] | +0.0010 [+0.0010, +0.0010] |
| surround | 6 / 1 | 1.0077 | 0.3328 | 0.1604 | 0.1639 | 0.2371 | 0.2018 | -0.61 / +0.74 / +0.77 / +0.38 / +0.52 | -0.1723 [-0.1723, -0.1723] | +0.0034 [+0.0034, +0.0034] | -0.0956 [-0.0956, -0.0956] | +0.0380 [+0.0380, +0.0380] |
| center_surround_interaction | 2 / 1 | 1.2636 | 0.6063 | 0.0746 | 0.2249 | 0.6797 | 0.4273 | -10506.18 / -213.80 / -1456.09 / -13207.52 / -5270.32 | -0.5317 [-0.5317, -0.5317] | +0.1504 [+0.1504, +0.1504] | +0.0735 [+0.0735, +0.0735] | +0.2024 [+0.2024, +0.2024] |
| center_effect_in_surround | 2 / 1 | 0.2216 | 0.1580 | 0.0383 | 0.0533 | 0.2801 | 0.0542 | -6.34 / +0.55 / -0.03 / -19.88 / -0.24 | -0.1197 [-0.1197, -0.1197] | +0.0150 [+0.0150, +0.0150] | +0.1221 [+0.1221, +0.1221] | +0.0009 [+0.0009, +0.0009] |

Groups that separate normalization from plain energy (C − B) with an interval excluding zero (≥ 5 images): none.
Groups that show signed linear responses add information (L − A) with an interval excluding zero (≥ 5 images): none.

**Reversal.** Odd part flips sign when the edit is reversed; even part persists. Mean |target| odd 0.0059, even 0.0027. R² on the odd part: A -3.84, B -5.18, C -3.34, L -1.85, CL -2.66; on the even part: A -0.35, B +0.33, C +0.35, L -0.11, CL -0.27. The added signed filter responses are odd for exact opposite edits; the full L model also includes A features.

**Surround suppression.** Centre effect E(s) = Δ(centre + surround s) − Δ(surround s alone); E(0) = Δ(centre alone). A negative change means the surround lowers the signed centre effect.

| surround angle | contrast | measured E(s) | E(s) − E(0) [CI] | E(s)/E(0) | predicted change A / B / C / L / CL |
|---:|---:|---|---|---:|---|
| 90 | 0.24 | +0.2216 [+0.2216, +0.2216] | -1.2636 [-1.2636, -1.2636] | 0.149 | -0.6574 / -1.1891 / -1.0387 / -0.5839 / -0.8363 |

## Target `x72`

| group | points / images | mean abs target | MAE A | B | C | L | CL | R² A / B / C / L / CL | B − A | C − B | L − A | CL − C |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| photos | 2 / 1 | 0.0839 | 0.0316 | 0.1473 | 0.1189 | 0.9030 | 0.1633 | +0.86 / -2.08 / -1.01 / -114.75 / -2.79 | +0.1157 [+0.1157, +0.1157] | -0.0284 [-0.0284, -0.0284] | +0.8714 [+0.8714, +0.8714] | +0.0444 [+0.0444, +0.0444] |
| natural_signed_texture | 8 / 1 | 0.0065 | 0.0124 | 0.0104 | 0.0118 | 0.0441 | 0.0111 | -2.28 / -1.39 / -1.96 / -49.37 / -1.76 | -0.0021 [-0.0021, -0.0021] | +0.0014 [+0.0014, +0.0014] | +0.0316 [+0.0316, +0.0316] | -0.0006 [-0.0006, -0.0006] |
| phase_shuffle | 8 / 1 | 0.0055 | 0.0087 | 0.0085 | 0.0097 | 0.0139 | 0.0091 | -1.78 / -1.73 / -2.42 / -8.81 / -2.07 | -0.0002 [-0.0002, -0.0002] | +0.0012 [+0.0012, +0.0012] | +0.0053 [+0.0053, +0.0053] | -0.0006 [-0.0006, -0.0006] |
| aperture_grating | 8 / 1 | 0.3678 | 0.2208 | 0.2841 | 0.2670 | 0.5841 | 0.2550 | -2.71 / -4.74 / -4.24 / -32.10 / -3.91 | +0.0633 [+0.0633, +0.0633] | -0.0172 [-0.0172, -0.0172] | +0.3633 [+0.3633, +0.3633] | -0.0120 [-0.0120, -0.0120] |
| aperture_grating_heldout_phases | 4 / 1 | 0.3441 | 0.2025 | 0.2583 | 0.2379 | 0.9351 | 0.2383 | -2.42 / -4.39 / -3.79 / -67.30 / -3.92 | +0.0558 [+0.0558, +0.0558] | -0.0204 [-0.0204, -0.0204] | +0.7326 [+0.7326, +0.7326] | +0.0004 [+0.0004, +0.0004] |
| across_phase | 8 / 1 | 0.0270 | 0.0273 | 0.0284 | 0.0300 | 0.3511 | 0.0253 | -0.01 / -0.16 / -0.28 / -190.08 / +0.25 | +0.0010 [+0.0010, +0.0010] | +0.0017 [+0.0017, +0.0017] | +0.3237 [+0.3237, +0.3237] | -0.0047 [-0.0047, -0.0047] |
| aligned_minus_shuffled | 4 / 1 | 0.0022 | 0.0034 | 0.0028 | 0.0035 | 0.0180 | 0.0042 | -1.12 / -1.02 / -1.66 / -81.45 / -2.49 | -0.0006 [-0.0006, -0.0006] | +0.0007 [+0.0007, +0.0007] | +0.0145 [+0.0145, +0.0145] | +0.0007 [+0.0007, +0.0007] |
| reversal_odd | 8 / 1 | 0.0060 | 0.0106 | 0.0094 | 0.0107 | 0.0284 | 0.0101 | -24.43 / -18.92 / -24.34 / -295.76 / -22.02 | -0.0011 [-0.0011, -0.0011] | +0.0013 [+0.0013, +0.0013] | +0.0179 [+0.0179, +0.0179] | -0.0006 [-0.0006, -0.0006] |
| reversal_even | 8 / 1 | 0.0032 | 0.0024 | 0.0028 | 0.0028 | 0.0038 | 0.0028 | -1.43 / -2.33 / -2.35 / -4.49 / -2.38 | +0.0004 [+0.0004, +0.0004] | -0.0000 [-0.0000, -0.0000] | +0.0014 [+0.0014, +0.0014] | +0.0000 [+0.0000, +0.0000] |
| surround | 6 / 1 | 0.9041 | 0.4179 | 0.5460 | 0.4832 | 0.6442 | 0.4690 | -0.80 / -2.04 / -1.40 / -2.85 / -1.27 | +0.1280 [+0.1280, +0.1280] | -0.0627 [-0.0627, -0.0627] | +0.2263 [+0.2263, +0.2263] | -0.0142 [-0.0142, -0.0142] |
| center_surround_interaction | 2 / 1 | 0.3995 | 0.1178 | 0.1240 | 0.1302 | 0.2763 | 0.1309 | -0.29 / -0.12 / -0.57 / -7.20 / -0.37 | +0.0062 [+0.0062, +0.0062] | +0.0062 [+0.0062, +0.0062] | +0.1586 [+0.1586, +0.1586] | +0.0007 [+0.0007, +0.0007] |
| center_effect_in_surround | 2 / 1 | 0.0529 | 0.0544 | 0.0335 | 0.0611 | 0.0491 | 0.0613 | -1.06 / +0.41 / -0.35 / -0.24 / -0.69 | -0.0209 [-0.0209, -0.0209] | +0.0275 [+0.0275, +0.0275] | -0.0053 [-0.0053, -0.0053] | +0.0002 [+0.0002, +0.0002] |

Groups that separate normalization from plain energy (C − B) with an interval excluding zero (≥ 5 images): none.
Groups that show signed linear responses add information (L − A) with an interval excluding zero (≥ 5 images): none.

**Reversal.** Odd part flips sign when the edit is reversed; even part persists. Mean |target| odd 0.0060, even 0.0032. R² on the odd part: A -24.43, B -18.92, C -24.34, L -295.76, CL -22.02; on the even part: A -1.43, B -2.33, C -2.35, L -4.49, CL -2.38. The added signed filter responses are odd for exact opposite edits; the full L model also includes A features.

**Surround suppression.** Centre effect E(s) = Δ(centre + surround s) − Δ(surround s alone); E(0) = Δ(centre alone). A negative change means the surround lowers the signed centre effect.

| surround angle | contrast | measured E(s) | E(s) − E(0) [CI] | E(s)/E(0) | predicted change A / B / C / L / CL |
|---:|---:|---|---|---:|---|
| 90 | 0.24 | -0.0056 [-0.0056, -0.0056] | -0.3995 [-0.3995, -0.3995] | -0.014 | -0.3345 / -0.3840 / -0.4704 / -0.1232 / -0.4443 |

