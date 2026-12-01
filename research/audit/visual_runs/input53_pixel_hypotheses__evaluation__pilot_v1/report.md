# Pixel-feature hypotheses for input 53 (and 72): held-out evaluation

Frozen model `research/audit/visual_runs/input53_pixel_hypotheses__frozen__pilot_v1.json` (sha256 ef066f15e303), fitted on 46 discovery images (28336 edit rows, 368 photo rows; aperture gratings at phases [0, 2] only). Evaluated on 46 held-out images. previously used images (cue validation, attenuation/dose/signed/phase-control edits, context sweep); held out from fitting here, not fresh

Anchor coverage (level, type): (0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5).
The phase control uses one deterministic shuffle per image, cell, and orientation.

Primary predictive comparison: C versus B on signed natural edits. The center-by-surround interaction tests what the added normalization feature captures.

Sets: A cue predictor; B + quadrature energy; C + surround-normalized energy; L A + signed cosine/sine responses; CL C + L. Edits are edit − matched control; photos are unedited cells centred within image. MAE is image-weighted with a percentile image bootstrap; differences are paired by image.

Selected λ: A: x53 0.001, x72 0.01; B: x53 0.001, x72 0.01; C: x53 0.001, x72 0.01; L: x53 0.0001, x72 0.01; CL: x53 0.001, x72 0.01

## Target `x53`

| group | points / images | mean abs target | MAE A | B | C | L | CL | R² A / B / C / L / CL | B − A | C − B | L − A | CL − C |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| photos | 368 / 46 | 0.4148 | 0.3683 | 0.3846 | 0.3821 | 0.4776 | 0.3959 | +0.22 / +0.18 / +0.19 / -0.29 / +0.15 | +0.0163 [+0.0009, +0.0313] | -0.0025 [-0.0038, -0.0012] | +0.1092 [+0.0747, +0.1471] | +0.0138 [+0.0042, +0.0240] |
| natural_signed_texture | 2944 / 46 | 0.0286 | 0.0427 | 0.0460 | 0.0460 | 0.0424 | 0.0451 | -0.73 / -0.84 / -0.84 / -0.80 / -0.79 | +0.0033 [+0.0010, +0.0056] | -0.0000 [-0.0000, +0.0000] | -0.0003 [-0.0016, +0.0011] | -0.0009 [-0.0015, -0.0002] |
| phase_shuffle | 2944 / 46 | 0.0309 | 0.0398 | 0.0419 | 0.0419 | 0.0406 | 0.0418 | -0.41 / -0.39 / -0.39 / -0.49 / -0.41 | +0.0021 [+0.0004, +0.0038] | +0.0000 [-0.0000, +0.0001] | +0.0008 [-0.0002, +0.0019] | -0.0001 [-0.0006, +0.0004] |
| aperture_grating | 35328 / 46 | 0.1901 | 0.2139 | 0.1720 | 0.1724 | 0.2067 | 0.1742 | -0.35 / +0.16 / +0.16 / -0.27 / +0.14 | -0.0419 [-0.0507, -0.0332] | +0.0004 [+0.0001, +0.0007] | -0.0072 [-0.0107, -0.0038] | +0.0018 [+0.0011, +0.0024] |
| aperture_grating_heldout_phases | 17664 / 46 | 0.1912 | 0.2144 | 0.1721 | 0.1725 | 0.2126 | 0.1769 | -0.34 / +0.18 / +0.17 / -0.32 / +0.14 | -0.0422 [-0.0508, -0.0338] | +0.0004 [+0.0001, +0.0007] | -0.0018 [-0.0056, +0.0017] | +0.0044 [+0.0034, +0.0053] |
| across_phase | 35328 / 46 | 0.0427 | 0.0440 | 0.0471 | 0.0473 | 0.0637 | 0.0552 | -0.05 / -0.21 / -0.22 / -1.71 / -0.68 | +0.0032 [+0.0027, +0.0037] | +0.0002 [+0.0001, +0.0002] | +0.0198 [+0.0190, +0.0205] | +0.0078 [+0.0074, +0.0083] |
| aligned_minus_shuffled | 1472 / 46 | 0.0325 | 0.0465 | 0.0483 | 0.0483 | 0.0476 | 0.0485 | -0.75 / -0.73 / -0.73 / -0.97 / -0.78 | +0.0018 [-0.0010, +0.0045] | +0.0000 [-0.0000, +0.0001] | +0.0011 [-0.0008, +0.0032] | +0.0002 [-0.0007, +0.0010] |
| reversal_odd | 2944 / 46 | 0.0197 | 0.0331 | 0.0355 | 0.0356 | 0.0334 | 0.0350 | -1.24 / -1.38 / -1.38 / -1.48 / -1.35 | +0.0025 [+0.0004, +0.0045] | +0.0000 [-0.0000, +0.0000] | +0.0003 [-0.0010, +0.0016] | -0.0005 [-0.0012, +0.0001] |
| reversal_even | 2944 / 46 | 0.0209 | 0.0226 | 0.0234 | 0.0234 | 0.0221 | 0.0233 | -0.11 / -0.09 / -0.09 / -0.08 / -0.08 | +0.0008 [+0.0001, +0.0016] | +0.0000 [+0.0000, +0.0000] | -0.0005 [-0.0006, -0.0004] | -0.0002 [-0.0002, -0.0001] |
| surround | 4784 / 46 | 0.6224 | 0.2960 | 0.2613 | 0.2619 | 0.3009 | 0.2609 | -0.19 / +0.10 / +0.10 / -0.18 / +0.10 | -0.0346 [-0.0499, -0.0182] | +0.0006 [-0.0001, +0.0012] | +0.0049 [-0.0055, +0.0152] | -0.0010 [-0.0028, +0.0008] |
| center_surround_interaction | 2208 / 46 | 1.0180 | 0.6937 | 0.4995 | 0.5012 | 0.8393 | 0.5267 | -4.45 / -2.31 / -2.34 / -6.65 / -2.63 | -0.1942 [-0.2156, -0.1683] | +0.0017 [+0.0002, +0.0035] | +0.1455 [+0.1357, +0.1564] | +0.0255 [+0.0214, +0.0290] |
| center_effect_in_surround | 2208 / 46 | 0.2555 | 0.1984 | 0.2510 | 0.2510 | 0.2926 | 0.2580 | +0.11 / -0.41 / -0.41 / -0.75 / -0.49 | +0.0526 [+0.0418, +0.0623] | -0.0000 [-0.0017, +0.0015] | +0.0942 [+0.0595, +0.1272] | +0.0070 [+0.0028, +0.0114] |

Groups that separate normalization from plain energy (C − B) with an interval excluding zero (≥ 5 images): ['aperture_grating', 'aperture_grating_heldout_phases', 'photos', 'reversal_even', 'across_phase', 'center_surround_interaction'].
Groups that show signed linear responses add information (L − A) with an interval excluding zero (≥ 5 images): ['aperture_grating', 'photos', 'reversal_even', 'across_phase', 'center_surround_interaction', 'center_effect_in_surround'].

**Reversal.** Odd part flips sign when the edit is reversed; even part persists. Mean |target| odd 0.0197, even 0.0209. R² on the odd part: A -1.24, B -1.38, C -1.38, L -1.48, CL -1.35; on the even part: A -0.11, B -0.09, C -0.09, L -0.08, CL -0.08. The added signed filter responses are odd for exact opposite edits; the full L model also includes A features.

**Surround suppression.** Centre effect E(s) = Δ(centre + surround s) − Δ(surround s alone); E(0) = Δ(centre alone). A negative change means the surround lowers the signed centre effect.

| surround angle | contrast | measured E(s) | E(s) − E(0) [CI] | E(s)/E(0) | predicted change A / B / C / L / CL |
|---:|---:|---|---|---:|---|
| 0 | 0.06 | +0.4275 [+0.3647, +0.4888] | -0.7655 [-0.8287, -0.6971] | 0.358 | -0.0939 / -0.4478 / -0.4507 / -0.0250 / -0.4306 |
| 0 | 0.12 | +0.1110 [+0.0506, +0.1689] | -1.0820 [-1.1566, -1.0073] | 0.093 | -0.2465 / -0.4068 / -0.4022 / -0.1043 / -0.3730 |
| 0 | 0.24 | -0.0672 [-0.1272, -0.0071] | -1.2601 [-1.3386, -1.1780] | -0.056 | -0.4026 / -0.4507 / -0.4411 / -0.1983 / -0.4060 |
| 90 | 0.06 | +0.2605 [+0.1954, +0.3258] | -0.9324 [-1.0046, -0.8638] | 0.218 | -0.3385 / -0.5987 / -0.6045 / -0.2310 / -0.5696 |
| 90 | 0.12 | +0.1519 [+0.0935, +0.2110] | -1.0410 [-1.1206, -0.9607] | 0.127 | -0.4226 / -0.6564 / -0.6544 / -0.2526 / -0.6172 |
| 90 | 0.24 | +0.1662 [+0.1077, +0.2279] | -1.0267 [-1.1161, -0.9333] | 0.139 | -0.4794 / -0.8140 / -0.8082 / -0.2631 / -0.7682 |

## Target `x72`

| group | points / images | mean abs target | MAE A | B | C | L | CL | R² A / B / C / L / CL | B − A | C − B | L − A | CL − C |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| photos | 368 / 46 | 0.4427 | 0.3959 | 0.3915 | 0.3971 | 0.3992 | 0.3968 | +0.22 / +0.24 / +0.21 / +0.21 / +0.21 | -0.0044 [-0.0152, +0.0064] | +0.0056 [+0.0002, +0.0114] | +0.0033 [-0.0077, +0.0145] | -0.0003 [-0.0086, +0.0085] |
| natural_signed_texture | 2944 / 46 | 0.0304 | 0.0336 | 0.0315 | 0.0311 | 0.0342 | 0.0320 | -0.11 / -0.04 / -0.02 / -0.14 / -0.05 | -0.0021 [-0.0029, -0.0013] | -0.0005 [-0.0006, -0.0003] | +0.0006 [-0.0000, +0.0012] | +0.0010 [+0.0004, +0.0015] |
| phase_shuffle | 2944 / 46 | 0.0317 | 0.0345 | 0.0324 | 0.0321 | 0.0355 | 0.0333 | -0.13 / -0.02 / -0.01 / -0.18 / -0.06 | -0.0021 [-0.0028, -0.0013] | -0.0003 [-0.0004, -0.0002] | +0.0010 [+0.0005, +0.0015] | +0.0012 [+0.0007, +0.0016] |
| aperture_grating | 35328 / 46 | 0.1581 | 0.1481 | 0.1349 | 0.1344 | 0.1539 | 0.1399 | -0.03 / +0.13 / +0.14 / -0.09 / +0.09 | -0.0132 [-0.0174, -0.0094] | -0.0004 [-0.0011, +0.0003] | +0.0059 [+0.0050, +0.0067] | +0.0054 [+0.0048, +0.0061] |
| aperture_grating_heldout_phases | 17664 / 46 | 0.1592 | 0.1491 | 0.1354 | 0.1350 | 0.1613 | 0.1460 | -0.03 / +0.14 / +0.14 / -0.16 / +0.04 | -0.0137 [-0.0180, -0.0098] | -0.0004 [-0.0011, +0.0003] | +0.0122 [+0.0109, +0.0135] | +0.0110 [+0.0100, +0.0120] |
| across_phase | 35328 / 46 | 0.0415 | 0.0431 | 0.0421 | 0.0417 | 0.0575 | 0.0544 | -0.08 / -0.02 / -0.01 / -1.00 / -0.76 | -0.0011 [-0.0014, -0.0008] | -0.0004 [-0.0005, -0.0003] | +0.0144 [+0.0137, +0.0151] | +0.0127 [+0.0122, +0.0134] |
| aligned_minus_shuffled | 1472 / 46 | 0.0323 | 0.0378 | 0.0338 | 0.0332 | 0.0392 | 0.0351 | -0.30 / -0.06 / -0.03 / -0.42 / -0.15 | -0.0040 [-0.0052, -0.0027] | -0.0006 [-0.0008, -0.0004] | +0.0014 [+0.0003, +0.0025] | +0.0019 [+0.0010, +0.0028] |
| reversal_odd | 2944 / 46 | 0.0197 | 0.0244 | 0.0212 | 0.0207 | 0.0254 | 0.0221 | -0.35 / -0.10 / -0.06 / -0.47 / -0.17 | -0.0031 [-0.0040, -0.0023] | -0.0006 [-0.0007, -0.0004] | +0.0010 [+0.0003, +0.0018] | +0.0015 [+0.0008, +0.0021] |
| reversal_even | 2944 / 46 | 0.0219 | 0.0216 | 0.0217 | 0.0218 | 0.0216 | 0.0218 | +0.01 / +0.01 / +0.01 / +0.01 / +0.01 | +0.0001 [-0.0001, +0.0003] | +0.0000 [-0.0000, +0.0001] | +0.0000 [-0.0000, +0.0000] | +0.0000 [+0.0000, +0.0001] |
| surround | 4784 / 46 | 0.7467 | 0.2478 | 0.2152 | 0.2122 | 0.2448 | 0.2083 | -0.15 / +0.11 / +0.13 / -0.13 / +0.15 | -0.0327 [-0.0414, -0.0231] | -0.0030 [-0.0060, +0.0006] | -0.0030 [-0.0042, -0.0018] | -0.0038 [-0.0053, -0.0023] |
| center_surround_interaction | 2208 / 46 | 0.6661 | 0.3538 | 0.2517 | 0.2549 | 0.3606 | 0.2470 | -0.79 / +0.00 / -0.02 / -0.84 / +0.03 | -0.1021 [-0.1359, -0.0652] | +0.0032 [-0.0013, +0.0078] | +0.0068 [+0.0046, +0.0090] | -0.0079 [-0.0125, -0.0032] |
| center_effect_in_surround | 2208 / 46 | 0.1795 | 0.2371 | 0.2090 | 0.1958 | 0.2298 | 0.1844 | -0.73 / -0.35 / -0.18 / -0.63 / -0.03 | -0.0281 [-0.0345, -0.0211] | -0.0133 [-0.0188, -0.0075] | -0.0073 [-0.0085, -0.0059] | -0.0114 [-0.0184, -0.0042] |

Groups that separate normalization from plain energy (C − B) with an interval excluding zero (≥ 5 images): ['natural_signed_texture', 'phase_shuffle', 'photos', 'reversal_odd', 'aligned_minus_shuffled', 'across_phase', 'center_effect_in_surround'].
Groups that show signed linear responses add information (L − A) with an interval excluding zero (≥ 5 images): ['phase_shuffle', 'aperture_grating', 'aperture_grating_heldout_phases', 'surround', 'reversal_odd', 'aligned_minus_shuffled', 'across_phase', 'center_surround_interaction', 'center_effect_in_surround'].

**Reversal.** Odd part flips sign when the edit is reversed; even part persists. Mean |target| odd 0.0197, even 0.0219. R² on the odd part: A -0.35, B -0.10, C -0.06, L -0.47, CL -0.17; on the even part: A +0.01, B +0.01, C +0.01, L +0.01, CL +0.01. The added signed filter responses are odd for exact opposite edits; the full L model also includes A features.

**Surround suppression.** Centre effect E(s) = Δ(centre + surround s) − Δ(surround s alone); E(0) = Δ(centre alone). A negative change means the surround lowers the signed centre effect.

| surround angle | contrast | measured E(s) | E(s) − E(0) [CI] | E(s)/E(0) | predicted change A / B / C / L / CL |
|---:|---:|---|---|---:|---|
| 0 | 0.06 | +0.1249 [+0.0673, +0.1846] | -0.5446 [-0.6130, -0.4737] | 0.187 | -0.2556 / -0.4923 / -0.4992 / -0.2406 / -0.5087 |
| 0 | 0.12 | +0.0074 [-0.0510, +0.0639] | -0.6621 [-0.7412, -0.5806] | 0.011 | -0.4075 / -0.5769 / -0.5588 / -0.3890 / -0.5782 |
| 0 | 0.24 | +0.0237 [-0.0418, +0.0836] | -0.6458 [-0.7278, -0.5637] | 0.035 | -0.5096 / -0.6392 / -0.6044 / -0.4918 / -0.6315 |
| 90 | 0.06 | +0.0622 [+0.0179, +0.1111] | -0.6073 [-0.6835, -0.5280] | 0.093 | -0.2155 / -0.4428 / -0.4598 / -0.2168 / -0.4855 |
| 90 | 0.12 | -0.0850 [-0.1391, -0.0324] | -0.7545 [-0.8457, -0.6633] | -0.127 | -0.3702 / -0.5818 / -0.5695 / -0.3642 / -0.5986 |
| 90 | 0.24 | -0.0986 [-0.1538, -0.0416] | -0.7681 [-0.8622, -0.6707] | -0.147 | -0.4844 / -0.6907 / -0.6618 / -0.4728 / -0.6954 |

