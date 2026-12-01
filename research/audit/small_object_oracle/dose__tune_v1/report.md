# How much correction is enough?

**Ground-truth-guided diagnostics on the 500 already-used tuning images: partial box corrections (fraction alpha of the encoded offset gap to ground truth) crossed with smaller target-class logit boosts. Held-out scoring is pending.**

1188 frozen missed small objects with their census anchors (from `factorial_frozen__tune_v1`), 500 images. Each setting moves every target anchor's encoded offsets a fraction α of the way to ground truth and adds δ to its target-class logit, jointly per image, and then runs normal postprocessing. Row α = 0 is the score-only arm and column δ = 0 the box-only arm. [Protocol](../../../small_object_dose_protocol.md) · [Frozen grid](../dose_frozen__tune_v1.json)

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, identity_reproduced True, only_planned_rows True, only_planned_entries True, boost_max_abs_error 9.5e-07, alpha0_decode_max_abs_px 0.0e+00, gt_roundtrip_max_abs_px 3.1e-05, replay {'pass': True, 'against': 'research/audit/small_object_oracle/factorial__tune_v1', 'recovery_mismatches': 0, 'ap_max_abs_diff': 0.0, 'baseline_ap_max_abs_diff': 0.0}.

## Small-object AP (0.50:0.95), COCO maxDets 100

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 1.85 | 1.92 | 2.58 | 3.05 | 4.04 |
| 0.25 | 1.95 | 2.28 | 3.51 | 4.71 | 6.58 |
| 0.5 | 2.26 | 3.04 | 4.97 | 7.74 | 11.43 |
| 0.75 | 2.90 | 4.60 | 7.88 | 14.37 | 20.81 |
| 1 | 3.63 | 6.67 | 11.89 | 23.77 | 35.52 |

## AP50 small

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 5.82 | 6.14 | 8.82 | 11.03 | 14.74 |
| 0.25 | 6.60 | 8.08 | 11.62 | 16.57 | 22.75 |
| 0.5 | 7.34 | 9.54 | 13.94 | 22.71 | 32.19 |
| 0.75 | 8.08 | 11.17 | 16.44 | 27.86 | 38.68 |
| 1 | 8.20 | 11.51 | 17.02 | 29.22 | 41.16 |

## AP75 small

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.91 | 0.92 | 0.91 | 0.96 | 0.85 |
| 0.25 | 0.91 | 0.99 | 1.03 | 1.23 | 1.44 |
| 0.5 | 0.92 | 1.11 | 2.84 | 3.60 | 5.86 |
| 0.75 | 1.88 | 3.66 | 7.39 | 14.23 | 21.08 |
| 1 | 2.53 | 5.51 | 10.64 | 22.44 | 34.13 |

## Recovered targets at IoU 0.50 (of 1188)

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 59 | 103 | 164 | 199 |
| 0.25 | 97 | 200 | 261 | 359 | 416 |
| 0.5 | 207 | 328 | 405 | 532 | 621 |
| 0.75 | 317 | 461 | 551 | 694 | 813 |
| 1 | 338 | 488 | 582 | 739 | 865 |

## Matches gained / lost (all objects) at IoU 0.50

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | +0 / −0 | +60 / −1 | +104 / −1 | +165 / −1 | +200 / −1 |
| 0.25 | +97 / −5 | +200 / −7 | +261 / −7 | +359 / −7 | +416 / −7 |
| 0.5 | +208 / −6 | +329 / −8 | +406 / −9 | +532 / −9 | +621 / −9 |
| 0.75 | +319 / −7 | +463 / −8 | +553 / −8 | +695 / −9 | +814 / −9 |
| 1 | +340 / −7 | +490 / −7 | +584 / −7 | +741 / −8 | +867 / −8 |

## Recovered targets at IoU 0.75 (of 1188)

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 5 | 8 | 10 | 16 |
| 0.25 | 0 | 10 | 14 | 26 | 35 |
| 0.5 | 6 | 38 | 57 | 81 | 106 |
| 0.75 | 206 | 295 | 358 | 464 | 530 |
| 1 | 336 | 488 | 582 | 739 | 865 |

## Matches gained / lost (all objects) at IoU 0.75

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | +0 / −0 | +5 / −0 | +8 / −0 | +10 / −1 | +16 / −2 |
| 0.25 | +2 / −0 | +12 / −0 | +16 / −0 | +28 / −0 | +37 / −1 |
| 0.5 | +10 / −0 | +42 / −0 | +61 / −0 | +85 / −0 | +110 / −1 |
| 0.75 | +210 / −0 | +299 / −0 | +362 / −0 | +468 / −0 | +534 / −0 |
| 1 | +340 / −0 | +492 / −0 | +586 / −0 | +743 / −0 | +869 / −1 |

## Arms: net small-object matches versus baseline [95% CI]

| Arm | Setting | IoU 0.50 | IoU 0.75 | AP small |
|---|---|---:|---:|---:|
| box only | α=0.25, δ=0 | +92 [+69, +117] | +2 [+0, +5] | 1.95 |
| box only | α=0.5, δ=0 | +203 [+163, +246] | +10 [+4, +17] | 2.26 |
| box only | α=0.75, δ=0 | +313 [+256, +374] | +210 [+168, +255] | 2.90 |
| box only | α=1, δ=0 | +334 [+273, +401] | +340 [+278, +408] | 3.63 |
| score only | α=0, δ=0.25 | +58 [+41, +76] | +5 [+1, +10] | 1.92 |
| score only | α=0, δ=0.5 | +102 [+77, +131] | +8 [+2, +15] | 2.58 |
| score only | α=0, δ=1 | +163 [+127, +202] | +9 [+2, +16] | 3.05 |
| score only | α=0, δ=1.5 | +198 [+158, +243] | +15 [+7, +25] | 4.04 |
| both | α=0.25, δ=0.25 | +193 [+153, +236] | +12 [+5, +20] | 2.28 |
| both | α=0.5, δ=0.5 | +398 [+327, +473] | +61 [+43, +80] | 4.97 |
| both | α=0.75, δ=1 | +687 [+577, +803] | +468 [+390, +552] | 14.37 |
| both | α=1, δ=1.5 | +860 [+726, +1002] | +868 [+733, +1012] | 35.52 |

## Size of the change needed to recover a target

IoU 0.50, median [quartiles]:

- Box only: 339 recovered; smallest α 0.50 [0.25, 0.75] (n=339) (counts {'0': 0, '0.25': 97, '0.5': 110, '0.75': 110, '1': 22}); IoU with ground truth there 0.603 [0.559, 0.671] (n=339); IoU gain 0.231 [0.102, 0.402] (n=339); centre shift 2.05 [1.15, 3.40] (n=339) px; |Δ log w| 0.176 [0.074, 0.402] (n=339); |Δ log h| 0.129 [0.053, 0.315] (n=339); non-monotone 1.
- Score only: 199 recovered; smallest δ 0.50 [0.25, 1.00] (n=199) (counts {'0': 0, '0.25': 59, '0.5': 44, '1': 61, '1.5': 35}); target-class probability gain 0.0293 [0.0211, 0.0466] (n=199); non-monotone 0.
- Smallest α by boost: δ=0: 339 recovered, counts {'0': 0, '0.25': 97, '0.5': 110, '0.75': 110, '1': 22}; δ=0.25: 489 recovered, counts {'0': 59, '0.25': 143, '0.5': 127, '0.75': 133, '1': 27}; δ=0.5: 585 recovered, counts {'0': 103, '0.25': 161, '0.5': 143, '0.75': 147, '1': 31}; δ=1: 741 recovered, counts {'0': 164, '0.25': 196, '0.5': 174, '0.75': 162, '1': 45}; δ=1.5: 865 recovered, counts {'0': 199, '0.25': 218, '0.5': 205, '0.75': 192, '1': 51}.

IoU 0.75, median [quartiles]:

- Box only: 337 recovered; smallest α 0.75 [0.75, 1.00] (n=337) (counts {'0': 0, '0.25': 0, '0.5': 6, '0.75': 200, '1': 131}); IoU with ground truth there 0.835 [0.796, 1.000] (n=337); IoU gain 0.394 [0.354, 0.743] (n=337); centre shift 3.46 [2.43, 5.41] (n=337) px; |Δ log w| 0.351 [0.147, 0.554] (n=337); |Δ log h| 0.233 [0.109, 0.445] (n=337); non-monotone 1.
- Score only: 16 recovered; smallest δ 0.75 [0.25, 1.50] (n=16) (counts {'0': 0, '0.25': 5, '0.5': 3, '1': 2, '1.5': 6}); target-class probability gain 0.0249 [0.0170, 0.0356] (n=16); non-monotone 0.
- Smallest α by boost: δ=0: 337 recovered, counts {'0': 0, '0.25': 0, '0.5': 6, '0.75': 200, '1': 131}; δ=0.25: 489 recovered, counts {'0': 5, '0.25': 5, '0.5': 28, '0.75': 257, '1': 194}; δ=0.5: 584 recovered, counts {'0': 8, '0.25': 6, '0.5': 43, '0.75': 302, '1': 225}; δ=1: 740 recovered, counts {'0': 10, '0.25': 16, '0.5': 55, '0.75': 383, '1': 276}; δ=1.5: 865 recovered, counts {'0': 16, '0.25': 19, '0.5': 71, '0.75': 424, '1': 335}.
