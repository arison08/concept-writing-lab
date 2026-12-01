# How much correction is enough?

**Ground-truth-guided diagnostics on the 500 already-used tuning images: partial box corrections (fraction alpha of the encoded offset gap to ground truth) crossed with smaller target-class logit boosts. Held-out scoring is pending.**

**Smoke run** on the first two tuning images with a target; it verifies the pipeline.

14 frozen missed small objects with their census anchors (from `factorial_frozen__tune_v1`), 2 images. Each setting moves every target anchor's encoded offsets a fraction α of the way to ground truth and adds δ to its target-class logit, jointly per image, and then runs normal postprocessing. Row α = 0 is the score-only arm and column δ = 0 the box-only arm. [Protocol](../../../small_object_dose_protocol.md) · [Frozen grid](../dose_frozen__smoke_v1.json)

Verification: unedited_checks_ok True, baseline_postprocess_reproduced True, identity_reproduced True, only_planned_rows True, only_planned_entries True, boost_max_abs_error 4.8e-07, alpha0_decode_max_abs_px 0.0e+00, gt_roundtrip_max_abs_px 3.1e-05, replay {'pass': True, 'against': 'research/audit/small_object_oracle/factorial__smoke_v1', 'recovery_mismatches': 0, 'ap_max_abs_diff': 0.0, 'baseline_ap_max_abs_diff': 0.0}.

## Small-object AP (0.50:0.95), COCO maxDets 100

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 8.33 | 8.33 | 8.38 | 8.75 | 10.06 |
| 0.25 | 8.84 | 9.01 | 9.52 | 11.88 | 15.74 |
| 0.5 | 10.28 | 10.78 | 12.12 | 18.25 | 24.91 |
| 0.75 | 11.80 | 12.95 | 16.01 | 29.92 | 42.73 |
| 1 | 13.41 | 15.54 | 21.09 | 49.66 | 71.76 |

## AP50 small

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 16.67 | 16.67 | 17.17 | 20.83 | 33.65 |
| 0.25 | 21.74 | 23.41 | 27.53 | 43.77 | 56.78 |
| 0.5 | 21.74 | 23.41 | 27.53 | 44.32 | 58.35 |
| 0.75 | 21.74 | 23.87 | 29.42 | 58.00 | 80.09 |
| 1 | 21.74 | 23.87 | 29.42 | 58.00 | 80.09 |

## AP75 small

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.25 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.75 | 5.07 | 6.75 | 10.87 | 27.65 | 41.69 |
| 1 | 5.07 | 7.20 | 12.75 | 41.33 | 63.43 |

## Recovered targets at IoU 0.50 (of 14)

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 1 | 1 | 2 |
| 0.25 | 2 | 4 | 5 | 5 | 6 |
| 0.5 | 2 | 4 | 5 | 6 | 8 |
| 0.75 | 2 | 6 | 8 | 10 | 13 |
| 1 | 2 | 6 | 8 | 10 | 13 |

## Matches gained / lost (all objects) at IoU 0.50

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | +0 / −0 | +0 / −0 | +1 / −0 | +1 / −0 | +2 / −0 |
| 0.25 | +2 / −0 | +4 / −0 | +5 / −0 | +5 / −0 | +6 / −0 |
| 0.5 | +2 / −0 | +4 / −0 | +5 / −0 | +6 / −0 | +8 / −0 |
| 0.75 | +2 / −0 | +6 / −0 | +8 / −0 | +10 / −0 | +13 / −0 |
| 1 | +2 / −0 | +6 / −0 | +8 / −0 | +10 / −0 | +13 / −0 |

## Recovered targets at IoU 0.75 (of 14)

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 |
| 0.25 | 0 | 0 | 0 | 0 | 0 |
| 0.5 | 0 | 0 | 0 | 0 | 0 |
| 0.75 | 2 | 4 | 5 | 6 | 7 |
| 1 | 2 | 6 | 8 | 10 | 13 |

## Matches gained / lost (all objects) at IoU 0.75

| Box correction α \ boost δ | 0 | 0.25 | 0.5 | 1 | 1.5 |
|---|---:|---:|---:|---:|---:|
| 0 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 |
| 0.25 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 |
| 0.5 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 |
| 0.75 | +2 / −0 | +4 / −0 | +5 / −0 | +6 / −0 | +7 / −0 |
| 1 | +2 / −0 | +6 / −0 | +8 / −0 | +10 / −0 | +13 / −0 |

## Arms: net small-object matches versus baseline [95% CI]

| Arm | Setting | IoU 0.50 | IoU 0.75 | AP small |
|---|---|---:|---:|---:|
| box only | α=0.25, δ=0 | +2 | +0 | 8.84 |
| box only | α=0.5, δ=0 | +2 | +0 | 10.28 |
| box only | α=0.75, δ=0 | +2 | +2 | 11.80 |
| box only | α=1, δ=0 | +2 | +2 | 13.41 |
| score only | α=0, δ=0.25 | +0 | +0 | 8.33 |
| score only | α=0, δ=0.5 | +1 | +0 | 8.38 |
| score only | α=0, δ=1 | +1 | +0 | 8.75 |
| score only | α=0, δ=1.5 | +2 | +0 | 10.06 |
| both | α=0.25, δ=0.25 | +4 | +0 | 9.01 |
| both | α=0.5, δ=0.5 | +5 | +0 | 12.12 |
| both | α=0.75, δ=1 | +10 | +6 | 29.92 |
| both | α=1, δ=1.5 | +13 | +13 | 71.76 |

## Size of the change needed to recover a target

IoU 0.50, median [quartiles]:

- Box only: 2 recovered; smallest α 0.25 [0.25, 0.25] (n=2) (counts {'0': 0, '0.25': 2, '0.5': 0, '0.75': 0, '1': 0}); IoU with ground truth there 0.525 [0.515, 0.536] (n=2); IoU gain 0.088 [0.086, 0.089] (n=2); centre shift 1.76 [1.55, 1.98] (n=2) px; |Δ log w| 0.109 [0.082, 0.136] (n=2); |Δ log h| 0.101 [0.068, 0.134] (n=2); non-monotone 0.
- Score only: 2 recovered; smallest δ 1.00 [0.75, 1.25] (n=2) (counts {'0': 0, '0.25': 0, '0.5': 1, '1': 0, '1.5': 1}); target-class probability gain 0.0259 [0.0243, 0.0276] (n=2); non-monotone 0.
- Smallest α by boost: δ=0: 2 recovered, counts {'0': 0, '0.25': 2, '0.5': 0, '0.75': 0, '1': 0}; δ=0.25: 6 recovered, counts {'0': 0, '0.25': 4, '0.5': 0, '0.75': 2, '1': 0}; δ=0.5: 8 recovered, counts {'0': 1, '0.25': 4, '0.5': 0, '0.75': 3, '1': 0}; δ=1: 10 recovered, counts {'0': 1, '0.25': 4, '0.5': 1, '0.75': 4, '1': 0}; δ=1.5: 13 recovered, counts {'0': 2, '0.25': 4, '0.5': 2, '0.75': 5, '1': 0}.

IoU 0.75, median [quartiles]:

- Box only: 2 recovered; smallest α 0.75 [0.75, 0.75] (n=2) (counts {'0': 0, '0.25': 0, '0.5': 0, '0.75': 2, '1': 0}); IoU with ground truth there 0.786 [0.775, 0.797] (n=2); IoU gain 0.348 [0.346, 0.350] (n=2); centre shift 5.29 [4.64, 5.95] (n=2) px; |Δ log w| 0.327 [0.247, 0.408] (n=2); |Δ log h| 0.303 [0.205, 0.401] (n=2); non-monotone 0.
- Score only: 0 recovered; smallest δ — (counts {'0': 0, '0.25': 0, '0.5': 0, '1': 0, '1.5': 0}); target-class probability gain —; non-monotone 0.
- Smallest α by boost: δ=0: 2 recovered, counts {'0': 0, '0.25': 0, '0.5': 0, '0.75': 2, '1': 0}; δ=0.25: 6 recovered, counts {'0': 0, '0.25': 0, '0.5': 0, '0.75': 4, '1': 2}; δ=0.5: 8 recovered, counts {'0': 0, '0.25': 0, '0.5': 0, '0.75': 5, '1': 3}; δ=1: 10 recovered, counts {'0': 0, '0.25': 0, '0.5': 0, '0.75': 6, '1': 4}; δ=1.5: 13 recovered, counts {'0': 0, '0.25': 0, '0.5': 0, '0.75': 7, '1': 6}.
