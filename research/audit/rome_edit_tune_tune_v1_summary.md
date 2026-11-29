# Single-row person edit at L0 / tall 1:3 on tuning fit/check (tune_v1)

Fit: 250 images, 16 target keys in 15 images. Check: 250 images, 8 targets in 6 images, 210 small non-crowd persons. Edits scaled to a mean fit-target increase of +1.5. lambda_rel 0.01. only ids[0:500] loaded; [500:5000] including the [4000:5000] edit-evaluation slice untouched.

## Checks: PASSED

- tuning_sha256: 6eda3341cf9404bc062bb0358b4b4537602fd89cf12a2a106a64d7e61a24e12c
- budget_unit_test: {'budget0_stops_before_first_fp': True, 'budget1_keeps_tie_group_out': True, 'budget2_counts_ignored_as_non_fp': True}
- moment_symmetric_max_abs: 0.0
- fit_key_readout_max_abs: 2.86102294921875e-06
- fit_mean_increase: {'none': 0.0, 'bias': 1.5, 'identity': 1.4999999999999996, 'preservation': 1.5000000000000002}
- fit_mean_increase_ok: True
- identity_loio_heldout_target_increase: {'mean': 1.4056668411114026, 'median': 1.4127131114808715, 'min': 0.8815221102112509, 'fraction_ge_1': 0.9375}
- l0_type5_person_readout_max_abs: 4.76837158203125e-06
- census_final_hit_mismatch_check: 0
- edit_only_row_entries_changed_all: True
- edit_regression_unchanged_all: True
- edit_analytic_delta_max_abs: 5.7220458984375e-06
- traced_postprocess_equals_model_all: True
- solve: {'lambda_rel': 0.01, 'lambda': 0.004532259574292427, 'solve_rel_residual': 2.1560271266612636e-14, 'min_eig_A': 0.004532259574292411}

## Preservation moment (fit)

Strata: {'background_uniform': {'vectors': 8000, 'weight': 0.16666666666666666}, 'background_hard': {'vectors': 2000, 'weight': 0.16666666666666666}, 'similar_fg': {'vectors': 438, 'weight': 0.3333333333333333}, 'larger_people': {'vectors': 688, 'weight': 0.3333333333333333}}
Similar classes (fit-chosen by mean person probability at usable type-5 cells): ['backpack', 'car', 'chair', 'motorcycle', 'truck', 'tie', 'tennis racket', 'tv', 'surfboard', 'couch']

## Edits on check

| edit | update norm | bias | check-target increase mean [min, max] | recovered | lost | person FP ≥0.1 (L0 t5) | person FP ≥0.3 | person FP all |
|---|---:|---:|---|---|---|---:|---:|---:|
| none | 0.000 | 0.00 | 0 [0, 0] | – | – | 1567 (547) | 50 | 17690 |
| bias | 0.000 | 1.50 | 1.500 [1.500, 1.500] | {'small_person_other': 3, 'larger_person': 2, 'check_target': 4, 'other_class': 1} | {'small_person_other': 10, 'other_class': 19, 'larger_person': 4} | 10117 (9615) | 1105 | 31585 |
| identity | 0.128 | 0.00 | 1.171 [0.925, 1.346] | {'small_person_other': 3, 'larger_person': 2, 'check_target': 4} | {'small_person_other': 9, 'other_class': 13, 'larger_person': 1} | 7202 (6613) | 675 | 26562 |
| preservation | 1.415 | 0.00 | 0.139 [-0.364, 0.737] | {'check_target': 3, 'small_person_other': 1, 'larger_person': 3} | {'larger_person': 2, 'small_person_other': 4} | 1926 (969) | 55 | 18019 |

## Small-person recall at a matched person-FP budget (check)

Budget = no-change person-FP count at score ≥ τ. Each edit uses its lowest threshold within the budget. Differences vs no change with a 95% paired image bootstrap.

| τ | budget | none | bias | identity | preservation |
|---:|---:|---:|---|---|---|
| 0.05 | 6329 | 0.2905 | 0.2476 (-0.0429, [-0.0957, +0.0046]; thr 0.143) | 0.2619 (-0.0286, [-0.0763, +0.0216]; thr 0.110) | 0.2952 (+0.0048, [-0.0268, +0.0333]; thr 0.053) |
| 0.1 | 1567 | 0.2048 | 0.1905 (-0.0143, [-0.0583, +0.0305]; thr 0.270) | 0.2000 (-0.0048, [-0.0531, +0.0362]; thr 0.230) | 0.2190 (+0.0143, [-0.0207, +0.0453]; thr 0.106) |
| 0.2 | 112 | 0.0476 | 0.0667 (+0.0190, [-0.0287, +0.0619]; thr 0.449) | 0.0667 (+0.0190, [-0.0248, +0.0670]; thr 0.443) | 0.0524 (+0.0048, [-0.0187, +0.0396]; thr 0.236) |
| 0.3 | 50 | 0.0190 | 0.0333 (+0.0143, [-0.0190, +0.0489]; thr 0.503) | 0.0286 (+0.0095, [-0.0182, +0.0549]; thr 0.505) | 0.0286 (+0.0095, [-0.0104, +0.0270]; thr 0.305) |
| 0.5 | 15 | 0.0000 | 0.0048 (+0.0048, [+0.0000, +0.0149]; thr 0.662) | 0.0095 (+0.0095, [+0.0000, +0.0224]; thr 0.674) | 0.0000 (+0.0000, [+0.0000, +0.0000]; thr 0.514) |

Small-person recall over the full final output (300 cap): {'none': 0.3381, 'bias': 0.3238, 'identity': 0.3286, 'preservation': 0.3381}

## Logit drift by preservation stratum

| edit | stratum | fit mean | fit mean abs | check n | check mean | check mean abs | check p95 abs | check max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bias | background_uniform | 1.500 | 1.500 | 8000 | 1.500 | 1.500 | 1.500 | 1.500 |
| bias | background_hard | 1.500 | 1.500 | 2000 | 1.500 | 1.500 | 1.500 | 1.500 |
| bias | larger_people | 1.500 | 1.500 | 448 | 1.500 | 1.500 | 1.500 | 1.500 |
| bias | similar_fg | 1.500 | 1.500 | 393 | 1.500 | 1.500 | 1.500 | 1.500 |
| identity | background_uniform | 1.043 | 1.043 | 8000 | 1.035 | 1.035 | 1.358 | 2.023 |
| identity | background_hard | 1.288 | 1.288 | 2000 | 1.293 | 1.293 | 1.719 | 2.084 |
| identity | larger_people | 1.402 | 1.402 | 448 | 1.411 | 1.411 | 1.715 | 2.013 |
| identity | similar_fg | 1.452 | 1.452 | 393 | 1.486 | 1.486 | 1.872 | 2.284 |
| preservation | background_uniform | 0.029 | 0.167 | 8000 | 0.00139 | 0.169 | 0.441 | 1.210 |
| preservation | background_hard | 0.058 | 0.204 | 2000 | 0.028 | 0.226 | 0.612 | 1.210 |
| preservation | larger_people | 0.013 | 0.120 | 448 | -0.00422 | 0.198 | 0.519 | 0.927 |
| preservation | similar_fg | 0.032 | 0.120 | 393 | 0.074 | 0.249 | 0.639 | 1.303 |

## Ridge sensitivity (fit strata only, no check scoring)

Held-out = leave-one-target-image-out on fit: the key is refit without one image, and that image's targets are scored. Identity edit held-out: {'mean': 1.4056668411114026, 'median': 1.4127131114808715, 'min': 0.8815221102112509, 'fraction_ge_1': 0.9375}.

| lambda_rel | update norm | fit target inc min/max | held-out inc mean / min / frac ≥1 | bg_uniform mean abs | bg_hard mean | similar mean | larger people mean |
|---:|---:|---|---|---:|---:|---:|---:|
| 0.0001 | 2.673 | 0.49 / 3.67 | 0.21 / -0.64 / 0.00 | 0.162 | 0.044 | 0.022 | 0.00738 |
| 0.001 | 2.176 | 0.53 / 3.58 | 0.22 / -0.59 / 0.00 | 0.163 | 0.046 | 0.024 | 0.00828 |
| 0.01 | 1.415 | 0.62 / 3.22 | 0.25 / -0.44 / 0.00 | 0.167 | 0.058 | 0.032 | 0.013 |
| 0.1 | 0.858 | 0.56 / 2.73 | 0.33 / -0.36 / 0.06 | 0.184 | 0.110 | 0.062 | 0.033 |
| 1 | 0.489 | 0.54 / 2.11 | 0.56 / -0.22 / 0.25 | 0.238 | 0.245 | 0.171 | 0.107 |

## Lost and recovered objects (check)

- bias recovered: 356612/2028931 person small_person_other (anchor 809); 436617/1276756 person larger_person (anchor 1043); 436617/1685926 person check_target (anchor 797); 436617/1697963 person check_target (anchor 743); 280891/1717168 person larger_person (anchor 965); 296284/1079529 donut other_class (anchor 1494); 140203/1263676 person check_target (anchor 47); 31118/2152737 person check_target (anchor 1739); 531135/1690338 person small_person_other (anchor 1889); 395575/433812 person small_person_other (anchor 755)
- bias lost: 79969/1756713 person small_person_other area 795; 555972/1585440 chair other_class area 12798; 436617/2018952 person larger_person area 1801; 236599/460202 person small_person_other area 97; 140583/66595 sheep other_class area 764; 140583/67997 sheep other_class area 72; 140583/1820769 cow other_class area 569; 140583/1820880 cow other_class area 551; 388258/1489433 bottle other_class area 1334; 112298/79572 bottle other_class area 921; 572620/1314021 person small_person_other area 458; 459272/1700329 person larger_person area 1474; 459272/1729370 person larger_person area 1419; 398028/544161 person small_person_other area 946; 398028/1739109 person small_person_other area 682; 398028/2031134 person small_person_other area 659; 336232/1373901 truck other_class area 1602; 336232/1782336 car other_class area 1799; 163640/1171037 backpack other_class area 2743; 140203/1736197 person small_person_other area 655
- identity recovered: 356612/2028931 person small_person_other (anchor 809); 436617/1276756 person larger_person (anchor 1043); 436617/1685926 person check_target (anchor 797); 436617/1697963 person check_target (anchor 743); 280891/1717168 person larger_person (anchor 845); 140203/1263676 person check_target (anchor 47); 31118/2152737 person check_target (anchor 1739); 531135/1690338 person small_person_other (anchor 1889); 395575/433812 person small_person_other (anchor 755)
- identity lost: 79969/1756713 person small_person_other area 795; 555972/1585440 chair other_class area 12798; 236599/460202 person small_person_other area 97; 140583/67997 sheep other_class area 72; 140583/1820880 cow other_class area 551; 388258/1489433 bottle other_class area 1334; 572620/1314021 person small_person_other area 458; 459272/1700329 person larger_person area 1474; 398028/544161 person small_person_other area 946; 398028/1739109 person small_person_other area 682; 336232/1373901 truck other_class area 1602; 336232/1782336 car other_class area 1799; 140203/1736197 person small_person_other area 655; 397303/1596250 chair other_class area 858; 397303/1599553 chair other_class area 1131; 397303/1945844 chair other_class area 804; 500613/1372833 truck other_class area 876; 341973/1391132 bench other_class area 1408; 212800/2008899 person small_person_other area 567; 142620/681675 cup other_class area 2055
- preservation recovered: 79969/2008882 person check_target (anchor 311); 356612/2028931 person small_person_other (anchor 809); 436617/1276756 person larger_person (anchor 923); 436617/1697963 person check_target (anchor 623); 572620/1324273 person larger_person (anchor 1371); 280891/1717168 person larger_person (anchor 965); 31118/2152737 person check_target (anchor 1739)
- preservation lost: 260106/235864 person larger_person area 1109; 342128/1703652 person small_person_other area 687; 255749/209965 person larger_person area 3156; 531135/1264168 person small_person_other area 135; 531135/1275629 person small_person_other area 194; 51976/2151484 person small_person_other area 591
