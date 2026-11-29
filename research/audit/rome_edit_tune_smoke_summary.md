# Single-row person edit at L0 / tall 1:3 on tuning fit/check (smoke)

Fit: 15 images, 16 target keys in 15 images. Check: 3 images, 2 targets in 2 images, 23 small non-crowd persons. Edits scaled to a mean fit-target increase of +1.5. lambda_rel 0.01. only ids[0:500] loaded; [500:5000] including the [4000:5000] edit-evaluation slice untouched.

## Checks: PASSED

- tuning_sha256: 6eda3341cf9404bc062bb0358b4b4537602fd89cf12a2a106a64d7e61a24e12c
- budget_unit_test: {'budget0_stops_before_first_fp': True, 'budget1_keeps_tie_group_out': True, 'budget2_counts_ignored_as_non_fp': True}
- moment_symmetric_max_abs: 0.0
- fit_key_readout_max_abs: 2.86102294921875e-06
- fit_mean_increase: {'none': 0.0, 'bias': 1.5, 'identity': 1.4999999999999996, 'preservation': 1.5000000000000002}
- fit_mean_increase_ok: True
- identity_loio_heldout_target_increase: {'mean': 1.4056668411114026, 'median': 1.4127131114808715, 'min': 0.8815221102112509, 'fraction_ge_1': 0.9375}
- l0_type5_person_readout_max_abs: 3.814697265625e-06
- census_final_hit_mismatch_check: 0
- edit_only_row_entries_changed_all: True
- edit_regression_unchanged_all: True
- edit_analytic_delta_max_abs: 3.814697265625e-06
- traced_postprocess_equals_model_all: True
- solve: {'lambda_rel': 0.01, 'lambda': 0.004108804878705156, 'solve_rel_residual': 8.624108506645054e-14, 'min_eig_A': 0.004108804878705155}

## Preservation moment (fit)

Strata: {'background_uniform': {'vectors': 480, 'weight': 0.16666666666666666}, 'background_hard': {'vectors': 120, 'weight': 0.16666666666666666}, 'similar_fg': {'vectors': 23, 'weight': 0.3333333333333333}, 'larger_people': {'vectors': 135, 'weight': 0.3333333333333333}}
Similar classes (fit-chosen by mean person probability at usable type-5 cells): ['chair']

## Edits on check

| edit | update norm | bias | check-target increase mean [min, max] | recovered | lost | person FP ≥0.1 (L0 t5) | person FP ≥0.3 | person FP all |
|---|---:|---:|---|---|---|---:|---:|---:|
| none | 0.000 | 0.00 | 0 [0, 0] | – | – | 149 (61) | 4 | 192 |
| bias | 0.000 | 1.50 | 1.500 [1.500, 1.500] | {'check_target': 1} | {'small_person_other': 1} | 267 (203) | 79 | 312 |
| identity | 0.128 | 0.00 | 1.344 [1.343, 1.346] | {'check_target': 1} | {'small_person_other': 1} | 230 (159) | 60 | 273 |
| preservation | 1.532 | 0.00 | 0.157 [-0.143, 0.456] | {'check_target': 1} | – | 159 (71) | 5 | 199 |

## Small-person recall at a matched person-FP budget (check)

Budget = no-change person-FP count at score ≥ τ. Each edit uses its lowest threshold within the budget. Differences vs no change with a 95% paired image bootstrap.

| τ | budget | none | bias | identity | preservation |
|---:|---:|---:|---|---|---|
| 0.05 | 192 | 0.2174 | 0.2174 (+0.0000, [-0.1000, +0.0769]; thr 0.145) | 0.2174 (+0.0000, [-0.1000, +0.0769]; thr 0.125) | 0.2609 (+0.0435, [-0.1000, +0.0769]; thr 0.060) |
| 0.1 | 149 | 0.2174 | 0.2174 (+0.0000, [-0.1000, +0.0769]; thr 0.181) | 0.2174 (+0.0000, [-0.1000, +0.0769]; thr 0.151) | 0.2609 (+0.0435, [-0.1000, +0.0769]; thr 0.103) |
| 0.2 | 10 | 0.0435 | 0.1304 (+0.0870, [+0.0000, +0.1538]; thr 0.486) | 0.0870 (+0.0435, [+0.0000, +0.0769]; thr 0.483) | 0.0870 (+0.0435, [+0.0000, +0.0769]; thr 0.240) |
| 0.3 | 4 | 0.0000 | 0.0870 (+0.0870, [+0.0000, +0.1538]; thr 0.510) | 0.0435 (+0.0435, [+0.0000, +0.0769]; thr 0.532) | 0.0000 (+0.0000, [+0.0000, +0.0000]; thr 0.342) |
| 0.5 | 0 | 0.0000 | 0.0435 (+0.0435, [+0.0000, +0.0769]; thr 0.576) | 0.0000 (+0.0000, [+0.0000, +0.0000]; thr 0.972) | 0.0000 (+0.0000, [+0.0000, +0.0000]; thr 0.972) |

Small-person recall over the full final output (300 cap): {'none': 0.2174, 'bias': 0.2174, 'identity': 0.2174, 'preservation': 0.2609}

## Logit drift by preservation stratum

| edit | stratum | fit mean | fit mean abs | check n | check mean | check mean abs | check p95 abs | check max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| bias | background_uniform | 1.500 | 1.500 | 96 | 1.500 | 1.500 | 1.500 | 1.500 |
| bias | background_hard | 1.500 | 1.500 | 24 | 1.500 | 1.500 | 1.500 | 1.500 |
| bias | larger_people | 1.500 | 1.500 | 3 | 1.500 | 1.500 | 1.500 | 1.500 |
| identity | background_uniform | 1.122 | 1.122 | 96 | 1.132 | 1.132 | 1.418 | 1.616 |
| identity | background_hard | 1.498 | 1.498 | 24 | 1.331 | 1.331 | 1.622 | 1.708 |
| identity | larger_people | 1.410 | 1.410 | 3 | 1.124 | 1.124 | 1.332 | 1.366 |
| preservation | background_uniform | 0.015 | 0.125 | 96 | -0.038 | 0.221 | 0.576 | 0.578 |
| preservation | background_hard | 0.033 | 0.075 | 24 | -0.031 | 0.184 | 0.472 | 0.552 |
| preservation | larger_people | 0.00121 | 0.046 | 3 | -0.056 | 0.105 | 0.221 | 0.039 |

## Ridge sensitivity (fit strata only, no check scoring)

Held-out = leave-one-target-image-out on fit: the key is refit without one image, and that image's targets are scored. Identity edit held-out: {'mean': 1.4056668411114026, 'median': 1.4127131114808715, 'min': 0.8815221102112509, 'fraction_ge_1': 0.9375}.

| lambda_rel | update norm | fit target inc min/max | held-out inc mean / min / frac ≥1 | bg_uniform mean abs | bg_hard mean | similar mean | larger people mean |
|---:|---:|---|---|---:|---:|---:|---:|
| 0.0001 | 4.128 | 0.59 / 2.89 | 0.10 / -0.67 / 0.06 | 0.059 | 0.00346 | 0.000369 | 0.000317 |
| 0.001 | 2.407 | 0.75 / 2.96 | 0.16 / -0.44 / 0.00 | 0.084 | 0.00979 | 0.00195 | 0.000646 |
| 0.01 | 1.532 | 0.66 / 3.10 | 0.15 / -0.53 / 0.00 | 0.125 | 0.033 | 0.00812 | 0.00121 |
| 0.1 | 0.968 | 0.66 / 2.94 | 0.17 / -0.39 / 0.06 | 0.196 | 0.131 | 0.034 | 0.00325 |
| 1 | 0.573 | 0.67 / 2.87 | 0.34 / -0.25 / 0.06 | 0.284 | 0.430 | 0.134 | 0.044 |

## Lost and recovered objects (check)

- bias recovered: 31118/2152737 person check_target (anchor 1739)
- bias lost: 79969/1756713 person small_person_other area 795
- identity recovered: 31118/2152737 person check_target (anchor 1739)
- identity lost: 79969/1756713 person small_person_other area 795
- preservation recovered: 31118/2152737 person check_target (anchor 1739)
- preservation lost: none
