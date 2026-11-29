# Anchor selection for the +1.5 person boost (tune_v1)

500 tuning images, 5 image-level folds, candidates = L0 tall-1:3 anchors. Training label: decoded IoU ≥ 0.5 with a missed small person. only ids[0:500] loaded; [500:5000] including [4000:5000] untouched. Figure: `rome_anchor_selector_tune_v1.svg`.

## Checks: PASSED

- tuning_sha256: 6eda3341cf9404bc062bb0358b4b4537602fd89cf12a2a106a64d7e61a24e12c
- baseline_equals_model_all: True
- census_hit_mismatches: 0
- target_anchors_recoverable_all: True
- pass2_baseline_reproduces_all: True
- boost_entries_changed_ok_all: True
- oracle_single_target_matches_saved: 18/18
- logistic_converged_all: True
- folds_disjoint_and_cover: [(0, 100), (1, 100), (2, 100), (3, 100), (4, 100)]

## Counts

- images: 500
- candidates: 200000
- recoverable_anchors: 44
- recoverable_objects: 30
- images_with_recoverable: 26
- census_targets: 24
- missed_small_persons: 309
- baseline_person_fp_all: 34041
- baseline_person_fp_ge_0.1: 3199
- recoverable_by_stage: {'topk_dropped': 21, 'cap_dropped': 6, 'in_final': 1, 'nms_suppressed': 15, 'below_threshold': 1}
- all_candidates_by_stage: {'topk_dropped': 121680, 'in_final': 13030, 'nms_suppressed': 10478, 'below_threshold': 44290, 'cap_dropped': 10522}

## Held-out ranking quality (pooled over folds)

| selector | AP recoverable | AP census targets |
|---|---:|---:|
| person_score | 0.00131 | 0.00073 |
| score_margin | 0.00115 | 0.000646 |
| overlap | 0.0013 | 0.000805 |
| full | 0.00245 | 0.00177 |
| random | 0.000381 | 0.000177 |

## Small-person recoveries at fixed net new person-FP budgets (primary budget 50)

Each selector uses its most aggressive cutoff within the budget. Differences are from person_score, with a 95% paired image bootstrap that recomputes the cutoff choice. * = the largest grid N was still within budget, so the budget did not bind.

| budget | person_score | score_margin | overlap | full | random |
|---:|---|---|---|---|---|
| 0 | 0 (0 tgt; N=40) | 0 (0 tgt; N=160) +0 [-1, +1] | 0 (0 tgt; N=80) +0 [-2, +0] | 0 (0 tgt; N=20) +0 [-2, +1] | 0 (0 tgt; N=5) +0 [-2, +0] |
| 10 | 1 (1 tgt; N=640) | 0 (0 tgt; N=640) -1 [-2, +1] | 0 (0 tgt; N=320) -1 [-3, +2] | 0 (0 tgt; N=80) -1 [-3, +2] | 0 (0 tgt; N=40) -1 [-3, +0] |
| 25 | 1 (1 tgt; N=1280) | 1 (1 tgt; N=1280) +0 [+0, +0] | 0 (0 tgt; N=320) -1 [-3, +4] | 1 (1 tgt; N=160) +0 [-3, +3] | 0 (0 tgt; N=80) -1 [-3, +0] |
| 50 | 1 (1 tgt; N=2560*) | 1 (1 tgt; N=1280) +0 [+0, +2] | 1 (0 tgt; N=640) +0 [-2, +5] | 1 (1 tgt; N=160) +0 [-2, +4] | 0 (0 tgt; N=160) -1 [-3, +0] |
| 100 | 1 (1 tgt; N=2560*) | 2 (1 tgt; N=2560*) +1 [+0, +3] | 3 (2 tgt; N=1280) +2 [-2, +6] | 2 (1 tgt; N=320) +1 [-2, +7] | 0 (0 tgt; N=320) -1 [-3, +0] |
| 200 | 1 (1 tgt; N=2560*) | 2 (1 tgt; N=2560*) +1 [+0, +3] | 6 (4 tgt; N=2560*) +5 [-0, +10] | 4 (2 tgt; N=640) +3 [+0, +11] | 0 (0 tgt; N=640) -1 [-3, +0] |

Oracle (census target anchors only): {'n_boosted': 24.0, 'n_boosted_recoverable': 24.0, 'rec_target': 21.0, 'rec_small_other': 0.0, 'rec_larger': 0.0, 'rec_other_class': 0.0, 'lost': 0.0, 'lost_person': 0.0, 'net_fp': -12.0, 'net_fp10': -4.0, 'rec_small_person': 21.0}

## Curves

| selector | N | boosted recoverable | targets rec | other small rec | larger rec | other-class rec | lost | net person FP | net FP ≥0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person_score | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| person_score | 10 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| person_score | 20 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| person_score | 40 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| person_score | 80 | 0 | 0 | 0 | 0 | 0 | 0 | +2 | +1 |
| person_score | 160 | 0 | 0 | 0 | 0 | 0 | 0 | +4 | +4 |
| person_score | 320 | 0 | 0 | 0 | 0 | 0 | 1 | +9 | +6 |
| person_score | 640 | 2 | 1 | 0 | 1 | 0 | 1 | +9 | +7 |
| person_score | 1280 | 2 | 1 | 0 | 2 | 0 | 3 | +16 | +12 |
| person_score | 2560 | 6 | 1 | 0 | 4 | 0 | 4 | +34 | +14 |
| score_margin | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| score_margin | 10 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| score_margin | 20 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| score_margin | 40 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| score_margin | 80 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +1 |
| score_margin | 160 | 0 | 0 | 0 | 0 | 0 | 0 | -2 | -1 |
| score_margin | 320 | 1 | 0 | 0 | 0 | 0 | 1 | +7 | +5 |
| score_margin | 640 | 1 | 0 | 0 | 1 | 0 | 1 | +6 | +8 |
| score_margin | 1280 | 2 | 1 | 0 | 1 | 0 | 3 | +11 | +15 |
| score_margin | 2560 | 3 | 1 | 1 | 2 | 0 | 7 | +67 | +128 |
| overlap | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| overlap | 10 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| overlap | 20 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +1 |
| overlap | 40 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +1 |
| overlap | 80 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +6 |
| overlap | 160 | 0 | 0 | 0 | 0 | 0 | 0 | +2 | +8 |
| overlap | 320 | 0 | 0 | 0 | 1 | 0 | 5 | +2 | +23 |
| overlap | 640 | 0 | 0 | 1 | 3 | 0 | 7 | +27 | +108 |
| overlap | 1280 | 2 | 2 | 1 | 4 | 0 | 11 | +55 | +229 |
| overlap | 2560 | 5 | 4 | 2 | 6 | 0 | 11 | +172 | +619 |
| full | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +2 | +3 |
| full | 10 | 0 | 0 | 0 | 0 | 0 | 0 | +1 | +5 |
| full | 20 | 0 | 0 | 0 | 0 | 0 | 0 | -2 | +4 |
| full | 40 | 0 | 0 | 0 | 0 | 0 | 2 | +1 | +13 |
| full | 80 | 0 | 0 | 0 | 0 | 0 | 2 | +5 | +24 |
| full | 160 | 1 | 1 | 0 | 0 | 0 | 4 | +23 | +48 |
| full | 320 | 1 | 1 | 1 | 1 | 0 | 4 | +51 | +89 |
| full | 640 | 2 | 2 | 2 | 1 | 0 | 6 | +110 | +181 |
| full | 1280 | 3 | 3 | 4 | 2 | 0 | 9 | +215 | +398 |
| full | 2560 | 6 | 6 | 6 | 3 | 0 | 16 | +490 | +841 |
| random | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| random | 10 | 0 | 0 | 0 | 0 | 0 | 0 | +3 | +1 |
| random | 20 | 0 | 0 | 0 | 0 | 0 | 0 | +5 | +3 |
| random | 40 | 0 | 0 | 0 | 0 | 0 | 0 | +9 | +7 |
| random | 80 | 0 | 0 | 0 | 0 | 0 | 0 | +18 | +16 |
| random | 160 | 0 | 0 | 0 | 0 | 0 | 0 | +37 | +21 |
| random | 320 | 0 | 0 | 0 | 1 | 0 | 0 | +69 | +38 |
| random | 640 | 0 | 0 | 0 | 2 | 0 | 0 | +123 | +78 |
| random | 1280 | 1 | 1 | 0 | 2 | 0 | 0 | +252 | +148 |
| random | 2560 | 2 | 1 | 0 | 2 | 0 | 0 | +542 | +300 |

## Logistic weights (standardized, fold 0)

- score_margin (positives 33): {'log_p_person': 0.8824, 'margin_bg': 0.8915, 'margin_fg': -0.2586}
- overlap (positives 33): {'log_p_person': 0.7959, 'margin_bg': 0.8318, 'margin_fg': -0.2639, 'stage_below_threshold': -0.1965, 'stage_topk_dropped': 0.1707, 'stage_nms_suppressed': 0.2338, 'stage_cap_dropped': 0.2123, 'stage_in_final': -0.4005, 'gap_cap': 0.3085, 'gap_topk': -0.1608, 'iou_final_person': 0.049, 'log_score_overlap_final_person': -0.3097, 'iou_higher_person_cand': 0.2313, 'n_higher_person_cand_iou50': -0.1709, 'iou_final_other': 0.3205}
- full (positives 33): {'log_p_person': 0.7199, 'margin_bg': 0.7613, 'margin_fg': -0.2333, 'stage_below_threshold': -0.1849, 'stage_topk_dropped': 0.1672, 'stage_nms_suppressed': 0.1714, 'stage_cap_dropped': 0.2137, 'stage_in_final': -0.3592, 'gap_cap': 0.3514, 'gap_topk': -0.2262, 'iou_final_person': 0.0838, 'log_score_overlap_final_person': -0.3089, 'iou_higher_person_cand': 0.3823, 'n_higher_person_cand_iou50': -0.1291, 'iou_final_other': 0.4929, 'log_area_orig': 0.0081, 'log_aspect': -0.2573, 'iou_default_anchor': -0.8593}
