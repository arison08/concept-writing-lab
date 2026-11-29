# Anchor selection for the +1.5 person boost (smoke)

20 tuning images, 2 image-level folds, candidates = L0 tall-1:3 anchors. Training label: decoded IoU ≥ 0.5 with a missed small person. only ids[0:500] loaded; [500:5000] including [4000:5000] untouched. Figure: `rome_anchor_selector_smoke.svg`.

## Checks: PASSED

- tuning_sha256: 6eda3341cf9404bc062bb0358b4b4537602fd89cf12a2a106a64d7e61a24e12c
- baseline_equals_model_all: True
- census_hit_mismatches: 0
- target_anchors_recoverable_all: True
- pass2_baseline_reproduces_all: True
- boost_entries_changed_ok_all: True
- oracle_single_target_matches_saved: 7/7
- logistic_converged_all: True
- folds_disjoint_and_cover: [(0, 10), (1, 10)]

## Counts

- images: 20
- candidates: 8000
- recoverable_anchors: 11
- recoverable_objects: 9
- images_with_recoverable: 8
- census_targets: 9
- missed_small_persons: 39
- baseline_person_fp_all: 1493
- baseline_person_fp_ge_0.1: 215
- recoverable_by_stage: {'nms_suppressed': 5, 'topk_dropped': 6}
- all_candidates_by_stage: {'topk_dropped': 4966, 'in_final': 636, 'nms_suppressed': 526, 'below_threshold': 1540, 'cap_dropped': 332}

## Held-out ranking quality (pooled over folds)

| selector | AP recoverable | AP census targets |
|---|---:|---:|
| person_score | 0.00843 | 0.00952 |
| score_margin | 0.00521 | 0.00584 |
| overlap | 0.012 | 0.014 |
| full | 0.029 | 0.035 |
| random | 0.0012 | 0.000989 |

## Small-person recoveries at fixed net new person-FP budgets (primary budget 50)

Each selector uses its most aggressive cutoff within the budget. Differences are from person_score, with a 95% paired image bootstrap that recomputes the cutoff choice. * = the largest grid N was still within budget, so the budget did not bind.

| budget | person_score | score_margin | overlap | full | random |
|---:|---|---|---|---|---|
| 0 | 1 (1 tgt; N=160*) | 1 (1 tgt; N=80) +0 [+0, +2] | 2 (1 tgt; N=160*) +1 [+0, +3] | 4 (3 tgt; N=160*) +3 [+0, +7] | 0 (0 tgt; N=0) -1 [-3, +0] |
| 10 | 1 (1 tgt; N=160*) | 2 (1 tgt; N=160*) +1 [+0, +2] | 2 (1 tgt; N=160*) +1 [+0, +3] | 4 (3 tgt; N=160*) +3 [+0, +8] | 0 (0 tgt; N=40) -1 [-3, +0] |
| 25 | 1 (1 tgt; N=160*) | 2 (1 tgt; N=160*) +1 [+0, +2] | 2 (1 tgt; N=160*) +1 [+0, +3] | 4 (3 tgt; N=160*) +3 [+0, +8] | 0 (0 tgt; N=80) -1 [-3, +0] |
| 50 | 1 (1 tgt; N=160*) | 2 (1 tgt; N=160*) +1 [+0, +2] | 2 (1 tgt; N=160*) +1 [+0, +3] | 4 (3 tgt; N=160*) +3 [+0, +8] | 0 (0 tgt; N=160*) -1 [-3, +0] |
| 100 | 1 (1 tgt; N=160*) | 2 (1 tgt; N=160*) +1 [+0, +2] | 2 (1 tgt; N=160*) +1 [+0, +3] | 4 (3 tgt; N=160*) +3 [+0, +8] | 0 (0 tgt; N=160*) -1 [-3, +0] |
| 200 | 1 (1 tgt; N=160*) | 2 (1 tgt; N=160*) +1 [+0, +2] | 2 (1 tgt; N=160*) +1 [+0, +3] | 4 (3 tgt; N=160*) +3 [+0, +8] | 0 (0 tgt; N=160*) -1 [-3, +0] |

Oracle (census target anchors only): {'n_boosted': 9.0, 'n_boosted_recoverable': 9.0, 'rec_target': 9.0, 'rec_small_other': 0.0, 'rec_larger': 0.0, 'rec_other_class': 0.0, 'lost': 0.0, 'lost_person': 0.0, 'net_fp': -4.0, 'net_fp10': -1.0, 'rec_small_person': 9.0}

## Curves

| selector | N | boosted recoverable | targets rec | other small rec | larger rec | other-class rec | lost | net person FP | net FP ≥0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| person_score | 5 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| person_score | 10 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| person_score | 20 | 0 | 0 | 0 | 0 | 0 | 0 | +1 | +1 |
| person_score | 40 | 1 | 1 | 0 | 0 | 0 | 0 | +0 | +0 |
| person_score | 80 | 1 | 1 | 0 | 0 | 0 | 0 | +0 | +0 |
| person_score | 160 | 2 | 1 | 0 | 0 | 0 | 0 | +0 | +0 |
| score_margin | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +0 | +0 |
| score_margin | 10 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| score_margin | 20 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +1 |
| score_margin | 40 | 0 | 0 | 0 | 0 | 0 | 0 | +1 | +1 |
| score_margin | 80 | 1 | 1 | 0 | 0 | 0 | 0 | +0 | +2 |
| score_margin | 160 | 1 | 1 | 1 | 0 | 0 | 0 | +1 | +3 |
| overlap | 5 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| overlap | 10 | 0 | 0 | 0 | 0 | 0 | 0 | -1 | +0 |
| overlap | 20 | 1 | 1 | 0 | 0 | 0 | 0 | -2 | -2 |
| overlap | 40 | 1 | 1 | 0 | 0 | 0 | 0 | +1 | +1 |
| overlap | 80 | 1 | 1 | 1 | 0 | 0 | 0 | +2 | +6 |
| overlap | 160 | 1 | 1 | 1 | 0 | 0 | 0 | -3 | +25 |
| full | 5 | 1 | 1 | 0 | 0 | 0 | 0 | -1 | -1 |
| full | 10 | 1 | 1 | 0 | 0 | 0 | 0 | -2 | -1 |
| full | 20 | 1 | 1 | 0 | 0 | 0 | 0 | -1 | +2 |
| full | 40 | 1 | 1 | 1 | 0 | 0 | 0 | -2 | +3 |
| full | 80 | 1 | 1 | 1 | 0 | 0 | 0 | -1 | +9 |
| full | 160 | 2 | 3 | 1 | 0 | 0 | 0 | -3 | +31 |
| random | 5 | 0 | 0 | 0 | 0 | 0 | 0 | +2 | +4 |
| random | 10 | 0 | 0 | 0 | 0 | 0 | 0 | +2 | +5 |
| random | 20 | 0 | 0 | 0 | 0 | 0 | 0 | +3 | +8 |
| random | 40 | 0 | 0 | 0 | 0 | 0 | 0 | +7 | +9 |
| random | 80 | 0 | 0 | 0 | 0 | 0 | 0 | +16 | +15 |
| random | 160 | 0 | 0 | 0 | 0 | 0 | 0 | +41 | +23 |

## Logistic weights (standardized, fold 0)

- score_margin (positives 4): {'log_p_person': 0.3336, 'margin_bg': 0.3316, 'margin_fg': 0.501}
- overlap (positives 4): {'log_p_person': 0.1183, 'margin_bg': 0.1162, 'margin_fg': 0.2174, 'stage_below_threshold': -0.06, 'stage_topk_dropped': 0.0074, 'stage_nms_suppressed': 0.3434, 'stage_cap_dropped': -0.057, 'stage_in_final': -0.2055, 'gap_cap': 0.1958, 'gap_topk': 0.1213, 'iou_final_person': 0.1395, 'log_score_overlap_final_person': -0.0936, 'iou_higher_person_cand': 0.3088, 'n_higher_person_cand_iou50': -0.0359, 'iou_final_other': -0.1615}
- full (positives 4): {'log_p_person': 0.121, 'margin_bg': 0.1197, 'margin_fg': 0.214, 'stage_below_threshold': -0.057, 'stage_topk_dropped': -0.0061, 'stage_nms_suppressed': 0.3553, 'stage_cap_dropped': -0.0536, 'stage_in_final': -0.1985, 'gap_cap': 0.1812, 'gap_topk': 0.1225, 'iou_final_person': 0.1444, 'log_score_overlap_final_person': -0.0728, 'iou_higher_person_cand': 0.3219, 'n_higher_person_cand_iou50': -0.017, 'iou_final_other': -0.136, 'log_area_orig': -0.0539, 'log_aspect': -0.2615, 'iou_default_anchor': -0.2292}
