# Oracle person-logit boost, person / L0 / tall_1to3 usable-box misses (tune_v1)

Oracle test: ground truth chose the anchor, and each object is boosted alone. Only the selected anchor's raw person logit changes. Box coordinates are fixed. The normal softmax, top-k, NMS, cap and one-to-one matching are rerun. The cell was chosen post hoc after both tuning halves were seen. Tuning images only.
Source census: `research/audit/rome_feasibility_tune_v1.json`. Boost grid: [0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0].

## Checks: PASSED

- tuning_split_sha256: 6eda3341cf9404bc062bb0358b4b4537602fd89cf12a2a106a64d7e61a24e12c
- protected_slices_untouched: ['heldout_500_1500', 'reserve_1500_2500', 'pilots_2500_3000', 'corrected_circuit_3000_3200']
- baseline_matches_model_output_all: True
- anchor_still_argmax_all: True
- baseline_target_unmatched_all: True
- baseline_stage_matches_census_all: True
- boost_changes_one_logit_only_all: True
- delta0_identical_to_baseline_all: True
- max_decoded_iou_abs_diff: 0.0
- max_person_logit_abs_diff: 0.0
- max_p_correct_abs_diff: 0.0
- one_to_one: asserted in every matching call

## Recovery by baseline loss mechanism

| split | mechanism | objects | images | recovered | median min boost | clean recovery | loss at min boost | non-monotonic | rescued by other anchor |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fit | score_ranking | 10 | 10 | 10 | 1.250 | 10 | 0 | 0 | 0 |
| fit | nms | 6 | 6 | 6 | 1.000 | 6 | 0 | 0 | 0 |
| fit | all | 16 | 15 | 16 | 1.000 | 16 | 0 | 0 | 0 |
| check | score_ranking | 6 | 4 | 6 | 0.500 | 6 | 0 | 0 | 0 |
| check | nms | 2 | 2 | 2 | 0.250 | 2 | 0 | 0 | 0 |
| check | all | 8 | 6 | 8 | 0.500 | 8 | 0 | 0 | 0 |
| all | score_ranking | 16 | 14 | 16 | 0.750 | 16 | 0 | 0 | 0 |
| all | nms | 8 | 8 | 8 | 1.000 | 8 | 0 | 0 | 0 |
| all | all | 24 | 21 | 24 | 1.000 | 24 | 0 | 0 | 0 |

## Cumulative recovery and collateral loss by boost (all 24-object pool unless smoke)

| delta | cum. recovered (score_ranking) | cum. recovered (nms) | cum. recovered (all) | objects with a loss | total lost objects |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 4 | 3 | 7 | 0 | 0 |
| 0.5 | 8 | 3 | 11 | 0 | 0 |
| 1.0 | 9 | 7 | 16 | 0 | 0 |
| 1.5 | 13 | 8 | 21 | 0 | 0 |
| 2.0 | 15 | 8 | 23 | 0 | 0 |
| 2.5 | 15 | 8 | 23 | 0 | 0 |
| 3.0 | 15 | 8 | 23 | 0 | 0 |
| 4.0 | 15 | 8 | 23 | 0 | 0 |
| 5.0 | 16 | 8 | 24 | 0 | 0 |
| 6.0 | 16 | 8 | 24 | 0 | 0 |
| 8.0 | 16 | 8 | 24 | 0 | 0 |
| 10.0 | 16 | 8 | 24 | 0 | 0 |
| 12.0 | 16 | 8 | 24 | 0 | 0 |

Causes for objects lost at each object's minimum boost: {}

## Per object

| split | image | ann | area | census trace | mechanism | bg−person | p base | min boost | p at min | clean min | lost at min | same anchor |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| fit | 5037 | 1276505 | 195 | nms_suppressed/suppressor_unmatched | nms | 3.11 | 0.0421 | 1.000 | 0.107 | 1.000 | 0 | True |
| fit | 16228 | 1703142 | 418 | nms_suppressed/suppressor_unmatched | nms | 1.87 | 0.132 | 1.500 | 0.406 | 1.500 | 0 | True |
| fit | 47740 | 1269043 | 628 | dropped_by_per_class_topk | score_ranking | 4.03 | 0.0166 | 1.500 | 0.070 | 1.500 | 0 | True |
| fit | 61268 | 205534 | 811 | dropped_by_per_class_topk | score_ranking | 4.29 | 0.0128 | 1.500 | 0.055 | 1.500 | 0 | True |
| fit | 105912 | 552296 | 213 | dropped_by_per_class_topk | score_ranking | 4.56 | 0.00953 | 1.500 | 0.041 | 1.500 | 0 | True |
| fit | 105912 | 553182 | 206 | nms_suppressed/suppressor_unmatched | nms | 3.30 | 0.0325 | 1.000 | 0.084 | 1.000 | 0 | True |
| fit | 156071 | 2018032 | 485 | dropped_by_per_class_topk | score_ranking | 2.12 | 0.103 | 0.250 | 0.129 | 0.250 | 0 | True |
| fit | 326248 | 1265901 | 810 | dropped_by_detection_cap | score_ranking | 2.36 | 0.0818 | 0.250 | 0.103 | 0.250 | 0 | True |
| fit | 342397 | 472686 | 219 | nms_suppressed/suppressor_unmatched | nms | 2.92 | 0.0503 | 1.000 | 0.126 | 1.000 | 0 | True |
| fit | 367095 | 1700890 | 538 | below_score_threshold | score_ranking | 7.76 | 0.000384 | 5.000 | 0.054 | 5.000 | 0 | True |
| fit | 383842 | 1750914 | 844 | dropped_by_per_class_topk | score_ranking | 3.96 | 0.0173 | 1.500 | 0.073 | 1.500 | 0 | True |
| fit | 392722 | 238150 | 168 | dropped_by_detection_cap | score_ranking | 3.34 | 0.0326 | 0.250 | 0.041 | 0.250 | 0 | True |
| fit | 414673 | 534572 | 736 | dropped_by_per_class_topk | score_ranking | 2.62 | 0.0654 | 0.500 | 0.103 | 0.500 | 0 | True |
| fit | 417249 | 526050 | 698 | nms_suppressed/suppressor_unmatched | nms | 2.67 | 0.0638 | 0.250 | 0.081 | 0.250 | 0 | True |
| fit | 555050 | 184327 | 486 | dropped_by_detection_cap | score_ranking | 3.56 | 0.0275 | 1.000 | 0.071 | 1.000 | 0 | True |
| fit | 569030 | 2003285 | 367 | nms_suppressed/suppressor_unmatched | nms | 2.08 | 0.11 | 1.000 | 0.252 | 1.000 | 0 | True |
| check | 31118 | 2152737 | 305 | nms_suppressed/suppressor_unmatched | nms | 1.13 | 0.233 | 0.250 | 0.280 | 0.250 | 0 | True |
| check | 79969 | 2008882 | 504 | nms_suppressed/suppressor_unmatched | nms | 1.96 | 0.121 | 0.250 | 0.150 | 0.250 | 0 | True |
| check | 140203 | 1263676 | 655 | dropped_by_per_class_topk | score_ranking | 3.75 | 0.0217 | 0.500 | 0.035 | 0.500 | 0 | True |
| check | 434459 | 2021368 | 593 | dropped_by_per_class_topk | score_ranking | 4.25 | 0.0123 | 2.000 | 0.084 | 2.000 | 0 | True |
| check | 434459 | 2030149 | 361 | dropped_by_per_class_topk | score_ranking | 2.96 | 0.0455 | 0.500 | 0.073 | 0.500 | 0 | True |
| check | 436617 | 1685926 | 769 | dropped_by_per_class_topk | score_ranking | 2.83 | 0.0525 | 0.500 | 0.084 | 0.500 | 0 | True |
| check | 436617 | 1697963 | 978 | dropped_by_per_class_topk | score_ranking | 2.56 | 0.069 | 0.250 | 0.087 | 0.250 | 0 | True |
| check | 511384 | 1249895 | 783 | dropped_by_per_class_topk | score_ranking | 6.53 | 0.0014 | 2.000 | 0.010 | 2.000 | 0 | True |

