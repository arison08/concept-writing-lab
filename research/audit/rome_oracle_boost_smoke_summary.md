# Oracle person-logit boost, person / L0 / tall_1to3 usable-box misses (smoke)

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
| fit | score_ranking | 1 | 1 | 1 | 1.500 | 1 | 0 | 0 | 0 |
| fit | nms | 2 | 2 | 2 | 1.250 | 2 | 0 | 0 | 0 |
| fit | all | 3 | 3 | 3 | 1.500 | 3 | 0 | 0 | 0 |
| all | score_ranking | 1 | 1 | 1 | 1.500 | 1 | 0 | 0 | 0 |
| all | nms | 2 | 2 | 2 | 1.250 | 2 | 0 | 0 | 0 |
| all | all | 3 | 3 | 3 | 1.500 | 3 | 0 | 0 | 0 |

## Cumulative recovery and collateral loss by boost (all 24-object pool unless smoke)

| delta | cum. recovered (score_ranking) | cum. recovered (nms) | cum. recovered (all) | objects with a loss | total lost objects |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 0 | 0 | 0 | 0 | 0 |
| 0.5 | 0 | 0 | 0 | 0 | 0 |
| 1.0 | 0 | 1 | 1 | 0 | 0 |
| 1.5 | 1 | 2 | 3 | 0 | 0 |
| 2.0 | 1 | 2 | 3 | 0 | 0 |
| 2.5 | 1 | 2 | 3 | 0 | 0 |
| 3.0 | 1 | 2 | 3 | 0 | 0 |
| 4.0 | 1 | 2 | 3 | 0 | 0 |
| 5.0 | 1 | 2 | 3 | 0 | 0 |
| 6.0 | 1 | 2 | 3 | 0 | 0 |
| 8.0 | 1 | 2 | 3 | 0 | 0 |
| 10.0 | 1 | 2 | 3 | 0 | 0 |
| 12.0 | 1 | 2 | 3 | 0 | 0 |

Causes for objects lost at each object's minimum boost: {}

## Per object

| split | image | ann | area | census trace | mechanism | bg−person | p base | min boost | p at min | clean min | lost at min | same anchor |
|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| fit | 5037 | 1276505 | 195 | nms_suppressed/suppressor_unmatched | nms | 3.11 | 0.0421 | 1.000 | 0.107 | 1.000 | 0 | True |
| fit | 16228 | 1703142 | 418 | nms_suppressed/suppressor_unmatched | nms | 1.87 | 0.132 | 1.500 | 0.406 | 1.500 | 0 | True |
| fit | 47740 | 1269043 | 628 | dropped_by_per_class_topk | score_ranking | 4.03 | 0.0166 | 1.500 | 0.070 | 1.500 | 0 | True |

