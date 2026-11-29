# ROME fresh-confirmation smoke on tuning images (smoke)

Tuning images [5037, 16228, 47740]. No fresh image read. Boost +1.5.

## Checks: PASSED

- anchor_geometry_max_abs_px: 3.0517578125e-05
- readout_cls_max_abs: 6.67572021484375e-06
- readout_reg_max_abs: 1.33514404296875e-05
- postprocess_box_max_abs_px: 0.0
- postprocess_score_max_abs: 0.0
- final_score_vs_anchor_softmax_max_abs: 0.0
- iou_320_vs_orig_frame_max_abs: 1.5497207641601562e-06
- postprocess_same_count_all: True
- postprocess_labels_equal_all: True
- decoded_clipped_in_frame_all: True
- one_to_one_all: True
- objects_with_tied_best_anchor: 0
- baseline_matches_model_output: True
- anchor_still_argmax: True
- baseline_target_unmatched: True
- baseline_stage_matches_census: True
- boost_changes_one_logit_only: True
- delta0_identical_to_baseline: True
- decoded_iou_abs_diff: 0.0
- person_logit_abs_diff: 0.0
- p_correct_abs_diff: 0.0
- census_vs_saved.objects_rebuilt: 24
- census_vs_saved.objects_saved: 24
- census_vs_saved.group_mismatch: 0
- census_vs_saved.anchor_mismatch: 0
- census_vs_saved.tier_mismatch: 0
- census_vs_saved.trace_mismatch: 0
- census_vs_saved.p_correct_max_abs: 0.0
- census_vs_saved.decoded_iou_max_abs: 0.0
- oracle_vs_saved.targets_rebuilt: 3
- oracle_vs_saved.targets_saved: 3
- oracle_vs_saved.recovered_mismatch: 0
- oracle_vs_saved.lost_count_mismatch: 0
- oracle_vs_saved.p_after_max_abs: 0.0

## Verdict: not_confirmed

- min_target_objects (12): NOT met
- min_target_images (10): NOT met
- max_top_image_share (0.25): NOT met
- min_recovered_fraction_at_boost (0.667): met
- max_lost_matches_per_recovered (0.1): met
- top image share 0.333, max targets in one image 1

## Targets and recovery at +1.5 by loss mechanism

| mechanism | objects | images | recovered | recovered images | fraction | 95% image bootstrap | rescued by other anchor | objects with a lost match | lost matches (person) | gained other |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| score_ranking | 1 | 1 | 1 | 1 | 1.000 | [1.000, 1.000] | 0 | 0 | 0 (0) | 0 |
| nms | 2 | 2 | 2 | 2 | 1.000 | [1.000, 1.000] | 0 | 0 | 0 (0) | 0 |
| all | 3 | 3 | 3 | 3 | 1.000 | [1.000, 1.000] | 0 | 0 | 0 (0) | 0 |

- score_ranking: traces {'dropped_by_per_class_topk': 1}; unrecovered after boost {}
- nms: traces {'nms_suppressed/suppressor_unmatched': 2}; unrecovered after boost {}
- all: traces {'nms_suppressed/suppressor_unmatched': 2, 'dropped_by_per_class_topk': 1}; unrecovered after boost {}
- lost-match causes: none

## Context

- Small objects scored: 24 in 3 images. Census groups: {'1_no_usable_box': 9, '3_usable_weak_rescued': 1, '4_usable_strong_miss': 4, '5_usable_strong_hit': 10}
- person / L0 / tall 1:3 by census group: {'1_no_usable_box': 3, '4_usable_strong_miss': 3}
- Targets by census group: {'4_usable_strong_miss': 3}

## Per target

| image | ann | area | trace | IoU | p before | p after | recovered | same anchor | lost |
|---:|---:|---:|---|---:|---:|---:|---|---|---|
| 5037 | 1276505 | 195 | nms_suppressed/suppressor_unmatched | 0.536 | 0.0421 | 0.165 | True | True | – |
| 16228 | 1703142 | 418 | nms_suppressed/suppressor_unmatched | 0.568 | 0.132 | 0.406 | True | True | – |
| 47740 | 1269043 | 628 | dropped_by_per_class_topk | 0.779 | 0.0166 | 0.0702 | True | True | – |
