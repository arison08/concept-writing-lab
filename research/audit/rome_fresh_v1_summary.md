# ROME target confirmation on fresh ids[3200:4000] (v1)

Manifest `research/audit/rome_fresh_manifest_v1.json` (written before scoring). Target person / L0 / tall 1:3, usable-box small misses. Oracle +1.5 at the selected anchor, one target at a time. Edit-evaluation slice ids[4000:5000] untouched.

## Checks: PASSED

- anchor_geometry_max_abs_px: 3.0517578125e-05
- readout_cls_max_abs: 1.430511474609375e-05
- readout_reg_max_abs: 2.6702880859375e-05
- postprocess_box_max_abs_px: 0.0
- postprocess_score_max_abs: 0.0
- final_score_vs_anchor_softmax_max_abs: 0.0
- iou_320_vs_orig_frame_max_abs: 2.0563602447509766e-06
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

## Verdict: confirmed

- min_target_objects (12): met
- min_target_images (10): met
- max_top_image_share (0.25): met
- min_recovered_fraction_at_boost (0.667): met
- max_lost_matches_per_recovered (0.1): met
- top image share 0.069, max targets in one image 2

## Targets and recovery at +1.5 by loss mechanism

| mechanism | objects | images | recovered | recovered images | fraction | 95% image bootstrap | rescued by other anchor | objects with a lost match | lost matches (person) | gained other |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| score_ranking | 17 | 17 | 17 | 17 | 1.000 | [1.000, 1.000] | 0 | 0 | 0 (0) | 0 |
| nms | 11 | 11 | 11 | 11 | 1.000 | [1.000, 1.000] | 0 | 0 | 0 (0) | 0 |
| assignment | 1 | 1 | 0 | 0 | 0.000 | [0.000, 0.000] | 0 | 0 | 0 (0) | 0 |
| all | 29 | 27 | 28 | 26 | 0.966 | [0.893, 1.000] | 0 | 0 | 0 (0) | 0 |

- score_ranking: traces {'dropped_by_per_class_topk': 13, 'dropped_by_detection_cap': 4}; unrecovered after boost {}
- nms: traces {'nms_suppressed/suppressor_unmatched': 9, 'nms_suppressed/suppressor_matched_other_object': 1, 'nms_suppressed/suppressor_dropped_by_cap': 1}; unrecovered after boost {}
- assignment: traces {'in_final_output/assigned_to_other_object': 1}; unrecovered after boost {'in_final_output/matched_other_object': 1}
- all: traces {'nms_suppressed/suppressor_unmatched': 9, 'dropped_by_per_class_topk': 13, 'nms_suppressed/suppressor_matched_other_object': 1, 'dropped_by_detection_cap': 4, 'in_final_output/assigned_to_other_object': 1, 'nms_suppressed/suppressor_dropped_by_cap': 1}; unrecovered after boost {'in_final_output/matched_other_object': 1}
- lost-match causes: none

## Context

- Small objects scored: 2549 in 800 images. Census groups: {'1_no_usable_box': 1505, '2_usable_weak_miss': 272, '3_usable_weak_rescued': 32, '4_usable_strong_miss': 185, '5_usable_strong_hit': 555}
- person / L0 / tall 1:3 by census group: {'1_no_usable_box': 138, '2_usable_weak_miss': 4, '4_usable_strong_miss': 25, '5_usable_strong_hit': 123}
- Targets by census group: {'4_usable_strong_miss': 25, '2_usable_weak_miss': 4}
- Tuning reference (post hoc cell): 24 targets in 21 of 500 images, mechanisms {'score_ranking': 16, 'nms': 8}, 21/24 recovered at +1.5

## Per target

| image | ann | area | trace | IoU | p before | p after | recovered | same anchor | lost |
|---:|---:|---:|---|---:|---:|---:|---|---|---|
| 55167 | 221742 | 237 | nms_suppressed/suppressor_unmatched | 0.529 | 0.0364 | 0.145 | True | True | – |
| 57150 | 2000538 | 710 | dropped_by_per_class_topk | 0.581 | 0.0764 | 0.27 | True | True | – |
| 67213 | 2156897 | 848 | nms_suppressed/suppressor_matched_other_object | 0.501 | 0.0927 | 0.314 | True | True | – |
| 99114 | 1759886 | 134 | dropped_by_detection_cap | 0.558 | 0.0701 | 0.253 | True | True | – |
| 128699 | 523438 | 851 | dropped_by_per_class_topk | 0.706 | 0.0365 | 0.145 | True | True | – |
| 166747 | 1321380 | 233 | dropped_by_per_class_topk | 0.502 | 0.0258 | 0.106 | True | True | – |
| 204186 | 1759417 | 1017 | nms_suppressed/suppressor_unmatched | 0.541 | 0.116 | 0.371 | True | True | – |
| 204186 | 1762836 | 528 | dropped_by_per_class_topk | 0.507 | 0.0822 | 0.286 | True | True | – |
| 222559 | 1679998 | 87 | dropped_by_per_class_topk | 0.564 | 0.0677 | 0.246 | True | True | – |
| 236426 | 1325308 | 946 | in_final_output/assigned_to_other_object | 0.577 | 0.205 | 0.537 | False | – | – |
| 250137 | 1685820 | 449 | dropped_by_per_class_topk | 0.698 | 0.0928 | 0.314 | True | True | – |
| 258793 | 1231457 | 316 | nms_suppressed/suppressor_dropped_by_cap | 0.567 | 0.0503 | 0.192 | True | True | – |
| 259690 | 1265601 | 974 | nms_suppressed/suppressor_unmatched | 0.543 | 0.0853 | 0.295 | True | True | – |
| 270297 | 1200861 | 334 | dropped_by_detection_cap | 0.706 | 0.0228 | 0.0948 | True | True | – |
| 309391 | 1677893 | 470 | dropped_by_detection_cap | 0.614 | 0.0615 | 0.227 | True | True | – |
| 332351 | 1688883 | 238 | nms_suppressed/suppressor_unmatched | 0.520 | 0.176 | 0.489 | True | True | – |
| 361147 | 2160627 | 952 | dropped_by_per_class_topk | 0.536 | 0.0514 | 0.195 | True | True | – |
| 365521 | 1734017 | 319 | nms_suppressed/suppressor_unmatched | 0.513 | 0.0738 | 0.263 | True | True | – |
| 409542 | 565411 | 1004 | dropped_by_per_class_topk | 0.587 | 0.0399 | 0.157 | True | True | – |
| 441543 | 1728697 | 749 | dropped_by_per_class_topk | 0.596 | 0.0639 | 0.234 | True | True | – |
| 446206 | 1757473 | 189 | dropped_by_detection_cap | 0.521 | 0.0175 | 0.0739 | True | True | – |
| 455624 | 1287370 | 413 | nms_suppressed/suppressor_unmatched | 0.520 | 0.101 | 0.334 | True | True | – |
| 462904 | 1288017 | 339 | nms_suppressed/suppressor_unmatched | 0.571 | 0.0766 | 0.271 | True | True | – |
| 465180 | 565350 | 808 | dropped_by_per_class_topk | 0.524 | 0.0113 | 0.0489 | True | True | – |
| 494188 | 1685831 | 338 | dropped_by_per_class_topk | 0.605 | 0.012 | 0.0514 | True | True | – |
| 553221 | 1689369 | 38 | dropped_by_per_class_topk | 0.606 | 0.0873 | 0.3 | True | True | – |
| 553221 | 1729313 | 200 | nms_suppressed/suppressor_unmatched | 0.517 | 0.123 | 0.386 | True | True | – |
| 570688 | 1315372 | 653 | dropped_by_per_class_topk | 0.703 | 0.104 | 0.342 | True | True | – |
| 578093 | 1238481 | 69 | nms_suppressed/suppressor_unmatched | 0.565 | 0.0806 | 0.282 | True | True | – |
