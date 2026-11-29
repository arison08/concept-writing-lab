# ROME feasibility census (tune_v1)

Split: COCO val2017 tuning ids[0:500], fit/check by image (random.Random(20261130), saved in research/audit/rome_feasibility_split.json). Fit 250 images, check 250 images processed. Held-out and reserve slices not loaded.
Model: SSDLite320_MobileNet_V3_Large_Weights.COCO_V1, score_thresh 0.001, per-class top-k 300, NMS 0.55, 300 detections/image.
Small: area <= 1024, non-crowd. Usable box: selected decoded IoU >= 0.5. Final hit: one-to-one greedy match at IoU >= 0.5.
Weak = below_threshold (p_correct <= score_thresh) or outranked (p_correct > score_thresh but a competing foreground class has a higher logit).

## Checks: PASSED

- tuning_split: {'matches_independent_rebuild': True, 'size_500': True, 'unique': True, 'disjoint_from_heldout_500_1500': True, 'disjoint_from_reserve_1500_2500': True, 'person_images': 277, 'baseline_tune_n_images_matches': True, 'baseline_tune_person_images_matches': True, 'sha256': '6eda3341cf9404bc062bb0358b4b4537602fd89cf12a2a106a64d7e61a24e12c'}
- fit_check_split_file: research/audit/rome_feasibility_split.json (written)
- matching_unit_test: {'one_detection_two_objects_matches_one': True, 'two_detections_one_object_matches_one': True, 'wrong_class_matches_none': True}
- anchor_geometry_max_abs_px: 3.0517578125e-05
- readout_cls_max_abs (row a*K+k vs head cls_logits): 1.33514404296875e-05
- readout_reg_max_abs (row a*4+j vs head bbox_regression): 3.24249267578125e-05
- decoded_clipped_in_frame_all: True
- postprocess_same_count_all: True
- postprocess_labels_equal_all: True
- postprocess_box_max_abs_px: 0.0
- postprocess_score_max_abs: 0.0
- final_score_vs_anchor_softmax_max_abs: 0.0
- one_to_one_all: True
- iou_320_vs_orig_frame_max_abs: 2.4437904357910156e-06
- objects_with_tied_best_anchor: 0
- tolerances: {'readout': 0.0001, 'anchor_px': 0.001, 'box_px': 0.001, 'score': 1e-06, 'iou_frame': 0.0001}

## Groups of small objects

| Group | fit | check |
|---|---:|---:|
| 1_no_usable_box | 558 | 391 |
| 2_usable_weak_miss | 101 | 70 |
| 3_usable_weak_rescued | 9 | 16 |
| 4_usable_strong_miss | 79 | 40 |
| 5_usable_strong_hit | 233 | 160 |
| total_small_eligible | 980 | 677 |
| images_with_small | 133 | 135 |
| 3_other_anchor | 8 | 13 |
| 3_same_anchor | 1 | 3 |
| 1_no_usable_box_final_miss | 558 | 391 |
| misses_lost_one_to_one_assignment | 1 | 3 |

Tier breakdown per group (fit / check): 
- 1_no_usable_box: fit {'strong': 281, 'outranked': 246, 'below_threshold': 31}, check {'below_threshold': 30, 'outranked': 169, 'strong': 192}
- 2_usable_weak_miss: fit {'outranked': 90, 'below_threshold': 11}, check {'outranked': 61, 'below_threshold': 9}
- 3_usable_weak_rescued: fit {'outranked': 9}, check {'outranked': 16}
- 4_usable_strong_miss: fit {'strong': 79}, check {'strong': 40}
- 5_usable_strong_hit: fit {'strong': 233}, check {'strong': 160}

Images where the 300-detection cap was binding: fit 249/250, check 250/250. Excluded small crowd annotations: fit 3, check 4. Small objects sharing a selected anchor with another small object: 123.

## Group 2 by class x level x anchor type (ranked on fit only)

Columns per split: objects / images / max per image / below-thr / outranked / median IoU / median p_correct. Flags use pre-declared descriptive thresholds (sparse: < 10 objects or < 5 images; concentrated: one image > 50% of fit objects).

| rank | class | level | type | fit obj | fit img | fit max/img | fit <thr | fit outr | fit med IoU | fit med p | check obj | check img | check max/img | check med IoU | check med p | flags |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | person | 0 | tall_1to3 | 5 | 4 | 2 | 1 | 4 | 0.532 | 0.013 | 2 | 2 | 1 | 0.705 | 0.00683 | sparse_on_fit, sparse_on_check |
| 2 | bicycle | 0 | wide_3to1 | 5 | 3 | 3 | 0 | 5 | 0.627 | 0.014 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 3 | cup | 0 | wide_2to1 | 5 | 3 | 2 | 0 | 5 | 0.636 | 0.016 | 0 | 0 | 0 | – | – | sparse_on_fit, sparse_on_check |
| 4 | chair | 0 | tall_1to3 | 4 | 4 | 1 | 0 | 4 | 0.611 | 0.028 | 1 | 1 | 1 | 0.590 | 0.021 | sparse_on_fit, sparse_on_check |
| 5 | person | 0 | wide_3to1 | 4 | 4 | 1 | 0 | 4 | 0.569 | 0.021 | 2 | 1 | 2 | 0.598 | 0.047 | sparse_on_fit, sparse_on_check |
| 6 | backpack | 0 | tall_1to3 | 3 | 3 | 1 | 1 | 2 | 0.675 | 0.00792 | 0 | 0 | 0 | – | – | sparse_on_fit, sparse_on_check |
| 7 | bowl | 0 | wide_2to1 | 3 | 3 | 1 | 1 | 2 | 0.653 | 0.00328 | 0 | 0 | 0 | – | – | sparse_on_fit, sparse_on_check |
| 8 | chair | 0 | tall_1to2 | 3 | 3 | 1 | 0 | 3 | 0.652 | 0.00592 | 1 | 1 | 1 | 0.556 | 0.00708 | sparse_on_fit, sparse_on_check |
| 9 | car | 0 | tall_1to2 | 2 | 2 | 1 | 0 | 2 | 0.566 | 0.021 | 2 | 2 | 1 | 0.534 | 0.033 | sparse_on_fit, sparse_on_check |
| 10 | car | 0 | wide_2to1 | 2 | 2 | 1 | 0 | 2 | 0.605 | 0.012 | 0 | 0 | 0 | – | – | sparse_on_fit, sparse_on_check |
| 11 | clock | 0 | tall_1to2 | 2 | 2 | 1 | 2 | 0 | 0.648 | 0.00043 | 0 | 0 | 0 | – | – | sparse_on_fit, sparse_on_check |
| 12 | clock | 0 | tall_1to3 | 2 | 2 | 1 | 0 | 2 | 0.722 | 0.00176 | 0 | 0 | 0 | – | – | sparse_on_fit, sparse_on_check |
| 13 | cup | 0 | wide_3to1 | 2 | 2 | 1 | 0 | 2 | 0.647 | 0.016 | 2 | 2 | 1 | 0.638 | 0.00479 | sparse_on_fit, sparse_on_check |
| 14 | motorcycle | 0 | tall_1to3 | 2 | 2 | 1 | 0 | 2 | 0.566 | 0.034 | 1 | 1 | 1 | 0.709 | 0.00103 | sparse_on_fit, sparse_on_check |
| 15 | wine glass | 0 | tall_1to3 | 2 | 2 | 1 | 0 | 2 | 0.667 | 0.00972 | 1 | 1 | 1 | 0.592 | 0.012 | sparse_on_fit, sparse_on_check |
| 16 | banana | 0 | tall_1to3 | 2 | 1 | 2 | 1 | 1 | 0.596 | 0.00327 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 17 | motorcycle | 0 | tall_1to2 | 2 | 1 | 2 | 0 | 2 | 0.564 | 0.023 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 18 | motorcycle | 0 | wide_2to1 | 2 | 1 | 2 | 0 | 2 | 0.613 | 0.024 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 19 | apple | 0 | wide_3to1 | 1 | 1 | 1 | 0 | 1 | 0.522 | 0.00858 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 20 | backpack | 0 | wide_3to1 | 1 | 1 | 1 | 0 | 1 | 0.532 | 0.00485 | 2 | 2 | 1 | 0.659 | 0.00609 | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 21 | banana | 0 | wide_2to1 | 1 | 1 | 1 | 0 | 1 | 0.631 | 0.00125 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 22 | banana | 0 | wide_3to1 | 1 | 1 | 1 | 1 | 0 | 0.695 | 0.000588 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 23 | baseball bat | 0 | wide_2to1 | 1 | 1 | 1 | 1 | 0 | 0.550 | 0.000853 | 2 | 1 | 2 | 0.749 | 0.000286 | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 24 | baseball bat | 0 | wide_3to1 | 1 | 1 | 1 | 0 | 1 | 0.571 | 0.00316 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 25 | bench | 0 | tall_1to3 | 1 | 1 | 1 | 0 | 1 | 0.600 | 0.00157 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 26 | book | 0 | tall_1to2 | 1 | 1 | 1 | 1 | 0 | 0.736 | 0.00068 | 1 | 1 | 1 | 0.623 | 0.00371 | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 27 | book | 0 | wide_3to1 | 1 | 1 | 1 | 0 | 1 | 0.527 | 0.00576 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 28 | bottle | 0 | square_s | 1 | 1 | 1 | 1 | 0 | 0.706 | 0.000836 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 29 | bottle | 0 | tall_1to2 | 1 | 1 | 1 | 0 | 1 | 0.610 | 0.017 | 0 | 0 | 0 | – | – | sparse_on_fit, concentrated_on_fit, sparse_on_check |
| 30 | bottle | 0 | tall_1to3 | 1 | 1 | 1 | 0 | 1 | 0.831 | 0.00895 | 1 | 1 | 1 | 0.533 | 0.015 | sparse_on_fit, concentrated_on_fit, sparse_on_check |

72 more cells in the JSON.

### Group 2 by class (marginal)

| key | fit obj | fit img | fit max/img | check obj | check img |
|---|---:|---:|---:|---:|---:|
| person | 10 | 8 | 2 | 8 | 7 |
| chair | 9 | 7 | 3 | 4 | 4 |
| cup | 8 | 6 | 2 | 2 | 2 |
| motorcycle | 7 | 2 | 6 | 1 | 1 |
| clock | 5 | 5 | 1 | 0 | 0 |
| bowl | 5 | 5 | 1 | 1 | 1 |
| bicycle | 5 | 3 | 3 | 1 | 1 |
| backpack | 4 | 4 | 1 | 2 | 2 |
| car | 4 | 4 | 1 | 2 | 2 |
| wine glass | 4 | 3 | 2 | 3 | 2 |
| banana | 4 | 2 | 3 | 0 | 0 |
| bottle | 3 | 3 | 1 | 4 | 3 |
| zebra | 2 | 2 | 1 | 0 | 0 |
| orange | 2 | 2 | 1 | 0 | 0 |
| book | 2 | 2 | 1 | 1 | 1 |

### Group 2 by level x anchor type (marginal)

| key | fit obj | fit img | fit max/img | check obj | check img |
|---|---:|---:|---:|---:|---:|
| [0, 'tall_1to3'] | 27 | 24 | 2 | 18 | 17 |
| [0, 'tall_1to2'] | 24 | 19 | 3 | 14 | 14 |
| [0, 'wide_3to1'] | 24 | 18 | 4 | 16 | 15 |
| [0, 'wide_2to1'] | 23 | 15 | 4 | 17 | 13 |
| [0, 'square_s'] | 3 | 3 | 1 | 5 | 5 |

### Check support for fit-ranked cells

- top1 [['person', 0, 'tall_1to3']]: 2 of 70 check group-2 objects
- top3 [['person', 0, 'tall_1to3'], ['bicycle', 0, 'wide_3to1'], ['cup', 0, 'wide_2to1']]: 2 of 70 check group-2 objects
- top5 [['person', 0, 'tall_1to3'], ['bicycle', 0, 'wide_3to1'], ['cup', 0, 'wide_2to1'], ['chair', 0, 'tall_1to3'], ['person', 0, 'wide_3to1']]: 5 of 70 check group-2 objects

## Postprocess trace of the selected anchor's correct-class candidate

- fit 4_usable_strong_miss: {'nms_suppressed/suppressor_unmatched': 25, 'dropped_by_per_class_topk': 35, 'dropped_by_detection_cap': 16, 'in_final_output/assigned_to_other_object': 1, 'nms_suppressed/suppressor_dropped_by_cap': 2}
- fit 2_outranked_miss: {'dropped_by_detection_cap': 32, 'dropped_by_per_class_topk': 47, 'nms_suppressed/suppressor_dropped_by_cap': 9, 'nms_suppressed/suppressor_unmatched': 2}
- check 4_usable_strong_miss: {'nms_suppressed/suppressor_unmatched': 13, 'dropped_by_detection_cap': 3, 'dropped_by_per_class_topk': 21, 'in_final_output/assigned_to_other_object': 1, 'nms_suppressed/suppressor_matched_other_object': 2}
- check 2_outranked_miss: {'dropped_by_detection_cap': 28, 'dropped_by_per_class_topk': 25, 'nms_suppressed/suppressor_dropped_by_cap': 6, 'nms_suppressed/suppressor_unmatched': 2}

## Example records

- **2_usable_weak_miss** fit image 105912 ann 552296 person area 213; anchor 857 level 0 cell [7, 2] tall_1to3 (row 456); decoded IoU 0.532 (prior 0.068); logits correct 6.73, bg 11.29, competitor car 8.39; rank 3/80; p 9.53e-03; tier outranked; trace dropped_by_per_class_topk
- **2_usable_weak_miss** fit image 105912 ann 553182 person area 206; anchor 845 level 0 cell [7, 0] tall_1to3 (row 456); decoded IoU 0.502 (prior 0.046); logits correct 8.47, bg 11.77, competitor car 9.09; rank 2/80; p 3.25e-02; tier outranked; trace nms_suppressed/suppressor_unmatched
- **2_usable_weak_miss** fit image 254814 ann 241548 bicycle area 728; anchor 1330 level 0 cell [11, 1] wide_3to1 (row 366); decoded IoU 0.553 (prior 0.109); logits correct 8.35, bg 12.04, competitor motorcycle 9.59; rank 2/80; p 2.19e-02; tier outranked; trace dropped_by_per_class_topk
- **2_usable_weak_miss** fit image 254814 ann 241697 bicycle area 338; anchor 688 level 0 cell [5, 14] wide_3to1 (row 366); decoded IoU 0.627 (prior 0.069); logits correct 6.48, bg 10.67, competitor person 7.71; rank 3/80; p 1.35e-02; tier outranked; trace dropped_by_per_class_topk
- **2_usable_weak_miss** fit image 308799 ann 1506211 cup area 96; anchor 1282 level 0 cell [10, 13] wide_3to1 (row 411); decoded IoU 0.732 (prior 0.014); logits correct 5.00, bg 9.08, competitor bottle 5.77; rank 4/80; p 1.48e-02; tier outranked; trace dropped_by_detection_cap
- **2_usable_weak_miss** fit image 254814 ann 1336467 bicycle area 454; anchor 1240 level 0 cell [10, 6] wide_3to1 (row 366); decoded IoU 0.763 (prior 0.117); logits correct 7.77, bg 11.58, competitor person 8.74; rank 3/80; p 1.94e-02; tier outranked; trace dropped_by_per_class_topk
- **4_usable_strong_miss** fit image 308799 ann 92633 bottle area 145; anchor 1029 level 0 cell [8, 11] tall_1to2 (row 317); decoded IoU 0.610 (prior 0.027); logits correct 7.34, bg 9.89, competitor cup 6.46; rank 1/80; p 6.68e-02; tier strong; trace nms_suppressed/suppressor_unmatched
- **4_usable_strong_miss** fit image 254814 ann 1261300 person area 202; anchor 1138 level 0 cell [9, 9] wide_3to1 (row 365); decoded IoU 0.561 (prior 0.039); logits correct 8.46, bg 11.33, competitor motorcycle 8.29; rank 1/80; p 4.92e-02; tier strong; trace dropped_by_per_class_topk
- **3_usable_weak_rescued** fit image 177935 ann 704763 spoon area 225; anchor 495 level 0 cell [4, 2] tall_1to2 (row 323); decoded IoU 0.773 (prior 0.045); logits correct 8.82, bg 12.16, competitor knife 9.16; rank 2/80; p 3.22e-02; tier outranked; trace in_final_output/unresolved_survived_unmatched; matched det anchor 377 L0 tall_1to3 score 0.040 IoU 0.542
- **3_usable_weak_rescued** fit image 105912 ann 551811 person area 194; anchor 844 level 0 cell [7, 0] wide_3to1 (row 365); decoded IoU 0.544 (prior 0.042); logits correct 7.94, bg 10.51, competitor car 9.04; rank 2/80; p 5.69e-02; tier outranked; trace in_final_output/matched_this_object; matched det anchor 844 L0 wide_3to1 score 0.057 IoU 0.544

