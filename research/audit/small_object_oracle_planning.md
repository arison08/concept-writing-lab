# Small-object oracle planning counts

Saved tuning census, 500 images. This is an opportunity count at IoU 0.50 before any oracle intervention. A usable box is the best clipped decoded box under the original census rule. Counts do not estimate gains after postprocessing.

| Cohort | Small objects | Final misses | Misses without usable box | Misses with usable box |
|---|---:|---:|---:|---:|
| fit | 980 | 738 | 558 | 180 |
| check | 677 | 501 | 391 | 110 |
| all | 1657 | 1239 | 949 | 290 |

## Baseline fate of the best anchor for usable-box misses

| Stage | Objects |
|---|---:|
| dropped_by_per_class_topk | 128 |
| dropped_by_detection_cap | 79 |
| nms_suppressed | 61 |
| below_score_threshold | 20 |
| in_final_output | 2 |

Each object contributes once. The selected anchor may be shared with another object. Score ranking and NMS can change when several oracle edits are applied together.
