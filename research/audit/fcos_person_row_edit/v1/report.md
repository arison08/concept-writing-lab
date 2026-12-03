# FCOS person classification filter edit

Development test on image-disjoint subsets of the 277 previously studied tuning images. The fit, calibration and test splits contained 122, 62 and 93 images. The teacher supplied 258 candidate targets across 12 fit images. The edit changed one 3×3 person-classification filter and ran on original-size images at every location and pyramid level. The original checkpoint remained the reference.

## Calibration at score 0.50

| Filter edit dose | Correct detections | False positives |
| --- | ---: | ---: |
| Baseline | 205 | 40 |
| 0.25 | 204 | 40 |
| 0.50 | 203 | 39 |
| 1.00 | 204 | 43 |
| 2.00 | 205 | 46 |

No nonzero dose improved calibration true positives within the cap of 46 false positives. The selection therefore retained the original filter. Under the frozen comparator selection, the threshold stayed at 0.50 and the random, affine and shuffled-teacher comparators also selected baseline. This supplies no evidence about whether those nonzero controls differ on the test set.

## Fixed unit-dose diagnostic

On 93 test images the untouched model had 293 correct detections and 46 false positives. The unit-dose edit had 288 correct detections and 49 false positives. It recovered two of 63 low-confidence matches and lost seven confident matches. The net change was −5 true positives and +3 false positives. The paired image-bootstrap intervals were [−13, +1] and [−3, +10] summed over 93 images.

The fitted edit predicted the patch-induced target logit change with image-weighted MSE 0.351 across 456 candidate targets in 13 test images. Predicting zero change gave MSE 0.283. This gives R² versus zero of −0.238 with a descriptive 95% paired image-bootstrap interval [−0.511, +0.080]. The measured feature-patch benefit did not distill into this shared filter edit.

[Calibration records](calibration.json) · [Test scores](score.json) · [Teacher diagnostic](teacher_diagnostic.json)
