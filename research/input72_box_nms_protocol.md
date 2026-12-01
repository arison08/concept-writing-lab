# Oracle input-72 box edits through normal NMS and matching (protocol)

**Label: tuning-only oracle ceiling.** Ground truth chooses each edit. NMS and one-to-one matching then run normally, with class scores fixed. Held-out scoring is pending.

Script: `research/input72_box_nms.py`. These rules were registered before any edited forward, NMS re-run or match change was computed. There are two steps:

1. `plan` reads the census and ground truth and fixes the edit per detection.
2. `score` applies the planned edits jointly, re-runs postprocessing and matching, and attributes every change.

## Data and seals

- Images: the same 500 already-used COCO val2017 tuning images `[0:500]`.
- The proposed final cohort is read only as an ID list for disjointness.
- `[4000:5000]` and the other reserved slices are never loaded.
- Earlier outputs are read only.
- Candidates are the frozen census candidates: `input72_box_census/frozen__v1.json`, the 92-pattern bank and quarter-strength amplitude, 12 per detection plus no edit. The isolated local-head option boxes come from `input72_box_census/score__v1/records.json`.

## Edit plan (ground truth used only here, for the oracle)

1. **Detections considered:** the census's eligible detections. These are final person detections with score ≥ 0.10, an interior level-0 type-5 source anchor, and original-frame area ≤ 96².
2. **Edit targets:**
   - **matched:** the detection is matched to a person at IoU 0.50 in the census. The target is that person.
   - **borderline unmatched:** the detection is unmatched, and its unedited box has IoU in [0.40, 0.50) with some non-crowd person ground truth. The target is the highest-IoU such person (ties go to the lower annotation ID). This holds whether or not that person is matched elsewhere.
   - Every other eligible detection stays unedited.
3. **Oracle choice:** for each target detection, the option with the highest isolated IoU with its target, using the census local-head boxes. It is applied only if that IoU exceeds no edit by more than 1e-6. Ties go to the earliest option in frozen order.

## Applying edits (normal detector path)

1. **Patch:** in each image, every planned edit is added to input 72 of the 112-channel projection input over its own 3×3 window, all in one forward. Overlapping windows add.
2. **Regression:** for every anchor at every level, taken from this patched forward. This includes side effects on neighbouring anchors and on later feature levels.
3. **Class scores:** all class logits are fixed at their unedited values. The pre-NMS candidate set (score threshold and per-class top-k) is therefore identical with and without edits.
4. **Postprocessing:** the detector's own decoding, clipping, per-class NMS at 0.55 and 300-detection cap (`rome_feasibility.traced_postprocess`). Boxes are mapped back to the original frame by the model transform.

## Matching and endpoints

- **Matching:** COCO-order greedy one-to-one matching of all final detections against non-crowd ground truth, run separately at IoU 0.50 and 0.75. At 0.50 this is identical to `rome_feasibility.greedy_match`.
- **Main counts at each threshold, edited versus unedited, over all 500 images:**
  - person true positives;
  - **gains:** persons matched only after edits;
  - **losses:** persons matched only before;
  - net change;
  - the same counts for all classes.
- **Interval:** a 95% bootstrap over the 500 tuning images (5,000 resamples) for the net change in the person-match total.
- **Cause of each gain or loss**, judged on the detection (anchor, label) that holds the match in the matched condition:
  - **NMS:** that detection was kept in one condition and suppressed or capped in the other;
  - **box:** kept in both, but its IoU with the person crossed the threshold;
  - **assignment:** kept in both and above threshold in both, but the greedy matching changed.
- **NMS reported separately:** the number of (anchor, label) detections that enter or leave the final kept set, over all classes and for persons.
- **Interaction check:** for each edited target anchor, the difference between its jointly patched box and its isolated census box. Images with overlapping windows are reported.

## Verification

1. **Smoke:** the first two tuning images, in tuning order, with at least one planned edit.
2. **Unedited detector:** the `rome_feasibility` / `input72_box_edit` checks. The re-implemented postprocess with unedited regression and fixed logits must reproduce the unedited final detections exactly.
3. **Zero edit:** an all-zero patch at the planned windows must be bit-identical in regression and classification outputs.
4. **Preservation:** only input 72 inside the union of the planned windows may change, and by exactly the sum of the patterns.
5. **Census replay:** for images with exactly one planned edit, the jointly patched target box must equal the census's isolated local-head box (≤ 1e-3 px). The unedited boxes of all census detections must reproduce.
6. **Matching:** the re-implemented matcher at 0.50 equals `rome_feasibility.greedy_match`.
