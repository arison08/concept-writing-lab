# Small-object box oracle versus score oracle (protocol)

**Label: ground-truth-guided diagnostics on already-used tuning images.** Both interventions use ground truth to decide what to edit. Held-out scoring is pending.

Script: `research/small_object_oracle.py`. These rules were registered before any edited postprocess was run.

- `freeze` reconciles the census, applies the target and shared-anchor rules, and records exclusions.
- `score` runs the baseline, both identity edits and the two oracles, one joint run per oracle per image.

## Data and seals

- Images: the 500 already-used COCO val2017 tuning images `[0:500]` (fit and check cohorts of `rome_feasibility_split.json`).
- The proposed final cohort is read only as an ID list for disjointness.
- `[4000:5000]` and every other reserved slice are never loaded.
- Census: `research/audit/rome_feasibility_tune_v1.json`, read only. Before freezing, its counts must equal `research/audit/small_object_oracle_planning.md`:
  - 1,657 small objects;
  - 1,239 final misses: 949 with no usable box and 290 with a usable box;
  - per cohort: fit 980 / 738 / 558 / 180, check 677 / 501 / 391 / 110;
  - usable-box miss stages: top-k 128, cap 79, NMS 61, below threshold 20, in final output 2.

## Targets

- **Small objects:** COCO area ≤ 32², non-crowd, positive width and height (the census rule). A **miss** has no one-to-one match at IoU 0.50 in the baseline.
- **Selected anchor:** the census anchor, i.e. the argmax of decoded clipped IoU over all 3,234 anchors (ties go to the lowest index). A box is **usable** when that IoU is ≥ 0.50.
- **Box-oracle targets:** misses without a usable box.
- **Score-oracle targets:** misses with a usable box.
- **Shared anchors,** within each oracle separately: if several targets in an image select the same anchor, keep the one with the highest decoded IoU (ties go to the lower annotation ID). Exclude the others as `shared_anchor`. Exclusion counts are recorded at freeze, before any edit. Excluded objects count as non-target small objects when scoring.

## Interventions (one joint run per oracle per image)

- **Box oracle:** at every box-target anchor, replace the decoded clipped 320-frame box with the target's ground-truth box mapped into the 320 frame by the model transform's scale factors. Every logit and every other box stays unchanged.
- **Score oracle:** at every score-target anchor, add +1.5 to the raw logit of the target's class. +1.5 is the fixed ROME oracle value registered in `rome_fresh_confirm.py`, and no grid is searched. Every box and every other logit entry stays unchanged. The softmax at that anchor renormalizes as it would in the detector.
- **Pipeline after each edit:** the detector's normal postprocess (score threshold 0.001, per-class top-k 300, per-class NMS 0.55, 300-detection cap, transform back to the original frame), via `rome_feasibility.traced_postprocess` as checked in `input72_box_nms`.
- **Matching:** COCO-order greedy one-to-one against all non-crowd ground truth, at IoU 0.50 and 0.75.

## Endpoints (each oracle, each threshold, edited versus baseline, over all 500 images)

1. **Small objects:** net new matches, gross gains and gross losses.
2. **Target group:** edited targets newly matched.
3. **Outside the target group:** gains and losses on other small objects, including shared-anchor exclusions, and on non-small objects.
4. **False positives:** the change in final detections left unmatched, all classes.
5. **Per edited target:** each total divided by the number of edited targets, so the two oracles can be compared despite different group sizes.
6. **Intervals:** 95% bootstrap over the 500 images (5,000 resamples, seed 20261208). Totals are resampled directly. Per-target rates resample numerator and denominator together.
7. **Cause of each gained or lost match,** judged on the detection (anchor, label) holding the match in the matched condition, by its state in the other condition:
   - **ranking:** not a pre-NMS candidate there (score threshold or per-class top-k);
   - **NMS:** a candidate but suppressed;
   - **cap:** survived NMS but cut by the 300 cap, also a ranking stage, reported separately;
   - **geometry:** kept, but its IoU with the object is below threshold;
   - **reassignment:** kept and above threshold, but greedy matching changed.

## Verification

1. **Smoke:** the first two tuning images, in tuning order, that contain a target of either oracle.
2. **Baseline parity:**
   - the explicit pipeline with the re-implemented postprocess reproduces `model([image])` and the rome checks;
   - each census object's selected anchor, usable flag and final-hit flag are recomputed and must equal the saved census.
3. **Identity edits:** replacing each target anchor's box with itself, and adding +0 to each target logit, must reproduce the baseline final detections exactly.
4. **Intended inputs only:**
   - the box oracle changes exactly the planned anchors' decoded rows, to the planned boxes;
   - the score oracle changes exactly the planned (anchor, class) logits, each by +1.5;
   - nothing else differs.
