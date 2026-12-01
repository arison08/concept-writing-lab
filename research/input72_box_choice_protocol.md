# Choosing a whole-box input-72 edit without ground truth (protocol)

**Label: tuning evidence.** End-to-end detection, NMS re-runs and held-out evaluation are pending.

Script: `research/input72_box_choice.py`. These rules were written before any candidate response was computed. There are three steps:

1. `detect` defines the eligible detections from unedited detector outputs only, and reads no annotation.
2. `freeze` records the candidates, folds, neighbor rule, learned-chooser specification and seeds.
3. `score` computes responses, verifies them, and only then reads ground truth. It uses ground truth to label training folds and to score held-out choices.

## Data and seals

- Images: the 500 already-used COCO val2017 tuning images `[0:500]`, rebuilt and verified by `rome_feasibility.tuning_ids`. Images without ground-truth persons are included.
- The proposed final cohort is read only as an ID list to assert disjointness.
- `[4000:5000]` and every other reserved slice are never loaded.
- Model: frozen torchvision SSDLite320 MobileNetV3-Large COCO_V1, its transform, box coder, clipping and postprocessor (`rome_feasibility.traced_postprocess`, checked against `model([image])`).

## Eligible detections (unedited outputs only)

A final detection (after score threshold, top-k, NMS and the 300 cap) is eligible when all of these hold:

1. Its label is person.
2. Its score is ≥ 0.30.
3. Its source anchor is level 0, type 5 (tall 1:3), on an interior cell (rows and columns 1–18), so the 3×3 projection-input window is complete.
4. Its box area in the original image frame is ≤ 96² (COCO small or medium).

Every eligible detection is kept, including false positives and duplicates.

## Ground-truth match (assigned after eligibility, in `score`)

- Matching is COCO-order greedy one-to-one (`rome_feasibility.greedy_match`) of all final detections against non-crowd ground truth, at IoU ≥ 0.5 in the original frame.
- An eligible detection is **matched** if this assigns it a person. All other eligible detections are **unmatched**.
- IoU is scored in the 320 frame against the ground truth scaled there. The scaling is axis-aligned, so IoU is unchanged.

## Candidates (same for every method)

- **Bank and amplitude:** the 92-pattern development bank and common quarter-strength RMS of `input72_box_edit.bank()`.
- **Draw:** for each detection, 6 patterns are drawn without replacement with `numpy.random.default_rng([20261203, image_id, anchor_index])`. Each is used with sign + and then −, giving 12 candidates in frozen order. Option 0 is no edit.
- **Edit site:** input 72 of the projection input, over the 3×3 window centred on the source anchor's cell.
- **Candidate boxes:** `box_head_sensitivity.LocalHead.exact` gives all four type-5 offset changes. The edited offsets are decoded with the model's box coder and clipped to 320 × 320. The detector computes these boxes without ground truth, so every chooser may use them.
- **Class scores:** fixed. No class logit is edited or used beyond eligibility and the neighbor rule.

## Choosers

### No edit

Option 0.

### Random candidate

The expected outcome of a uniformly random edit: the mean over the 12 candidates. It always edits.

### Neighbor agreement

1. **Neighbors:** every other pre-NMS anchor (all levels and types, target anchor excluded) whose person softmax score is ≥ 0.05, and whose decoded clipped box has IoU ≥ 0.5 with the target's unedited box.
2. **Consensus box:** the score-weighted mean of the neighbor boxes.
3. **Agreement gain** of candidate k: IoU(candidate k, consensus) − IoU(unedited, consensus).
4. **Choice:** the candidate with the largest agreement gain, edited only if that gain exceeds the margin m. There is no edit when a detection has no neighbors.
5. **Two variants:**
   - `neighbor_fixed` uses m = 0.
   - `neighbor_tuned` fits m in the training folds. The grid is {0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, ∞}. The objective is the image-weighted mean realized IoU change on matched training detections, and ties go to the larger m.

### Learned chooser

1. **Model:** a ridge regression without intercept predicts each candidate's IoU change from 13 unedited-detector features.
2. **Candidate change d** = (Δcx / w₀, Δcy / h₀, ln(w / w₀), ln(h / h₀)), relative to the unedited box.
3. **Features:**
   - d itself (4);
   - d multiplied element-wise by the consensus offsets g, the same four quantities for the consensus box (4);
   - the agreement gain (1);
   - the width and height terms of d multiplied by ln(h₀ / w₀) (2);
   - the width and height terms of d multiplied by ln w₀ and ln h₀ (2).

   No edit has all-zero features, so it is predicted 0. Detections without neighbors use g = 0 and agreement gain 0.
4. **Training:** on matched detections in the training images only. Each image has equal total weight, and features are scaled by their weighted RMS.
5. **Penalty:** chosen from {0.01, 0.1, 1, 10, 100, 1000} by weighted squared error over four inner image folds.
6. **Edit threshold t:** fitted on the inner out-of-fold predictions. The grid is 0, every positive out-of-fold maximum, and ∞. The objective is the image-weighted mean realized IoU change, and ties go to the larger t.
7. **Choice:** the candidate with the largest predicted gain, edited only if that gain exceeds t.
8. **Fallback:** with fewer than 20 matched training detections, t = ∞.

### Oracle (reference only)

The exact candidate, no edit included, with the highest ground-truth IoU.

Folds are five image-level folds over all 500 tuning images: `input72_pixel_width.fold_indices(sorted tuning IDs, 5, 20261204)`. Inner folds use seed 20261205.

## Endpoints

1. **Primary:** paired decoded IoU change versus no edit on matched eligible detections. The 95% interval is an image bootstrap (5,000 resamples, detections averaged within image).
2. **Secondary on matched detections:**
   - regret against the best exact candidate;
   - the fractions improved, worsened (|ΔIoU| > 1e-6) and left alone.
3. **Unmatched detections:** edit rate, reported separately.
4. **IoU-versus-edit-rate curve:** for neighbor agreement (agreement gain), the learned chooser (predicted gain) and the oracle (exact gain), the edit threshold is swept over quantiles of each method's confidence on all eligible detections. Each point reports:
   - the edit rate on matched and on unmatched detections;
   - the detection-pooled mean IoU change on matched detections;
   - the fractions of matched detections improved and worsened.

## Verification

1. **Smoke:** two images, the first two tuning images with at least one eligible detection.
2. **Frozen responses:** the frozen responses of `input72_box_edit` `score__v1` (516 targets, offsets and decoded IoUs) are reproduced by this script's response function.
3. **Exact decoding:** for every eligible detection and every option, a full forward with input 72 patched must give the same four offsets and decoded box as the local head.
4. **Zero edit:** a zero edit must be bit-identical in regression and classification outputs.
5. **Preservation:** only input 72 inside the window may change.
6. **Unedited detector:** anchor indexing, readout rows and postprocessing pass the `rome_feasibility` checks. The eligible set and its offsets reproduce exactly at score time.
7. **Withholding ground truth:** choices for held-out images are computed from inference views that carry no ground truth. They must be identical after the held-out images' ground-truth labels are deleted or permuted. Refitting each fold after permuting held-out labels must give identical parameters and choices.
