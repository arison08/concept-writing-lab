# Oracle census of input-72 box edits by detection score (protocol)

**Label: tuning-only oracle census.** It measures how much the frozen candidates could improve boxes when ground truth picks the best one. Chooser training, NMS re-runs and held-out detection scoring are pending.

Script: `research/input72_box_census.py`. These rules were registered before any candidate response or ground truth was scored. There are three steps:

1. `detect` uses unedited outputs only and reads no annotation.
2. `freeze` records candidates and hashes.
3. `score` computes responses, verifies them, and then reads ground truth.

## Data and seals

- Images: the same 500 already-used COCO val2017 tuning images `[0:500]`, rebuilt by `rome_feasibility.tuning_ids`.
- The proposed final cohort is read only as an ID list for disjointness.
- `[4000:5000]` and the other reserved slices are never loaded.
- Earlier outputs (`input72_box_choice/*__v1`, `input72_box_edit/*__v1`) are read only for replay.
- Model and postprocess: as in `input72_box_choice`.

## Eligibility and bands (unedited outputs only)

The `input72_box_choice` rules are kept unchanged except for the score floor:

- the final detection's label is person;
- its source anchor is level 0, type 5, on an interior cell (rows and columns 1–18);
- its original-frame box area is ≤ 96²;
- its score is ≥ 0.10.

Eligible detections are split into score bands:

| Band | Score |
|---|---|
| low | [0.10, 0.20) |
| mid | [0.20, 0.30) |
| high | ≥ 0.30 |

The high band must reproduce the `input72_box_choice` v1 eligible set exactly: the same detections, offsets and boxes.

## Candidates

- **Bank:** the frozen 92-pattern bank and quarter-strength amplitude used by `input72_box_choice` (`input72_box_edit.bank()`). The bank must equal the one in `input72_box_choice/frozen__v1.json`.
- **Draw:** for each detection, `input72_box_choice.draw`: 6 patterns from `default_rng([20261203, image_id, anchor_index])`, each with sign + and −, giving 12 candidates. Option 0 is no edit.
- **High band:** the candidates must equal the v1 frozen entries.
- **Responses:** `LocalHead.exact` gives the changes in all four type-5 offsets. The edited boxes are decoded with the detector's box coder and clipped to 320 × 320. Class scores are fixed.

## Ground truth and endpoints

- **Matching:** after responses are verified, all final detections are matched greedily (COCO order, one-to-one, IoU ≥ 0.5, `rome_feasibility.greedy_match`) to non-crowd ground truth. An eligible detection is **matched** if it is assigned a person, and **unmatched** otherwise. IoU is computed in the 320 frame.
- **Coverage, per band:** counts of eligible, matched and unmatched detections, and the number of images contributing to each.
- **Opportunity, per band, on matched detections:**
  - baseline IoU;
  - mean best-candidate IoU gain over the 13 options including no edit (the oracle; never negative);
  - the fraction of detections whose best gain is ≥ 0.01.

  Intervals are 95% image bootstraps (5,000 resamples, detections averaged within image first).
- **Secondary:** a pooled row over all bands, and paired band differences in best gain (low − high, mid − high). The band differences use a bootstrap that resamples images within each band independently, because a single image can contribute to several bands.

## Verification

1. **Smoke:** the first two tuning images with an eligible detection in any band.
2. **Anchor indexing and unedited detector:** the `rome_feasibility` and `input72_box_edit` checks (anchor rebuild, readout rows, postprocess agreement, local offsets from the window).
3. **Decoding:** for every eligible detection and every option, a full forward with input 72 patched must give the same four offsets and decoded box as the local head.
4. **Zero edit:** bit-identical regression and classification outputs. Only input 72 inside the window changes.
5. **Replay of the prior pilots:**
   - the high band reproduces the `input72_box_choice` v1 detections, candidates, decoded boxes, match flags and per-option IoUs;
   - `input72_box_edit` `score__v1` responses reproduce exactly.
