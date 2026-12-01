# Direct box-edit control for the oracle input-72 NMS run (protocol)

**Label: tuning-only oracle control.** Held-out scoring is pending.

Script: `research/input72_box_direct.py`. These rules were registered before the control was scored. The control isolates what the activation-patch run (`input72_box_nms`, `score__v1`) owes to its side effects: it moved other boxes, and nearby edits could interact.

## Design

- **Plan:** the same edit plan, `input72_box_nms/plan__v1.json`, with its hash checked. That is 196 oracle-chosen candidates in 65 images, chosen by ground truth.
- **Images:** the same 500 tuning images. The proposed final cohort is read only as an ID list, and `[4000:5000]` is never loaded.
- **Edit:** for each planned edit, the target anchor's decoded and clipped 320-frame box is replaced by the plan's `isolated_box`. That is exactly the box the oracle chose, from the census local-head responses.
- **Everything else unchanged:**
  - every other anchor, at every level, keeps its baseline decoded box exactly;
  - all class logits keep their unedited values;
  - no activation is patched.
- **Pipeline:** the same postprocess as the activation-patch run (score threshold, per-class top-k, NMS 0.55, 300 cap, transform back to the original frame). Then the same greedy one-to-one matching at IoU 0.50 and 0.75 against non-crowd ground truth.

## Endpoints

1. **For the direct control:** the endpoints of the activation-patch run. These are the person and all-class true positives before and after, gains and losses with causes (box, NMS, assignment), and NMS entries and exits.
2. **Comparison with the activation-patch run:**
   - paired per-image differences (direct − patch) in net person and all-class match changes at each threshold, with a 95% bootstrap over the 500 images (5,000 resamples, seed 20261207);
   - gains and losses shared by both runs or unique to one, keyed by (annotation, threshold);
   - NMS entries and exits;
   - the number of moved kept boxes.

## Verification

- The plan hash equals the hash recorded by the activation-patch run.
- Postprocessing from baseline decoded boxes reproduces the unedited detector's final detections exactly.
- In each edited image, exactly the planned anchors differ from baseline. Each equals its planned box bit for bit.
- Per image and threshold, the baseline true-positive counts equal those saved by the activation-patch run.
- The smoke uses `plan__smoke_v1` against `score__smoke_v1`.
