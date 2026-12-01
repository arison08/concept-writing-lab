# Input-72 box-edit feasibility on tuning images (protocol)

**Label: oracle-guided fixed-anchor test.** Ground truth supplies the desired width direction. Final detection, NMS and held-out scoring are pending.

Script: `research/input72_box_edit.py`. These rules were written before any edit response was computed. The `freeze` step records them in a manifest with the target list, candidates, amplitudes and seed. `score` refuses to run if the targets, bank or candidate draw differ from the frozen manifest.

## Data and seals

- Images: the 500 already-used COCO val2017 tuning images `[0:500]` (sorted IDs, `random.Random(0).shuffle`), rebuilt and verified by `rome_feasibility.tuning_ids`.
- Never loaded: held-out `[500:1500]`, the other reserved slices, and the fitted-edit reserve `[4000:5000]`.
- The proposed final cohort (`research/audit/pixel_width_group/manifest__v1.json`) is read only as an ID list to assert that it is disjoint from the tuning images.
- The perturbation bank comes from saved development records (`input72_pixel_width/development_v1`). No development image is opened.
- Model: frozen torchvision SSDLite320 MobileNetV3-Large COCO_V1 with its own transform, box coder (weights 10, 10, 5, 5) and clipping to the 320 × 320 frame.

## Targets

1. **Objects:** COCO `area` ≤ 32², `iscrowd` = 0, positive width and height. Boxes are mapped to the 320 × 320 model frame by the transform's scale factors.
2. **Anchor match:** among the 400 level-0 anchors of type 5 (tall 1:3), take the one whose unedited decoded and clipped box has the highest IoU with the ground truth. Ties go to the lowest flat index. The object is matched if that IoU is ≥ 0.30.
3. **Interior cells only:** the anchor cell must lie in rows and columns 1–18, so that its 3×3 projection-input window is complete. Border anchors are excluded and counted.
4. **Measurable width error:** |decoded clipped width − ground-truth width| ≥ max(1 px, 0.10 × ground-truth width) in the 320 frame. The desired direction is widen when the decoded box is narrower than the ground truth, and narrow otherwise.
5. **Shared anchors:** if several qualifying objects in an image select the same anchor, keep the one with the highest decoded IoU (ties go to the lower annotation ID). The others are excluded as `shared_anchor`.
6. **Fixed comparison:** each target's anchor, ground-truth box, unedited regression offsets and class scores stay fixed in every comparison. No class logit is edited or used.

Counts at each exclusion step and target and image counts are reported.

## Candidate edits (frozen before responses)

- **Bank:** the 46 development donor images, each contributing the first cell's measured input-72 swap change. Both arms (S and CS) are used, giving 92 patterns over 3×3.
- **Amplitude:** every pattern is rescaled to the same RMS, 0.25 × the image-weighted median RMS of all 333 development changes (both arms pooled). This is the quarter strength of `input72_intervention_choice`. Each candidate's amplitude factor is recorded.
- **Draw:** for each target, 6 distinct patterns are drawn without replacement with `numpy.random.default_rng([20261203, image_id, annotation_id])`, each used with sign +1 and −1. That gives 12 candidates in a fixed order: pattern draw order, then +, then −. Candidate ID = `donor_image:arm:sign`.
- **No edit:** option 0 for every method.
- **Edit site:** the pattern is added to input 72 of the 112-channel projection input over the 3×3 window centred on the anchor's cell. Nothing else changes.

## Methods

Every method sees the same 13 options and the desired direction s (+1 widen, −1 narrow).

| Method | Choice |
|---|---|
| No edit | option 0 |
| Random candidate | expected outcome of a uniformly random edit, i.e. the mean over the 12 candidates (always edits) |
| Training-average sensitivity | predicted Δdw = S̄ · pattern. S̄ is the image-weighted mean of the full type-5 dw sensitivity to input 72 over targets in the other tuning images (leave one image out). |
| Full measured local sensitivity | predicted Δdw = S · pattern, with S the target's own first-order sensitivity from `box_head_sensitivity.LocalHead` |
| Oracle ceiling | the option with the highest exact decoded IoU, no edit included |

**Choice rule:** pick the candidate with the largest s × predicted Δdw. If that value is ≤ 0, choose no edit. Exact ties go to the earliest candidate in frozen order.

## Scoring

1. **Responses:** `LocalHead.exact` gives the exact changes in all four type-5 offsets (dx, dy, dw, dh). Edited offsets are the unedited offsets plus those changes. They are decoded with the model's box coder against the fixed anchor, clipped to 320 × 320, and compared by IoU with the fixed ground truth.
2. **Primary endpoint:** paired decoded IoU change versus no edit for each method. The 95% interval is an image bootstrap (5,000 resamples; targets averaged within image first).
3. **Secondary measures:**
   - IoU regret against the oracle.
   - Fractions of targets improved and worsened (|ΔIoU| > 1e-6).
   - Chosen edits where width moved in the intended direction while IoU fell.
   - No-edit rate.
4. **Breakdowns:** widening and narrowing targets are reported separately, as well as pooled.

## Verification

Checks run on every image or target:

1. **Anchor indexing:** anchor boxes are rebuilt from (level, y, x, type), and head rows are recomputed from cached 1×1 inputs (`rome_feasibility`).
2. **Unedited detector:** `model([image])` agrees with the explicit pipeline and traced postprocessor. The decoded box from the stored offsets equals the detector's decoded box.
3. **Offsets:** `LocalHead` reproduces the unedited four offsets at the anchor from the 3×3 window.
4. **Zero edit:** a zero edit leaves every regression output bit-identical, and `LocalHead.exact` returns 0.
5. **Patched regression head:** with a hook adding each candidate to input 72, the full patched forward gives the four offsets at the anchor. These must agree with `LocalHead`. So must the real head modules applied to the patched 3×3 window.
6. **Preservation:** the patched projection input differs from the original only in input 72 inside the 3×3 window, by exactly the pattern.

The smoke run uses the first two tuning images, in tuning order, that contain at least one target.
