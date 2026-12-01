# Can inputs 72 and 53 produce the corrections the dose grid required? (protocol)

**Label: ground-truth-guided diagnostics on already-used tuning images.** Ground truth defines the required correction and designs each edit. Held-out scoring is pending.

Script: `research/small_object_reach.py`. These rules were registered before any sensitivity, designed edit or postprocessing result was computed.

## Subset and required correction

1. **Source:** the dose-grid run `research/audit/small_object_oracle/dose__tune_v1` (records and frozen grid, checked by hash), on the 500 already-used tuning images. The proposed final cohort is read only as IDs, and `[4000:5000]` is never loaded.
2. **Subset:** every dose target recovered at IoU 0.50 in at least one grid setting whose census anchor is level 0 on an interior cell (rows and columns 1–18). That is 689 targets in 186 images. Level 0 is required because inputs 53 and 72 reach the level-0 heads locally through the 3×3 window.
3. **Smallest recovering setting:** among the settings that recovered the target at IoU 0.50, the one minimizing α + δ/1.5. Ties go to the smaller α.
4. **Required correction t** (5 components):
   - box: α·(o_gt − o₀) in the detector's encoded offset units (dx, dy, dw, dh; box coder weights 10, 10, 5, 5). Here o₀ is the anchor's unedited regression and o_gt = `encode_single(ground-truth box, anchor)`;
   - score: δ, added to the target-class logit.
5. **Caveat:** the dose grid applied its setting to all targets in an image at once. t is the per-target requirement in that joint context.

## Local engine and sensitivity

1. **Engine:** float64 copies of the detector's own modules. These are the final `features[0]` layer (1×1 expansion, BatchNorm, Hardswish), and the level-0 regression and classification heads (3×3 depthwise conv, BatchNorm, ReLU6, then a 1×1 readout).
2. **Inputs and outputs:** the engine reads the 112-channel projection-input window (3×3) centred on the anchor's cell. It returns the anchor's four offsets and its target-class logit at the centre position.
3. **Jacobian J:** the 5 outputs with respect to the edit variables, by automatic differentiation at the unedited window. The three arms:
   - input 72: 9 positions;
   - input 53: 9 positions;
   - both: 18 positions.

## Edit design (same budget for every arm)

1. **Budget:** an L2 norm B on the edit vector, equal to the full-strength natural input-72 change. B = 3 × 4 × the quarter-strength RMS of the frozen candidate bank (`input72_box_edit.bank()`). That is the image-weighted median per-position RMS of the measured development swaps, times 4, over 9 positions. The 18-dimensional "both" arm shares the same B.
2. **Design:** the edit is E = argmin ‖J·E − t‖² subject to ‖E‖ ≤ B, in native output units (encoded offsets and logits). If the minimum-norm exact solution J⁺t is within B, it is used. Otherwise the ridge solution (JᵀJ + λI)⁻¹Jᵀt is used, with λ solved so that ‖E‖ = B.
3. **Size of edit needed:** ‖J⁺t‖ is reported as the linear edit norm needed for the full correction, as a ratio to B.
4. **Responses:**
   - linear: J·E;
   - exact: the engine's output change.
5. **Fraction achieved:** 1 − ‖y − t‖/‖t‖, using the exact change y. 1 is perfect; ≤ 0 means no progress.
6. **Also per arm:**
   - the component-wise achieved/required ratios;
   - the exact decoded box's IoU with ground truth, compared with the box at the required setting;
   - the target-class probability change.

## Promising arm and postprocessing

1. **Rule:** the promising arm is the one with the highest median fraction achieved over the 689 targets. Ties go to the arm with fewer edit dimensions.
2. **Runs:** three runs on the 186 subset images, each with every subset target edited jointly:
   - **baseline;**
   - **required (reference):** each target anchor's offsets become o₀ + t_box, decoded and clipped, and its target-class logit gets + δ. Nothing else changes;
   - **promising arm, real:** the designed edits are added to the projection input in a single forward, with overlapping windows adding. All regression and classification outputs come from that patched forward, so boxes and scores both change through the network.
3. **Pipeline:** normal postprocessing (threshold, top-k, NMS, 300 cap), then COCO-order greedy one-to-one matching at IoU 0.50 and 0.75.
4. **Endpoints:**
   - recovered subset targets;
   - gross gains and losses over all objects;
   - net small-object matches, with a 95% image bootstrap;
   - COCO small-object AP over the 500 tuning images, with unedited images at baseline.

## Verification

1. **Engine at zero edit:** must reproduce the detector's anchor offsets and target-class logit (≤ 1e-4).
2. **Zero edit:** bit-identical outputs.
3. **Patched forward:**
   - for every target and arm, a full detector forward with the designed edit patched in must give the engine's exact offsets and logit (≤ 1e-4);
   - only inputs 53 and 72 inside the window may change.
4. **Jacobian:** checked by central finite differences on a seeded sample of targets.
5. **Required run:** each subset target's box and logit must equal the planned values. At the required correction, recovery is checked against the dose grid's flag for that setting; agreement is reported, not required, because the dose grid also edited the non-subset targets.
6. **Smoke:** the first two subset images in tuning order.
