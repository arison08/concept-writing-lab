# How much correction is enough? Partial box corrections × smaller score boosts (protocol)

**Label: ground-truth-guided diagnostics on already-used tuning images.** Held-out images stay sealed and held-out scoring is pending.

Script: `research/small_object_dose.py`. These rules were registered before any setting was scored.

## Targets

- The frozen targets of `research/audit/small_object_oracle/factorial_frozen__tune_v1.json`, checked by hash: 1,188 missed small objects in 229 of the 500 tuning images, each with its census-selected anchor.
- No new selection.
- The proposed final cohort is read only as an ID list, and `[4000:5000]` is never loaded.

## Grid (each setting applied jointly to every target in an image)

1. **Box correction α ∈ {0, 0.25, 0.5, 0.75, 1}:**
   - o₀ is the target anchor's unedited encoded regression (dx, dy, dw, dh), and o_gt = `box_coder.encode_single(ground truth, anchor)`, using the detector's box coder and weights (10, 10, 5, 5).
   - For 0 < α < 1, the anchor's offsets become o₀ + α(o_gt − o₀). They are decoded with `box_coder.decode_single` and clipped to 320 × 320, as in normal postprocessing.
   - At α = 0 the box is unchanged. At α = 1 the box is the ground-truth box mapped into the 320 frame, exactly as in `small_object_factorial`.
2. **Score boost δ ∈ {0, 0.25, 0.5, 1.0, 1.5}:** added to the raw logit of the target's class at the anchor.
3. **All 25 (α, δ) settings** are run:
   - (0, 0) is the baseline;
   - δ = 0 is the box-only arm;
   - α = 0 is the score-only arm.

   Every other box and logit stays unchanged.
4. **Pipeline:** the normal postprocess (threshold 0.001, per-class top-k 300, NMS 0.55, 300 cap, transform back to the original frame), then COCO-order greedy one-to-one matching against non-crowd ground truth at IoU 0.50 and 0.75.

## Endpoints

1. **Small-object AP per setting:** COCO `COCOeval` bbox on the 500 tuning images (maxDets 100). It reports AP small (0.50:0.95), AP50 small and AP75 small, with overall AP for context. Point estimates only.
2. **Recovered targets per setting** at 0.50 and 0.75.
3. **Matches per setting versus baseline,** at 0.50 and 0.75, over all 500 images:
   - gross gains and gross losses over all ground-truth objects;
   - net change for all objects and for small objects. The net small-object change gets a 95% image bootstrap (5,000 resamples, seed 20261210).
4. **Size of the change needed,** per target:
   - **box-only arm:** the smallest α that recovers it, plus the box's IoU with ground truth there, the IoU gain over α = 0, the centre shift (320-frame px) and |Δ log w| and |Δ log h|;
   - **score-only arm:** the smallest δ that recovers it, plus the gain in the target-class softmax probability at the anchor;
   - **each δ:** the smallest α that recovers it.

   Each is summarized by median and quartiles over the recovered targets. Targets recovered at some value but not at a larger value in the same arm are counted as non-monotone.

## Verification

1. **Smoke:** the first two tuning images that contain a target.
2. **Baseline parity:** the re-implemented postprocess equals `model([image])`.
3. **Identity:** the (0, 0) setting, with boxes and logits written back unchanged, reproduces the baseline final detections exactly.
4. **Intended inputs only:** each setting changes only the target anchors' decoded rows and target (anchor, class) logits, by the planned amounts.
5. **Interpolation endpoints:** at α = 0 the decoded offsets reproduce the unedited box. The encode–decode round trip of the ground-truth box is reported.
6. **Replay of `small_object_factorial` `factorial__tune_v1`:** settings (1, 0), (0, 1.5) and (1, 1.5) must reproduce its box, score and both conditions exactly. That means the same per-target recovery at both thresholds and the same COCO AP values.
