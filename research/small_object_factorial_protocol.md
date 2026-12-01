# Box correction × score promotion on one frozen set of missed small objects (protocol)

**Label: ground-truth-guided diagnostics on already-used tuning images.** Held-out images stay sealed and held-out scoring is pending.

Script: `research/small_object_factorial.py`. These rules were registered before any edited condition was scored.

## Targets (frozen once, shared by every condition)

1. **Start:** the frozen targets of `research/audit/small_object_oracle/frozen__tune_v1.json`, checked by hash. These are the 908 box-oracle and 288 score-oracle targets, after that run's within-group shared-anchor rule (41 and 2 exclusions).
2. **Cross-group rule:** the union is passed through the same shared-anchor rule. Per (image, anchor), the target with the highest census decoded IoU is kept (ties go to the lower annotation ID). The other targets are excluded and counted at freeze, before any edit.
3. **Result:** one target per anchor. Each target keeps its census-selected anchor and its ground-truth box.

## Conditions (each applied jointly to every target in an image)

| Condition | Box at target anchors | Target-class logit at target anchors |
|---|---|---|
| baseline | unchanged | unchanged |
| box | ground-truth box mapped into the 320 frame | unchanged |
| score | unchanged | +1.5 (fixed ROME value) |
| both | ground-truth box | +1.5 |

- **Unchanged elsewhere:** all other boxes and logits.
- **Pipeline:** the detector's normal postprocess (threshold 0.001, per-class top-k 300, NMS 0.55, 300 cap, transform back to the original frame), then COCO-order greedy one-to-one matching against non-crowd ground truth.
- **Scope:** all 500 tuning images. Images without targets are unchanged by construction and still count in run-level totals and AP.

## Per-target recovery

A target is **recovered** under a condition if it is matched at that IoU threshold. No target is matched at baseline. At IoU 0.50 and 0.75 separately, with B = box, S = score and J = both, each target falls into exactly one class:

| Class | Definition |
|---|---|
| both single edits | B and S |
| box alone only | B and not S |
| score alone only | S and not B |
| only both | J, not B and not S |
| not recovered | none of B, S, J |

- **Derived counts:** recovered by either single edit (B or S), and recovered by J in total.
- **Negative interaction:** targets recovered by a single edit but not by J, counted separately.
- **Breakdown:** counts are also split by the target's original census group (no usable box or usable box).

## Run-level endpoints (each condition versus baseline)

- **Net matches:** net change in matches, all objects and small objects, at IoU 0.50 and 0.75. 95% image bootstrap over the 500 images (5,000 resamples, seed 20261209).
- **Small-object AP:** COCO `COCOeval` bbox on the 500 tuning images with the standard parameters (maxDets 100, area "small"). It reports AP over IoU 0.50:0.95, AP at 0.50 and AP at 0.75, plus overall AP for context. The detections are each condition's final outputs. AP is a point estimate on these images; no interval is computed.

## Verification

1. **Smoke:** the first two tuning images, in tuning order, with a target.
2. **Baseline parity:** the re-implemented postprocess equals `model([image])`. Each census object's anchor, usable flag and hit flag reproduce. The baseline COCO detections equal the detector's outputs.
3. **Identity edits:** the box replaced by itself, and +0 on the logit, reproduce the baseline final detections exactly.
4. **Intended inputs only:**
   - the box condition changes only the target anchors' decoded rows, to the planned boxes;
   - the score condition changes only the target (anchor, class) logits, by +1.5;
   - the both condition changes exactly the union of these.
5. **Replay:** the score oracle restricted to the original score targets is the condition of `small_object_oracle` `score__tune_v1`. It is not rerun here. The baseline per-image match counts must equal those saved in that run's records.
