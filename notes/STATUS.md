# Research status

Updated 2026-11-29. This page is the active handoff. The objective is to explain a detector computation well enough to predict what happens when its inputs are changed.

## Current checkpoint

**Channel 229 in SSDLite’s first box-regression head expands the tall, narrow anchor when its local gated activation increases.** Its post-ReLU6 change times the fixed anchor-specific readout reproduces the measured offset change to about 7.5 × 10⁻⁷ in the smoke sample. For type 5 the signed coefficients for dx, dy, dw, dh are approximately −0.109, −0.079, +1.165, +0.863. The source-0 default shape is approximately 37 × 111 pixels in the 320 × 320 input. The readout weights establish the relative sensitivity of the six anchor types. Activation prevalence and the visual cue are empirical questions.

**Next experiment:** [backbone_contributors.py](../research/backbone_contributors.py) is written. This snapshot has no saved backbone-contribution result. Smoke-test its reconstruction of the 112-input pointwise projection, BatchNorm, and Hardswish before inspecting contribution rankings. Then use the same discovery pairs to see whether the leading signed inputs recur across images and whether center-cell behavior extends to the 3×3 patch mean. The backbone Hardswish and the head ReLU6 are separate. Commands and expected checks are in [reproducibility](REPRODUCIBILITY.md).

## Evidence in order

| Experiment | Result and interpretation |
|---|---|
| COCO audit | Original-test AP rose by 0.090 points under the selected structured edit in the CPU rerun. Reserve AP rose by 0.060 points. Removing the tuning-ranked top 20 channels reduced reserve AP by 6.426 points, versus 0.594 for one random 20-channel draw. The ranking transfers. The improvement is small. [Records](../research/audit/detector_rechecks.json) |
| Fixed-anchor group ablation | Removing channels 255, 229, 43, and 173 reduced mean box IoU from 0.705 to 0.585 for 156 source-0 anchors over 44 categories. Height fell in 75%. Correct-class logit effects fell within random controls. [Records](../research/audit/anchor_language.json) |
| Top/bottom occlusion and patching | Across 376 objects, height recovery was 2.2% after boundary occlusion and 2.8% after controls. A per-scale check also gave no support for preferential top/bottom recovery. [Summary](../research/audit/anchor_occlusion_pilot_summary.md) |
| Bidirectional height donors | At 155 source-0 anchors the four-channel patch moved height +0.232/−0.289 px for taller/shorter donors, versus +0.262/−0.368 for random groups. The average unpatched gap was 24 px and patch magnitudes differed. Little height transferred under this protocol. [Reanalysis](../research/audit/anchor_height_donor_reanalysis.txt) |
| Gate and coordinate tracing | In the corrected 12-cell smoke run, channel 229 was below zero at 8 baseline cells. Uniform +1σ turned on 3 of those. Zero response when the gate stays off follows from ReLU6. The cross-anchor comparison follows from the fixed readout. [Corrected smoke](../research/audit/channel229_saturation_smoke2_summary.md) |
| Foreground cue | On 50 validation images the frozen low-foreground rule reached 56.7% balanced accuracy. Earlier smoke AUC was inflated by tied ranks. Corrected scoring is used in the pilot. [Summary](../research/audit/gate_visual_rule_pilot_summary.md) |
| Annotated boundary distance | Far background exceeded near-boundary activation in 64 of 92 paired images. Mean near-minus-far pre-activation was −0.334, with bootstrap interval [−0.482, −0.192]. This argues against a boundary peak. The mask cannot label every real object. [Summary](../research/audit/boundary_preference_pilot_summary.md) |
| Cues within matched far background | In 46 discovery images and 1,762 pairs, contrast, edge strength, brightness, and saturation each fell below the preset balance threshold. Validation remained unscored. [Summary](../research/audit/far_background_cues_pilot_summary.md) |
| Exact 3×3 patch decomposition | Mean signal accounted for 0.8421 of the mean 1.2783 gap. Spatial deviations accounted for 0.4362. Mean term led in 44 of 46 images. Reconstruction error 3.44e−6. Pairs were selected on gate state, so these figures partition the gap and do not measure the fraction of cells that a mean-only intervention would switch on. Check whether the three reported counterexamples count displayed panels. [Summary](../research/audit/patch_decomposition_pilot_summary.md) |

## Other tracks

- **Breakout completed.** Fresh Astra xhigh 473.345, fresh Astra high 134.265, Claude replay 123.412, and published Astra checkpoint local replay 502.880 under the same evaluation. One fresh generation per effort. [Replication](../breakout_replication/README.md)
- **Dissection.** The saved pooled null inflated label counts by comparing a maximum to unmaximized null scores. The best-versus-best recheck reduced features.0’s tuning count from 656 to 320. Channel 438/fire hydrant and 547/cow are leads with ablation effects. Category association leaves the visual cue open. [Recheck](../research/audit/dissection_recheck.json) · [Features.1 results](../detector/results/dissect_features1_train_leads_f1.json)
- **Representation and repair.** The atlas, geometry, interaction, and SAE outputs are exploratory. Direction repair was given the planted direction. Blind discovery and a matched-budget fine-tune comparison remain open. [Research results](../research/results/)
- **Tracking.** The 600-frame MOT17-02 pilot yielded 0.190 versus 0.162 IDF1 for SORT-style and ByteTrack-style at matched strong thresholds. This used a local visibility filter and temporary NumPy shim. The assignment counterexample remains a code issue. [Tracking audit](../research/audit/tracking_audit.json)

The [study guide](Understanding-Our-Detector-Study-Guide.pdf) covers the concepts and worked examples. Add later findings to this page with a run link, sample and split, effect size, and what the evidence supports.
