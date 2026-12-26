# Research track: how does the detector represent the world?

> **Historical (28–29 Nov 2026).** Superseded by the [overview](OVERVIEW.md) and the [status page](STATUS.md). Kept for the record.

**Start with [the current lesson](#6-from-one-channel-to-a-tested-circuit)** for the validated channel-229 circuit and the next experiment. Sections 1–5 capture the earlier representation questions.

Started 2026-11-28. Runs in parallel with the dissection, right-sizing and tracking tracks.
Question: what is the detector's internal language, sparse signals or a shared code, and can we
read it well enough to edit it on purpose?

## 1. Literature (checked 2026-11-28)

- Feature superposition: networks can encode more features than they have dimensions by using
  nearly orthogonal directions. Most work is on transformers.
  (arXiv 2405.00208 primer; arXiv 2512.13568 superposition as lossy compression)
- Sparse autoencoders (SAEs) as dictionary learners on activations. The standard tool for
  finding single-concept directions in a mixed layer.
  - Vision SAEs with real-image exemplars and controlled interventions on ViTs:
    Stevens et al., arXiv 2502.06755 (revised Nov 2025).
  - Vision SAEs as interpretability tools for VLMs: Pach et al., NeurIPS 2025.
  - Vision SAE representational power and ontology recovery: Olson et al., ICCV 2025 Findings,
    arXiv 2508.11277.
- CNN-specific: Hesse et al., arXiv 2504.12939, "Disentangling Polysemantic Channels in
  Convolutional Neural Networks". Splits polysemantic channels by comparing activation similarity
  with the preceding layer.
- Warning from the same literature: an earlier sparsity-inducing activation (SoLU) pushed
  polysemanticity into other neurons instead of removing it (arXiv 2411.08166).
- Gap: no SAE work found on a detection architecture (YOLO, SSD, Faster R-CNN). This is open.
- Goodfire essay (already-clean.goodfire.com, read earlier): most neurons interpretable with
  better tools; superposition treated as a last resort. Their evidence is informal and partly
  subjective.

## 2. Measurement 1: is features.0 a sparse code or a shared one?

Script: `research/geometry_features0.py`. Result file: `research/results/geometry_features0.json`.
Data: 100 tuning images, 40,000 spatial vectors of 672 channels.

| Measure | Result | Read |
|---|---|---|
| Per-location Hoyer sparsity (median) | 0.31 (p10 0.25, p90 0.39) | energy spread across many channels at a spot; not a one-channel code |
| Per-channel Hoyer sparsity (median) | 0.25 | channels are not spiky over space |
| Components for 90% variance | 87 of 672 | variance concentrated in roughly 90 directions |
| Components for 99% variance | 249 of 672 | a long tail of directions still matters |
| Channel pairs with |r| > 0.8 | 40 of 225,456 | almost no redundant copies |
| Median |r| between channels | 0.08 | channels are nearly uncorrelated in pairs |

Reading (tentative): the layer is neither a sparse set of one-concept detectors nor a set of
copies. Pairwise the channels look independent, but the variance is spread over many mixed
directions. That pattern is what superposition predicts: concepts packed into directions that
are not the channel axes. This is not proof. Hoyer sparsity here uses absolute values, because
Hardswish outputs have negative tails.

## 3. Next measurement (the decisive test)

Train a sparse autoencoder on features.0 spatial vectors (tuning images only):
- If it finds directions sparser than the channels, and those directions dissect to cleaner
  single categories than the raw channels did, then superposition is present and the SAE
  directions are the better "words".
- If the SAE finds no sparser directions, the channels are already the right units, and the
  dissection labels were weak for a different reason.

Cost: a small autoencoder (672 -> about 2,700 -> 672) trained on about 4 million vectors. This
trains a probe model, not the detector. Minutes on the GPU.
Controls: an SAE trained on random Gaussian vectors with matched statistics, and an SAE on the
shuffled detector activations. Both should look worse on sparsity and dissection.

## 4. What counts as "understanding the language"

Working definition, to be tested, not assumed:
- A unit is understood when (a) its label survives a held-out, shuffled-null test, (b) ablating
  it changes the output for that category more than for others (specificity), and (c) a
  synthetic input built to activate it reproduces the effect.
- The detector's "language" is the set of such units plus the rule for combining them. We have
  none of these fully yet. The specificity check so far is negative for channel labels.

## 5. Open questions to steer

1. Is the goal the SAE route (more machinery, possibly cleaner units) or staying with channels
   (cheaper, but weakly labelled)?
2. Should the research go deeper into the detector (features.1, extra.0), where superposition
   may be lower?
3. How far to take the "language" idea: stop at units and their labels, or also model how
   units combine?

## 6. From one channel to a tested circuit

Use this lesson after pages 2–5 of the [detector study guide](Understanding-Our-Detector-Study-Guide-Updated.pdf). The guide introduces the anchor, the 3×3 head filter, ReLU6, and the four box offsets. This lesson connects those pieces to our latest discovery and validation results.

### Follow the intervention from input to box

1. At one spatial cell, the last backbone projection combines **112 upstream channels** into **672 output channels**. We call 53 and 72 *upstream inputs*. Channel 229 is an output of that projection, so its number lives in a different layer.
2. The backbone applies BatchNorm and Hardswish to those projected values. The first regression head then reads a 3×3 neighborhood separately for each channel, applies its own BatchNorm, and clips each result with ReLU6.
3. Each type-5 offset reads the 672 post-ReLU6 values with a fixed vector of weights. At one cell, the change contributed by channel j is its post-ReLU6 change multiplied by its readout weight for that offset. The head's bias cancels when you subtract baseline from intervention.
4. The experiment swaps the upstream 3×3 patches of inputs 53 and 72 between matched active and inactive cells from the same image. Those two inputs feed many projected channels, so their swap can disturb many routes to the box. The intervention and output are at fixed cells and anchor types, before thresholding and non-maximum suppression.

For example, the active-to-inactive swap on discovery produced these **image-mean** changes in the type-5 height offset:

```text
Path through 229           +0.060
All other paths            −1.098
Full encoded height change −1.038
```

Channel 229 pushes the box toward greater height in isolation. In this swap, other channels contribute enough in the opposite direction to make the actual box shorter. Channels 173 and 43 recur among the strongest opposing contributors in both directions and for both width and height. The decomposition over all 672 channels matched the head within about 8 × 10⁻⁶. This is a check on how the output is computed. It leaves open which visual cue drives the channels on intact images. [Swap pilot](../research/audit/upstream_swap_pilot_summary.md) · [Contribution pilot](../research/audit/upstream_swap_contributors_pilot_summary.md)

### What validation taught us

We froze channels 229, 173, and 43 using discovery results. Then we summed those three channels' signed contributions on **1,883 matched pairs from 46 validation images**. These images were disjoint from discovery and previously included in the boundary analysis. This tests a fixed shortlist on separate images from the same protocol.

| Recipient and offset | Zero MAE | 229-only MAE | Direction-only MAE | Three-channel MAE | Three-channel sign agreement |
|---|---:|---:|---:|---:|---:|
| Inactive, width | 1.391 | 1.456 | 1.202 | 0.972 | 82% |
| Inactive, height | 1.722 | 1.770 | 1.530 | 1.117 | 85% |
| Active, width | 1.377 | 1.717 | 0.988 | 1.081 | 81% |
| Active, height | 1.743 | 1.993 | 1.271 | 1.161 | 92% |

MAE is mean absolute error in encoded offset units. Take the absolute prediction error for each pair, average the pairs within an image, then average the image scores. Give each image equal weight so one image with many matches cannot dominate. Sign agreement treats changes smaller than 0.05 units in absolute value as zero.

A **direction-only baseline** uses the same number for every pair in a condition. For each direction and offset, we computed the median full effect on discovery, weighting images equally. The median is appropriate when the loss is absolute error. This baseline tests whether the circuit helps beyond the information we already have about which way we swapped. We added the comparison after seeing validation, then used discovery data alone to fit its constants. Record this distinction when reporting the result.

The three channels captured the sign much better than 229 alone, and beat the direction-only constant on three of the four magnitude comparisons. For width when swapping into already-active cells, the shortlist lost by **0.093 encoded units** with a paired image-bootstrap interval of **0.035–0.153**. It also tended to underestimate the size of the effect. Sign and magnitude are distinct tests. [Frozen validation](../research/audit/shortlist_validation_validation_summary.md) · [Direction-only recheck](../research/audit/shortlist_validation_direction_baseline.json)

### Next experiment — use the circuit to predict differences between examples

**Question.** Once we account for the typical effect of swap direction, does the three-channel circuit predict which boxes move farther or less far than usual?

**Competing explanations.** The omitted channels might contribute a fairly stable offset within each condition. In that case, adding a discovery-fitted correction can improve the short circuit's magnitude prediction. Alternatively, the omitted contribution might vary strongly across examples. A constant correction could fix the average while leaving individual errors large.

**What to ask Claude to implement.**

1. Reuse the joint 53+72 intervention on discovery to obtain the actual offset change and exact contribution of 229+173+43 for each pair. The saved discovery rows do not include the full per-pair shortlist, so extract it from the existing contributor calculation if needed.
2. Compute `residual = measured change − shortlist contribution`. For each swap direction and coordinate, fit the image-weighted median residual on discovery. The new prediction is `shortlist contribution + fitted residual constant`. Keep the channel list and slope fixed. Fit the direction-only median from the same discovery rows.
3. Before opening a new split, record the image IDs, matching rules, frozen constants, and decision rule. Choose a truly unused COCO slice and verify it against saved manifests. The earlier 46-image validation result stays frozen. Use it to report the first test, with a new slice for the revised prediction.
4. Score the raw shortlist, the corrected shortlist, and the direction-only baseline on the same pairs. Use **active-recipient width** as the primary comparison. Report the other three conditions as secondary. Use the paired difference in image-level MAE and an image-cluster bootstrap interval. Also show residual distributions, sample counts, and a few examples where the corrected circuit loses.
5. Interpret the result. If the corrected circuit beats the direction-only baseline on fresh images, the three channels provide useful example-specific information for that condition. If it matches or loses, inspect omitted contributions on discovery before choosing additional channels. The fitted constant is a prediction aid. It does not identify a neural pathway.

Start by making a small table from discovery only. Keep the validation code and protocol ready until the discovery replay and numerical sum checks pass. This is cheaper and clearer than searching many new shortlists after seeing validation.

### Work it out yourself before reading the answers

1. An anchor's contribution through 229 is +0.12 and the remainder is −0.30. What is the total? Does the remainder oppose 229? Does it reverse the final sign?
2. For a validation pair, the real width change is +1.4. The shortlist predicts +0.3, the direction-only baseline predicts +1.0, and the discovery-fitted residual constant is +0.8. Calculate the three absolute errors. Which models predict the right sign?
3. Suppose the corrected model reduces average residual bias to nearly zero, but its MAE equals the direction-only baseline. What claim about predicting individual boxes can you defend?

**Worked answers**

1. The total is −0.18. The remainder opposes 229 and is large enough to flip the total sign.
2. The raw shortlist error is 1.1. The direction-only error is 0.4. The corrected shortlist predicts +1.1 and has error 0.3. All three get the sign right. One example demonstrates how the metrics differ. The image-level comparison determines how well the prediction generalizes.
3. The correction removes systematic average bias in this sample. There is no measured MAE advantage for predicting individual boxes over the direction-only baseline. Keep the validated mechanistic claim about the three paths and narrow the predictive claim.

### Worked toy: predict signed contributions by hand

`research/toy_regression_head.py` builds a two-channel copy of the real head block with torchvision's own `_prediction_block`. The block is a depthwise 3×3 convolution, BatchNorm with SSDLite's eps of 0.001, in-place ReLU6, and a 1×1 readout. All weights are set by hand so every number can be checked on paper. It runs on CPU and needs no data or checkpoint.

**Setup.** The input is two channels on a 5×5 grid, all zero at baseline. A case fills the 3×3 window around the centre cell with one value per channel. Both channels use the same 3×3 kernel: 0.5 at the centre and 0.0625 at each of the eight neighbours. The kernel sums to 1, so a uniform window value v gives a filtered value d = v. BatchNorm is set to a folded scale of 1 and a bias of −0.5, so the pre-activation is h = v − 0.5. ReLU6 clips h to the range [0, 6]. The width readout is +1 · post₀ − 3 · post₁ + 0.25.

**Baseline.** With v = 0 for both channels, h = −0.5 and post = 0 for both. Width is the bias, +0.25.

| Case | Window values (ch0, ch1) | h = v − 0.5 | post | Contribution = post change × weight | Width change |
|---|---|---|---|---|---:|
| Positive path stays off | 0.25, 0 | −0.25, −0.5 | 0, 0 | 0 × (+1), 0 × (−3) | 0 |
| Positive path on alone | 1.5, 0 | +1, −0.5 | 1, 0 | +1, 0 | +1 |
| Both paths on | 1.5, 1.5 | +1, +1 | 1, 1 | +1, −3 | −2 |

Three lessons follow.

1. **A changed pre-activation can contribute nothing.** In the first case h₀ rises by +0.25, but it stays below zero, so ReLU6 holds post₀ at 0 and the contribution is 0. This is why our contributions use post-ReLU6 changes, and why "the gate stays off" gives an exact zero.
2. **The decomposition is exact, not an approximation.** The readout is linear in the post-ReLU6 values, so the per-channel contributions add up to the measured change and the bias cancels. Expect a reconstruction error at machine precision. The real 672-channel sums gave about 10⁻⁶ in float32.
3. **Opposing paths can reverse the sign.** When both channels switch on, the +1 path is outweighed by the −3 path and the width shrinks by 2. This is the same pattern as 229 versus 173 and 43 in the swap pilot.

**What this checks in the real tracing pipeline.** The real scripts compute the formula inline on the real model, and their reusable `Circuit` class loads the checkpoint. The toy therefore re-implements three pieces on a hand-set head:

- the contribution formula `(post_case − post_base) × W_out` used in `upstream_swap_contributors.py` and `shortlist_fresh_test.py`
- the agreement check between explicit folded math (convolution, folded BatchNorm, ReLU6, einsum readout) and the torchvision module forward, as in `Circuit.explicit` versus `Circuit.real`
- the rule that a pre-activation hook must be cloned before ReLU6 runs in place. The toy also stores the hook output without cloning. In the first case that copy reads 0 instead of −0.25.

It does not test the backbone projection, Hardswish, the anchor indexing, or real activation statistics.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/toy_regression_head.py --tag v1
```

## 7. A preservation-aware rank-one edit for SSDLite

This is a proposed weight-editing experiment. The validated three-channel circuit concerns box regression. Here we study a classification failure with a usable box, so the circuit result does not select the edit site. [ROME paper](https://arxiv.org/abs/2202.05262)

### The edit in one equation

At one feature level, SSDLite's classification block ends with a 1×1 convolution after a depthwise block and ReLU6. Cache the vector entering that 1×1 convolution. Pick one anchor type and one foreground class. Confirm the flattened output row by comparing a direct readout with the model's raw logits.

Let k be the mean feature vector of the target anchors. Let C be the uncentered second moment of preservation features, with a ridge term added for stability. Solve C u = k and normalize u so u·k = 1. Add δu to the chosen weight row. The mean target key then receives a raw logit increase of δ. For any feature vector x, the exact logit change before softmax is δu·x. With other rows fixed, this update minimizes the regularized mean squared change on the preservation features for that mean-key constraint. An identity-moment control gives the alternative direction k/(k·k).

### First experiment

1. Divide existing tuning images into fit and check sets by image. On fit, count eligible targets by class, feature level, and anchor type. Choose one adequately supported group. Define targets from the frozen unedited model using COCO small-object labels, a minimum decoded box IoU, and weak class evidence. Keep the same anchors when measuring immediate logit changes.
2. Stratify preservation vectors into background, similar foreground categories, and larger instances of the target class. Report sampling and weighting, and keep audit examples from these groups outside the moment fit. The inverse moment can amplify poorly sampled directions. Use a ridge and a linear solve, and report the update norm, target shift, and per-group score drift.
3. On check, compare no change, identity-moment rank one, preservation-moment rank one, and a bias-only shift of the same row. Compare them at the same achieved mean target logit increase or on the same prespecified increase grid. Lock the edit strength, target definition, primary endpoint, and preservation tolerances before final scoring.
4. Evaluate exact logit changes, then end-to-end class-specific small-object recall at a fixed false-positive budget and class-specific small-object AP. Track larger same-class objects, similar categories, and false positives on look-alike background. Record filter and NMS effects. Use image-level paired uncertainty when sample counts support it.
5. The original test split is independent of fitting this edit, but it has already been used for other detector experiments. Check the saved manifests and choose a new disjoint final slice if possible. Report the number of target objects and images in every split.

Add one-key versus mean-key as a specificity follow-up, and match data access and calibration budgets before interpreting a fine-tune comparison. Once the editor has a measurable effect, compare sites chosen by restoration against control sites with the same edit family and budget. A restoration score and edit quality measure different outcomes, as illustrated by Hase et al. in a language-model setting. [Localization and editing study](https://arxiv.org/abs/2301.04213)

## 8. HyperNetworks and conditional detector edits

Ha, Dai, and Le train a network to generate weights for another network. In the static version, a shared generator maps learned layer or kernel-block embeddings to convolution kernels. Once trained, the generated convolution weights are fixed for inference. In the dynamic version, the generator uses recurrent context to change effective recurrent weights over time. Both versions are trained with backpropagation. In the authors' CIFAR-10 WRN 40-1 comparison, parameter count fell from 563,000 to 97,000 and test error rose from 6.73% to 8.02%. This shows a compression trade-off on a classifier. The paper does not measure detector editing or small-object AP. [HyperNetworks, sections 3.1–3.2 and Table 2](https://arxiv.org/pdf/1609.09106)

### What we can test in SSDLite

A fixed preservation-aware edit supplies one row update `delta_w` for a chosen class, feature level, and anchor type. Its exact logit correction at a cell is `delta_w · x`, where `x` is the classification 1×1 head's input. A conditional extension keeps the direction and lets a small function of inference-available features set its strength:

```text
change in target logit = g(context) × (delta_w · x)
```

For a first test, keep the backbone, regression head, and edit direction frozen. Fit or calibrate a bounded scalar gate on fit data. An example input is an unedited target-versus-background logit margin. Ground truth can define fit examples and evaluation strata. It cannot supply the gate input at inference. If the gate varies by cell, implement it as a gated logit residual at the selected head row. This is equivalent to a location-dependent effective row update and can be evaluated without materializing a different convolution for every cell.

Compare the gated edit with the frozen static edit, no edit, and the simpler gate-only control `g(context) × bias` on the same output row. Use a shared calibration budget or report a target-recovery versus preservation trade-off on the check split. Measure anchor-logit changes, small-target recall at fixed false positives, and drift for larger same-class objects, similar classes, and look-alike background. Freeze the choice before testing on separate images. If the gate-only control performs similarly, the learned context rule may explain most of the gain.

First establish that the fixed ROME-inspired edit can recover a defined small-object failure. The conditional experiment earns priority if that recovery comes with collateral score changes. The gate here would control an externally proposed classification edit. The channel-229 ReLU6 we traced is an existing operation in the box-regression head. That trace gives us a method for checking a gated effect, while the two gates play different roles.

## 9. Hypernetwork survey and detector precedent

Chauhan et al. (version 3, 2024) review hypernetworks by their conditioning inputs, the target weights they emit, whether inputs and output dimensions vary, and the generator architecture. Their output taxonomy distinguishes generating all weights at once, generating components or chunks, and using multiple generator heads. A useful distinction for our project is that an image-conditioned generator can change weight values from one example to another while the detector architecture and tensor dimensions stay fixed. The review also highlights initialization, stability, and compute costs. Sections 3, 5, and 6 are the most relevant starting points. [Survey, v3](https://arxiv.org/pdf/2306.06955v3)

The review cites Sylph, a closer detector precedent than the original HyperNetworks paper. Sylph generates class-specific classifier weights from a few labeled support objects and uses a separately pretrained class-agnostic localization branch. Its goal is to add novel classes. Our immediate goal is to repair missed detections of an existing class in a frozen SSDLite detector. Sylph also uses independent sigmoid classifiers, while SSDLite uses a shared softmax across classes for each anchor. Changing one SSDLite logit can therefore change the probabilities of the others even when their weights and raw logits stay fixed. Audit these probability shifts and end-to-end detections on preservation groups. [Sylph, section 3](https://openaccess.thecvf.com/content/CVPR2022/papers/Yin_Sylph_A_Hypernetwork_Framework_for_Incremental_Few-Shot_Object_Detection_CVPR_2022_paper.pdf)

For our first conditional experiment, use a fixed classification row and let an inference-available context produce one bounded scalar. This varies the effective row values with context and keeps the output shape fixed. The next larger design would predict coefficients for a short basis of independently fitted edit directions. Whole-head generation adds far more degrees of freedom and makes it harder to attribute gains or regressions. Compare a context-gated bias, fixed rank-one edit, and context-gated rank-one edit before increasing complexity. Record calibration data access, preservation, and latency. The survey motivates this design sequence. It does not establish an improvement for SSDLite.

## 10. What would establish a weight-space advantage?

Sean Goedecke's critique argues that demonstrating a frontier model can read or write weights leaves open whether it beats a competent human or a conventional method. For the game-identification task, the supplied observation layout gives spatial and semantic structure. A first-layer input-weight norm heatmap is a plausible transparent baseline. The original setup uses a 10×10 grid with five channels. The critique's prose mentions 8×8, while its code uses the correct 10×10. The heatmap is a diagnostic of weight concentration. A blinded classification comparison would be a separate experiment. [Critique](https://www.seangoedecke.com/llms-are-not-superhuman-at-reading-and-writing-neural-network-weights/) · [Original experiment 1](https://rikiyat.github.io/blog/weight-space-programming/#can-astra-tell-which-game-the-network-was-trained-on-just-from-the-weights)

For Qwen3.5-0.8B, the critique sees the successful update as familiar activation-difference steering applied to a localized failure. The original evaluation used the same 32,768-token cap for both checkpoints. The edit let more answers finish within that cap. It reduced the MATH-500 limit-hit rate from 93.0% to 33.1% while accuracy rose from 7.9% to 48.1%. The authors also reported no established improvement on the rarely looping Gemma baseline. This supports distinguishing removal of a failure mode from acquiring new reasoning ability. [Original experiment 8 and Gemma follow-up](https://rikiyat.github.io/blog/weight-space-programming/#make-a-language-model-better-at-math)

Our MinAtar Breakout replication supports a one-shot, tool-free capability under the logged prompt and scoring protocol. The PPO comparison measures policy score. A benchmark against human engineers or a conventional compiler implementing the same heuristic within the same actor would answer a different question about the weight-writing method. Keep those comparisons separate. [Local Breakout replication](../breakout_replication/README.md)

For SSDLite, define the missed-detection mechanism first. For example, identify small objects with a plausible pre-NMS box and weak class evidence, and distinguish them from cases with no usable box. Compare the proposed preservation-moment edit with an identity-moment direction and a bias-only control at comparable target logit changes, then measure recovery at matched false positives on fresh images. If comparing an LLM-guided editor against a conventional one, give both the same evidence, candidate budget, and evaluation data. If claiming an advantage over training, include an appropriately budgeted fine-tuning comparator. Report both recovered targets and collateral changes. Interpretability can help nominate a precise failure and predict effects, while the comparison establishes whether the intervention improves the detector.

## 11. The fresh test of the corrected circuit

The discovery-fitted correction was locked and evaluated once on the registered COCO val2017 slice [3000:3200]. The three channels were 229, 173, and 43, the intervention remained the joint 53+72 swap, and the readout stayed at type 5. Of 200 images, 193 contributed 7,669 matched pairs. [Frozen manifest](../research/audit/shortlist_fresh_manifest_v1.json) · [Results](../research/audit/shortlist_fresh_v1_summary.md)

On the primary active-recipient width test, MAE was 1.105 for the three raw contributions, 1.001 for direction alone, and 0.790 for the corrected circuit. The paired image-weighted improvement was 0.210 encoded units (95% interval 0.198–0.224), about 21% of the baseline error. The corrected prediction won on average in all 193 contributing images. Across individual pairs it won 6,277 and lost 1,392. Sign agreement was about 84% for both the corrected circuit and direction-only. Here the added information improves magnitude prediction. The three secondary comparisons also favored the corrected circuit on MAE.

A useful way to read this is that the discovery-fitted constant supplies a typical omitted contribution, while the shortlist varies between examples. Their sum beats a constant that only knows the direction. The calibrated prediction is a compact account of the specified intervention. The constant itself has no identified neural source, and the test does not measure changes in final detections or AP. Freeze these results. Use discovery examples to inspect the largest residuals, or define a separate experiment on a different swap or anchor before drawing a broader conclusion.
