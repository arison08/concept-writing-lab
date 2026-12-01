# Two papers and what they mean for our detector work

Read 2026-11-28. Coverage: all main text, theory statements, experiments and limitations of both.
Appendix proofs and most tables were not read in full.

## Paper A: "Language Models Can Rewrite Their Own Weights" (arXiv 2611.21885v2, Fan et al.)

**Claim.** A 27B open model (Qwen3.5) edits its own weights, with no gradients, no optimiser and
no stronger model. It reads its hidden states, writes edits as Python code, and tests each edit
against its unedited self on practice problems before submitting or withdrawing it.

**Method.**
- Session: diagnose failures on practice problems, then propose and test edits.
- Edit operation: remove or weaken a direction in a matrix's output, W <- W - alpha u u^T W
  (alpha = 0.05 in the final edit). The direction u is the difference between the mean hidden
  state of answers that finish and of answers that run out of tokens (layer 8).
- Paired test (their eq. 3): same problems, same seeds, base vs edited. Per-problem differences
  d_i, mean delta, and standard error from the spread of d_i.
- Damaged-copy test: a corrupted weight block (8 rows, noise with lambda = 200). The model is told
  only that some values are corrupted. Its repair clips the outlier weights in layer 30 (1397x the
  median). The repair found on text transfers to six image benchmarks.

**Results.**
- Held-out 490 problems, 8 answers each, fixed in advance: 57.2% -> 63.8% (+6.6), p < 1e-5.
- Damaged copy: 0.0% -> 33.0% on 200 held-out text problems (base 58.5%).
- Image benchmarks never seen: 7.3% -> 70.2% (six pooled; 83% of base accuracy).
- Scale: 2B and 4B make no useful edit; 4B and 9B break themselves; only 27B improves. Smaller
  models add random noise to weights and keep edits their tests do not support.
- Withdrawals: in the first eight sessions with the second protocol, the model withdrew five and
  submitted three. Each submitted edit replaced the previous one.

**What we take from it.**
1. The validation design is the one we want: a reserved split, a paired test with shared seeds,
   a standard error from per-item differences, and the option to withdraw. Our held-out rule is
   the same idea, but we have no per-item paired test yet.
2. Their discussion (appendix A) gives the reason for the damaged-copy test. If an edit fails on
   a natural failure, you cannot tell whether no edit exists or the editor failed. A planted
   failure with a known fix separates the two. For us: plant noise in a layer and check whether
   a weight edit can recover AP. This is a test with a known answer.
3. Their edit family is a rank-one direction removal, found from a difference of activations.
   Our edits so far scaled BatchNorm per channel and found nothing. A closer test would remove
   one direction of the features.0 output, taken from a sparse-autoencoder dictionary or from a
   difference of activations between images where the detector succeeds and where it fails.
4. Caveat: the capability appears only at 27B. Our 3-million-weight detector is far smaller, so
   we should not expect self-diagnosis. We should use our own measurements to choose edits.

## Paper B: "Counterfactual World Models: JEPAs That Reason About 'What If'" (arXiv 2611.24778v1, Balestriero, LeCun, Varaku)

**Question.** Given an observed outcome under one action, what would have happened under another
action, with the same hidden disturbance that actually occurred? This is an individual
counterfactual.

**Key theory.**
- Factual data cannot identify it, even with infinite data and a perfect generative model
  (theorem 2.2). The coupling between alternative outcomes is a gauge freedom.
- Residual reuse: y_hat(a') = y + mu(z, a') - mu(z, a). The observed residual carries the event;
  the factual predictor carries the action change.
- Exact when action and disturbance add (additive response). Otherwise the error equals the
  variance across disturbances of the action effect (eq. 10).
- Interaction ratio rho = tr Var(Delta) / tr Var(Y(a')). Residual reuse helps when rho < 1. The
  ratio needs paired outcomes to compute, so it is a diagnostic, not something available from
  factual logs alone.
- Error is O(h^2) for short transitions with separate force-like channels (theorem 3.3).

**Results.**
- With exact simulator means, rho <= 0.033 on actuator offsets, and <= 0.12 on other coordinates.
  Gain faults keep rho near 2; contacts and folded coordinates give rho > 1. Residual reuse then
  fails, measurably.
- With frozen DINOv2 and MAE encoders, counterfactual R^2 rises from 38-46% to 86-96%, and to
  90-94% on the underwater vehicle with 16 times more factual data.
- Correction after a physical readout works better than in raw feature space, by 1.4 to 25.9
  points, but needs physical-state labels to fit the readout.

**Limitations (their own list).** Coordinates must be near-additive. Transitions must avoid
contacts. Only one transition is corrected, not chains of them. Logged actions must depend only on
what the model sees. Everything is simulated.

**What we take from it.**
1. The principle that matters most: observational data (our probes and dissection labels) cannot
   separate "which unit does what" from "which unit merely co-occurs with it". Interventions are
   needed. Our ablations and specificity checks are interventions. This supports treating
   ablation as the test of use.
2. Our overlap result is a non-additivity measurement. The top-10 single-channel drops sum to
   about 0.086 AP; zeroing those 20 channels jointly costs about 0.063. Their interaction ratio
   is the formal version of this. A pairwise version (zero two channels together and compare
   with the sum of the two single drops) would give a measure of channel interaction that we can
   compute.
3. For tracking, residual correction is a learned-predictor counterpart of a Kalman innovation:
   the observed residual plus a predicted change under a candidate motion. It applies only if the
   motion and the disturbance (such as occlusion or a sudden turn) act through separate channels.
   Testing that is a separate experiment.
4. Caveat: the theory is for dynamics models in simulation. Our detector is a static image model,
   so the direct mapping is not valid. The ideas transfer as tests, not as results.

## What we will do with these

- Add a planted-damage test (from paper A) and a pairwise ablation-interaction test (from paper B)
  to the research queue. Neither has been run.
- Keep ablation as the test of use, and keep the held-out rule.
- Consider a direction-removal edit (paper A) once the sparse-autoencoder fix is in.
- For tracking, keep residual correction as an idea, and test additivity of motion before using it.

## Three detector-specific papers (read 2026-11-29; abstracts, conclusions and limitations read, appendices not read)

Source files: arXiv 2611.29882, 2611.26408, 2611.17789. Text extracted to scratchpad.

### 2611.29882 "Reparameterizing Your Object Detectors for Weight Space Programming" (Wang, Academia Sinica)
- Claim: direct gradient-free edits of converged detectors collapse or stall because set prediction
  penalises duplicate boxes as false positives. Fix: lift each layer with exact function-preserving
  operators (E, C) into decoupled subspaces (moment, 2D-DCT, PCA, Stiefel-Procrustes), edit there
  in closed form, fold back. Reported: 26/26 MS COCO settings improved, up to +0.31 APs, zero
  extra parameters or FLOPs.
- Their ablations: an isometric split and a random orthogonal rotation fold back to the same
  weights and do not improve; only structured operators improve. Gains are concentrated on
  heavily converged detectors where the absolute gain is bounded (+0.01 to +0.16 AP).
- Caveats: offline synthesis used a frontier LLM (Gemini 4); calibration uses data; the
  "pure" 1.00x single-checkpoint variant collapses. Their gains are measured on their own
  settings; no independent replication found.
- Relevance: the lifting idea (exact re-basis, then edit) is a candidate for features.0, using
  our PCA or SAE basis. The duplicate-collapse diagnosis matters only for NMS-free heads.

### 2611.26408 "Training Vision Models for LLM-Driven Weight-Space Programming" (Ropinski, Kranz, Ulm)
- Benchmark: five LLM editors, 2,600+ edit processes on classifiers (ResNet-18/50, ViT-B/16),
  scored on held-out images for success and side effects.
- Claim: a training objective that rehearses closed-form edits (Edit-Ready Training, ERT) raises
  edit success over standard training where networks are hard to edit; reported as significant
  on the three hardest settings.
- Relevance: a matched-budget competitor. Editability training is a third arm between "no
  training" (our edits) and "full fine-tune". It also says our no-training premise may be the
  limit: the network may need training to be editable.

### 2611.17789 "Can LLMs Optimize Pretrained Neural Network Weights? ... YOLO26" (Salem)
- Five phases of gradient-free editing of pretrained YOLO26 on COCO: scaling, random
  perturbations, differential evolution, CMA-ES, and LLM-proposed edits, with matched random-policy
  controls.
- Findings (negative): development gains did not generalise. CMA-ES raised development gains from
  +0.11 to +0.28 points with more evaluations, but its selection changes stayed negative (-0.03 to
  -0.12). LLM vs matched random: no significant difference (p = 0.61, 0.37, 0.69). Five-seed
  replication: official AP +0.004 points (95% CI -0.026 to +0.034). Evaluation provenance has
  contradictions, so some "unseen" splits are not fully clean.
- Relevance (strong): this is the closest match to our edit search. Our search needs a matched
  random-search baseline with the same number of evaluations, and it needs a selection split
  separate from the final test. Their lesson: more search on development data inflates the gain
  without generalising.

## Reading map for the detector mechanism work

This targeted pass covers the current shortlist experiment, upstream visual interpretation, and the paused weight-edit branch. The local library check was a filename inventory of `~/Documents/Papers` plus first-page excerpts for four matched PDFs. The external pass used primary paper pages and author publications. The experiment ideas below are transfers to SSDLite, and need their own tests.

### Read now

- **Selective Classification for Deep Neural Networks.** Geifman and El-Yaniv study the trade-off between how often a classifier answers and how often the answers it keeps are wrong. Here the prediction is the sign of the full-head width change. At 80% retained coverage, compare the sign error rate among retained pairs for absolute shortlist magnitude and normalized cancellation. Also report the fraction of errors caught among the 20% flagged. Keep the original zero threshold, distinguish opposite signs from zero disagreements, and resample images. The 20% flag rate describes the comparison point. Any deployable numerical cutoff would need to be frozen separately. [Paper](https://arxiv.org/abs/1705.08500)
- **Causal Abstractions of Neural Networks.** Geiger et al. align variables in a small causal model with network internals, then test whether swapping values between examples has the effects the abstraction predicts. For SSDLite, specify the donor, recipient, activation site, anchor, and output before testing. Start with separate 53-only, 72-only, and joint swaps. A prediction rule that fits the joint swap has yet to explain the individual swaps. Compare the joint change with the sum of the individual changes to quantify interaction through nonlinearities. [Paper](https://arxiv.org/abs/2106.02997)
- **Curve Detectors and Network Dissection.** The curve study combines controlled synthetic stimuli, tuning curves, dataset examples, and circuit evidence. Dissection measures spatial alignment with labeled concepts. Use crop and mask overlap to generate hypotheses for inputs 53 and 72, then vary one image property at a time and measure both the upstream response and the downstream gate. Our weak foreground and boundary cues argue for comparing controls before naming a feature. [Curve Detectors](https://distill.pub/2020/circuits/curve-detectors/) · [Network Dissection](https://arxiv.org/abs/1704.05796)
- **Towards Best Practices of Activation Patching.** Zhang and Nanda show that metrics and corruption choices can change localization results on language models. For our regression swaps, preserve the fixed anchor and report signed encoded offsets, the decoded change where useful, identity swaps, both donor directions, and patch magnitudes. The metric should match the claim being tested. [Paper](https://arxiv.org/abs/2309.16042)
- **Tracr.** Its known-mechanism construction motivates our toy regression head. The current toy verifies exact signed contributions and the in-place hook check. A stronger future benchmark would hide the known weights from a tracing procedure and score its recovered paths across several planted variants. [Paper](https://arxiv.org/abs/2301.05062) · [Saved toy check](audit/toy_regression_head_v1_summary.md)

### Reference when the question changes

- **Toy Models of Superposition and Sparse Autoencoders Find Highly Interpretable Features in Language Models.** Both PDFs are under `~/Documents/Papers/11-Latest-AI-Research/00-Foundations/8-Interpretability/`. The former supplies a known-mechanism example of feature interference. The latter learns sparse directions from language-model activations. Our measured cancellation between different readout channels is compatible with an ordinary linear sum and by itself supplies no evidence of superposition. If we test a learned basis later, compare it with native channels on both reconstruction and intervention fidelity. [Superposition](https://arxiv.org/abs/2209.10652) · [Sparse autoencoders](https://arxiv.org/abs/2309.08600)
- **SSD and TIDE.** SSD supplies the detector architecture background. TIDE applies distinct error oracles to detections and measures their effect on AP. Use it to situate our census. Our per-anchor traces additionally locate losses at top-k, NMS, or the global cap before final matching. [SSD](https://arxiv.org/abs/1512.02325) · [TIDE](https://arxiv.org/abs/2008.08115)
- **ROME and Does Localization Inform Editing?** ROME motivates the preservation-moment edit. Hase et al. found that tracing did not identify the best edit layer for the factual overwrite task they studied. Our own test likewise separates locating a usable intervention from finding an edit that generalizes, although the architectures and interventions differ. The detector-specific work already reviewed above remains relevant if this branch reopens. [ROME](https://arxiv.org/abs/2202.05262) · [Localization versus editing](https://arxiv.org/abs/2301.04213)
- **HyperNetworks and the hypernetwork review.** A learned generator can emit weights conditional on an input. This adds a learned selection problem to the intervention. Our existing selector tested whether current signals can identify which anchors to boost, and found no improvement in gross recoveries at the primary budget. A weight generator belongs after evidence of useful conditioning signal. The original paper is arXiv 1609.09106 and the review is 2306.06955v3. [Original paper](https://arxiv.org/abs/1609.09106) · [Review](https://arxiv.org/abs/2306.06955v3)
- **Weight-Space Programming Doesn't Need Transformers.** A local PDF is in `01-Trending-HF` under the same library. The authors let models design an architecture and observe sparse associative tables on their benchmark. This informs how we might construct transparent synthetic models. Editing a pretrained convolutional detector is a different test. [Preprint](https://arxiv.org/abs/2611.22055)

### Experiment order

1. Finish the saved-records cancellation comparison on discovery. Preserve the 20% endpoint and treat a risk–coverage curve as descriptive.
2. Write one causal prediction for a new intervention and specify the observed result that would refute it. Single-input versus joint swaps are a direct test if those comparisons have not already been exposed on the intended evaluation images.
3. Use controlled visual stimuli to test one hypothesis for input 53 or 72, with matched controls and a downstream readout. Keep the fitted-edit reserve `[4000:5000]` sealed.

## Follow-up reading for the circuit test runner

- **MIB: A Mechanistic Interpretability Benchmark** (Mueller et al., ICML 2025, §3.1). The benchmark compares how faithfully selected circuits reproduce behavior as circuit size changes. For our runner, compare a discovery-ranked nested list at sizes 1, 2, 4, 8, and 16 with readout-weight and seeded random controls. At the terminal linear readout, restoring selected post-activation coordinates to baseline simply subtracts their measured contributions. Treat that as an accounting check. To test a causal explanation, freeze an intervention site upstream, patch the selected feature windows and their complement independently, and measure both heads. [Paper](https://proceedings.mlr.press/v267/mueller25a.html)
- **Interpreting Neural Networks through the Polytope Lens** (Black et al.). ReLU networks have locally linear regions separated by activation boundaries. Our head's ReLU6 gives a small concrete version: off, responsive, and capped. SSDLite's upstream Hardswish adds curvature, so the piecewise-linear result applies to the head at a fixed pre-activation intervention site. A follow-up would sweep swap strength between baseline and donor and compare predicted ReLU6 crossing locations with observed changes, while measuring the upstream pre-ReLU6 residual separately. [Paper](https://arxiv.org/abs/2211.12312)
- **A Parametric Texture Model Based on Joint Statistics of Complex Wavelet Coefficients** (Portilla and Simoncelli). Their texture model distinguishes orientation and scale energy from spatial and cross-scale correlations. This motivates measuring local band energy and its spatial envelope after our taper, then adding several phase realizations as controls. The existing vertical-edit comparison used a single phase shuffle per patch and matched pixel RMS, with about 88% versus 79% final in-band power. Repeating phase draws while matching final in-band power addresses a specific limitation of that experiment. [Paper](https://www.cns.nyu.edu/pub/lcv/portilla99-reprint.pdf)

## Recent work on reading trained weights

- **SVD as a Fast Interpretability Method for Transformers** (Xue and Andrzejak, ICML 2026). Each rank-one term of a trained linear map pairs an input direction with an output direction. The paper evaluates this decomposition on GPT-2 MLP projections. A detector adaptation could compare SVD components of a joint width/height/classification readout, with row scaling fixed to account for different output units. Compare top singular-value directions, native channels, and matched controls on held-out interventions. The weight decomposition is exact before truncation. Which directions dominate actual outputs depends on activations and the chosen readout. [Paper](https://proceedings.mlr.press/v306/xue26a.html)
- **Finding Usable Weight Mechanisms with Tiled SVD** (Manvi and Tajreen, 2026 preprint). Runs SVD on column blocks and tests whether input directions induce their predicted output writes in Gemma-2-2B. An SSDLite version could compare whole-matrix and tiled decompositions of the folded 112-to-672 projection. Choose a tiling before evaluation and score the downstream gate and head changes, including control directions. The authors' write-energy endpoints do not establish semantic feature names. [Preprint](https://arxiv.org/abs/2608.06969)
- **Bilinear MLPs enable weight-based mechanistic interpretability** (Pearce et al., ICLR 2025). Bilinear layers express interactions as quadratic forms whose eigenvectors reveal dominant directions. SSDLite's architecture differs, but Hardswish has a quadratic middle region. On paths that stay within it, derive the pairwise interaction from folded weights and test the correction at a fixed anchor. Compare separately with inputs that cross a Hardswish or ReLU6 boundary. Our local Hardswish test already establishes this kind of calculation for a single channel. [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/7504142a20a3e1fe9dd7de42f475828c-Abstract-Conference.html)
- **Neurons as an Interpretable Basis** (Tigges et al., Goodfire, 2026). Studies native intermediate MLP units in Qwen using ablation and attribution. The comparison it suggests for us is empirical: test how well native channel subsets and weight-derived directions reproduce intervention effects at matched size. The Qwen results leave convolutional detector units to be tested directly. [Research article](https://www.goodfire.com/research/neurons-as-an-interpretable-basis/paper.pdf)

The next detector test would freeze candidate directions from the checkpoint before inspecting intervention responses. Compare a structure-only ranking and a baseline-state-aware ranking using the same perturbation budget. Score selected-path reconstruction of type-5 width and a fixed classification margin against the native channel sets and random controls. This tests whether the weights supply useful predictions about the path, beyond exact summation after the intervention.

## Local library screening and the next mechanism test

Reviewed the first two pages of 576 PDFs under `notes/Study-Library` (52) and `~/Documents/Papers` (524), then read selected methods sections in the most relevant papers. Front matter was extractable in 575 files. The Kalman and Bayesian Filters volume supplied no usable front-matter text in this pass. This is a relevance screen, with closer reading of the items below. The systems and training infrastructure papers are mostly reference material for this detector question.

1. **Searching for MobileNetV3, architecture section.** Squeeze-and-excitation (SE) pools a feature map over space, computes channel gains, and multiplies each spatial position by those gains. Inspecting the installed torchvision SSDLite architecture identified five such modules upstream of inputs 53/72 in the first regression feature level, at sliced-backbone paths `4.block.2`, `5.block.2`, `6.block.2`, `11.block.2`, and `12.block.2`. This is a concrete route by which a surround edit can alter the center's response. It can amplify or attenuate, and its global pooling differs from the explicit local normalization proxy in model C. [Local paper](<../notes/Study-Library/CV-Papers/4 MobileNetV3 - Hardswish, Your Backbone.pdf>)
2. **How to Use and Interpret Activation Patching, noising and denoising.** Reciprocal interchange tests answer different causal questions. For a fixed center and two surround conditions, capture SE gains before and after changing the surround. In the edited run, restore gains from the matched control. In the control run, transplant the edited gains. Compare input 53 and the center-by-surround contrast in both directions, with identity patches. Do this for each module and for the joint set. A downstream module should recompute from the patched inputs unless the intervention explicitly replaces its gains. [Local paper](<../notes/Study-Library/Research-Papers/5-Causal-Interventions-and-Patching/05 How to Use and Interpret Activation Patching.pdf>)
3. **GAN Dissection, contextual unit interventions.** The authors show that activating object-linked units has effects that vary by scene context. The detector adaptation is to map where a texture-induced activation patch changes the downstream output rather than label the channel from a gallery or rely on the mean. Reuse the current phase and context interventions and compare sign reversals at the fixed anchor. [Local paper](<../notes/Study-Library/Research-Papers/4-Vision-Units-and-Circuits/03 GAN Dissection.pdf>)
4. **Editing a Classifier by Rewriting Its Prediction Rules.** Useful for a later repair study because it targets a defined visual rule and asks where changes generalize. Our current selector and edit results motivate identifying a specific visual condition with reliable end-to-end benefit before editing the checkpoint again. [Local paper](<../notes/Study-Library/Research-Papers/1-Model-Editing/04 Editing a Classifier by Rewriting Its Prediction Rules.pdf>)
5. **Understanding AI from the Inside: The State of Mechanistic Interpretability for AI Safety.** The local survey's causal verification and evaluation sections are useful reference material for describing what a probe, replay, or intervention can establish. Our visual models test prediction, while a fixed-gain or transplanted-gain experiment would test causal mediation. [Author preprint](https://arxiv.org/abs/2611.08438)

Suggested SE endpoint if the pilot reveals a repeatable surround effect: compare the signed center-by-surround interaction in the intact model and with the SE gains held at the matched control for each image and site. A loss of the effect under clamping and a partial recovery by reciprocal transplant would support an SE route. Persistent suppression under the clamp motivates tracing the direct spatial path. Measure both heads as secondary outcomes, use image-level pairing, and disclose previously used images. Keep the current pilot unchanged and both reserved slices sealed.

## iWSP visual encoding and explanation rebuild

[Interpretable weight-space programming builds transparent transformers and brain encoding models](https://arxiv.org/pdf/2611.18114) (Mehta et al., 2026 preprint) is the source for the explicit-feature idea used in the input-53 visual pilot. Section 4.1 and Appendix A.2 describe a hand-programmed visual feature extractor and a ridge readout fitted by the evaluator, with held-out image/subject and cross-dataset checks. The reported model extends its oriented-energy and normalization front end with local shading geometry, contour curvature, and feature-map correlations. These are hypotheses for SSDLite if the existing pilot leaves structured residuals. Its brain-encoding results provide no direct evidence about SSDLite or input 53.

The especially relevant new test is the short-description rebuild audit in Figure 1 and Appendix A.2. A second implementation receives a short description and rebuilds the feature computation before it sees evaluation outcomes. For our detector language, compare the rebuilt and original explanations on the same intervention contrasts and disagreements, including failures. A reproducible description tests whether we communicated an operational mechanism. Agreement between two implementations alone does not establish that the trained detector uses that mechanism. Keep the current pilot frozen and use discovery residuals to choose any follow-up cue.
