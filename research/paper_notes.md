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
