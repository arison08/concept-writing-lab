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
