# Research track: how does the detector represent the world?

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
