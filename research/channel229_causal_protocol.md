# Channel 229: do inputs 53 and 72 add at the gate? A causal protocol

Written 2026-11-30, revised the same day after review. **Status: implemented in `research/channel229_hinge_fresh.py`; discovery smoke run; evaluation not run.** No new image has been read, and `[4000:5000]` stays sealed. Every number below comes from saved discovery records unless it is marked otherwise. The calculation is in the appendix. This work is independent of the shortlist-cancellation thread. It uses channel 229 alone and none of that thread's outputs.

**Freeze rule.** Once this protocol is approved, its SHA-256 and the script's SHA-256 go into the run manifest. The manifest is written before any single-swap measurement on `[3000:3200]`. A change to this file after that point voids the test for the changed item. The discovery smoke run reads only discovery images, so it may happen before the freeze.

## 0. Summary

The 229 explanation in this protocol is three steps: add the two upstream pushes at channel 229's pre-ReLU6 gate, apply ReLU6, then multiply by the fixed type-5 readout (+1.1646 for dw). The pushes add only approximately. Upstream Hardswish leaves a small pre-ReLU6 interaction, and the hypothesis allows for it. On discovery this rule predicts the joint 53+72 swap from the two single swaps with an error of 5.5% of the interaction. The obvious alternative, adding the two single-swap contributions after ReLU6, misses whenever the hinge is crossed. The single swaps have only ever been run on the 46 discovery images.

The proposed test uses `[3000:3200]`. Those images were previously exposed for joint swaps; the test adds new single-swap measurements. It runs 53-only, 72-only and the frozen controls on the 7,669 frozen pairs, then scores the parameter-free rule once against the saved joint outcome.

## 1. What has already been examined

### Scripts

`research/upstream_swap.py` rebuilds the path from the projection inputs to the head output explicitly. `x` is 112 × 20 × 20. Then `z = Wf·x + bf` (folded 1×1 projection and BN), Hardswish, the depthwise 3×3 with folded head BN, the gate `h[229]`, ReLU6, and the pointwise readout. The script replaces the 3×3 window of input channel 53, 72 or both (or controls 40, 74, 40+74) around the recipient cell with the donor cell's window, in the same image and with the same zero padding. It saves per-pair `d_gate`, `gate_crossed`, total `d_dw` and `d_dh`, and the channel-229 route `W_out[5·4+j, 229] · Δpost229`, at the type-5 anchor of the recipient cell only. `research/upstream_swap_contributors.py` decomposes the **joint swap only** over all 672 regression channels. Its saved rows keep 229, the remainder and the total, not per-channel values.

### Ledger of quantities × directions × images

| Run (file) | Images | Configs | Directions | Quantities saved | Not saved |
|---|---|---|---|---|---|
| `upstream_swap_smoke.json` | 1 discovery image, 21 pairs | 6 | both | as pilot | — |
| `upstream_swap_pilot.json` | 46 discovery images (`[2900:3000]` discovery half), 1,762 pairs | 53, 72, 53+72, 40, 74, 40+74 | into_inactive, into_active | Δgate(229), crossed, type-5 Δdw/Δdh total, 229 route | baseline gate g0 (recoverable from `boundary_preference_pilot.json` `pre`), other channels for singles, dx/dy, other anchor types, decoded boxes |
| `upstream_swap_contributors_pilot.json` | same 46 | 53+72 only | both | 229, remainder, total; top opposing channels in summary | per-channel per-pair values |
| `shortlist_validation_residual_fit_v1.json`, `cancellation_discovery_rows_v1.json` | same 46 | 53+72 only | both | measured, 229-alone, 229+173+43 (separately in the cancellation rows) | singles |
| `shortlist_validation_validation.json` | 46 validation images (`[2900:3000]` other half), 1,883 pairs | 53+72 only | both | measured, 229-alone, shortlist | gate, singles |
| `shortlist_fresh_v1.json` | `[3000:3200]`, 193 of 200 images, 7,669 pairs | 53+72 only | both | gate_base, gate_swap, contrib 229/173/43, measured dw/dh | **singles, controls** |
| `cancellation_frozen_v1.json` | the same fresh rows, records only | 53+72 only | into_active:dw | reversal catch rates | — |

A scan of every JSON in `research/audit`, `research/results` and `detector/results` for the 200 fresh image IDs found them only in the three `shortlist_fresh_v1` files. The cancellation test reads those rows by path. **On `[3000:3200]`, no single-input swap and no control swap has ever been computed.** This proposal read only the field layout of the fresh rows. It computed no statistic on them.

### The interaction on discovery is already answerable from saved rows

Define the interaction for any quantity Y as **I = Y(53+72) − Y(53 only) − Y(72 only)**, per pair, at the same recipient and donor. No saved summary reports it, but the pilot rows contain all three terms. Image-weighted means over the 46 discovery images, with 95% image bootstrap intervals (5,000 resamples, seed 20261130):

| Y | into_inactive I | joint Y | into_active I | joint Y |
|---|---|---|---|---|
| pre-ReLU6 gate of 229 | +0.0044 [+0.0033, +0.0057] | +0.255 | +0.0039 [+0.0029, +0.0051] | −0.374 |
| 229 route, type-5 dw | +0.0183 [+0.0113, +0.0262] | +0.081 | +0.0416 [+0.0320, +0.0519] | −0.301 |
| remainder (other 671 channels), dw | −0.0115 [−0.0278, +0.0049] | −0.934 | −0.0069 [−0.0290, +0.0128] | +1.513 |
| total measured dw, mean signed I | +0.0068 [−0.0113, +0.0268] | −0.852 | +0.0347 [+0.0110, +0.0594] | +1.212 |
| total measured dw, mean \|I\| | 0.124 [0.110, 0.140] | mean \|joint\| 1.381 | 0.113 [0.095, 0.133] | mean \|joint\| 1.363 |
| total measured dh, mean signed I | +0.0138 [−0.0146, +0.0446] | −1.038 | +0.0314 [−0.0105, +0.0732] | +1.501 |
| total measured dh, mean \|I\| | 0.176 [0.155, 0.199] | mean \|joint\| 1.686 | 0.158 [0.130, 0.193] | mean \|joint\| 1.711 |

The gate is nearly additive. Its mean interaction is 1–2% of the joint change, and its mean |I| is 0.006. The 229 route is not additive: its interaction is 23% of the joint route into inactive recipients and 14% into active ones.

Total width needs both columns. The mean signed interaction is small (0.8–2.9% of the mean joint change). The mean absolute interaction is 0.11–0.18 encoded units, 8–10% of the mean absolute joint change. So total width is not additive pair by pair. Its interactions mostly cancel across pairs, and the remainder's interaction partly offsets 229's.

A discovery-only additivity analysis would therefore add nothing new. New evidence needs images where the singles have not been run.

## 2. What transfers from the literature

**Geiger, Lu, Icard & Potts, *Causal Abstractions of Neural Networks* (NeurIPS 2021, arXiv 2106.02997).**
- §3 defines an interchange intervention on a toy model. The base input is run with one high-level variable set to the value it takes on a source input, and the network is compared with the causal model under the same swap (Eqs. 1–3).
- §5.1 requires the network to match the causal model on every base and source pair at a fixed alignment (Eq. 6). It calls an intervention *impactful* when the causal model predicts an output change (Eq. 7). Under "Quantifying Partial Success" it reports the largest subset of examples on which the abstraction holds. Under "Alignment Search" it searches only a restricted set of candidate locations, because a full search is intractable.
- Limitations from the same sections: each intervention sets one variable at one location. The results hold only on the subset where the abstraction succeeds. Only one synthetic task (MQNLI) and two models were studied. The paper has no limitations section, and it does not define joint interventions on several variables.

What transfers to SSDLite:
- Base = recipient cell. Source = donor cell in the same image. Low-level location = the 3×3 window of projection inputs 53 and/or 72.
- The high-level variables are *push53*, *push72*, the gate, and 229's width contribution. The test asks *where* the pushes combine. There are two candidate alignments: summed at the pre-ReLU6 gate (the hinge rule), or summed after ReLU6 (the route-additive rule).
- Scoring on "impactful" interventions maps to scoring informative pairs, where the two alignments disagree. Elsewhere both are trivially right and would dilute the endpoint.
- The joint swap is our extension, not the paper's procedure.
- A failed alignment would rule out only that alignment, not 229's role.

**Zhang & Nanda, *Towards Best Practices of Activation Patching in Language Models* (ICLR 2024, arXiv 2309.16042).**
- §4.2: probability is bounded below, so it misses a negative name-mover head that logit difference finds. §6 recommends against probability.
- §5: patching a window of layers jointly gave peaks 1.40–1.75× the summed single-layer peaks. §6 says to read joint results as joint effects and to try single components first.
- §2.1, §3.2 and §6 prefer in-distribution symmetric token replacement over Gaussian noise, because the noise creates out-of-distribution states.
- Limitations (§8): decoder-only language models, only clean-into-corrupted patching, and only tentative evidence for the out-of-distribution concern. The paper gives no guidance on the two patching directions.

What transfers to SSDLite:
1. **ReLU6 is a bounded metric for 229's route.** Into an active recipient, the route cannot fall below −1.1646 × post0. Once the joint swap closes the gate, any error in the gate change is invisible. On discovery the hinge rule's error on informative pairs is 0.0004 into active cells and 0.0071 into inactive cells. **Decision: the primary endpoint uses into_inactive:dw.** The earlier fresh test used into_active:dw. The unbounded gate is reported as a secondary.
2. Every out-of-sample 229 claim so far was calibrated on the joint swap. Singles come first.
3. Keep real donor windows and add no noise or scaling. One caveat remains: a single swap makes a mixed window, with 53 from the donor and 72 from the recipient, which may be less natural than either original window.

**Cammarata et al., *Curve Detectors* (Distill 2020).**
- "Dataset Analysis" studies ReLU units through their pre-activation distribution, because it "shows us how close the neuron is to firing."
- "Visualizing Attribution" notes that attribution w·x is agreed upon for linear functions and contested once nonlinearities enter.
- "Synthetic Curves" varies one stimulus property at a time and finds "wisps", where tiny changes swing the activation by several standard deviations.
- The conclusion asks for several independent lines of evidence. The work covers one classification network (InceptionV1), and the hand-labeled analysis could not support a precision–recall curve.

What transfers to SSDLite:
- The baseline gate g0, its distance to the hinge, is the covariate that decides whether an interaction appears. The hinge rule and the teaching example are written in terms of g0.
- Up to the folded projection the path is linear, so the 53 and 72 contributions to z add exactly. Any non-additivity must arise at Hardswish or ReLU6.
- The wisps finding predicts that hinge-rule sign failures concentrate where g0 + a + b is near zero, so failures are reported by distance to the hinge.
- The synthetic-stimulus method belongs to the separate visual-cue test of inputs 53 and 72 (step 3 of the reading map), not this one.

**Sources searched and not added.** The local library (`~/Documents/Papers`) holds *Toy Models of Superposition*, the sparse-autoencoder paper, a 2026 interpretability review and a Loom-attention preprint. The repo notes add selective classification, which belongs to the cancellation thread, plus Tracr, SSD and TIDE. None of them changes a design choice here.

## 3. Worked example: a positive 229 contribution inside a negative total

Discovery image 311950, into_inactive. The recipient is cell (15, 1), in far background (d = −105 px), with baseline gate g0 = −0.7507. The donor is cell (11, 0), with gate +0.674. Readout W_out[22, 229] = +1.1646 for type-5 dw.

| swap | Δgate | gate after | 229 route = 1.1646·[ReLU6(after) − ReLU6(g0)] | measured total Δdw |
|---|---|---|---|---|
| 53 only | +0.5307 | −0.2200 | 0 | −1.6612 |
| 72 only | +0.6248 | −0.1259 | 0 | −1.6906 |
| 53 + 72 | +1.1809 | +0.4302 | 1.1646 × 0.4302 = **+0.5010** | **−3.1024** |

The joint total splits as follows. 229 contributes +0.501. Channels 173 and 43 together contribute −1.795 (from the aligned rows in `shortlist_validation_residual_fit_v1.json`, where the measured value matches to 1e−4). The other 669 channels contribute −1.808. The sum is −3.102.

Two facts explain the coexistence. First, the swap does not act on 229 alone. Inputs 53 and 72 feed all 672 projected channels through the columns Wf[:, 53] and Wf[:, 72], and each channel has its own type-5 width readout. The 229 route answers "what would width do if only 229's post-ReLU6 value had changed?" The total answers "what does width do when every channel changes?" These are different quantities, and they can have opposite signs. The same pattern holds on average over all discovery pairs: 229 +0.081, remainder −0.934, total −0.852.

Second, this pair shows the interaction. Neither single swap opens the gate, so each contributes exactly 0 through 229. Together they open it, so I_229 = +0.501 − 0 − 0 = +0.501. The total interaction is −3.1024 + 1.6612 + 1.6906 = +0.249, which means the remainder's interaction is −0.252.

## 4. Where the architecture can produce a nonzero interaction

Follow one recipient cell through the path, stage by stage:

1. **Input swap.** Replacing channel 53's window and channel 72's window changes disjoint coordinates, so Δx(joint) = Δx(53) + Δx(72) exactly. No interaction.
2. **Folded 1×1 projection + BN.** This stage is linear. For every channel c and window cell u, Δz_c(u) = Wf[c, 53]·Δx53(u) + Wf[c, 72]·Δx72(u). No interaction.
3. **Backbone Hardswish, applied to each of the 672 channels at each of the 9 window cells.** This is **source 1**. The interaction term is the second difference Hsw(z+a+b) − Hsw(z+a) − Hsw(z+b) + Hsw(z). On (−3, 3) it equals a·b/3, because the curvature is 1/3. There are concave kinks at ±3, where the slope drops from 0 to −0.5 and from 1.5 to 1.
4. **Depthwise 3×3 + head BN.** This stage is linear and **per channel**. Head gate c depends only on backbone channel c, so gate 229 sees only feat0[229]. Its whole interaction is I_gate = s_229 · Σ_u k_229(u) · [Hardswish second difference at u], with a_u = Wf[229, 53]·Δx53(u) and b_u = Wf[229, 72]·Δx72(u).
5. **Head ReLU6, applied to each of the 672 channels at the recipient cell.** This is **source 2**. The hinge at 0 is convex, so the second difference is ≥ 0 when the two pushes share a sign and ≤ 0 when they oppose. The cap at 6 is concave, but it is never reached: the largest discovery gate after any swap is 3.19.
6. **Pointwise readout.** This stage is linear. I_total = Σ_c W_out[22, c] · I_post,c. It adds no interaction, but it sums 672 per-channel interactions whose readouts have mixed signs, so they can cancel. There is no cross-channel term anywhere before this sum.

For channel 229, I_229 = 1.1646 · [R(g0+a+b+ε) − R(g0+a) − R(g0+b) + R(g0)], where R = ReLU6, a and b are the single-swap gate changes, and ε = I_gate. Setting ε = 0 gives the hinge rule. The rule fails only through ε, which is Hardswish curvature in feat0[229].

## 5. Hypothesis

**H: Pre-ReLU6 gate changes approximately add, and applying ReLU6 after combining them predicts most of channel 229's interaction.**

"Approximately" allows a small pre-ReLU6 residual ε = Δg(53+72) − Δg(53) − Δg(72). Hardswish curvature in feat0[229] produces it (§4). On discovery it is +0.0044 [+0.0033, +0.0057] over all into_inactive pairs and +0.0040 [+0.0023, +0.0057] over the informative ones. H does not claim ε = 0. It claims ε is small enough that the combined-then-ReLU6 rule still predicts most of the interaction.

- **Donor:** the matched far-background cell of the opposite gate state, in the same image. The primary direction is *into_inactive*: an **active donor and an inactive recipient**.
- **Recipient:** the other cell of the frozen pair.
- **Intervention site:** the 3×3 window of backbone projection inputs (output of `features[0][:-1]`, 112 × 20 × 20, zero-padded) around the recipient. Three versions: channel 53 only, channel 72 only, or both, replaced by the donor's window. Every other input keeps the recipient's values.
- **Fixed anchor:** source 0 (20 × 20 grid), the recipient cell, anchor type 5 (about 37 × 111 px), index (r·20 + c)·6 + 5.
- **Output:** channel 229's contribution to the encoded dw offset, 1.1646 · [ReLU6(g′) − ReLU6(g0)]. The measured full-head Δdw is a secondary.
- **Prediction:** the combined-then-ReLU6 rule H(p) = 1.1646 · [ReLU6(g0 + Δg53 + Δg72) − ReLU6(g0)] predicts the joint route. The competitor is the route-additive rule A(p) = route53 + route72. On informative pairs, A's error is exactly the interaction: |route_J − A| = |I_229|. So the error ratio Q = MAE_H / MAE_A is the share of 229's mean absolute interaction that H fails to predict. **"Most" means Q ≤ 0.15**, so H predicts at least 85% of it. The discovery value is Q = 0.055 [0.047, 0.065].
- **Verdict on the primary.** D = MAE_combined_then_ReLU6 − MAE_plain_addition, computed on informative pairs as image-weighted MAEs. Its 95% image-bootstrap interval decides the verdict:
  - **Inconclusive:** the interval straddles or touches zero (lower ≤ 0 ≤ upper). The advantage is not established in either direction.
  - **Plain addition performed better:** the whole interval is above zero (lower > 0). This counts against H.
  - **Combined-then-ReLU6 performed better:** the whole interval is below zero (upper < 0). Then judge the bar on the point estimate of Q, reporting its interval alongside:
    - **Meets the proposed bar:** Q ≤ 0.15. The rule predicts most of 229's interaction, as H claims.
    - **Below the proposed bar:** Q > 0.15. The rule helps, but by less than H claims. This counts against H.
- **Gate tolerance, reported separately.** This is a second check with its own pass or fail. It does not change the verdict above. The approximation passes if, in both directions, the image-weighted mean pre-ReLU6 interaction ε over all pairs satisfies |mean ε| ≤ 0.02 and |mean ε| ≤ 0.10 × |mean joint gate change|. Discovery: into_inactive 0.0044 against +0.255 (1.7%), and into_active 0.0039 against −0.374 (1.0%), so it passes. If the primary meets the bar but the tolerance fails, report both outcomes. The interaction is then predicted, but the gate changes are less additive than "approximately" allows.

**What this test can add, and what it cannot.** On discovery the outcome is nearly fixed by the architecture once ε is small. The empirical content is whether ε stays small on 193 new images, under interventions never run there. Expect H to pass. Its value is that it makes the 229 explanation tested out of sample on interventions other than the one it was built on. The part with real uncertainty is the total-width interaction (secondary S3), which has 1,344 nonlinear sites and, on discovery, cancels across pairs rather than being small. H says nothing about the remainder, which is where 229's sign and the total's sign separate. It also does not test anchor types other than 5: under the fixed readout they would follow trivially.

## 6. Minimal evaluation plan

**Primary endpoint (one).** Condition into_inactive:dw: active donor, inactive recipient, type-5 width offset.

- **Selection, without the outcome.** A pair is *informative* when the baseline gate and the two single-swap gate changes alone predict a nonzero interaction: |1.1646·[R(g0+a+b) − R(g0+a) − R(g0+b) + R(g0)]| > 1e−6, with a = Δg53 and b = Δg72. These are the pairs where H and A disagree; Geiger's "impactful" interventions, §2. The selection never reads the joint gate, the joint route or any total-width value. On discovery, 478 of 1,762 pairs qualify, in all 46 images.
- **Scoring, against the joint outcome.** For each informative pair, compute e_H = |route_J − H| and e_A = |route_J − A|, where route_J is the measured joint 229 route.
- **Per image** i with at least one informative pair, take the mean over its informative pairs of e_H − e_A. Call it Δ_i.
- **Statistic:** D = MAE_combined_then_ReLU6 − MAE_plain_addition = (image-weighted MAE_H) − (image-weighted MAE_A) = mean of Δ_i over images. Q = (image-weighted MAE_H) / (image-weighted MAE_A). Both come from the same resamples.
- **Reported with the primary:**
  - MAE_H and MAE_A, each with an interval;
  - the number of informative pairs and of contributing images, and the number of images with no informative pair;
  - the direct pre-ReLU6 interaction ε, as the mean signed value and mean |ε|, over informative pairs and over all pairs.
- **Discovery values:**
  - MAE_H = 0.0071 [0.0055, 0.0090];
  - MAE_A = mean |I_229| = 0.1295 [0.1116, 0.1486];
  - D = −0.122 [−0.140, −0.106];
  - Q = 0.055 [0.047, 0.065];
  - 478 pairs in 46 images;
  - ε = +0.0040 [+0.0023, +0.0057] on informative pairs and +0.0044 [+0.0033, +0.0057] on all pairs (mean |ε| 0.0064 [0.0053, 0.0076]).
- **Decision:** the verdict and the separate gate tolerance check in §5. The bar stays at Q ≤ 0.15. On discovery the result would read "combined-then-ReLU6 performed better; meets the proposed bar; gate tolerance passed."

**Controls.**
- **Identity:** donor = recipient for each of the six configurations. The maximum change of the whole 24 × 20 × 20 head output must be 0.
- **Matched inputs 40 and 74 (and 40+74):** these were frozen on discovery in `upstream_swap.py` by matching projection weight and window difference. Their |Wf[229, ·]| is smaller: 0.033 versus 0.059, and 0.032 versus 0.052. H is a statement about the architecture, so it predicts the same Q ≤ 0.15 for the controls, with fewer informative pairs (on discovery, 245 versus 478 into inactive). If the rule held for 53/72 and failed for 40/74, that would count against H's generality.
- **Competitor:** the route-additive rule A, the alternative alignment.

**Evaluation split.** COCO val2017 `[3000:3200]`, **previously exposed for joint swaps, with new single-swap measurements.** The test reuses the 7,669 frozen pairs in `shortlist_fresh_v1.json` (pairing rule recorded in `shortlist_fresh_manifest_v1.json`). This is not a fresh-image test.
- **Previously exposed:** the joint 53+72 swap. It was scored twice: MAE and sign agreement in `shortlist_fresh_v1`, and reversals in `cancellation_frozen_v1`, records only.
- **New measurements:** the 53-only, 72-only, 40, 74 and 40+74 swaps. None has been computed on these images. The protocol is frozen (see the freeze rule at the top) before any of them is measured.
- **`[4000:5000]` stays sealed.** The run neither reads it nor computes its IDs.
- **Why exposure of the joint cannot leak into the prediction:** H has no free parameters (fixed readout, fixed ReLU6). The remaining choices are the direction, offset, informative threshold and decision bounds, and they are frozen here from discovery.
- **Weakness:** the person proposing the test knows the aggregate fresh joint results.
- **Alternatives rejected:**
  - The 46-image validation half: same exposure, a quarter of the pairs.
  - The train2017 subset: never swapped, but these are the detector's training images, dissection used them, and new cell records and pairing would be needed. That changes two things at once.
  - `[4000:5000]`: sealed.

**Image-level uncertainty.** Average within image first, so that each image counts once. Use the percentile bootstrap over images with replacement: 5,000 resamples, `np.random.default_rng(20261130)`, 2.5 and 97.5 percentiles for D and Q from the same index draws. Report the number of contributing images, the number of informative pairs, and the number of images excluded for having no informative pair.

**Secondary (descriptive, no decision unless stated in §5):**
- **S1:** the pre-ReLU6 interaction ε (= I_gate) for the into_active direction (into_inactive is reported with the primary): mean signed, mean |ε|, interval, and the fraction of pairs with |ε| > 0.05 (0.6% on discovery). This tests the "approximately" bound in §5 in both directions.
- **S2:** the sign rule on informative pairs with |predicted I| ≥ 0.05 (the project's zero rule): the fraction where sign(I_229) matches. On discovery all 3 failures among 478 informative pairs had one push ≤ 0.01 and a predicted |I| ≤ 0.011. Report failures binned by |g0 + a + b|.
- **S3:** total-width interaction I_total for dw and dh in both directions. Report the **mean signed I_total and the mean |I_total|**, each image-weighted with an interval, next to the mean signed and mean absolute joint change. A small signed mean with a large absolute mean means effects that cancel across pairs, not small effects. On discovery, into_inactive:dw is +0.007 signed against 0.124 absolute (joint −0.852 signed, 1.381 absolute). Also split I_total exactly into Σ_c W_out[22, c] · (per-channel hinge term using single-swap gate changes) plus the pre-ReLU6 residual term. That measures how much of the detector-level interaction is ReLU6 and how much is Hardswish. No decision rides on S3.
- **S4:** the primary statistic for into_active:dw, both dh conditions, and the 40/74 controls.

**Checks before scoring.** Stop if any check exceeds 1e−4:
- the explicit path versus the real head, and the features.0 reconstruction;
- the replayed joint swap versus the saved fresh `gate_base`, `gate_swap`, `contrib_229` and `measured`;
- identity swaps.

Before the fresh run, a discovery smoke run must reproduce all six configurations of `upstream_swap_pilot.json` to 1e−4.

**Answered from saved records versus needing a new run.**

| Item | Source |
|---|---|
| Every discovery number in this document (interactions, D, Q, sign rule, worked example) | saved: `upstream_swap_pilot.json` + `boundary_preference_pilot.json` (g0), `shortlist_validation_residual_fit_v1.json` for 173/43 in the example |
| Fresh joint term (gate, 229 route, measured) | saved: `shortlist_fresh_v1.json`, used only as the joint term and as a replay check |
| Fresh 53-only, 72-only, 40, 74, 40+74, identity per configuration | **new run** |
| S3 per-channel hinge split on fresh | **new run** (per-pair aggregates computed in-process; per-channel values not saved) |

The script is `research/channel229_hinge_fresh.py`. It reuses `Circuit`, `swap_window` and the image path of `shortlist_fresh_test.py`. It takes the evaluation IDs and the 7,669 pairs from the saved `shortlist_fresh_v1` files and never computes the val2017 shuffle, so `[4000:5000]` IDs are never materialized. It is a CPU job. Each tag is written once. Order: (1) discovery smoke, which reads only discovery images; (2) write the manifest, which hashes this protocol, the script, the saved joint rows and the passing smoke, and reads no image; (3) evaluation, which stops if any hash changed and replays the saved joint outputs before scoring the single swaps.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/channel229_hinge_fresh.py --discovery-smoke --tag discovery_smoke 2>&1 | tee research/audit/channel229_hinge_discovery_smoke_log.txt
.venv/bin/python research/channel229_hinge_fresh.py --write-manifest --smoke research/audit/channel229_hinge_discovery_smoke.json --tag v1
systemd-inhibit --what=sleep:idle:handle-lid-switch --why="channel229 hinge eval" .venv/bin/python research/channel229_hinge_fresh.py --manifest research/audit/channel229_hinge_manifest_v1.json --tag v1 2>&1 | tee research/audit/channel229_hinge_v1_log.txt
```

## 7. Teaching section

**Calculate by hand.** Discovery image 55072, into_inactive, recipient (3, 5), donor (2, 7). The baseline gate is g0 = −0.3960. The single swaps change the gate by Δg53 = +0.3402 and Δg72 = +0.3588. The readout is 1.1646.

1. What does each single swap contribute through 229?
2. What does the route-additive rule predict for the joint swap? What does the hinge rule predict?
3. What interaction does the hinge rule predict?

Answer:
1. The gate after 53 alone is −0.0558, and after 72 alone it is −0.0372. Both are still closed, so each route is 0.
2. The additive rule predicts 0 + 0 = 0. The hinge rule takes −0.3960 + 0.3402 + 0.3588 = +0.3030, so it predicts 1.1646 × 0.3030 = **+0.353**.
3. The predicted interaction is +0.353.

Saved result: the joint gate change was +0.7065, not 0.6990, so ε = +0.0075. The joint route was +0.3616. The hinge rule missed by 0.0087 = 1.1646 × 0.0075, which is the Hardswish part. The additive rule missed by 0.362. Meanwhile total width fell (−1.496, −1.978, joint −3.290). The detector-level interaction was +0.185.

A second case to check yourself, into an active cell: image 3255, recipient (1, 13). The baseline gate is g0 = +0.4294, and the pushes are −0.3526 and −0.3604. The singles give routes −0.411 and −0.420. The additive rule predicts −0.830. The hinge floors the joint at −1.1646 × 0.4294 = −0.500. The interaction is again positive, +0.330, even though both pushes are negative. Convexity makes same-sign pushes interact positively in either direction.

**How to read the fresh result.**
- **Positive** (D's interval entirely below 0 and Q ≤ 0.15, "meets the proposed bar"): the three-step rule (add the pushes at the gate, apply the hinge, multiply by 1.165) predicts 229's contribution under interventions it was not built on. Read the gate tolerance check next. If it also passed, the "approximately additive" part holds too. The rule says nothing yet about total width. For that, read S3 and the remainder work.
- **Below the bar** (D's interval entirely below 0 but Q > 0.15): combining before ReLU6 helps, but the pre-ReLU6 residual is too large for the rule to count as predicting most of the interaction. The gate tolerance check will usually have failed as well. Inspect ε against where z229 sits relative to Hardswish's curved range and its ±3 kinks. A Hardswish term would then have to be added to the explanation.
- **Inconclusive** (D's interval straddles or touches 0): either few pairs cross the hinge, so check the informative count, or the residual is as large as the interaction itself. Check the replay and identity results first.
- **Opposite** (D's interval entirely above 0, "plain addition performed better"): this contradicts ReLU6 given the exact reconstruction, so treat it as a pipeline error until proven otherwise. Candidates: misaligned g0, in-place ReLU6 overwriting the pre-activation, pair or direction mix-ups, or a sign error in the readout. If every check passes, the 229 route is not ReLU6 of the gate, which would overturn the 7.5e−7 readout identity.

## 8. Decisions recorded at review (2026-11-30)

1. The primary is into_inactive:dw: active donor, inactive recipient.
2. H is stated as approximate additivity of pre-ReLU6 gate changes, with ReLU6 applied after combining predicting most of 229's interaction. The Hardswish residual is allowed and reported.
3. The bar is Q ≤ 0.15.
4. Informative pairs are selected from the baseline and single-swap predictions only, then scored against the joint outcome.
5. Total width is reported as both mean signed and mean absolute interaction, and stays secondary.
6. `[3000:3200]` is described as previously exposed for joint swaps, with new single-swap measurements. The protocol is frozen before those measurements. `[4000:5000]` stays sealed.
7. The verdict uses D = MAE_combined_then_ReLU6 − MAE_plain_addition. An interval touching or straddling zero is inconclusive. An interval entirely above zero means plain addition performed better. An interval entirely below zero is judged against Q ≤ 0.15. The gate tolerance is reported as a separate pass or fail.

## Appendix: records-only discovery calculation

Run with `.venv/bin/python -I` from the repository root. It reads only discovery files.

```python
import json, numpy as np
from collections import defaultdict
d = json.load(open('research/audit/upstream_swap_pilot.json'))
pre = {(r['image_id'], tuple(r['cell'])): r['pre']
       for r in json.load(open('research/audit/boundary_preference_pilot.json'))['records']}
w, R = 1.16460224, lambda x: float(np.clip(x, 0, 6))   # W_out[22, 229]; equals route / Δpost in the rows
by = defaultdict(dict)
for r in d['rows']:
    by[(r['image_id'], r['direction'], tuple(r['recipient']), tuple(r['donor']))][r['config']] = r
eh, ea = defaultdict(list), defaultdict(list)
for k, c in by.items():
    if k[1] != 'into_inactive': continue
    g0, a, b = pre[(k[0], k[2])], c['53']['d_gate'], c['72']['d_gate']
    if abs(w * (R(g0+a+b) - R(g0+a) - R(g0+b) + R(g0))) <= 1e-6: continue   # informative only
    m = c['53+72']['d_dw_channel229']
    eh[k[0]].append(abs(m - w * (R(g0+a+b) - R(g0))))
    ea[k[0]].append(abs(m - c['53']['d_dw_channel229'] - c['72']['d_dw_channel229']))
ids = sorted(eh); H = np.array([np.mean(eh[i]) for i in ids]); A = np.array([np.mean(ea[i]) for i in ids])
idx = np.random.default_rng(20261130).integers(0, len(ids), (5000, len(ids)))
D = (H - A)[idx].mean(1); Q = H[idx].mean(1) / A[idx].mean(1)
print((H - A).mean(), np.percentile(D, [2.5, 97.5]), H.mean() / A.mean(), np.percentile(Q, [2.5, 97.5]))
# expected: -0.1223 [-0.140, -0.106]  0.0552 [0.047, 0.065]
```
