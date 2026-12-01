# Input 53's centre-by-surround response: SE clamp, channel 229 route, and head readouts

Shared run `research/audit/shared_exec_runs/surround_first_study__bench__bench_v2/shared_r1`, plan `surround_first_study` v1 (manifest c3b892a4110e). Images [2431, 3255], cells [[8, 8], [11, 11]]. Primary surround setting: angle 0 (cross-oriented), contrast 0.24, chosen in research/se_gain_protocols/surround_se_gains.toml [decision].

Exposure: 46 boundary-pilot discovery images; used for gate and cue discovery, measured with these surround stimuli by the visual pilot and the SE-gain smoke and v1 run; not fresh. [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never formed and no shortlist_fresh record is read.

**Descriptive.** 2 images × 2 cells = 4 units at the primary setting. No intervals and no verdict; these numbers show what the pilot will measure.

All three questions use the same stored forwards. The intact control, centre, surround and centre+surround forwards are shared by the visual, SE-gain and stage experiments; each experiment scored its own contrast from them offline.

Notation: I = R(CS) − R(S) − R(C) + R(ctrl), the centre-by-surround interaction of readout R. Negative I at input 53 is suppression: the surround lowers input 53 more when the centre is present. Ratios to I are shown only when |I| is at least 10% of |CS − C| + |S − ctrl|; otherwise they divide by a small difference of large main effects and are marked 'I small'.

## 1. How much suppression survives the SE clamp at input 53?

Readout `x53` (3×3 mean). Comparison: intact arms versus the same four stimuli with the listed SE blocks given the control's gains (downstream blocks recompute). Swaps transplant only gains (G_f: surround's gains into the no-surround images; G_r: what the surround images lose when given no-surround gains).

Intact I = -1.4298.

| SE set | I under clamp | retained = clamp / intact | G_f | G_f / I | G_r | G_r / I |
|---|---:|---:|---:|---:|---:|---:|
| se4 | -1.4469 | +1.01 | -0.0459 | +0.03 | +0.0110 | -0.01 |
| se5 | -1.4566 | +1.02 | -0.0153 | +0.01 | +0.0313 | -0.02 |
| se6 | -1.3961 | +0.98 | -0.0416 | +0.03 | -0.0249 | +0.02 |
| se11 | -1.3642 | +0.95 | -0.1575 | +0.11 | -0.0245 | +0.02 |
| se12 | -1.4130 | +0.99 | -0.0409 | +0.03 | +0.0098 | -0.01 |
| all5 | -1.3553 | +0.95 | -0.1328 | +0.09 | -0.0355 | +0.02 |

All surround settings, joint clamp (`all5`), readout `x53`:

| angle | contrast | intact I | I under all5 clamp | retained |
|---:|---:|---:|---:|---:|
| 0 | 0.06 | -0.8791 | -0.8143 | +0.93 |
| 0 | 0.12 | -1.2542 | -1.1721 | +0.93 |
| 0 | 0.24 | -1.4298 | -1.3553 | +0.95 |
| 90 | 0.06 | -1.0141 | -0.9719 | +0.96 |
| 90 | 0.12 | -1.0426 | -1.1176 | +1.07 |
| 90 | 0.24 | -0.9844 | -1.1249 | +1.14 |

**Claim 1** (readout x53; intact vs all5-clamped arms, primary setting): the joint clamp leaves +0.95 of the intact interaction (-1.3553 vs -1.4298); the gain-only transplants recreate +0.09 (forward) and +0.02 (reverse).

## 2. How much of that response reaches width through channel 229?

Readouts: channel 229's gate before and after ReLU6 (`g229_pre`, `g229_post`), its term in type-5 width (`route229_dw` = post-ReLU6 × fixed readout weight), and the full raw type-5 width (`L0t5:dw`). Comparisons: full pixel edits (intact arms) versus patch routes, where only the listed projection inputs' 3×3 window is copied from each edit into the control (visual arms); and intact versus all5 clamp (SE arms).

| readout | full edit I | p53 only | p72 only | p53+72 | other 110 (comp) | all 112 (window) | all5 clamp I | retained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `x53` | -1.4298 | -1.4298 | +0.0000 | -1.4298 | +0.0000 | -1.4298 | -1.3553 | +0.95 |
| `g229_pre` | -0.7919 | -0.5008 | +0.6235 | +0.1309 | -0.8694 | -0.7919 | -0.4752 | +0.60 |
| `g229_post` | -0.1769 | +0.0000 | +0.0000 | +0.0000 | -0.0620 | -0.1769 | -0.1839 | +1.04 |
| `route229_dw` | -0.2060 | +0.0000 | +0.0000 | +0.0000 | -0.0722 | -0.2060 | -0.2141 | +1.04 |
| `L0t5:dw` | +0.0321 | +2.2694 | -1.2019 | +0.1416 | +0.0689 | +0.0321 | +0.1400 | – (I small) |

Channel 229's gate at the primary setting, per condition over units: ctrl open in 0/4 (mean pre-activation -0.827), C open in 2/4 (mean pre-activation -0.002), S open in 0/4 (mean pre-activation -3.608), CS open in 0/4 (mean pre-activation -3.575).

- **Claim 2a** (readouts g229_post, route229_dw, L0t5:dw; full-edit arms): channel 229 adds to width only where its gate opens, here in C. Its width-term interaction is -0.2060, so the surround removes that opening. The full raw width interaction is +0.0321; 229's part of it is not meaningful: the width interaction is small relative to its main effects (CS − C +1.7909, S − ctrl +1.7588).
- **Claim 2b** (readouts g229_pre, route229_dw; p53 patch arms vs full-edit arms): input 53's window alone moves 229's pre-activation interaction by -0.5008 (full edit -0.7919) but gives +0.0000 through 229's width term, because it does not open the gate in any condition. The other 110 inputs give -0.0722; the remainder needs both together (all 112: -0.2060). The p53 route reproduces the x53 interaction exactly by construction (-1.4298 vs -1.4298).
- **Claim 2c** (readout route229_dw; intact vs all5 clamp arms): 229's width-term interaction under the clamp is -0.2141 versus -0.2060 intact.

## 3. Do the full regression and classification readouts follow the same pattern?

Readouts: the four raw type-5 offsets and the person − background margin at the same level-0 anchor. Comparisons as in question 1 (SE arms) and question 2 (patch routes).

| readout | intact I | all5 clamp I | retained | G_f / I | G_r / I | p53 route | comp route | p53+72 + comp − window | window − full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `x53` | -1.4298 | -1.3553 | +0.95 | +0.09 | +0.02 | -1.4298 | +0.0000 | +0.0000 | +0.000000 |
| `L0t5:dx` | -0.0238 | -0.0508 | – (I small) | – (I small) | – (I small) | -0.0327 | +0.1790 | +0.1225 | +0.000000 |
| `L0t5:dy` | -0.6556 | -1.0119 | +1.54 | +0.20 | -0.50 | -0.0891 | -0.9742 | -0.2034 | +0.000000 |
| `L0t5:dw` | +0.0321 | +0.1400 | – (I small) | – (I small) | – (I small) | +2.2694 | +0.0689 | +0.1784 | +0.000000 |
| `L0t5:dh` | +1.0777 | +1.1931 | +1.11 | +0.51 | +0.04 | +2.9406 | +1.1488 | -0.3480 | +0.000000 |
| `L0t5:person_margin` | +3.4307 | +3.4284 | +1.00 | +0.30 | +0.03 | -0.7961 | +5.0635 | +0.3414 | +0.000000 |

The window route copies all 112 projection inputs in the cell's 3×3 window; level-0 outputs at the cell read only that window, so `window − full` must be zero for these readouts (a consistency check). `p53+72 + comp − window` measures non-additivity of the routes: when it is large, single-route effects (such as the p53 column) are not shares of the full effect.

- **Claim 3 (L0t5:dx)** (intact vs all5 clamp arms; full vs p53/comp routes): I -0.0238 (main effects CS − C -0.1702, S − ctrl -0.1464), retained – (I small); input 53's window alone gives -0.0327, the other 110 inputs +0.1790.
- **Claim 3 (L0t5:dy)** (intact vs all5 clamp arms; full vs p53/comp routes): I -0.6556 (main effects CS − C +1.2077, S − ctrl +1.8633), retained +1.54; input 53's window alone gives -0.0891, the other 110 inputs -0.9742.
- **Claim 3 (L0t5:dw)** (intact vs all5 clamp arms; full vs p53/comp routes): I +0.0321 (main effects CS − C +1.7909, S − ctrl +1.7588), retained – (I small); input 53's window alone gives +2.2694, the other 110 inputs +0.0689.
- **Claim 3 (L0t5:dh)** (intact vs all5 clamp arms; full vs p53/comp routes): I +1.0777 (main effects CS − C +3.2657, S − ctrl +2.1880), retained +1.11; input 53's window alone gives +2.9406, the other 110 inputs +1.1488.
- **Claim 3 (L0t5:person_margin)** (intact vs all5 clamp arms; full vs p53/comp routes): I +3.4307 (main effects CS − C +1.8832, S − ctrl -1.5475), retained +1.00; input 53's window alone gives -0.7961, the other 110 inputs +5.0635.

Comparing patterns: a readout follows input 53's pattern if its clamp retention is similar to x53's and its interaction is carried by the p53 route. A large comp route means other projection inputs carry it.

## Stage taps (stage_trace experiment, same intact forwards)

- Tap `b12_53_72` (features[0][12] output, channels 53 and 72, 3×3 mean) matches the `x53`/`x72` readouts: max abs 0.0e+00 on the interaction.
- Tap `b11_all` (block 11 output, 112 channels, 3×3 mean): largest |I| channels at the primary setting (mean over units): 37 (+1.005), 55 (+0.819), 80 (+0.777), 32 (-0.683), 42 (+0.674).
- Tap `feat0_229` (feat0 channel 229, 3×3 values): centre-value interaction -0.1567 (mean over units).

