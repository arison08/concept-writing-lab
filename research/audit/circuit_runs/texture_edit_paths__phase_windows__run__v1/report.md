# texture_edit_paths v1: run on `phase_windows` (v1)

**Question.** For matched aligned-versus-phase-shuffled vertical texture edits of natural windows, do the edited 3x3
windows of projection inputs 53 and 72 (the inputs traced into channel 229) carry the resulting change in type-5
width and in the type-5 person-minus-background margin at the cell, or does the rest of the window carry it?

Status: new claim; bars set before measurement; previously used images

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.38e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **dw: no measurable full-edit contrast; person_margin_t5: the complement carries most of the effect (selected share -0.100 [-0.535, 0.209])**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** Claims concern the fixed cell's head outputs (type-5 width and person margin) after a pixel edit. The level-0 heads at a cell read only the 3x3 window of the 112 projection inputs, so patching the whole window reproduces the full edit there (checked against a full forward of the edited image and against the saved edit effects). Selected and complement partition that window exactly; any shortfall of their sum is a non-additive interaction (Hardswish, then ReLU6). Final detections are outside the claim.

**Both facts hold at once:** the contributions add up exactly to the measured output, yet the proposed rule does not predict the intervention outcome well enough. Exact accounting does not imply a correct mechanism.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 184, images 38
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/texture_edit_paths.toml` sha256 b3b809660243; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers

Contrast `vertical_phase` = +0.5·aligned_v+ + +0.5·aligned_v- + -0.5·shuffled_v+ + -0.5·shuffled_v-, over 184 cells in 38 images. Patch sets copy the edited 3x3 window of the listed projection inputs into the unedited image: `full` = all, `selected` = [53, 72], `complement` = complement:selected, `control` = [40, 74], `53` = [53], `72` = [72].

- **dw**: full-edit contrast +0.0084 [-0.0520, +0.0718]. Share of it carried by `selected` -0.161 [-5.291, +5.945], `complement` +1.579 [-5.452, +6.820], `control` -0.602 [-2.673, +3.378], `53` +0.030 [-3.954, +4.342], `72` -0.259 [-3.855, +3.498]. Interaction (full − selected − complement) -0.0035 [-0.0090, +0.0018], mean |interaction| / mean |full| = 0.121. **no measurable full-edit contrast**.
- **person_margin_t5**: full-edit contrast -0.0321 [-0.0632, -0.0022]. Share of it carried by `selected` -0.100 [-0.535, +0.209], `complement` +1.097 [+0.785, +1.542], `control` +0.016 [-0.253, +0.179], `53` +0.044 [-0.167, +0.335], `72` -0.150 [-0.596, +0.091]. Interaction (full − selected − complement) -0.0001 [-0.0014, +0.0015], mean |interaction| / mean |full| = 0.041. **the complement carries most of the effect (selected share -0.100 [-0.535, 0.209])**.

Shares are ratios of image-weighted means with a paired image bootstrap, so they can exceed 1 or be negative when a patch set pushes the opposite way.

## Signal path under each patch set (contrast values, image-weighted means)

The last column is the mean |full − selected − complement|: where the two parts of the window stop adding.

```text
stage                                         full    selected  complement     control          53          72  |interact|
  | pixel edit -> backbone -> edited projection inputs; the patch set copies its channels' 3x3 window
upstream_window:53                         -0.0002     -0.0002     +0.0000     +0.0000     -0.0002     +0.0000      0.0000
upstream_window:72                         +0.0044     +0.0044     +0.0000     +0.0000     +0.0000     +0.0044      0.0000
  | 1x1 projection + BatchNorm (linear)
projection_pre_hardswish                   -0.0002     -0.0009     +0.0007     +0.0004     -0.0005     -0.0004      0.0000
projection_pre_hardswish_window_mean       +0.0006     -0.0002     +0.0009     +0.0002     -0.0000     -0.0002      0.0000
  | Hardswish (verified stage: endpoint composition reproduces the gate to ~1e-7)
hardswish                                  -0.0002     -0.0004     +0.0002     +0.0001     -0.0003     -0.0001      0.0001
hardswish_window_mean                      +0.0002     -0.0001     +0.0003     +0.0001     -0.0000     -0.0001      0.0000
  | 3x3 depthwise + BatchNorm, regression head channel 229
gate_pre_relu6                             +0.0127     -0.0025     +0.0152     +0.0015     -0.0012     -0.0014      0.0007
  | ReLU6
post_relu6                                 +0.0006     -0.0016     +0.0012     +0.0003     -0.0024     +0.0004      0.0037
  | same feat0 window -> classification head channel 229
cls_gate_pre_relu6                         -0.0017     +0.0004     -0.0021     -0.0002     +0.0003     +0.0001      0.0001
cls_post_relu6                             -0.0003     +0.0001     -0.0004     -0.0001     -0.0000     +0.0001      0.0001
  | x readout weight of channel 229 (each head's own channel 229)
contribution[dw]                           +0.0007     -0.0019     +0.0014     +0.0004     -0.0028     +0.0005      0.0043
  | + all other channels (exact sum)
head_output[dw]                            +0.0084     -0.0014     +0.0133     -0.0051     +0.0002     -0.0022      0.0233
contribution[person_margin_t5]             -0.0001     +0.0000     -0.0001     -0.0000     -0.0000     +0.0000      0.0000
head_output[person_margin_t5]              -0.0321     +0.0032     -0.0352     -0.0005     -0.0014     +0.0048      0.0049
```

## One worked cell: image 64718, cell (5, 14) (largest |full dw contrast|)

Edit RMS 0.0149.

| readout | full | selected | complement | control | 53 | 72 | interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| dw | -1.0103 | -0.2195 | -0.8544 | -0.0491 | -0.0528 | -0.1642 | +0.0637 |
| person_margin_t5 | +0.1197 | -0.0323 | +0.1590 | -0.0019 | +0.0161 | -0.0479 | -0.0069 |

Full edit by arm (effect relative to the unedited image): aligned_v+: dw +0.5328, person_margin_t5 -0.3928; aligned_v-: dw +0.1710, person_margin_t5 -0.2442; shuffled_v+: dw +1.3616, person_margin_t5 -0.4931; shuffled_v-: dw +1.3628, person_margin_t5 -0.3834

## Largest interactions (dw)

| image | cell | dw full / selected / complement / interaction | person_margin_t5 full / selected / complement / interaction |
|---:|---|---|---|
| 180135 | (5, 14) | +0.2567 / +0.1749 / -0.2037 / +0.2855 | +0.6565 / +0.0278 / +0.6202 / +0.0085 |
| 180135 | (5, 8) | +0.3077 / +0.2006 / -0.1549 / +0.2619 | +0.3849 / +0.0371 / +0.3339 / +0.0139 |
| 95843 | (8, 14) | +0.2990 / +0.2957 / +0.1854 / -0.1820 | +0.0213 / +0.0163 / -0.0069 / +0.0119 |
| 170670 | (5, 11) | +0.2018 / -0.0284 / +0.0499 / +0.1802 | -0.2556 / +0.0173 / -0.2617 / -0.0112 |
| 327601 | (8, 14) | +0.0715 / -0.0413 / +0.2407 / -0.1280 | -0.1496 / +0.0300 / -0.1792 / -0.0004 |

## Protocol decision

**dw: no measurable full-edit contrast; person_margin_t5: the complement carries most of the effect (selected share -0.100 [-0.535, 0.209])**

| readout | set | contrast | share of full | channel-229 contrast |
|---|---|---|---|---|
| dw | full | +0.0084 [-0.0520, +0.0718] | +1.000 [+1.000, +1.000] | +0.0007 [-0.0170, +0.0175] |
| dw | selected | -0.0014 [-0.0313, +0.0256] | -0.161 [-5.291, +5.945] | -0.0019 [-0.0113, +0.0068] |
| dw | complement | +0.0133 [-0.0434, +0.0710] | +1.579 [-5.452, +6.820] | +0.0014 [-0.0103, +0.0131] |
| dw | control | -0.0051 [-0.0125, +0.0024] | -0.602 [-2.673, +3.378] | +0.0004 [-0.0052, +0.0061] |
| dw | 53 | +0.0002 [-0.0229, +0.0202] | +0.030 [-3.954, +4.342] | -0.0028 [-0.0113, +0.0047] |
| dw | 72 | -0.0022 [-0.0183, +0.0136] | -0.259 [-3.855, +3.498] | +0.0005 [-0.0044, +0.0057] |
| person_margin_t5 | full | -0.0321 [-0.0632, -0.0022] | +1.000 [+1.000, +1.000] | -0.0001 [-0.0002, +0.0001] |
| person_margin_t5 | selected | +0.0032 [-0.0034, +0.0099] | -0.100 [-0.535, +0.209] | +0.0000 [-0.0000, +0.0001] |
| person_margin_t5 | complement | -0.0352 [-0.0684, -0.0023] | +1.097 [+0.785, +1.542] | -0.0001 [-0.0002, +0.0000] |
| person_margin_t5 | control | -0.0005 [-0.0039, +0.0033] | +0.016 [-0.253, +0.179] | -0.0000 [-0.0001, +0.0000] |
| person_margin_t5 | 53 | -0.0014 [-0.0051, +0.0026] | +0.044 [-0.167, +0.335] | -0.0000 [-0.0000, +0.0000] |
| person_margin_t5 | 72 | +0.0048 [-0.0009, +0.0109] | -0.150 [-0.596, +0.091] | +0.0000 [-0.0000, +0.0001] |

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | – | – | 4.54e-06 |
| person_margin_t5 | – | – | 6.38e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 9.54e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 6.38e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 3.814697265625e-06, 'direct_person_margin': 6.9141387939453125e-06, 'via53_dw': 3.814697265625e-06, 'via53_person_margin': 8.106231689453125e-06, 'compared_configs': 1472}

