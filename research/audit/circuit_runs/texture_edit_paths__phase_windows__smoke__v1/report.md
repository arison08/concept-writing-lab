# texture_edit_paths v1: smoke on `phase_windows` (v1)

**Question.** For matched aligned-versus-phase-shuffled vertical texture edits of natural windows, do the edited 3x3
windows of projection inputs 53 and 72 (the inputs traced into channel 229) carry the resulting change in type-5
width and in the type-5 person-minus-background margin at the cell, or does the rest of the window carry it?

Status: new claim; bars set before measurement; previously used images

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.38e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **dw: no measurable full-edit contrast; person_margin_t5: no measurable full-edit contrast**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** Claims concern the fixed cell's head outputs (type-5 width and person margin) after a pixel edit. The level-0 heads at a cell read only the 3x3 window of the 112 projection inputs, so patching the whole window reproduces the full edit there (checked against a full forward of the edited image and against the saved edit effects). Selected and complement partition that window exactly; any shortfall of their sum is a non-additive interaction (Hardswish, then ReLU6). Final detections are outside the claim.

**Both facts hold at once:** the contributions add up exactly to the measured output, yet the proposed rule does not predict the intervention outcome well enough. Exact accounting does not imply a correct mechanism.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 6, images 2, limited to 2 images
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/texture_edit_paths.toml` sha256 b3b809660243; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers

Contrast `vertical_phase` = +0.5·aligned_v+ + +0.5·aligned_v- + -0.5·shuffled_v+ + -0.5·shuffled_v-, over 6 cells in 2 images. Patch sets copy the edited 3x3 window of the listed projection inputs into the unedited image: `full` = all, `selected` = [53, 72], `complement` = complement:selected, `control` = [40, 74], `53` = [53], `72` = [72].

- **dw**: full-edit contrast +0.2407 [-0.0733, +0.5546]. Share of it carried by `selected` +0.149 [+0.149, +0.252], `complement` +0.892 [+0.868, +0.892], `control` -0.055 [-0.055, +0.080], `53` +0.232 [+0.179, +0.232], `72` -0.098 [-0.098, +0.084]. Interaction (full − selected − complement) -0.0099 [-0.0286, +0.0088], mean |interaction| / mean |full| = 0.062. **no measurable full-edit contrast**.
- **person_margin_t5**: full-edit contrast -0.0215 [-0.0977, +0.0547]. Share of it carried by `selected` +0.779 [+0.003, +0.779], `complement` +0.578 [+0.578, +1.056], `control` -0.414 [-0.414, +0.222], `53` +0.355 [+0.058, +0.355], `72` +0.421 [-0.046, +0.421]. Interaction (full − selected − complement) +0.0077 [-0.0032, +0.0186], mean |interaction| / mean |full| = 0.094. **no measurable full-edit contrast**.

Shares are ratios of image-weighted means with a paired image bootstrap, so they can exceed 1 or be negative when a patch set pushes the opposite way.

## Signal path under each patch set (contrast values, image-weighted means)

The last column is the mean |full − selected − complement|: where the two parts of the window stop adding.

```text
stage                                         full    selected  complement     control          53          72  |interact|
  | pixel edit -> backbone -> edited projection inputs; the patch set copies its channels' 3x3 window
upstream_window:53                         -0.0296     -0.0296     +0.0000     +0.0000     -0.0296     +0.0000      0.0000
upstream_window:72                         -0.0158     -0.0158     +0.0000     +0.0000     +0.0000     -0.0158      0.0000
  | 1x1 projection + BatchNorm (linear)
projection_pre_hardswish                   +0.0102     +0.0008     +0.0094     +0.0034     -0.0006     +0.0014      0.0000
projection_pre_hardswish_window_mean       -0.0012     -0.0009     -0.0003     +0.0003     -0.0018     +0.0008      0.0000
  | Hardswish (verified stage: endpoint composition reproduces the gate to ~1e-7)
hardswish                                  +0.0028     -0.0001     +0.0029     +0.0009     -0.0008     +0.0007      0.0000
hardswish_window_mean                      -0.0016     -0.0007     -0.0008     +0.0001     -0.0010     +0.0003      0.0000
  | 3x3 depthwise + BatchNorm, regression head channel 229
gate_pre_relu6                             -0.0529     -0.0341     -0.0190     +0.0181     -0.0432     +0.0089      0.0008
  | ReLU6
post_relu6                                 -0.0840     -0.0429     -0.0411     +0.0116     -0.0479     +0.0050      0.0006
  | same feat0 window -> classification head channel 229
cls_gate_pre_relu6                         +0.0070     +0.0054     +0.0016     -0.0028     +0.0064     -0.0009      0.0001
cls_post_relu6                             -0.0028     -0.0007     -0.0022     -0.0003     -0.0004     -0.0002      0.0000
  | x readout weight of channel 229 (each head's own channel 229)
contribution[dw]                           -0.0978     -0.0499     -0.0479     +0.0135     -0.0558     +0.0058      0.0007
  | + all other channels (exact sum)
head_output[dw]                            +0.2407     +0.0359     +0.2147     -0.0133     +0.0558     -0.0236      0.0199
contribution[person_margin_t5]             -0.0006     -0.0001     -0.0004     -0.0001     -0.0001     -0.0000      0.0000
head_output[person_margin_t5]              -0.0215     -0.0168     -0.0124     +0.0089     -0.0076     -0.0091      0.0112
```

## One worked cell: image 30675, cell (14, 11) (largest |full dw contrast|)

Edit RMS 0.0161.

| readout | full | selected | complement | control | 53 | 72 | interaction |
|---|---:|---:|---:|---:|---:|---:|---:|
| dw | +0.7215 | +0.1720 | +0.5471 | -0.0189 | +0.2010 | -0.0263 | +0.0024 |
| person_margin_t5 | -0.2480 | -0.0349 | -0.2241 | -0.0052 | -0.0298 | -0.0069 | +0.0110 |

Full edit by arm (effect relative to the unedited image): aligned_v+: dw +0.5300, person_margin_t5 -0.1287; aligned_v-: dw +0.2758, person_margin_t5 -0.1693; shuffled_v+: dw -0.3980, person_margin_t5 +0.0866; shuffled_v-: dw -0.2392, person_margin_t5 +0.1114

## Largest interactions (dw)

| image | cell | dw full / selected / complement / interaction | person_margin_t5 full / selected / complement / interaction |
|---:|---|---|---|
| 30675 | (14, 14) | +0.3877 / +0.0085 / +0.4389 / -0.0596 | +0.0526 / -0.0324 / +0.0588 / +0.0262 |
| 1993 | (11, 5) | -0.0812 / -0.0430 / -0.0534 / +0.0152 | +0.0523 / +0.0121 / +0.0390 / +0.0012 |
| 1993 | (14, 5) | -0.0113 / -0.0231 / +0.0017 / +0.0101 | -0.0691 / -0.0140 / -0.0515 / -0.0036 |
| 1993 | (14, 8) | -0.2336 / -0.0312 / -0.2110 / +0.0085 | +0.1450 / +0.0062 / +0.1493 / -0.0105 |
| 30675 | (14, 11) | +0.7215 / +0.1720 / +0.5471 / +0.0024 | -0.2480 / -0.0349 / -0.2241 / +0.0110 |

## Protocol decision

**dw: no measurable full-edit contrast; person_margin_t5: no measurable full-edit contrast**

| readout | set | contrast | share of full | channel-229 contrast |
|---|---|---|---|---|
| dw | full | +0.2407 [-0.0733, +0.5546] | +1.000 [+1.000, +1.000] | -0.0978 [-0.1538, -0.0418] |
| dw | selected | +0.0359 [-0.0185, +0.0902] | +0.149 [+0.149, +0.252] | -0.0499 [-0.1011, +0.0012] |
| dw | complement | +0.2147 [-0.0636, +0.4930] | +0.892 [+0.868, +0.892] | -0.0479 [-0.0521, -0.0437] |
| dw | control | -0.0133 [-0.0208, -0.0059] | -0.055 [-0.055, +0.080] | +0.0135 [+0.0005, +0.0265] |
| dw | 53 | +0.0558 [-0.0131, +0.1248] | +0.232 [+0.179, +0.232] | -0.0558 [-0.1139, +0.0022] |
| dw | 72 | -0.0236 [-0.0410, -0.0061] | -0.098 [-0.098, +0.084] | +0.0058 [-0.0010, +0.0126] |
| person_margin_t5 | full | -0.0215 [-0.0977, +0.0547] | +1.000 [+1.000, +1.000] | -0.0006 [-0.0011, +0.0000] |
| person_margin_t5 | selected | -0.0168 [-0.0337, +0.0001] | +0.779 [+0.003, +0.779] | -0.0001 [-0.0003, +0.0000] |
| person_margin_t5 | complement | -0.0124 [-0.0826, +0.0578] | +0.578 [+0.578, +1.056] | -0.0004 [-0.0009, +0.0000] |
| person_margin_t5 | control | +0.0089 [+0.0057, +0.0121] | -0.414 [-0.414, +0.222] | -0.0001 [-0.0001, +0.0000] |
| person_margin_t5 | 53 | -0.0076 [-0.0184, +0.0031] | +0.355 [+0.058, +0.355] | -0.0001 [-0.0002, +0.0000] |
| person_margin_t5 | 72 | -0.0091 [-0.0156, -0.0025] | +0.421 [-0.046, +0.421] | -0.0000 [-0.0001, +0.0000] |

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | – | – | 2.72e-06 |
| person_margin_t5 | – | – | 6.38e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.58e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 6.38e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 1.9073486328125e-06, 'direct_person_margin': 2.7418136596679688e-06, 'via53_dw': 2.86102294921875e-06, 'via53_person_margin': 1.9073486328125e-06, 'compared_configs': 48}
- full_window_patch_vs_full_map_edit: 2.86102294921875e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

