# margin_input_sets v1: smoke on `test` (v1)

**Question.** On images not used for ranking, does patching only a small frozen set of upstream projection inputs
(the top 1, 2, 4, 8 or 16 from stage 1) reproduce the per-cell type-5 person-margin contrast of the full texture
edit, better than random sets of the same size, even if the average direction differs across images?

Status: new claim; ranking, controls, seeds and bar fixed before measurement

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 5.29e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **ranked sets beat same-size controls but none reaches R² >= 0.8 with confidence (best: top16, R² 0.054)**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** Claims concern how well patching a frozen subset of upstream inputs reproduces the per-cell person-margin contrast at the fixed cell on held-out images. The full-window patch equals the full edit there (checked). Final detections are outside the claim.

**Both facts hold at once:** the contributions add up exactly to the measured output, yet the proposed rule does not predict the intervention outcome well enough. Exact accounting does not imply a correct mechanism.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 11, images 2, limited to 2 images
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_input_sets.toml` sha256 c4ccb5fa4b3a; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (test image group)

11 cells in 2 test images; ranking frozen in `research/audit/circuit_runs/margin_input_ranking__rank__run__v1` on 19 other images (disjoint: True). Target: the per-cell full-edit person_margin_t5 contrast, mean +0.0806 [+0.0298, +0.1315], mean |target| +0.1465 [+0.1192, +0.1737]. Predicting zero gives MAE +0.1465 [+0.1192, +0.1737].

R² is pooled over cells (1 − SSE/SST about the pooled mean). Within-image R² first removes each image's mean from prediction and target, so it scores per-cell variation even when the average direction differs across images. Controls: same-size random sets drawn from inputs outside the top 16.

| k | ranked set | MAE ranked [CI] | R² ranked [CI] | within-image R² [CI] | r | controls: mean MAE / mean R² / max R² | controls with R² ≥ ranked | MAE ranked − controls [CI] |
|---:|---|---|---|---|---:|---|---:|---|
| 1 | [56] | 0.14704 [+0.106, +0.189] | -0.474 [-0.796, +0.230] | +0.032 [-0.023, +0.252] | +0.023 | 0.14600 / -0.372 / -0.243 | 1.00 | +0.00104 [-0.01439, +0.01647] |
| 2 | [56, 11] | 0.13023 [+0.093, +0.168] | -0.198 [-0.449, +0.332] | +0.182 [+0.133, +0.379] | +0.626 | 0.14539 / -0.369 / -0.236 | 0.00 | -0.01516 [-0.02735, -0.00297] |
| 4 | [56, 11, 99, 52] | 0.15256 [+0.151, +0.154] | -0.156 [-0.555, -0.156] | +0.151 [-0.505, +0.315] | +0.245 | 0.14724 / -0.340 / -0.124 | 0.05 | +0.00533 [-0.01528, +0.02593] |
| 8 | [56, 11, 99, 52, 72, 71, 25, 60] | 0.15610 [+0.152, +0.160] | -0.187 [-0.666, -0.185] | +0.157 [-0.473, +0.314] | +0.155 | 0.14271 / -0.274 / +0.045 | 0.35 | +0.01340 [-0.01179, +0.03858] |
| 16 | [56, 11, 99, 52, 72, 71, 25, 60, 8, 33, 102, 5, 62, 28, 10, 19] | 0.11581 [+0.093, +0.139] | +0.054 [-0.142, +0.464] | +0.410 [+0.381, +0.527] | +0.581 | 0.14574 / -0.144 / +0.185 | 0.15 | -0.02993 [-0.05034, -0.00951] |

**Verdict: ranked sets beat same-size controls but none reaches R² >= 0.8 with confidence (best: top16, R² 0.054)**

## Cells the largest set reproduces worst

| image | cell | full | top1 | top2 | top4 | top8 | top16 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 50145 | (8, 5) | +0.4216 | -0.0180 | +0.0300 | +0.1006 | +0.0808 | +0.0411 |
| 50145 | (14, 8) | +0.3220 | -0.0103 | +0.0238 | +0.0280 | +0.0389 | +0.0529 |
| 146489 | (5, 8) | -0.0872 | -0.0142 | -0.0397 | +0.1461 | +0.1734 | +0.0565 |
| 50145 | (8, 11) | +0.1761 | -0.0033 | +0.0019 | -0.0063 | +0.0081 | +0.0464 |
| 50145 | (11, 8) | +0.0794 | -0.0100 | +0.0305 | +0.0190 | -0.0019 | -0.0237 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 4.77e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 2.86e-06
- accounting_max_abs: 5.29e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 2.384185791015625e-06, 'direct_person_margin': 4.0531158447265625e-06, 'via53_dw': 0.0, 'via53_person_margin': 0.0, 'compared_configs': 44}
- full_window_patch_vs_full_map_edit: 2.86102294921875e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

