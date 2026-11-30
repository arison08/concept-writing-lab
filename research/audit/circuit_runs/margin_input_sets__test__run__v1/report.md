# margin_input_sets v1: run on `test` (v1)

**Question.** On images not used for ranking, does patching only a small frozen set of upstream projection inputs
(the top 1, 2, 4, 8 or 16 from stage 1) reproduce the per-cell type-5 person-margin contrast of the full texture
edit, better than random sets of the same size, even if the average direction differs across images?

Status: new claim; ranking, controls, seeds and bar fixed before measurement

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.91e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **the ranked sets do not beat same-size controls**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** Claims concern how well patching a frozen subset of upstream inputs reproduces the per-cell person-margin contrast at the fixed cell on held-out images. The full-window patch equals the full edit there (checked). Final detections are outside the claim.

**Both facts hold at once:** the contributions add up exactly to the measured output, yet the proposed rule does not predict the intervention outcome well enough. Exact accounting does not imply a correct mechanism.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 99, images 19
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_input_sets.toml` sha256 c4ccb5fa4b3a; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (test image group)

99 cells in 19 test images; ranking frozen in `research/audit/circuit_runs/margin_input_ranking__rank__run__v1` on 19 other images (disjoint: True). Target: the per-cell full-edit person_margin_t5 contrast, mean -0.0045 [-0.0479, +0.0392], mean |target| +0.1217 [+0.0950, +0.1496]. Predicting zero gives MAE +0.1217 [+0.0950, +0.1496].

R² is pooled over cells (1 − SSE/SST about the pooled mean). Within-image R² first removes each image's mean from prediction and target, so it scores per-cell variation even when the average direction differs across images. Controls: same-size random sets drawn from inputs outside the top 16.

| k | ranked set | MAE ranked [CI] | R² ranked [CI] | within-image R² [CI] | r | controls: mean MAE / mean R² / max R² | controls with R² ≥ ranked | MAE ranked − controls [CI] |
|---:|---|---|---|---|---:|---|---:|---|
| 1 | [56] | 0.11712 [+0.089, +0.145] | +0.027 [-0.114, +0.098] | +0.039 [-0.087, +0.102] | +0.179 | 0.12181 / +0.003 / +0.050 | 0.10 | -0.00469 [-0.01205, +0.00245] |
| 2 | [56, 11] | 0.11665 [+0.090, +0.145] | +0.019 [-0.093, +0.107] | +0.018 [-0.053, +0.116] | +0.175 | 0.12249 / +0.011 / +0.050 | 0.40 | -0.00584 [-0.01418, +0.00307] |
| 4 | [56, 11, 99, 52] | 0.12119 [+0.095, +0.146] | +0.047 [-0.067, +0.147] | +0.028 [-0.091, +0.175] | +0.233 | 0.12146 / +0.036 / +0.118 | 0.40 | -0.00027 [-0.00895, +0.00774] |
| 8 | [56, 11, 99, 52, 72, 71, 25, 60] | 0.11411 [+0.092, +0.137] | +0.060 [-0.102, +0.162] | +0.033 [-0.147, +0.145] | +0.294 | 0.12103 / +0.057 / +0.171 | 0.55 | -0.00692 [-0.02372, +0.00729] |
| 16 | [56, 11, 99, 52, 72, 71, 25, 60, 8, 33, 102, 5, 62, 28, 10, 19] | 0.10343 [+0.085, +0.122] | +0.274 [+0.148, +0.361] | +0.274 [+0.129, +0.371] | +0.526 | 0.11777 / +0.116 / +0.230 | 0.00 | -0.01434 [-0.02767, +0.00035] |

**Verdict: the ranked sets do not beat same-size controls**

## Cells the largest set reproduces worst

| image | cell | full | top1 | top2 | top4 | top8 | top16 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 517056 | (14, 11) | -0.2936 | -0.0395 | -0.0043 | +0.0789 | +0.1987 | +0.1936 |
| 180135 | (5, 14) | +0.6565 | +0.1266 | +0.0493 | +0.0518 | +0.0423 | +0.1828 |
| 180135 | (5, 11) | -0.5512 | -0.0041 | -0.0476 | +0.0045 | -0.0222 | -0.0947 |
| 517056 | (5, 5) | +0.4501 | -0.0499 | -0.0375 | -0.0518 | -0.0774 | -0.0001 |
| 50145 | (8, 5) | +0.4216 | -0.0180 | +0.0300 | +0.1006 | +0.0808 | +0.0411 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 7.63e-06
- explicit_vs_real_reg_out: 5.72e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 6.91e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 3.814697265625e-06, 'direct_person_margin': 6.9141387939453125e-06, 'via53_dw': 0.0, 'via53_person_margin': 0.0, 'compared_configs': 396}

