# margin_input_ranking v1: run on `rank` (v1)

**Question.** Which single upstream projection inputs, patched alone from the edited image, move the type-5
person-minus-background margin contrast the most at the edited cell (rank image group)?

Status: ranking step; seeds fixed before measurement

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 5.31e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **ranking frozen on 19 rank-group images (in-sample; not a test). Top 16 by mean |person_margin_t5 contrast|: [56, 11, 99, 52, 72, 71, 25, 60, 8, 33, 102, 5, 62, 28, 10, 19]**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** This step only ranks inputs on one image group and freezes the order. It tests nothing; the nested-set protocol scores the frozen order on the other group.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 85, images 19
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_input_ranking.toml` sha256 e368666d9101; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Frozen ranking (rank image group; in-sample, not a test)

85 cells in 19 images. Each input's 3x3 window was patched alone from the edited image. Score = image-weighted mean |person_margin_t5 contrast| (`vertical_phase`). Full-edit contrast -0.0596 [-0.1006, -0.0216], mean |full| +0.1128 [+0.0848, +0.1437]. Sum of all 112 single-input contrasts misses the full contrast by mean 0.0217 (0.188 of mean |full|): how additive the window is.

| rank | input | mean abs contrast | signed mean | sign consistency across images |
|---:|---:|---:|---:|---:|
| 1 | 56 | 0.02793 | -0.00484 | 0.53 |
| 2 | 11 | 0.02664 | -0.00155 | 0.47 |
| 3 | 99 | 0.02413 | +0.00699 | 0.63 |
| 4 | 52 | 0.02366 | -0.01284 | 0.53 |
| 5 | 72 | 0.02353 | +0.00888 | 0.53 |
| 6 | 71 | 0.02307 | +0.00083 | 0.58 |
| 7 | 25 | 0.02253 | +0.00590 | 0.63 |
| 8 | 60 | 0.02203 | -0.00238 | 0.32 |
| 9 | 8 | 0.01994 | +0.00525 | 0.58 |
| 10 | 33 | 0.01989 | +0.00184 | 0.37 |
| 11 | 102 | 0.01926 | -0.00125 | 0.42 |
| 12 | 5 | 0.01859 | -0.00902 | 0.63 |
| 13 | 62 | 0.01845 | -0.00167 | 0.74 |
| 14 | 28 | 0.01840 | -0.00301 | 0.58 |
| 15 | 10 | 0.01826 | +0.00108 | 0.37 |
| 16 | 19 | 0.01816 | +0.00730 | 0.68 |

In-sample sum of the top-k single-input contrasts against the full contrast (rank group; optimistic):

| k | MAE | R² |
|---:|---:|---:|
| 1 | 0.10974 | 0.045 |
| 2 | 0.11254 | 0.001 |
| 4 | 0.11827 | -0.055 |
| 8 | 0.12352 | -0.161 |
| 16 | 0.13079 | -0.256 |
| 32 | 0.10359 | 0.124 |

Full ordering of all inputs: result.json → decision.ranking.order. Ranks 17-32: [111, 6, 96, 12, 66, 79, 16, 45, 53, 78, 17, 86, 75, 97, 100, 110].

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 1.14e-05
- explicit_vs_real_reg_out: 4.77e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 5.31e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 2.86102294921875e-06, 'direct_person_margin': 6.198883056640625e-06, 'via53_dw': 3.5762786865234375e-06, 'via53_person_margin': 4.76837158203125e-06, 'compared_configs': 680}

