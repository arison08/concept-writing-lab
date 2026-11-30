# margin_input_ranking v1: smoke on `rank` (v1)

**Question.** Which single upstream projection inputs, patched alone from the edited image, move the type-5
person-minus-background margin contrast the most at the edited cell (rank image group)?

Status: ranking step; seeds fixed before measurement

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 5.26e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **ranking frozen on 2 rank-group images (in-sample; not a test). Top 16 by mean |person_margin_t5 contrast|: [52, 19, 45, 71, 75, 102, 8, 99, 27, 17, 111, 23, 56, 66, 59, 98]**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** This step only ranks inputs on one image group and freezes the order. It tests nothing; the nested-set protocol scores the frozen order on the other group.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 6, images 2, limited to 2 images
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_input_ranking.toml` sha256 e368666d9101; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Frozen ranking (rank image group; in-sample, not a test)

6 cells in 2 images. Each input's 3x3 window was patched alone from the edited image. Score = image-weighted mean |person_margin_t5 contrast| (`vertical_phase`). Full-edit contrast -0.0215 [-0.0977, +0.0547], mean |full| +0.1198 [+0.0892, +0.1503]. Sum of all 112 single-input contrasts misses the full contrast by mean 0.0278 (0.253 of mean |full|): how additive the window is.

| rank | input | mean abs contrast | signed mean | sign consistency across images |
|---:|---:|---:|---:|---:|
| 1 | 52 | 0.03831 | -0.02991 | 1.00 |
| 2 | 19 | 0.02778 | +0.02673 | 1.00 |
| 3 | 45 | 0.02555 | +0.01014 | 1.00 |
| 4 | 71 | 0.02518 | +0.01126 | 1.00 |
| 5 | 75 | 0.02397 | +0.01110 | 0.50 |
| 6 | 102 | 0.02351 | +0.00212 | 0.50 |
| 7 | 8 | 0.02323 | +0.00985 | 1.00 |
| 8 | 99 | 0.02248 | +0.01101 | 0.50 |
| 9 | 27 | 0.02218 | -0.00220 | 0.50 |
| 10 | 17 | 0.02147 | -0.00062 | 0.50 |
| 11 | 111 | 0.02145 | +0.01792 | 1.00 |
| 12 | 23 | 0.02031 | -0.00774 | 1.00 |
| 13 | 56 | 0.01931 | +0.00540 | 0.50 |
| 14 | 66 | 0.01903 | -0.00200 | 0.50 |
| 15 | 59 | 0.01882 | -0.01152 | 1.00 |
| 16 | 98 | 0.01866 | -0.00903 | 1.00 |

In-sample sum of the top-k single-input contrasts against the full contrast (rank group; optimistic):

| k | MAE | R² |
|---:|---:|---:|
| 1 | 0.12621 | -0.268 |
| 2 | 0.11928 | -0.349 |
| 4 | 0.07466 | 0.200 |
| 8 | 0.08219 | 0.194 |
| 16 | 0.07033 | 0.523 |
| 32 | 0.08050 | 0.368 |

Full ordering of all inputs: result.json → decision.ranking.order. Ranks 17-32: [25, 85, 88, 70, 62, 103, 21, 97, 33, 83, 16, 11, 96, 79, 26, 104].

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 1.14e-05
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 5.26e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 1.9073486328125e-06, 'direct_person_margin': 2.7418136596679688e-06, 'via53_dw': 2.86102294921875e-06, 'via53_person_margin': 1.9073486328125e-06, 'compared_configs': 48}
- full_window_patch_vs_full_map_edit: 2.86102294921875e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

