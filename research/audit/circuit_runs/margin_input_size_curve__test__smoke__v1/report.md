# margin_input_size_curve v1: smoke on `test` (v1)

**Question.** Does increasing the number of frozen ranked inputs recover the full per-cell margin response,
and is the response left over after adding each set and its complement large enough to explain the shortfall?

Status: post hoc extension on the previously scored test windows; ranking unchanged

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 5.94e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **no steady gain with set size (R² top64 − top16 +0.704 [+0.285, +0.978], monotone from k = 8: False); interaction neither large nor small by the frozen bounds**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** A follow-up on previously exposed test images (the nested-set test already scored them), so it describes rather than confirms. It separates two explanations for that test's shortfall: a response spread across many inputs (steady gain with set size, ranked sets no better than random ones) versus groups of inputs that act together (large set × complement interaction). Final detections are outside the claim.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 11, images 2, limited to 2 images
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_input_size_curve.toml` sha256 f39f6d016e34; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (follow-up on exposed test images)

11 cells in 2 images; frozen ranking `research/audit/circuit_runs/margin_input_ranking__rank__run__v1` (disjoint image group: True). Full-edit person_margin_t5 contrast +0.0806 [+0.0298, +0.1315], mean |full| +0.1465 [+0.1192, +0.1737].

1. **Spread across many inputs?** Not by the frozen rule. Pooled R² gain from top16 to top64: +0.704 [+0.285, +0.978]; within-image +0.423 [+0.222, +0.532]; monotone from k = 8: False. Fraction of same-size random sets at least as good as the ranked set, by size: {'8': 0.6, '16': 0.35, '32': 0.85, '64': 0.0, '96': 0.0} (near 0.5 means set size, not the ranking, does the work).
2. **Did single-input ranking miss groups that work together?** The interaction is neither large nor small by the frozen bounds. Interaction relative size (mean |F − S − C| / mean |F|) by k: 8: 0.060 [0.050, 0.067], 16: 0.064 [0.058, 0.073], 32: 0.092 [0.062, 0.136], 64: 0.086 [0.079, 0.098], 96: 0.083 [0.059, 0.119].

## R² of the ranked set against the full edit, by set size

Bars: pooled R² of the ranked set (#) and the mean of same-size random sets (.), from 0 to 1.

```text
   k   ranked  within  random  0                                       1
   8   -0.187  +0.157  -0.195  #········································
  16   +0.054  +0.410  -0.126  ###······································
  32   -0.146  +0.025  +0.068  #..······································
  64   +0.832  +0.880  +0.447  ##################################·······
  96   +0.977  +0.982  +0.845  ########################################·
```

## Set, complement and interaction

| k | ranked R² [CI] | within [CI] | complement R² | S + C R² | interaction mean [CI] | mean abs interaction / mean abs F [CI] | interaction variance share | random sets: mean / max R² |
|---:|---|---|---:|---:|---|---|---:|---|
| 8 | -0.187 [-0.666, -0.185] | +0.157 [-0.473, +0.314] | +0.846 | +0.992 | +0.0022 [+0.0017, +0.0026] | 0.060 [0.050, 0.067] | 0.007 | -0.195 / +0.151 |
| 16 | +0.054 [-0.142, +0.464] | +0.410 [+0.381, +0.527] | +0.877 | +0.992 | -0.0065 [-0.0087, -0.0043] | 0.064 [0.058, 0.073] | 0.007 | -0.126 / +0.359 |
| 32 | -0.146 [-2.749, +0.391] | +0.025 [-2.194, +0.580] | +0.372 | +0.991 | -0.0081 [-0.0162, -0.0000] | 0.092 [0.062, 0.136] | 0.008 | +0.068 / +0.471 |
| 64 | +0.832 [+0.749, +0.836] | +0.880 [+0.749, +0.912] | +0.318 | +0.982 | -0.0121 [-0.0127, -0.0116] | 0.086 [0.079, 0.098] | 0.013 | +0.447 / +0.753 |
| 96 | +0.977 [+0.970, +0.997] | +0.982 [+0.978, +1.000] | -0.273 | +0.988 | -0.0045 [-0.0126, +0.0036] | 0.083 [0.059, 0.119] | 0.012 | +0.845 / +0.958 |

**Reading:** no steady gain with set size (R² top64 − top16 +0.704 [+0.285, +0.978], monotone from k = 8: False); interaction neither large nor small by the frozen bounds.

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 5.72e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 2.86e-06
- accounting_max_abs: 5.94e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 2.384185791015625e-06, 'direct_person_margin': 4.0531158447265625e-06, 'via53_dw': 0.0, 'via53_person_margin': 0.0, 'compared_configs': 44}
- full_window_patch_vs_full_map_edit: 2.86102294921875e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

