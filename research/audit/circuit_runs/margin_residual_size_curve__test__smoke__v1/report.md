# margin_residual_size_curve v1: smoke on `test` (v1)

**Question.** Does increasing the number of frozen ranked inputs recover the full per-cell margin response,
and is the response left over after adding each set and its complement large enough to explain the shortfall?

Status: post hoc extension on the previously scored test windows; ranking chosen on the rank group by fixed-coefficient residual reduction

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 5.94e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **no steady gain with set size (R² top64 − top16 +0.389 [-0.321, +0.807], monotone from k = 8: True); interaction neither large nor small by the frozen bounds**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** A follow-up on previously exposed test images (the nested-set test already scored them), so it describes rather than confirms. It separates two explanations for that test's shortfall: a response spread across many inputs (steady gain with set size, ranked sets no better than random ones) versus groups of inputs that act together (large set × complement interaction). Final detections are outside the claim.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 11, images 2, limited to 2 images
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_residual_size_curve.toml` sha256 dce2405ab6bb; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (follow-up on exposed test images)

11 cells in 2 images; frozen ranking `research/audit/circuit_runs/margin_residual_ranking__rank__run__v1` (disjoint image group: True). Full-edit person_margin_t5 contrast +0.0806 [+0.0298, +0.1315], mean |full| +0.1465 [+0.1192, +0.1737].

1. **Spread across many inputs?** Not by the frozen rule. Pooled R² gain from top16 to top64: +0.389 [-0.321, +0.807]; within-image +0.286 [-0.062, +0.475]; monotone from k = 8: True. Fraction of same-size random sets at least as good as the ranked set, by size: {'8': 0.6, '16': 0.45, '32': 0.45, '64': 0.45, '96': 0.55} (near 0.5 means set size, not the ranking, does the work).
2. **Did single-input ranking miss groups that work together?** The interaction is neither large nor small by the frozen bounds. Interaction relative size (mean |F − S − C| / mean |F|) by k: 8: 0.063 [0.058, 0.067], 16: 0.061 [0.039, 0.076], 32: 0.054 [0.047, 0.065], 64: 0.120 [0.073, 0.188], 96: 0.096 [0.055, 0.155].

## R² of the ranked set against the full edit, by set size

Bars: pooled R² of the ranked set (#) and the mean of same-size random sets (.), from 0 to 1.

```text
   k   ranked  within  random  0                                       1
   8   -0.208  +0.118  -0.195  #········································
  16   -0.022  +0.290  -0.126  #········································
  32   +0.102  +0.484  +0.068  #####····································
  64   +0.517  +0.658  +0.447  #####################····················
  96   +0.855  +0.850  +0.845  ###################################······
```

## Set, complement and interaction

| k | ranked R² [CI] | within [CI] | complement R² | S + C R² | interaction mean [CI] | mean abs interaction / mean abs F [CI] | interaction variance share | random sets: mean / max R² |
|---:|---|---|---:|---:|---|---|---:|---|
| 8 | -0.208 [-0.333, -0.184] | +0.118 [-0.151, +0.185] | +0.957 | +0.992 | +0.0003 [-0.0055, +0.0061] | 0.063 [0.058, 0.067] | 0.008 | -0.195 / +0.151 |
| 16 | -0.022 [-0.229, +0.402] | +0.290 [+0.261, +0.409] | +0.884 | +0.994 | -0.0012 [-0.0024, -0.0001] | 0.061 [0.039, 0.076] | 0.006 | -0.126 / +0.359 |
| 32 | +0.102 [-0.524, +0.170] | +0.484 [+0.477, +0.512] | +0.708 | +0.996 | +0.0008 [-0.0025, +0.0040] | 0.054 [0.047, 0.065] | 0.004 | +0.068 / +0.471 |
| 64 | +0.517 [+0.081, +0.578] | +0.658 [+0.347, +0.736] | +0.623 | +0.982 | -0.0117 [-0.0191, -0.0042] | 0.120 [0.073, 0.188] | 0.015 | +0.447 / +0.753 |
| 96 | +0.855 [+0.354, +0.966] | +0.850 [+0.369, +0.970] | +0.084 | +0.991 | -0.0079 [-0.0168, +0.0009] | 0.096 [0.055, 0.155] | 0.008 | +0.845 / +0.958 |

**Reading:** no steady gain with set size (R² top64 − top16 +0.389 [-0.321, +0.807], monotone from k = 8: True); interaction neither large nor small by the frozen bounds.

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

