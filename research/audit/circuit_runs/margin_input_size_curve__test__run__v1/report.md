# margin_input_size_curve v1: run on `test` (v1)

**Question.** Does increasing the number of frozen ranked inputs recover the full per-cell margin response,
and is the response left over after adding each set and its complement large enough to explain the shortfall?

Status: post hoc extension on the previously scored test windows; ranking unchanged

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.74e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **steady gain with set size (R² top64 − top16 +0.624 [+0.542, +0.715], monotone from k = 8: True); interaction neither large nor small by the frozen bounds**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** A follow-up on previously exposed test images (the nested-set test already scored them), so it describes rather than confirms. It separates two explanations for that test's shortfall: a response spread across many inputs (steady gain with set size, ranked sets no better than random ones) versus groups of inputs that act together (large set × complement interaction). Final detections are outside the claim.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 99, images 19
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_input_size_curve.toml` sha256 f39f6d016e34; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (follow-up on exposed test images)

99 cells in 19 images; frozen ranking `research/audit/circuit_runs/margin_input_ranking__rank__run__v1` (disjoint image group: True). Full-edit person_margin_t5 contrast -0.0045 [-0.0479, +0.0392], mean |full| +0.1217 [+0.0950, +0.1496].

1. **Spread across many inputs?** Yes: steady gain with set size. Pooled R² gain from top16 to top64: +0.624 [+0.542, +0.715]; within-image +0.640 [+0.552, +0.746]; monotone from k = 8: True. Fraction of same-size random sets at least as good as the ranked set, by size: {'8': 0.7, '16': 0.05, '32': 0.0, '64': 0.0, '96': 0.0} (near 0.5 means set size, not the ranking, does the work).
2. **Did single-input ranking miss groups that work together?** The interaction is neither large nor small by the frozen bounds. Interaction relative size (mean |F − S − C| / mean |F|) by k: 8: 0.094 [0.064, 0.133], 16: 0.135 [0.087, 0.220], 32: 0.149 [0.090, 0.257], 64: 0.144 [0.093, 0.229], 96: 0.085 [0.061, 0.117].

## R² of the ranked set against the full edit, by set size

Bars: pooled R² of the ranked set (#) and the mean of same-size random sets (.), from 0 to 1.

```text
   k   ranked  within  random  0                                       1
   8   +0.060  +0.033  +0.100  ###..····································
  16   +0.274  +0.274  +0.156  ###########······························
  32   +0.535  +0.573  +0.290  ######################···················
  64   +0.889  +0.909  +0.564  ####################################·····
  96   +0.972  +0.978  +0.861  #######################################··
```

## Set, complement and interaction

| k | ranked R² [CI] | within [CI] | complement R² | S + C R² | interaction mean [CI] | mean abs interaction / mean abs F [CI] | interaction variance share | random sets: mean / max R² |
|---:|---|---|---:|---:|---|---|---:|---|
| 8 | +0.060 [-0.102, +0.162] | +0.033 [-0.147, +0.145] | +0.789 | +0.976 | -0.0019 [-0.0061, +0.0020] | 0.094 [0.064, 0.133] | 0.024 | +0.100 / +0.190 |
| 16 | +0.274 [+0.148, +0.361] | +0.274 [+0.129, +0.371] | +0.718 | +0.970 | -0.0062 [-0.0144, -0.0000] | 0.135 [0.087, 0.220] | 0.030 | +0.156 / +0.295 |
| 32 | +0.535 [+0.209, +0.701] | +0.573 [+0.257, +0.728] | +0.389 | +0.981 | -0.0050 [-0.0150, +0.0020] | 0.149 [0.090, 0.257] | 0.019 | +0.290 / +0.408 |
| 64 | +0.889 [+0.844, +0.913] | +0.909 [+0.856, +0.936] | +0.195 | +0.980 | -0.0045 [-0.0115, +0.0013] | 0.144 [0.093, 0.229] | 0.020 | +0.564 / +0.686 |
| 96 | +0.972 [+0.953, +0.980] | +0.978 [+0.960, +0.985] | +0.042 | +0.994 | -0.0038 [-0.0087, +0.0001] | 0.085 [0.061, 0.117] | 0.006 | +0.861 / +0.923 |

**Reading:** steady gain with set size (R² top64 − top16 +0.624 [+0.542, +0.715], monotone from k = 8: True); interaction neither large nor small by the frozen bounds.

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.58e-06
- explicit_vs_real_reg_out: 4.77e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 6.74e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 3.814697265625e-06, 'direct_person_margin': 6.9141387939453125e-06, 'via53_dw': 0.0, 'via53_person_margin': 0.0, 'compared_configs': 396}

