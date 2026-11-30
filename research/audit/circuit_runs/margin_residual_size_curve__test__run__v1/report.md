# margin_residual_size_curve v1: run on `test` (v1)

**Question.** Does increasing the number of frozen ranked inputs recover the full per-cell margin response,
and is the response left over after adding each set and its complement large enough to explain the shortfall?

Status: post hoc extension on the previously scored test windows; ranking chosen on the rank group by fixed-coefficient residual reduction

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.97e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **steady gain with set size (R² top64 − top16 +0.336 [+0.181, +0.430], monotone from k = 8: True); interaction neither large nor small by the frozen bounds**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope.** A follow-up on previously exposed test images (the nested-set test already scored them), so it describes rather than confirms. It separates two explanations for that test's shortfall: a response spread across many inputs (steady gain with set size, ranked sets no better than random ones) versus groups of inputs that act together (large set × complement interaction). Final detections are outside the claim.

## Split and provenance

- previously used natural-texture windows: 184 cells in 38 images from natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; boundary-pilot images, COCO val2017 [2900:3000]) (reserved: False)
- units 99, images 19
- artifacts: `research/audit/natural_orientation_phase_control_v1.json` e396652b331c, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/margin_residual_size_curve.toml` sha256 dce2405ab6bb; code 14 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (follow-up on exposed test images)

99 cells in 19 images; frozen ranking `research/audit/circuit_runs/margin_residual_ranking__rank__run__v1` (disjoint image group: True). Full-edit person_margin_t5 contrast -0.0045 [-0.0479, +0.0392], mean |full| +0.1217 [+0.0950, +0.1496].

1. **Spread across many inputs?** Yes: steady gain with set size. Pooled R² gain from top16 to top64: +0.336 [+0.181, +0.430]; within-image +0.321 [+0.153, +0.404]; monotone from k = 8: True. Fraction of same-size random sets at least as good as the ranked set, by size: {'8': 0.95, '16': 0.25, '32': 0.1, '64': 0.65, '96': 0.9} (near 0.5 means set size, not the ranking, does the work).
2. **Did single-input ranking miss groups that work together?** The interaction is neither large nor small by the frozen bounds. Interaction relative size (mean |F − S − C| / mean |F|) by k: 8: 0.066 [0.048, 0.092], 16: 0.107 [0.070, 0.165], 32: 0.114 [0.071, 0.180], 64: 0.133 [0.077, 0.236], 96: 0.098 [0.076, 0.129].

## R² of the ranked set against the full edit, by set size

Bars: pooled R² of the ranked set (#) and the mean of same-size random sets (.), from 0 to 1.

```text
   k   ranked  within  random  0                                       1
   8   -0.009  -0.037  +0.100  #....····································
  16   +0.202  +0.217  +0.156  #########································
  32   +0.396  +0.445  +0.290  ################·························
  64   +0.547  +0.553  +0.564  ######################.··················
  96   +0.769  +0.751  +0.861  ###############################....······
```

## Set, complement and interaction

| k | ranked R² [CI] | within [CI] | complement R² | S + C R² | interaction mean [CI] | mean abs interaction / mean abs F [CI] | interaction variance share | random sets: mean / max R² |
|---:|---|---|---:|---:|---|---|---:|---|
| 8 | -0.009 [-0.097, +0.125] | -0.037 [-0.117, +0.132] | +0.883 | +0.995 | -0.0030 [-0.0051, -0.0008] | 0.066 [0.048, 0.092] | 0.004 | +0.100 / +0.190 |
| 16 | +0.202 [+0.099, +0.339] | +0.217 [+0.122, +0.399] | +0.810 | +0.990 | -0.0043 [-0.0084, -0.0008] | 0.107 [0.070, 0.165] | 0.009 | +0.156 / +0.295 |
| 32 | +0.396 [+0.219, +0.507] | +0.445 [+0.289, +0.565] | +0.721 | +0.983 | -0.0031 [-0.0090, +0.0022] | 0.114 [0.071, 0.180] | 0.017 | +0.290 / +0.408 |
| 64 | +0.547 [+0.393, +0.651] | +0.553 [+0.428, +0.661] | +0.587 | +0.979 | -0.0073 [-0.0164, -0.0006] | 0.133 [0.077, 0.236] | 0.020 | +0.564 / +0.686 |
| 96 | +0.769 [+0.631, +0.862] | +0.751 [+0.597, +0.853] | +0.305 | +0.986 | -0.0028 [-0.0064, +0.0007] | 0.098 [0.076, 0.129] | 0.014 | +0.861 / +0.923 |

**Reading:** steady gain with set size (R² top64 − top16 +0.336 [+0.181, +0.430], monotone from k = 8: True); interaction neither large nor small by the frozen bounds.

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.58e-06
- explicit_vs_real_reg_out: 4.77e-06
- explicit_vs_real_cls_out: 3.81e-06
- accounting_max_abs: 6.97e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched': 0, 'rms': 0.0, 'range_error': 0.0, 'direct_dw': 3.814697265625e-06, 'direct_person_margin': 6.9141387939453125e-06, 'via53_dw': 0.0, 'via53_person_margin': 0.0, 'compared_configs': 396}

