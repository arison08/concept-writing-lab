# toy_signed_paths v1: smoke on `toy` (v1)

**Question.** Do the runner's stages, accounting and rules reproduce the hand calculations: a path that stays off
contributes nothing, opposing paths reverse the sign, the in-place ReLU6 hook overwrites the pre-activation, and two
sub-threshold pushes on one gate interact only through ReLU6?

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 0.00e+00 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **all expectations met**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

## Split and provenance

- synthetic toy head, baseline input all zeros; no images (reserved: False)
- units 1, images 1
- artifacts: 
- protocol `research/circuit_protocols/toy_signed_paths.toml` sha256 996bea008e8a; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': None, 'bootstrap_reps': None}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Signal path (traced channel, fixed recipient cell and anchor)

Direction `toy`, readout `width`, 1 units. Each value is an image-weighted mean change from the unit's baseline. The last column is the mean |joint − (A) − (B)|: where the two inputs stop adding.

```text
stage                    A only      B only         A+B     |J-A-B|
  | set the 3x3 input window values
upstream_window:0       +0.3000     +0.3000     +0.6000      0.0000
  | 3x3 depthwise conv + BatchNorm
gate_pre_relu6          +0.3000     +0.3000     +0.6000      0.0000
  | ReLU6 (in place in the real module)
post_relu6              +0.0000     +0.0000     +0.1000      0.1000
  | x readout weight of the traced channel
contribution            +0.0000     +0.0000     +0.1000      0.1000
  | + the other channel (exact sum) = measured output change
head_output             +0.0000     +0.0000     +0.1000      0.1000
```

## One worked pair

Image 0, toy, recipient (2, 2), donor (2, 2).

```text
baseline gate g0                       -0.5000   ReLU6(g0) = 0.0000
single-swap gate changes  a, b         +0.3000, +0.3000
rule: g0 + a + b                       +0.1000   ReLU6 = 0.1000
H = w (ReLU6(g0+a+b) - ReLU6(g0))      +1.0000 x (0.1000 - 0.0000) = +0.1000
A = measured single contributions      +0.0000 + +0.0000 = +0.0000
measured joint gate change             +0.6000   (eps = +0.0000)
measured joint traced contribution     +0.1000   |error| H 0.0000, A 0.1000
measured joint head output             +0.1000   = sum of all contributions +0.1000
```

## Largest counterexamples to the rule (informative primary units)

Units where the rule is worse than plain addition: 0 of 1.

| image | recipient | donor | g0 | a | b | eps | H | A | joint | |e_H| | |e_A| |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | (2, 2) | (2, 2) | -0.500 | +0.300 | +0.300 | +0.0000 | +0.1000 | +0.0000 | +0.1000 | 0.0000 | 0.1000 |

## Protocol decision

| config | readout | quantity | expected | got | ok | note |
|---|---|---|---:|---:|---|---|
| weak | width | measured | +0.0000 | +0.0000 | yes | pre-activation rose to -0.25 but ReLU6 holds post at 0 |
| weak |  | uncloned_hook_value | +0.0000 | +0.0000 | yes | in-place ReLU6 overwrote the uncloned hook storage (true pre-activation -0.25) |
| pos | width | measured | +1.0000 | +1.0000 | yes |  |
| both | width | per_channel:0 | +1.0000 | +1.0000 | yes |  |
| both | width | per_channel:1 | -3.0000 | -3.0000 | yes |  |
| both | width | measured | -2.0000 | -2.0000 | yes | sign reversal: the positive path pushes +1, the total is -2 |
| both | width | accounting_error | +0.0000 | +0.0000 | yes |  |
| A+B | width | traced | +0.1000 | +0.1000 | yes | neither push opens the gate alone; together h0 = +0.1 |

Predictions on the toy unit: {'combined_then_relu6': 0.09999999999999987, 'plain_addition': 0.0}

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| width | +0.1000 | +0.1000 | 0.00e+00 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 0.00e+00
- explicit_vs_real_reg_out: 0.00e+00
- explicit_vs_real_cls_out: n/a for this model
- accounting_max_abs: 0.00e+00
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: 0.00e+00
- saved_record_comparison: {'note': 'no saved records for the toy'}
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

