# channel229_hinge v1: smoke on `discovery` (v1)

**Question.** When upstream inputs 53 and 72 are swapped from a donor cell into a recipient cell, does adding their
single-swap changes at channel 229's pre-ReLU6 gate and then applying ReLU6 predict channel 229's contribution to
the type-5 width offset under the joint swap better than adding the two single-swap contributions?

Status: reproduction of a frozen, already scored test

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.57e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.048 <= 0.15)**; gate tolerance passed.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope of the rule.** The rule predicts the traced channel's route only. Mean |joint − 53 − 72| in `into_inactive`: traced channel 0.0578, full head output 0.0899. The rest of the head-level interaction comes from other channels and is accounted for exactly (item 1) but not predicted by this rule.

## Split and provenance

- discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched far-background pairs, both directions (research/audit/upstream_swap_pilot.json) (reserved: False)
- units 172, images 2, limited to 2 images
- artifacts: `research/audit/upstream_swap_pilot.json` 47f31a65e072, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/channel229_hinge.toml` sha256 5612eb2d9095; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Signal path (traced channel, fixed recipient cell and anchor)

Direction `into_inactive`, readout `dw`, 86 units. Each value is an image-weighted mean change from the unit's baseline. The last column is the mean |joint − (53) − (72)|: where the two inputs stop adding.

```text
stage                          53 only     72 only       53+72     |J-A-B|
  | swap the donor's 3x3 window of the listed projection inputs into the recipient
upstream_window:53             +0.2933     +0.0000     +0.2933      0.0000
upstream_window:72             +0.0000     -0.3275     -0.3275      0.0000
  | 1x1 projection + BatchNorm (linear in the inputs)
projection_pre_hardswish       +0.0508     +0.0168     +0.0676      0.0000
  | Hardswish (curved: small interactions appear here)
hardswish                      +0.0249     +0.0078     +0.0331      0.0005
  | 3x3 depthwise conv + BatchNorm of the traced channel (linear in the feat0 window)
gate_pre_relu6                 +0.1976     +0.2511     +0.4523      0.0056
  | ReLU6 (hinge at 0 and 6: the large interaction lives here)
post_relu6                     +0.0215     +0.0715     +0.1377      0.0496
  | x fixed readout weight of the traced channel
contribution                   +0.0251     +0.0833     +0.1604      0.0578
  | + every other channel's contribution (exact sum) = measured head output change
head_output                    -0.7688     -0.8724     -1.5980      0.0899
```

## One worked pair

Image 3255, into_inactive, recipient (1, 1), donor (0, 3).

```text
baseline gate g0                       -0.2731   ReLU6(g0) = 0.0000
single-swap gate changes  a, b         +0.4895, -0.2390
rule: g0 + a + b                       -0.0227   ReLU6 = 0.0000
H = w (ReLU6(g0+a+b) - ReLU6(g0))      +1.1646 x (0.0000 - 0.0000) = +0.0000
A = measured single contributions      +0.2520 + +0.0000 = +0.2520
measured joint gate change             +0.2489   (eps = -0.0016)
measured joint traced contribution     +0.0000   |error| H 0.0000, A 0.2520
measured joint head output             -1.4646   = sum of all contributions -1.4646
```

## Largest counterexamples to the rule (informative primary units)

Units where the rule is worse than plain addition: 0 of 28.

| image | recipient | donor | g0 | a | b | eps | H | A | joint | |e_H| | |e_A| |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3255 | (16, 11) | (15, 7) | -0.071 | +0.991 | +0.440 | +0.0437 | +1.5844 | +1.5021 | +1.6352 | 0.0509 | 0.1331 |
| 3255 | (15, 5) | (14, 6) | -0.471 | +0.607 | +0.654 | +0.0343 | +0.9211 | +0.3731 | +0.9611 | 0.0399 | 0.5879 |
| 3255 | (16, 5) | (15, 6) | -0.431 | +0.540 | +0.321 | +0.0294 | +0.5008 | +0.1269 | +0.5349 | 0.0342 | 0.4081 |
| 3255 | (4, 5) | (4, 8) | -0.214 | +0.683 | +0.645 | +0.0290 | +1.2977 | +1.0486 | +1.3315 | 0.0338 | 0.2829 |
| 3255 | (6, 5) | (6, 8) | -0.327 | +0.496 | +0.518 | +0.0181 | +0.7995 | +0.4186 | +0.8206 | 0.0211 | 0.4020 |

## Protocol decision

Frozen scorer `channel229_hinge_fresh.score_all`. Readout weights {'dw': 1.1646016836166382, 'dh': 0.8630371689796448}.

- informative pairs 28 in 2 images (of 86 pairs, 2 images)
- MAE combined-then-ReLU6 +0.0069 [+0.0040, +0.0098]
- MAE plain addition +0.1420 [+0.1356, +0.1485]
- D -0.1352 [-0.1387, -0.1316]; Q +0.048 [+0.029, +0.066]
- verdict: **combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.048 <= 0.15)**; gate tolerance **passed**
- selection unchanged with joint values hidden and shuffled: True

| condition | informative / images | MAE combined | MAE plain | D | Q |
|---|---|---:|---:|---|---:|
| target:into_inactive:dw | 28 / 2 | 0.0069 | 0.1420 | -0.1352 [-0.1387, -0.1316] | 0.048 |
| target:into_inactive:dh | 28 / 2 | 0.0051 | 0.1053 | -0.1002 [-0.1028, -0.0975] | 0.048 |
| target:into_active:dw | 37 / 1 | 0.0003 | 0.1690 | -0.1687 [-0.1687, -0.1687] | 0.002 |
| target:into_active:dh | 37 / 1 | 0.0003 | 0.1253 | -0.1250 [-0.1250, -0.1250] | 0.002 |
| control:into_inactive:dw | 10 / 1 | 0.0011 | 0.0412 | -0.0402 [-0.0402, -0.0402] | 0.026 |
| control:into_inactive:dh | 10 / 1 | 0.0008 | 0.0305 | -0.0298 [-0.0298, -0.0298] | 0.026 |
| control:into_active:dw | 7 / 1 | 0.0000 | 0.0892 | -0.0892 [-0.0892, -0.0892] | 0.000 |
| control:into_active:dh | 7 / 1 | 0.0000 | 0.0661 | -0.0661 [-0.0661, -0.0661] | 0.000 |

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | -1.5980 | +0.1604 | 4.54e-06 |
| dh | -2.1603 | +0.1188 | 5.88e-06 |
| level0_offsets:t0:dx | +0.0834 | +0.0015 | 9.38e-07 |
| level0_offsets:t0:dy | +0.0934 | -0.0011 | 1.15e-06 |
| level0_offsets:t0:dw | -0.2075 | -0.0005 | 2.79e-06 |
| level0_offsets:t0:dh | -0.3744 | +0.0050 | 2.26e-06 |
| level0_offsets:t1:dx | +0.0162 | +0.0005 | 7.73e-07 |
| level0_offsets:t1:dy | -0.0078 | +0.0001 | 1.32e-06 |
| level0_offsets:t1:dw | +0.1566 | +0.0019 | 9.62e-07 |
| level0_offsets:t1:dh | -0.0442 | -0.0012 | 1.33e-06 |
| level0_offsets:t2:dx | -0.0117 | +0.0009 | 1.54e-06 |
| level0_offsets:t2:dy | +0.0453 | +0.0002 | 2.02e-06 |
| level0_offsets:t2:dw | -0.1442 | -0.0002 | 5.46e-06 |
| level0_offsets:t2:dh | -0.3658 | -0.0005 | 3.52e-06 |
| level0_offsets:t3:dx | +0.1498 | -0.0037 | 2.41e-06 |
| level0_offsets:t3:dy | +0.0966 | -0.0005 | 2.11e-06 |
| level0_offsets:t3:dw | -1.2820 | -0.0082 | 5.29e-06 |
| level0_offsets:t3:dh | -1.4594 | +0.0042 | 6.57e-06 |
| level0_offsets:t4:dx | +0.0051 | +0.0013 | 1.59e-06 |
| level0_offsets:t4:dy | +0.0016 | -0.0000 | 1.07e-06 |
| level0_offsets:t4:dw | -0.1147 | +0.0008 | 3.92e-06 |
| level0_offsets:t4:dh | -0.3092 | -0.0014 | 3.18e-06 |
| level0_offsets:t5:dx | +0.0129 | -0.0150 | 1.16e-06 |
| level0_offsets:t5:dy | +0.5004 | -0.0109 | 2.59e-06 |
| level0_offsets:t5:dw | -1.5980 | +0.1604 | 4.54e-06 |
| level0_offsets:t5:dh | -2.1603 | +0.1188 | 5.88e-06 |
| person_margin_t5 | -0.0325 | -0.0001 | 4.80e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.58e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 1.91e-06
- accounting_max_abs: 6.57e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched_units': 0, 'g0': 2.562999725341797e-06, 'configs_compared': ['53', '72', '53+72', 'ctrl_40', 'ctrl_74', 'ctrl_40+74'], 'd_gate': 1.1920928955078125e-06, 'route_dw': 5.553253572543326e-07, 'route_dh': 4.11528191079924e-07, 'total_dw': 5.7220458984375e-06, 'total_dh': 8.58306884765625e-06}
- full_map_vs_local: 2.86102294921875e-06
- agreement_with_frozen_measure_image: 3.814697265625e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

