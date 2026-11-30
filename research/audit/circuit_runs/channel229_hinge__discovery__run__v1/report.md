# channel229_hinge v1: run on `discovery` (v1)

**Question.** When upstream inputs 53 and 72 are swapped from a donor cell into a recipient cell, does adding their
single-swap changes at channel 229's pre-ReLU6 gate and then applying ReLU6 predict channel 229's contribution to
the type-5 width offset under the joint swap better than adding the two single-swap contributions?

Status: reproduction of a frozen, already scored test

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 9.26e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.055 <= 0.15)**; gate tolerance passed.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope of the rule.** The rule predicts the traced channel's route only. Mean |joint − 53 − 72| in `into_inactive`: traced channel 0.0356, full head output 0.1240. The rest of the head-level interaction comes from other channels and is accounted for exactly (item 1) but not predicted by this rule.

## Split and provenance

- discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched far-background pairs, both directions (research/audit/upstream_swap_pilot.json) (reserved: False)
- units 3524, images 46
- artifacts: `research/audit/upstream_swap_pilot.json` 47f31a65e072, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/channel229_hinge.toml` sha256 5612eb2d9095; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Signal path (traced channel, fixed recipient cell and anchor)

Direction `into_inactive`, readout `dw`, 1762 units. Each value is an image-weighted mean change from the unit's baseline. The last column is the mean |joint − (53) − (72)|: where the two inputs stop adding.

```text
stage                          53 only     72 only       53+72     |J-A-B|
  | swap the donor's 3x3 window of the listed projection inputs into the recipient
upstream_window:53             +0.1722     +0.0000     +0.1722      0.0000
upstream_window:72             +0.0000     -0.0988     -0.0988      0.0000
  | 1x1 projection + BatchNorm (linear in the inputs)
projection_pre_hardswish       +0.0275     +0.0123     +0.0398      0.0000
  | Hardswish (curved: small interactions appear here)
hardswish                      +0.0123     +0.0054     +0.0179      0.0003
  | 3x3 depthwise conv + BatchNorm of the traced channel (linear in the feat0 window)
gate_pre_relu6                 +0.1764     +0.0743     +0.2551      0.0064
  | ReLU6 (hinge at 0 and 6: the large interaction lives here)
post_relu6                     +0.0374     +0.0165     +0.0696      0.0306
  | x fixed readout weight of the traced channel
contribution                   +0.0435     +0.0192     +0.0811      0.0356
  | + every other channel's contribution (exact sum) = measured head output change
head_output                    -0.6469     -0.2124     -0.8524      0.1240
```

## One worked pair

Image 128658, into_inactive, recipient (9, 2), donor (5, 3).

```text
baseline gate g0                       -0.6948   ReLU6(g0) = 0.0000
single-swap gate changes  a, b         +0.9625, +0.4115
rule: g0 + a + b                       +0.6792   ReLU6 = 0.6792
H = w (ReLU6(g0+a+b) - ReLU6(g0))      +1.1646 x (0.6792 - 0.0000) = +0.7910
A = measured single contributions      +0.3118 + +0.0000 = +0.3118
measured joint gate change             +1.3786   (eps = +0.0047)
measured joint traced contribution     +0.7964   |error| H 0.0054, A 0.4846
measured joint head output             -2.8641   = sum of all contributions -2.8641
```

## Largest counterexamples to the rule (informative primary units)

Units where the rule is worse than plain addition: 4 of 478.

| image | recipient | donor | g0 | a | b | eps | H | A | joint | |e_H| | |e_A| |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 168619 | (13, 5) | (9, 4) | -0.674 | +1.705 | +1.142 | +0.1213 | +2.5297 | +1.7443 | +2.6710 | 0.1413 | 0.9267 |
| 459634 | (14, 1) | (10, 0) | -1.565 | +1.218 | +0.652 | +0.1014 | +0.3545 | +0.0000 | +0.4726 | 0.1181 | 0.4726 |
| 168619 | (13, 2) | (9, 3) | -0.913 | +1.604 | +0.996 | +0.0945 | +1.9650 | +0.9014 | +2.0750 | 0.1100 | 1.1736 |
| 459634 | (13, 2) | (9, 3) | -1.503 | +0.981 | +1.367 | +0.0748 | +0.9850 | +0.0000 | +1.0720 | 0.0871 | 1.0720 |
| 136334 | (15, 1) | (11, 1) | -0.717 | +1.438 | +0.624 | +0.0564 | +1.5669 | +0.8405 | +1.6325 | 0.0657 | 0.7921 |

## Protocol decision

Frozen scorer `channel229_hinge_fresh.score_all`. Readout weights {'dw': 1.1646016836166382, 'dh': 0.8630371689796448}.

- informative pairs 478 in 46 images (of 1762 pairs, 46 images)
- MAE combined-then-ReLU6 +0.0071 [+0.0055, +0.0090]
- MAE plain addition +0.1295 [+0.1116, +0.1486]
- D -0.1223 [-0.1399, -0.1057]; Q +0.055 [+0.046, +0.065]
- verdict: **combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.055 <= 0.15)**; gate tolerance **passed**
- selection unchanged with joint values hidden and shuffled: True

| condition | informative / images | MAE combined | MAE plain | D | Q |
|---|---|---:|---:|---|---:|
| target:into_inactive:dw | 478 / 46 | 0.0071 | 0.1295 | -0.1223 [-0.1399, -0.1057] | 0.055 |
| target:into_inactive:dh | 478 / 46 | 0.0053 | 0.0959 | -0.0906 [-0.1036, -0.0783] | 0.055 |
| target:into_active:dw | 710 / 44 | 0.0004 | 0.1562 | -0.1558 [-0.1810, -0.1344] | 0.003 |
| target:into_active:dh | 710 / 44 | 0.0003 | 0.1158 | -0.1154 [-0.1341, -0.0996] | 0.003 |
| control:into_inactive:dw | 245 / 40 | 0.0014 | 0.0676 | -0.0661 [-0.0768, -0.0563] | 0.021 |
| control:into_inactive:dh | 245 / 40 | 0.0011 | 0.0501 | -0.0490 [-0.0569, -0.0417] | 0.021 |
| control:into_active:dw | 278 / 43 | 0.0004 | 0.0658 | -0.0654 [-0.0754, -0.0557] | 0.006 |
| control:into_active:dh | 278 / 43 | 0.0003 | 0.0487 | -0.0485 [-0.0559, -0.0413] | 0.006 |

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | -0.8524 | +0.0811 | 7.37e-06 |
| dh | -1.0382 | +0.0601 | 9.26e-06 |
| level0_offsets:t0:dx | +0.0302 | +0.0008 | 1.38e-06 |
| level0_offsets:t0:dy | +0.0908 | -0.0005 | 1.61e-06 |
| level0_offsets:t0:dw | -0.2335 | -0.0003 | 5.06e-06 |
| level0_offsets:t0:dh | -0.3871 | +0.0026 | 4.72e-06 |
| level0_offsets:t1:dx | -0.0123 | +0.0002 | 1.28e-06 |
| level0_offsets:t1:dy | -0.0449 | +0.0001 | 1.32e-06 |
| level0_offsets:t1:dw | +0.1023 | +0.0010 | 1.21e-06 |
| level0_offsets:t1:dh | -0.0229 | -0.0006 | 1.82e-06 |
| level0_offsets:t2:dx | +0.0116 | +0.0004 | 2.51e-06 |
| level0_offsets:t2:dy | +0.0442 | +0.0001 | 3.06e-06 |
| level0_offsets:t2:dw | -0.1694 | -0.0001 | 7.59e-06 |
| level0_offsets:t2:dh | -0.3495 | -0.0003 | 4.23e-06 |
| level0_offsets:t3:dx | +0.0696 | -0.0019 | 3.50e-06 |
| level0_offsets:t3:dy | +0.1281 | -0.0002 | 3.00e-06 |
| level0_offsets:t3:dw | -0.7278 | -0.0042 | 6.69e-06 |
| level0_offsets:t3:dh | -0.8223 | +0.0021 | 8.09e-06 |
| level0_offsets:t4:dx | +0.0104 | +0.0007 | 2.43e-06 |
| level0_offsets:t4:dy | +0.0249 | -0.0000 | 1.72e-06 |
| level0_offsets:t4:dw | -0.1421 | +0.0004 | 5.13e-06 |
| level0_offsets:t4:dh | -0.2784 | -0.0007 | 4.05e-06 |
| level0_offsets:t5:dx | +0.0305 | -0.0076 | 2.14e-06 |
| level0_offsets:t5:dy | +0.2833 | -0.0055 | 3.35e-06 |
| level0_offsets:t5:dw | -0.8524 | +0.0811 | 7.37e-06 |
| level0_offsets:t5:dh | -1.0382 | +0.0601 | 9.26e-06 |
| person_margin_t5 | +0.0353 | -0.0014 | 5.38e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.58e-06
- explicit_vs_real_reg_out: 5.72e-06
- explicit_vs_real_cls_out: 2.86e-06
- accounting_max_abs: 9.26e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched_units': 0, 'g0': 3.4570693969726562e-06, 'configs_compared': ['53', '72', '53+72', 'ctrl_40', 'ctrl_74', 'ctrl_40+74'], 'd_gate': 1.430511474609375e-06, 'route_dw': 6.941566965679158e-07, 'route_dh': 5.14410238849905e-07, 'total_dw': 6.67572021484375e-06, 'total_dh': 1.239776611328125e-05}

## Reproduction of the saved result (read only)

- reference `research/audit/channel229_hinge_discovery_smoke.json`: {'informative_pairs_equal_all_conditions': True, 'max_abs_diff_mae_D_Q': 2.9616281512281906e-07, 'reference_primary_verdict': 'combined-then-ReLU6 performed better; meets the proposed bar (Q = 0.055 <= 0.15)', 'reference_gate_tolerance_pass': True}
- protocol's stated discovery values: informative_pairs 478, informative_images 46, mae_combined 0.0071, mae_plain 0.1295, D -0.1223, Q 0.0552
- records-only scoring of the saved rows, max abs difference 7.35e-06
- **reproduced: True**

