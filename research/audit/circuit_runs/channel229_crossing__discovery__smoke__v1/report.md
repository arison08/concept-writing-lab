# channel229_crossing v1: smoke on `discovery` (v1)

**Question.** If the swapped inputs are blended from the recipient's window toward the donor's window,
x(alpha) = (1 - alpha) x_recipient + alpha x_donor, does channel 229's pre-ReLU6 gate move along the straight line
between its alpha = 0 and alpha = 1 values closely enough that the line predicts where the gate crosses zero, i.e.
whether channel 229 is open or closed at each intermediate strength?

Status: new claim; bars set before measurement

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 6.64e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **linear gate interpolation predicts the open/closed state (changed-state fraction 0.0067, upper bound 0.0133 <= 0.02)**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope of the rule.** It predicts the traced channel's pre-ReLU6 gate at intermediate swap strengths from the two endpoint gates, and the open/closed state that follows (open = gate above the threshold). The downstream route is a secondary comparison; the head output is accounted for exactly (item 1) but not predicted.

## Split and provenance

- discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched far-background pairs, both directions (research/audit/upstream_swap_pilot.json) (reserved: False)
- units 172, images 2, limited to 2 images
- artifacts: `research/audit/upstream_swap_pilot.json` 47f31a65e072, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/channel229_crossing.toml` sha256 b5c1100e8f8c; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Signal path along the swap strength (traced channel, fixed recipient cell and anchor)

Series `53+72`, direction `into_inactive`, 86 units. Each value is an image-weighted mean change from the baseline at strength α; the last column is the mean |Y(α) − α·Y(1)| over the intermediate strengths, i.e. how far each stage bends away from a straight line in α.

```text
stage                                        α=0    α=0.25     α=0.5    α=0.75       α=1      bend
  | swap the donor's 3x3 window of the listed projection inputs into the recipient
upstream_window:53                       +0.0000   +0.0733   +0.1466   +0.2200   +0.2933    0.0000
upstream_window:72                       +0.0000   -0.0819   -0.1637   -0.2456   -0.3275    0.0000
  | 1x1 projection + BatchNorm (linear in the inputs)
projection_pre_hardswish                 +0.0000   +0.0169   +0.0338   +0.0507   +0.0676    0.0000
projection_pre_hardswish_window_mean     +0.0000   +0.0086   +0.0172   +0.0257   +0.0343    0.0000
  | Hardswish (curved: small interactions appear here)
hardswish                                +0.0000   +0.0080   +0.0162   +0.0246   +0.0331    0.0003
hardswish_window_mean                    +0.0000   +0.0039   +0.0078   +0.0119   +0.0160    0.0001
  | 3x3 depthwise conv + BatchNorm of the traced channel (linear in the feat0 window)
gate_pre_relu6                           +0.0000   +0.1103   +0.2224   +0.3364   +0.4523    0.0031
  | ReLU6 (hinge at 0 and 6: the large interaction lives here)
post_relu6                               +0.0000   +0.0035   +0.0406   +0.0870   +0.1377    0.0251
  | x fixed readout weight of the traced channel
contribution                             +0.0000   +0.0040   +0.0473   +0.1014   +0.1604    0.0293
  | + every other channel's contribution (exact sum) = measured head output change
head_output                              +0.0000   -0.4402   -0.8529   -1.2337   -1.5980    0.0699
```

## One worked unit (a straddling pair whose predicted crossing is nearest α = 0.5)

Image 3255, into_inactive, recipient (3, 7), donor (3, 8). Endpoint gates g(0) = -0.1752, g(1) = +0.1801; predicted crossing α* = (0 − g(0)) / (g(1) − g(0)) = 0.4931.

```text
     α    g pred    g meas     error  open pred  open meas  route rule  route lin  route meas
  0.25   -0.0864   -0.0874   -0.0010      False      False     +0.0000    +0.0524     +0.0000
   0.5   +0.0025   +0.0012   -0.0013       True       True     +0.0029    +0.1049     +0.0013
  0.75   +0.0913   +0.0903   -0.0010       True       True     +0.1063    +0.1573     +0.1052
```

route rule = w·(ReLU6(g pred) − ReLU6(g(0))); route lin = α·route(1).

## Largest gate errors (primary condition)

| image | recipient | donor | g(0) | g(1) | α | g pred | g meas | error | open pred | open meas |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 3255 | (16, 11) | (15, 7) | -0.071 | +1.404 | 0.5 | +0.6668 | +0.6415 | -0.0252 | True | True |
| 3255 | (16, 11) | (15, 7) | -0.071 | +1.404 | 0.25 | +0.2981 | +0.2791 | -0.0189 | True | True |
| 3255 | (16, 11) | (15, 7) | -0.071 | +1.404 | 0.75 | +1.0354 | +1.0165 | -0.0189 | True | True |
| 3255 | (15, 5) | (14, 6) | -0.471 | +0.825 | 0.5 | +0.1773 | +0.1599 | -0.0174 | True | True |
| 3255 | (16, 5) | (15, 6) | -0.431 | +0.459 | 0.5 | +0.0142 | -0.0014 | -0.0157 | True | False |

## Points where the predicted open/closed state is wrong (primary condition)

| image | recipient | donor | g(0) | g(1) | α | g pred | g meas | error | open pred | open meas |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 3255 | (16, 5) | (15, 6) | -0.431 | +0.459 | 0.5 | +0.0142 | -0.0014 | -0.0157 | True | False |

## Protocol decision

Verdict on the primary condition: **linear gate interpolation predicts the open/closed state (changed-state fraction 0.0067, upper bound 0.0133 <= 0.02)**

| series:direction | units / images | straddling units | gate MAE | gate signed error | max |error| | state changes (all / straddling points) | changed fraction among straddling points | route MAE rule | route MAE linear |
|---|---|---:|---|---|---:|---|---|---|---|
| 53+72:into_inactive | 86 / 2 | 26 | +0.0031 [+0.0024, +0.0037] | -0.0031 [-0.0037, -0.0024] | 0.0252 | 1 / 1 (of 258 / 78) | +0.0067 [+0.0000, +0.0133] | +0.0009 [+0.0008, +0.0011] | +0.0293 [+0.0222, +0.0364] |
| 53+72:into_active | 86 / 2 | 34 | +0.0028 [+0.0022, +0.0035] | -0.0028 [-0.0035, -0.0022] | 0.0252 | 1 / 1 (of 258 / 102) | +0.0098 [+0.0098, +0.0098] | +0.0029 [+0.0026, +0.0033] | +0.0196 [+0.0026, +0.0367] |
| 53:into_inactive | 86 / 2 | 16 | +0.0013 [+0.0012, +0.0014] | -0.0013 [-0.0014, -0.0012] | 0.0108 | 0 / 0 (of 258 / 48) | +0.0000 [+0.0000, +0.0000] | +0.0001 [+0.0000, +0.0003] | +0.0054 [+0.0000, +0.0108] |
| 53:into_active | 86 / 2 | 12 | +0.0012 [+0.0011, +0.0012] | -0.0012 [-0.0012, -0.0011] | 0.0108 | 1 / 1 (of 258 / 36) | +0.0278 [+0.0278, +0.0278] | +0.0013 [+0.0012, +0.0014] | +0.0051 [+0.0014, +0.0088] |
| 72:into_inactive | 86 / 2 | 15 | +0.0010 [+0.0008, +0.0013] | -0.0010 [-0.0013, -0.0008] | 0.0059 | 0 / 0 (of 258 / 45) | +0.0000 [+0.0000, +0.0000] | +0.0003 [+0.0001, +0.0004] | +0.0190 [+0.0076, +0.0304] |
| 72:into_active | 86 / 2 | 14 | +0.0008 [+0.0004, +0.0011] | -0.0008 [-0.0011, -0.0004] | 0.0059 | 3 / 3 (of 258 / 42) | +0.0714 [+0.0714, +0.0714] | +0.0008 [+0.0005, +0.0012] | +0.0048 [+0.0005, +0.0090] |

Signed gate error by strength and state changes by strength: 53+72:into_inactive: {'0.25': -0.0033360958792442497, '0.5': -0.004448153944902642, '0.75': -0.0033361180577167245} / {'0.25': 0, '0.5': 1, '0.75': 0}; 53+72:into_active: {'0.25': -0.003091657231020373, '0.5': -0.004122221885725509, '0.75': -0.0030916787164155827} / {'0.25': 1, '0.5': 0, '0.75': 0}; 53:into_inactive: {'0.25': -0.0011012509118678959, '0.5': -0.0014683368594147438, '0.75': -0.0011012398226316585} / {'0.25': 0, '0.5': 0, '0.75': 0}; 53:into_active: {'0.25': -0.0010324323246645372, '0.5': -0.0013765668453172195, '0.75': -0.0010324326712031697} / {'0.25': 0, '0.5': 1, '0.75': 0}; 72:into_inactive: {'0.25': -0.001135559102823568, '0.5': -0.0015140990185183148, '0.75': -0.0011355947963027067} / {'0.25': 0, '0.5': 0, '0.75': 0}; 72:into_active: {'0.25': -0.0010062253405881483, '0.5': -0.0013416482265605483, '0.75': -0.0010062353902084882} / {'0.25': 1, '0.5': 1, '0.75': 1}
Gate change at strength 0 (must be 0): max 0.0e+00.

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | -1.5980 | +0.1604 | 5.32e-06 |
| dh | -2.1603 | +0.1188 | 6.64e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 7.63e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 1.91e-06
- accounting_max_abs: 6.64e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched_units': 0, 'g0': 2.562999725341797e-06, 'configs_compared': ['53', '72', '53+72'], 'd_gate': 7.152557373046875e-07, 'route_dw': 5.553253572543326e-07, 'route_dh': 4.11528191079924e-07, 'total_dw': 5.7220458984375e-06, 'total_dh': 6.67572021484375e-06}
- full_map_vs_local: 2.86102294921875e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

