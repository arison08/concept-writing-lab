# channel229_crossing v1: run on `discovery` (v1)

**Question.** If the swapped inputs are blended from the recipient's window toward the donor's window,
x(alpha) = (1 - alpha) x_recipient + alpha x_donor, does channel 229's pre-ReLU6 gate move along the straight line
between its alpha = 0 and alpha = 1 values closely enough that the line predicts where the gate crosses zero, i.e.
whether channel 229 is open or closed at each intermediate strength?

Status: new claim; bars set before measurement

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 9.58e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **linear gate interpolation predicts the open/closed state (changed-state fraction 0.0102, upper bound 0.0173 <= 0.02)**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope of the rule.** It predicts the traced channel's pre-ReLU6 gate at intermediate swap strengths from the two endpoint gates, and the open/closed state that follows (open = gate above the threshold). The downstream route is a secondary comparison; the head output is accounted for exactly (item 1) but not predicted.

## Split and provenance

- discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched far-background pairs, both directions (research/audit/upstream_swap_pilot.json) (reserved: False)
- units 3524, images 46
- artifacts: `research/audit/upstream_swap_pilot.json` 47f31a65e072, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/channel229_crossing.toml` sha256 b5c1100e8f8c; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Signal path along the swap strength (traced channel, fixed recipient cell and anchor)

Series `53+72`, direction `into_inactive`, 1762 units. Each value is an image-weighted mean change from the baseline at strength α; the last column is the mean |Y(α) − α·Y(1)| over the intermediate strengths, i.e. how far each stage bends away from a straight line in α.

```text
stage                                        α=0    α=0.25     α=0.5    α=0.75       α=1      bend
  | swap the donor's 3x3 window of the listed projection inputs into the recipient
upstream_window:53                       +0.0000   +0.0430   +0.0861   +0.1291   +0.1722    0.0000
upstream_window:72                       +0.0000   -0.0247   -0.0494   -0.0741   -0.0988    0.0000
  | 1x1 projection + BatchNorm (linear in the inputs)
projection_pre_hardswish                 +0.0000   +0.0099   +0.0199   +0.0298   +0.0398    0.0000
projection_pre_hardswish_window_mean     +0.0000   +0.0038   +0.0077   +0.0115   +0.0153    0.0000
  | Hardswish (curved: small interactions appear here)
hardswish                                +0.0000   +0.0043   +0.0088   +0.0133   +0.0179    0.0002
hardswish_window_mean                    +0.0000   +0.0015   +0.0030   +0.0046   +0.0063    0.0001
  | 3x3 depthwise conv + BatchNorm of the traced channel (linear in the feat0 window)
gate_pre_relu6                           +0.0000   +0.0605   +0.1232   +0.1881   +0.2551    0.0036
  | ReLU6 (hinge at 0 and 6: the large interaction lives here)
post_relu6                               +0.0000   +0.0044   +0.0180   +0.0399   +0.0696    0.0140
  | x fixed readout weight of the traced channel
contribution                             +0.0000   +0.0052   +0.0210   +0.0465   +0.0811    0.0163
  | + every other channel's contribution (exact sum) = measured head output change
head_output                              +0.0000   -0.2037   -0.4152   -0.6323   -0.8524    0.0679
```

## One worked unit (a straddling pair whose predicted crossing is nearest α = 0.5)

Image 459634, into_inactive, recipient (17, 2), donor (17, 3). Endpoint gates g(0) = -0.2284, g(1) = +0.2285; predicted crossing α* = (0 − g(0)) / (g(1) − g(0)) = 0.4998.

```text
     α    g pred    g meas     error  open pred  open meas  route rule  route lin  route meas
  0.25   -0.1142   -0.1156   -0.0014      False      False     +0.0000    +0.0665     +0.0000
   0.5   +0.0001   -0.0018   -0.0019       True      False     +0.0001    +0.1331     +0.0000
  0.75   +0.1143   +0.1129   -0.0014       True       True     +0.1331    +0.1996     +0.1314
```

route rule = w·(ReLU6(g pred) − ReLU6(g(0))); route lin = α·route(1).

## Largest gate errors (primary condition)

| image | recipient | donor | g(0) | g(1) | α | g pred | g meas | error | open pred | open meas |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 325031 | (16, 18) | (12, 19) | -4.670 | -2.826 | 0.5 | -3.7480 | -3.8217 | -0.0737 | False | False |
| 168619 | (13, 5) | (9, 4) | -0.674 | +2.294 | 0.5 | +0.8096 | +0.7443 | -0.0653 | True | True |
| 168619 | (13, 2) | (9, 3) | -0.913 | +1.782 | 0.5 | +0.4343 | +0.3783 | -0.0560 | True | True |
| 325031 | (16, 18) | (12, 19) | -4.670 | -2.826 | 0.75 | -3.2868 | -3.3421 | -0.0553 | False | False |
| 325031 | (16, 18) | (12, 19) | -4.670 | -2.826 | 0.25 | -4.2091 | -4.2644 | -0.0553 | False | False |

## Points where the predicted open/closed state is wrong (primary condition)

| image | recipient | donor | g(0) | g(1) | α | g pred | g meas | error | open pred | open meas |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 3255 | (16, 5) | (15, 6) | -0.431 | +0.459 | 0.5 | +0.0142 | -0.0014 | -0.0157 | True | False |
| 67616 | (13, 8) | (12, 12) | -0.080 | +0.245 | 0.25 | +0.0012 | -0.0030 | -0.0042 | True | False |
| 173799 | (1, 1) | (1, 0) | -0.504 | +0.170 | 0.75 | +0.0011 | -0.0046 | -0.0057 | True | False |
| 181542 | (19, 0) | (19, 3) | -0.238 | +0.243 | 0.5 | +0.0027 | -0.0022 | -0.0049 | True | False |
| 214753 | (6, 4) | (3, 5) | -0.125 | +0.127 | 0.5 | +0.0010 | -0.0011 | -0.0021 | True | False |
| 311950 | (1, 5) | (0, 6) | -0.070 | +0.227 | 0.25 | +0.0040 | -0.0028 | -0.0068 | True | False |
| 367386 | (5, 7) | (5, 8) | -0.298 | +0.307 | 0.5 | +0.0041 | -0.0007 | -0.0048 | True | False |
| 426795 | (10, 15) | (6, 15) | -0.354 | +0.369 | 0.5 | +0.0078 | -0.0045 | -0.0123 | True | False |
| 459634 | (17, 2) | (17, 3) | -0.228 | +0.229 | 0.5 | +0.0001 | -0.0018 | -0.0019 | True | False |
| 474028 | (4, 1) | (4, 0) | -0.448 | +0.153 | 0.75 | +0.0027 | -0.0016 | -0.0043 | True | False |

## Protocol decision

Verdict on the primary condition: **linear gate interpolation predicts the open/closed state (changed-state fraction 0.0102, upper bound 0.0173 <= 0.02)**

| series:direction | units / images | straddling units | gate MAE | gate signed error | max |error| | state changes (all / straddling points) | changed fraction among straddling points | route MAE rule | route MAE linear |
|---|---|---:|---|---|---:|---|---|---|---|
| 53+72:into_inactive | 1762 / 46 | 407 | +0.0036 [+0.0031, +0.0042] | -0.0036 [-0.0042, -0.0031] | 0.0737 | 11 / 11 (of 5286 / 1221) | +0.0102 [+0.0043, +0.0173] | +0.0006 [+0.0005, +0.0008] | +0.0163 [+0.0131, +0.0199] |
| 53+72:into_active | 1762 / 46 | 655 | +0.0031 [+0.0026, +0.0037] | -0.0031 [-0.0037, -0.0026] | 0.0736 | 12 / 12 (of 5286 / 1965) | +0.0112 [+0.0020, +0.0283] | +0.0025 [+0.0021, +0.0029] | +0.0297 [+0.0247, +0.0353] |
| 53:into_inactive | 1762 / 46 | 317 | +0.0016 [+0.0014, +0.0019] | -0.0016 [-0.0019, -0.0014] | 0.0242 | 6 / 6 (of 5286 / 951) | +0.0050 [+0.0013, +0.0096] | +0.0002 [+0.0002, +0.0003] | +0.0083 [+0.0065, +0.0104] |
| 53:into_active | 1762 / 46 | 420 | +0.0015 [+0.0012, +0.0017] | -0.0015 [-0.0017, -0.0012] | 0.0242 | 6 / 6 (of 5286 / 1260) | +0.0116 [+0.0017, +0.0297] | +0.0013 [+0.0011, +0.0016] | +0.0143 [+0.0114, +0.0179] |
| 72:into_inactive | 1762 / 46 | 196 | +0.0011 [+0.0009, +0.0012] | -0.0011 [-0.0012, -0.0009] | 0.0240 | 2 / 2 (of 5286 / 588) | +0.0047 [+0.0000, +0.0136] | +0.0001 [+0.0001, +0.0001] | +0.0041 [+0.0028, +0.0057] |
| 72:into_active | 1762 / 46 | 304 | +0.0008 [+0.0007, +0.0010] | -0.0008 [-0.0010, -0.0007] | 0.0239 | 5 / 5 (of 5286 / 912) | +0.0032 [+0.0000, +0.0075] | +0.0008 [+0.0007, +0.0010] | +0.0078 [+0.0061, +0.0097] |

Signed gate error by strength and state changes by strength: 53+72:into_inactive: {'0.25': -0.003380081422889138, '0.5': -0.004506774035268691, '0.75': -0.0033800799006365755} / {'0.25': 2, '0.5': 7, '0.75': 2}; 53+72:into_active: {'0.25': -0.0029723070959362893, '0.5': -0.003963074385781564, '0.75': -0.002972308905725447} / {'0.25': 4, '0.5': 4, '0.75': 4}; 53:into_inactive: {'0.25': -0.0013735247405920342, '0.5': -0.0018313639246510863, '0.75': -0.0013735183978730245} / {'0.25': 2, '0.5': 4, '0.75': 0}; 53:into_active: {'0.25': -0.0012671790687234124, '0.5': -0.0016895685509845158, '0.75': -0.0012671788995842388} / {'0.25': 4, '0.5': 2, '0.75': 0}; 72:into_inactive: {'0.25': -0.00111292526717895, '0.5': -0.0014839065974741057, '0.75': -0.0011129282609423227} / {'0.25': 0, '0.5': 1, '0.75': 1}; 72:into_active: {'0.25': -0.0008998708408347053, '0.5': -0.0011998255664184606, '0.75': -0.0008998691494429694} / {'0.25': 2, '0.5': 2, '0.75': 1}
Gate change at strength 0 (must be 0): max 0.0e+00.

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | -0.8524 | +0.0811 | 7.37e-06 |
| dh | -1.0382 | +0.0601 | 9.58e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.11e-06
- explicit_vs_real_reg_out: 5.72e-06
- explicit_vs_real_cls_out: 2.86e-06
- accounting_max_abs: 9.58e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched_units': 0, 'g0': 3.4570693969726562e-06, 'configs_compared': ['53', '72', '53+72'], 'd_gate': 1.1920928955078125e-06, 'route_dw': 6.941566965679158e-07, 'route_dh': 5.14410238849905e-07, 'total_dw': 6.67572021484375e-06, 'total_dh': 1.239776611328125e-05}

