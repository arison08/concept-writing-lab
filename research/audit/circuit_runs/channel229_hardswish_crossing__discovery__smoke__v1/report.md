# channel229_hardswish_crossing v1: smoke on `discovery` (v1)

**Question.** At the intermediate fractional-swap strengths of channel229_crossing, does interpolating channel 229's
projection value at each of the nine 3x3 window positions, applying Hardswish to each, and passing them through the
depthwise kernel and BatchNorm predict the measured pre-ReLU6 gate, and its open/closed state, where the straight
line between endpoint gates missed?

Status: new claim; bars set before the projection windows were recorded

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 5.32e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **the Hardswish composition accounts for the straight line's errors: gate MAE upper bound 9.8e-08 <= 0.0001, 1 of 1 wrong states fixed, 0 new**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope of the rule.** It predicts channel 229's local pre-ReLU6 gate, and the open/closed state, at intermediate swap strengths: interpolate the projection at each of the nine window positions, apply Hardswish, then the depthwise kernel and BatchNorm. Nothing is fitted. Full-head width is accounted for exactly (item 1) but not predicted, and final detections are outside the claim.

## Split and provenance

- discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched far-background pairs, both directions (research/audit/upstream_swap_pilot.json) (reserved: False)
- units 172, images 2, limited to 2 images
- artifacts: `research/audit/upstream_swap_pilot.json` 47f31a65e072, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/channel229_hardswish_crossing.toml` sha256 3f5c91b073aa; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (primary condition: 53+72, into_inactive)

Prediction inputs: the two endpoint projection windows (α = 0, 1), the border mask and the frozen kernel and folded BatchNorm only. Leakage check (intermediate replay fields set to NaN): max change 0.0e+00, all finite True. Scored against research/audit/circuit_runs/channel229_crossing__discovery__run__v1/records.jsonl.gz (saved gates; read only).

1. **Wrong-state predictions.** The straight line had 1 (the saved crossing run reported 11). The Hardswish rule fixes **1** of them and introduces **0** new ones (0 wrong states in total).
2. **Does the predicted correction match the measured gate error?** Correlation 1.000000, slope through the origin 0.999997, mean signed residual +1.2e-08 (a wrong folded bias would show as a constant offset), largest residual 4.2e-07 against a mean measured line error 0.0037. On the ten largest line errors the residuals are listed below. Padding: 18 points come from border recipients; their largest residual is 2.3e-07 (interior 4.2e-07); dropping the mask on border recipients would give an endpoint error of 1.18e+00 instead of 2.1e-07.
3. **Which misses involved a Hardswish breakpoint (−3 or +3)?** 0 of 1 line misses had at least one in-image window position whose projection segment crossed a breakpoint; the other 1 missed from curvature inside (−3, 3) alone (Hardswish is x(x+3)/6 there). Across all primary points, 0 of 258 crossed a breakpoint; mean |line error| was None with a crossing and 0.0037 without.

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

## One worked point: nine positions at α = 0.5

Image 3255, into_inactive, recipient (16, 5), donor (15, 6): the primary point where the straight line errs most among its wrong states.
Gate = 17.5380 · Σ w_k f_k + (+1.2323). The chord is the straight line in α through f_k(0) and f_k(1); the curve is Hardswish of the interpolated projection.

```text
  pos mask     z(0)     z(1)     z(α)    curve    chord      w_k  s·w·(curve−chord)
(0,0)    1  +0.0022  -0.1068  -0.0523  -0.0257  -0.0252  +0.0871           -0.00076
(0,1)    1  +0.0393  +0.0269  +0.0331  +0.0167  +0.0168  +0.3808           -0.00004
(0,2)    1  +0.0775  -0.0090  +0.0343  +0.0173  +0.0176  +0.0274           -0.00015
(1,0)    1  -0.2207  -0.1770  -0.1988  -0.0928  -0.0927  +0.0147           -0.00002
(1,1)    1  -0.1863  -0.0259  -0.1061  -0.0512  -0.0501  +0.2475           -0.00465
(1,2)    1  -0.0481  +0.0303  -0.0089  -0.0044  -0.0042  -0.0202           +0.00009
(2,0)    1  -0.2969  -0.3041  -0.3005  -0.1352  -0.1352  +0.0910           -0.00000
(2,1)    1  -0.2473  -0.0966  -0.1720  -0.0811  -0.0801  +0.5849           -0.00970
(2,2)    1  -0.1257  -0.0068  -0.0663  -0.0324  -0.0318  +0.0404           -0.00042
  straight line   +0.01424   Hardswish rule -0.00141   saved measured gate -0.00141
  predicted correction -0.01565   measured error -0.01565   open: line True, rule False, measured False
  breakpoint crossings: none
```

## Predicted correction versus measured error on the ten largest line errors

| image | recipient | α | border | line error (measured) | predicted correction | residual | breakpoints | open line / rule / measured |
|---:|---|---:|---|---:|---:|---:|---|---|
| 3255 | (16, 11) | 0.5 | False | -0.02523 | -0.02523 | -3.8e-08 | 0 | True / True / True |
| 3255 | (16, 11) | 0.25 | False | -0.01893 | -0.01893 | -3.2e-08 | 0 | True / True / True |
| 3255 | (16, 11) | 0.75 | False | -0.01893 | -0.01893 | +2.2e-07 | 0 | True / True / True |
| 3255 | (15, 5) | 0.5 | False | -0.01741 | -0.01741 | -4.7e-09 | 0 | True / True / True |
| 3255 | (16, 5) | 0.5 | False | -0.01565 | -0.01565 | -1.6e-08 | 0 | True / False / False |
| 3255 | (4, 5) | 0.5 | False | -0.01503 | -0.01503 | +8.7e-08 | 0 | True / True / True |
| 3255 | (15, 5) | 0.75 | False | -0.01306 | -0.01306 | +3.9e-08 | 0 | True / True / True |
| 3255 | (15, 5) | 0.25 | False | -0.01306 | -0.01306 | +8.1e-08 | 0 | False / False / False |
| 3255 | (16, 5) | 0.75 | False | -0.01174 | -0.01174 | -5.9e-08 | 0 | True / True / True |
| 3255 | (16, 5) | 0.25 | False | -0.01174 | -0.01174 | +6.3e-08 | 0 | False / False / False |

## Each straight-line miss

| image | recipient | donor | α | g(0) | g(1) | line | rule | measured | rule fixes it | breakpoint crossings (pos, bp) | positions in (−3, 3) at α |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| 3255 | (16, 5) | (15, 6) | 0.5 | -0.431 | +0.459 | +0.01424 | -0.00141 | -0.00141 | True | – | 9 |

## Protocol decision

Verdict on the primary condition: **the Hardswish composition accounts for the straight line's errors: gate MAE upper bound 9.8e-08 <= 0.0001, 1 of 1 wrong states fixed, 0 new**

| series:direction | points | gate MAE line | gate MAE Hardswish | Hardswish − line | max |error| line / Hardswish | wrong states line / Hardswish (fixed, new) | misses with a breakpoint | correction r / slope | route MAE line / Hardswish |
|---|---:|---|---|---|---|---|---:|---|---|
| 53+72:into_inactive | 258 | +0.0031 [+0.0024, +0.0037] | +0.0000001 [+0.0000001, +0.0000001] | -0.0031 [-0.0037, -0.0024] | 0.0252 / 4.2e-07 | 1 / 0 (1, 0) | 0 | 1.000000 / 0.999997 | +0.0009 [+0.0008, +0.0011] / +0.0000000 [+0.0000000, +0.0000000] |
| 53+72:into_active | 258 | +0.0028 [+0.0022, +0.0035] | +0.0000001 [+0.0000000, +0.0000001] | -0.0028 [-0.0035, -0.0022] | 0.0252 / 2.7e-07 | 1 / 0 (1, 0) | 0 | 1.000000 / 1.000002 | +0.0029 [+0.0026, +0.0033] / +0.0000001 [+0.0000000, +0.0000001] |
| 53:into_inactive | 258 | +0.0013 [+0.0012, +0.0014] | +0.0000001 [+0.0000001, +0.0000001] | -0.0013 [-0.0014, -0.0012] | 0.0108 / 5.6e-07 | 0 / 0 (0, 0) | 0 | 1.000000 / 1.000000 | +0.0001 [+0.0000, +0.0003] / +0.0000000 [+0.0000000, +0.0000000] |
| 53:into_active | 258 | +0.0012 [+0.0011, +0.0012] | +0.0000001 [+0.0000001, +0.0000001] | -0.0012 [-0.0012, -0.0011] | 0.0108 / 2.9e-07 | 1 / 0 (1, 0) | 0 | 1.000000 / 0.999996 | +0.0013 [+0.0012, +0.0014] / +0.0000001 [+0.0000001, +0.0000001] |
| 72:into_inactive | 258 | +0.0010 [+0.0008, +0.0013] | +0.0000001 [+0.0000001, +0.0000001] | -0.0010 [-0.0013, -0.0008] | 0.0059 / 4.9e-07 | 0 / 0 (0, 0) | 0 | 1.000000 / 0.999992 | +0.0003 [+0.0001, +0.0004] / +0.0000000 [+0.0000000, +0.0000000] |
| 72:into_active | 258 | +0.0008 [+0.0004, +0.0011] | +0.0000001 [+0.0000001, +0.0000001] | -0.0008 [-0.0011, -0.0004] | 0.0059 / 3.2e-07 | 3 / 0 (3, 0) | 0 | 1.000000 / 1.000002 | +0.0008 [+0.0005, +0.0012] / +0.0000001 [+0.0000001, +0.0000001] |

## Stage-model and scoring checks

- projection linear in α at every in-image position: max 7.45e-08
- composition reproduces the saved endpoint gates (tests kernel, scale and folded bias): max 3.89e-07; border recipients 2.13e-07
- replay matches the saved crossing gates: endpoints 0.00e+00, intermediate 0.00e+00 (agreement check only); units missing in the saved run 0

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | -1.5980 | +0.1604 | 5.32e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 7.63e-06
- explicit_vs_real_reg_out: 3.81e-06
- explicit_vs_real_cls_out: 1.91e-06
- accounting_max_abs: 5.32e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched_units': 0, 'g0': 2.562999725341797e-06, 'configs_compared': ['53', '72', '53+72'], 'd_gate': 7.152557373046875e-07, 'route_dw': 5.553253572543326e-07, 'route_dh': 4.11528191079924e-07, 'total_dw': 5.7220458984375e-06, 'total_dh': 6.67572021484375e-06}
- full_map_vs_local: 2.86102294921875e-06
- toy_selftest: {'positive_path_alone': 1.0, 'both_paths_per_channel': [1.0, -3.0], 'both_paths_total': -2.0, 'sign_reversal': True, 'off_path_pre_cloned': -0.25, 'off_path_uncloned_hook': 0.0, 'hinge_joint': 0.09999999999999987, 'hinge_rule_H': 0.09999999999999987, 'plain_addition_A': 0.0, 'accounting_max_abs': 0.0, 'identity_max_abs': 0.0, 'pass': True}

