# channel229_hardswish_crossing v1: run on `discovery` (v1)

**Question.** At the intermediate fractional-swap strengths of channel229_crossing, does interpolating channel 229's
projection value at each of the nine 3x3 window positions, applying Hardswish to each, and passing them through the
depthwise kernel and BatchNorm predict the measured pre-ReLU6 gate, and its open/closed state, where the straight
line between endpoint gates missed?

Status: new claim; bars set before the projection windows were recorded

## What was shown, and what kind of claim it is

1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and readout, the per-channel contributions sum to the measured head-output change within 7.37e-06 (tolerance 0.0001): **holds**.
2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): **the Hardswish composition accounts for the straight line's errors: gate MAE upper bound 1.1e-07 <= 0.0001, 11 of 11 wrong states fixed, 0 new**.
3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections.

**Scope of the rule.** It predicts channel 229's local pre-ReLU6 gate, and the open/closed state, at intermediate swap strengths: interpolate the projection at each of the nine window positions, apply Hardswish, then the depthwise kernel and BatchNorm. Nothing is fitted. Full-head width is accounted for exactly (item 1) but not predicted, and final detections are outside the claim.

## Split and provenance

- discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched far-background pairs, both directions (research/audit/upstream_swap_pilot.json) (reserved: False)
- units 3524, images 46
- artifacts: `research/audit/upstream_swap_pilot.json` 47f31a65e072, `research/audit/boundary_preference_pilot.json` 1595a7881597
- protocol `research/circuit_protocols/channel229_hardswish_crossing.toml` sha256 3f5c91b073aa; code 13 files hashed in result.json
- seeds: {'bootstrap_seed': 20261130, 'bootstrap_reps': 5000}
- [4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read.

## Answers (primary condition: 53+72, into_inactive)

Prediction inputs: the two endpoint projection windows (α = 0, 1), the border mask and the frozen kernel and folded BatchNorm only. Leakage check (intermediate replay fields set to NaN): max change 0.0e+00, all finite True. Scored against research/audit/circuit_runs/channel229_crossing__discovery__run__v1/records.jsonl.gz (saved gates; read only).

1. **Wrong-state predictions.** The straight line had 11 (the saved crossing run reported 11). The Hardswish rule fixes **11** of them and introduces **0** new ones (0 wrong states in total).
2. **Does the predicted correction match the measured gate error?** Correlation 1.000000, slope through the origin 1.000001, mean signed residual +1.6e-10 (a wrong folded bias would show as a constant offset), largest residual 6.2e-07 against a mean measured line error 0.0038. On the ten largest line errors the residuals are listed below. Padding: 639 points come from border recipients; their largest residual is 4.2e-07 (interior 6.2e-07); dropping the mask on border recipients would give an endpoint error of 1.47e+00 instead of 3.2e-07.
3. **Which misses involved a Hardswish breakpoint (−3 or +3)?** 0 of 11 line misses had at least one in-image window position whose projection segment crossed a breakpoint; the other 11 missed from curvature inside (−3, 3) alone (Hardswish is x(x+3)/6 there). Across all primary points, 0 of 5286 crossed a breakpoint; mean |line error| was None with a crossing and 0.0038 without.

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
| 325031 | (16, 18) | 0.5 | False | -0.07373 | -0.07373 | -3.2e-07 | 0 | False / False / False |
| 168619 | (13, 5) | 0.5 | False | -0.06528 | -0.06528 | -7.4e-08 | 0 | True / True / True |
| 168619 | (13, 2) | 0.5 | False | -0.05597 | -0.05597 | -3.8e-08 | 0 | True / True / True |
| 325031 | (16, 18) | 0.75 | False | -0.05530 | -0.05530 | -2.5e-07 | 0 | False / False / False |
| 325031 | (16, 18) | 0.25 | False | -0.05530 | -0.05530 | +2.3e-07 | 0 | False / False / False |
| 459634 | (14, 1) | 0.5 | False | -0.05429 | -0.05429 | -3.2e-07 | 0 | False / False / False |
| 168619 | (13, 5) | 0.25 | False | -0.04896 | -0.04896 | -1.1e-08 | 0 | True / True / True |
| 168619 | (13, 5) | 0.75 | False | -0.04896 | -0.04896 | -1.1e-07 | 0 | True / True / True |
| 459634 | (13, 2) | 0.5 | False | -0.04778 | -0.04778 | +4.1e-08 | 0 | False / False / False |
| 325031 | (17, 18) | 0.5 | False | -0.04387 | -0.04387 | -8.9e-08 | 0 | False / False / False |

## Each straight-line miss

| image | recipient | donor | α | g(0) | g(1) | line | rule | measured | rule fixes it | breakpoint crossings (pos, bp) | positions in (−3, 3) at α |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| 3255 | (16, 5) | (15, 6) | 0.5 | -0.431 | +0.459 | +0.01424 | -0.00141 | -0.00141 | True | – | 9 |
| 67616 | (13, 8) | (12, 12) | 0.25 | -0.080 | +0.245 | +0.00120 | -0.00300 | -0.00300 | True | – | 9 |
| 173799 | (1, 1) | (1, 0) | 0.75 | -0.504 | +0.170 | +0.00111 | -0.00459 | -0.00459 | True | – | 9 |
| 181542 | (19, 0) | (19, 3) | 0.5 | -0.238 | +0.243 | +0.00270 | -0.00222 | -0.00222 | True | – | 4 |
| 214753 | (6, 4) | (3, 5) | 0.5 | -0.125 | +0.127 | +0.00096 | -0.00115 | -0.00115 | True | – | 9 |
| 311950 | (1, 5) | (0, 6) | 0.25 | -0.070 | +0.227 | +0.00402 | -0.00281 | -0.00281 | True | – | 9 |
| 367386 | (5, 7) | (5, 8) | 0.5 | -0.298 | +0.307 | +0.00406 | -0.00070 | -0.00070 | True | – | 9 |
| 426795 | (10, 15) | (6, 15) | 0.5 | -0.354 | +0.369 | +0.00778 | -0.00448 | -0.00448 | True | – | 9 |
| 459634 | (17, 2) | (17, 3) | 0.5 | -0.228 | +0.229 | +0.00007 | -0.00184 | -0.00184 | True | – | 9 |
| 474028 | (4, 1) | (4, 0) | 0.75 | -0.448 | +0.153 | +0.00268 | -0.00164 | -0.00164 | True | – | 9 |
| 545007 | (9, 1) | (10, 0) | 0.5 | -0.184 | +0.185 | +0.00050 | -0.00355 | -0.00355 | True | – | 9 |

## Protocol decision

Verdict on the primary condition: **the Hardswish composition accounts for the straight line's errors: gate MAE upper bound 1.1e-07 <= 0.0001, 11 of 11 wrong states fixed, 0 new**

| series:direction | points | gate MAE line | gate MAE Hardswish | Hardswish − line | max |error| line / Hardswish | wrong states line / Hardswish (fixed, new) | misses with a breakpoint | correction r / slope | route MAE line / Hardswish |
|---|---:|---|---|---|---|---|---:|---|---|
| 53+72:into_inactive | 5286 | +0.0036 [+0.0031, +0.0042] | +0.0000001 [+0.0000001, +0.0000001] | -0.0036 [-0.0042, -0.0031] | 0.0737 / 6.2e-07 | 11 / 0 (11, 0) | 0 | 1.000000 / 1.000001 | +0.0006 [+0.0005, +0.0008] / +0.0000000 [+0.0000000, +0.0000000] |
| 53+72:into_active | 5286 | +0.0031 [+0.0026, +0.0037] | +0.0000001 [+0.0000001, +0.0000001] | -0.0031 [-0.0037, -0.0026] | 0.0736 / 5.9e-07 | 12 / 0 (12, 0) | 0 | 1.000000 / 1.000000 | +0.0025 [+0.0021, +0.0029] / +0.0000001 [+0.0000001, +0.0000001] |
| 53:into_inactive | 5286 | +0.0016 [+0.0014, +0.0019] | +0.0000001 [+0.0000001, +0.0000001] | -0.0016 [-0.0019, -0.0014] | 0.0242 / 7.4e-07 | 6 / 0 (6, 0) | 0 | 1.000000 / 0.999999 | +0.0002 [+0.0002, +0.0003] / +0.0000000 [+0.0000000, +0.0000000] |
| 53:into_active | 5286 | +0.0015 [+0.0012, +0.0017] | +0.0000001 [+0.0000001, +0.0000001] | -0.0015 [-0.0017, -0.0012] | 0.0242 / 4.6e-07 | 6 / 0 (6, 0) | 0 | 1.000000 / 1.000000 | +0.0013 [+0.0011, +0.0016] / +0.0000001 [+0.0000001, +0.0000001] |
| 72:into_inactive | 5286 | +0.0011 [+0.0009, +0.0012] | +0.0000001 [+0.0000001, +0.0000001] | -0.0011 [-0.0012, -0.0009] | 0.0240 / 7.3e-07 | 2 / 0 (2, 0) | 0 | 1.000000 / 0.999998 | +0.0001 [+0.0001, +0.0001] / +0.0000000 [+0.0000000, +0.0000000] |
| 72:into_active | 5286 | +0.0008 [+0.0007, +0.0010] | +0.0000001 [+0.0000001, +0.0000001] | -0.0008 [-0.0010, -0.0007] | 0.0239 / 7.9e-07 | 5 / 0 (5, 0) | 0 | 1.000000 / 1.000004 | +0.0008 [+0.0007, +0.0010] / +0.0000001 [+0.0000001, +0.0000001] |

## Stage-model and scoring checks

- projection linear in α at every in-image position: max 1.49e-07
- composition reproduces the saved endpoint gates (tests kernel, scale and folded bias): max 6.37e-07; border recipients 3.18e-07
- replay matches the saved crossing gates: endpoints 0.00e+00, intermediate 0.00e+00 (agreement check only); units missing in the saved run 0

## All readouts from the same replay

One model state per unit serves every readout. Means are the joint config in the primary direction.

| readout | mean measured change | mean traced-channel contribution | max accounting error |
|---|---:|---:|---:|
| dw | -0.8524 | +0.0811 | 7.37e-06 |

## Reconstruction and replay checks (max abs)

- explicit_vs_real_gate: 8.11e-06
- explicit_vs_real_reg_out: 5.72e-06
- explicit_vs_real_cls_out: 2.86e-06
- accounting_max_abs: 7.37e-06
- identity_max_abs: 0.00e+00
- inplace_hook_holds_post: n/a for this model
- saved_record_comparison: {'unmatched_units': 0, 'g0': 3.4570693969726562e-06, 'configs_compared': ['53', '72', '53+72'], 'd_gate': 1.1920928955078125e-06, 'route_dw': 6.941566965679158e-07, 'route_dh': 5.14410238849905e-07, 'total_dw': 6.67572021484375e-06, 'total_dh': 1.239776611328125e-05}

