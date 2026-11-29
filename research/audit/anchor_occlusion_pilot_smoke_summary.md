# Anchor occlusion pilot: summary

Images: 3 (val2017, ids[2600:2700]).
Candidate objects: 12; eligible: 6.
Excluded: crowd or small 6, no mask 0, no anchor IoU>=0.3 0, interior too tall 0.

Signed height change from the occluded image (320 px space), mean with 95% cluster-bootstrap CI.

| variant | n objects | target change | random-group change | target minus random | restore target | restore target minus random | fraction larger after occlusion |
|---|---|---|---|---|---|---|---|
| top | 6 | -0.011 [-0.034, +0.026] | +0.414 [+0.070, +0.776] | -0.425 [-0.750, -0.064] | -0.003 [-0.007, +0.000] | -0.038 [-0.082, +0.015] | 0.0 |
| bottom | 6 | -0.017 [-0.022, +0.008] | +0.129 [+0.063, +0.411] | -0.146 [-0.403, -0.085] | +0.001 [-0.001, +0.002] | -0.001 [-0.023, +0.009] | 0.0 |
| side | 6 | +0.024 [-0.013, +0.055] | +0.030 [-0.031, +0.068] | -0.006 [-0.039, +0.018] | -0.014 [-0.027, -0.000] | -0.022 [-0.051, +0.012] | 0.5 |
| interior | 6 | +0.001 [-0.013, +0.009] | +0.020 [-0.017, +0.048] | -0.020 [-0.039, +0.005] | -0.007 [-0.010, -0.000] | -0.025 [-0.051, +0.001] | 0.3333333333333333 |

Primary: restoration of intact height by the target patch.
  top/bottom pooled: -0.001 [-0.002, +0.000]
  side/interior pooled: -0.011 [-0.018, -0.000]
  difference (top/bottom minus side/interior): +0.009 [+0.001, +0.016]
Counterexamples: 4 top/bottom cases where the target patch moved height away from intact.

Scope: the target patch copies the four channels at every spatial position of features.0 (full map).
Random groups: 6 fixed random 4-channel groups (seed 71). Self-patch: identity (zero change by construction).
