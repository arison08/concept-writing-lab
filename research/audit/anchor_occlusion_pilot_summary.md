# Anchor occlusion pilot: summary

Images: 100 (val2017, ids[2600:2700]).
Candidate objects: 902; eligible: 376.
Excluded: crowd or small 485, no mask 0, no anchor IoU>=0.3 41, interior too tall 0.

Signed height change from the occluded image (320 px space), mean with 95% cluster-bootstrap CI.

| variant | n objects | target change | random-group change | target minus random | restore target | restore target minus random | fraction larger after occlusion |
|---|---|---|---|---|---|---|---|
| top | 376 | +0.150 [+0.021, +0.320] | +0.237 [+0.192, +0.292] | -0.087 [-0.235, +0.087] | +0.009 [-0.007, +0.026] | -0.008 [-0.024, +0.009] | 0.09308510638297872 |
| bottom | 376 | -0.058 [-0.209, +0.071] | +0.061 [+0.040, +0.085] | -0.118 [-0.262, +0.009] | +0.035 [+0.004, +0.079] | +0.031 [+0.001, +0.077] | 0.125 |
| side | 376 | -0.093 [-0.300, +0.026] | +0.004 [-0.029, +0.043] | -0.097 [-0.280, +0.017] | +0.029 [-0.000, +0.070] | +0.019 [-0.011, +0.059] | 0.5851063829787234 |
| interior | 376 | +0.048 [-0.042, +0.157] | +0.031 [+0.002, +0.063] | +0.017 [-0.078, +0.126] | +0.028 [-0.005, +0.069] | +0.015 [-0.016, +0.054] | 0.3882978723404255 |

Primary: restoration of intact height by the target patch.
  top/bottom pooled: +0.022 [+0.003, +0.050]
  side/interior pooled: +0.028 [-0.002, +0.068]
  difference (top/bottom minus side/interior): -0.006 [-0.034, +0.011]
Counterexamples: 225 top/bottom cases where the target patch moved height away from intact.

Scope: the target patch copies the four channels at every spatial position of features.0 (full map).
Random groups: 6 fixed random 4-channel groups (seed 71). Self-patch: identity (zero change by construction).
