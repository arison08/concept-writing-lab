# Height-donor follow-up: summary

Images: 100 (val2017, ids[2700:2800]).
Candidate objects: 744; eligible: 214.
Excluded: small or crowd 366, no mask 0, no anchor IoU>=0.3 24, render out of bounds 140.

Heights in 320 px space, change from the recipient's unpatched height, mean with 95% cluster-bootstrap CI.

## A: recipient shorter, donor taller (height should go UP)

- target patch, change in height: +0.171 [+0.030, +0.351] (n=214)
- target patch, follow index (change / donor gap): +0.014 [+0.001, +0.033] (n=205)
- random 4-channel groups, change in height: +0.277 [+0.218, +0.344] (n=214)
- sham (identity), change in height: +0.000 [+0.000, +0.000] (n=214)
- target patch, change in width: +0.040 [-0.007, +0.093] (n=214)
- patch magnitude, target: +0.019 [+0.017, +0.021] (n=214); random: +0.029 [+0.026, +0.032] (n=214)
- fraction of objects where target patch increased height: 0.29906542056074764

## B: recipient taller, donor shorter (height should go DOWN)

- target patch, change in height: -0.212 [-0.457, -0.030] (n=214)
- target patch, follow index (change / donor gap): +0.015 [+0.001, +0.035] (n=205)
- random 4-channel groups, change in height: -0.287 [-0.385, -0.196] (n=214)
- sham (identity), change in height: +0.000 [+0.000, +0.000] (n=214)
- target patch, change in width: -0.036 [-0.085, +0.008] (n=214)
- patch magnitude, target: +0.019 [+0.017, +0.021] (n=214); random: +0.029 [+0.026, +0.032] (n=214)
- fraction of objects where target patch increased height: 0.24299065420560748

Follow index near +1 in direction A and near +1 in direction B means height follows the donor.
Target increases in both directions point to a general box-size effect.
