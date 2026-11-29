# Height-donor follow-up: summary

Images: 3 (val2017, ids[2700:2800]).
Candidate objects: 13; eligible: 5.
Excluded: small or crowd 3, no mask 0, no anchor IoU>=0.3 0, render out of bounds 5.

Heights in 320 px space, change from the recipient's unpatched height, mean with 95% cluster-bootstrap CI.

## A: recipient shorter, donor taller (height should go UP)

- target patch, change in height: +0.008 [-0.007, +0.012] (n=5)
- target patch, follow index (change / donor gap): +0.001 [-0.000, +0.001] (n=5)
- random 4-channel groups, change in height: +0.120 [+0.082, +0.273] (n=5)
- sham (identity), change in height: +0.000 [+0.000, +0.000] (n=5)
- target patch, change in width: -0.017 [-0.021, -0.002] (n=5)
- patch magnitude, target: +0.027 [+0.021, +0.052] (n=5); random: +0.041 [+0.030, +0.086] (n=5)
- fraction of objects where target patch increased height: 0.4

## B: recipient taller, donor shorter (height should go DOWN)

- target patch, change in height: -0.000 [-0.002, +0.008] (n=5)
- target patch, follow index (change / donor gap): +0.001 [-0.000, +0.001] (n=5)
- random 4-channel groups, change in height: -0.131 [-0.159, -0.017] (n=5)
- sham (identity), change in height: +0.000 [+0.000, +0.000] (n=5)
- target patch, change in width: +0.016 [-0.029, +0.027] (n=5)
- patch magnitude, target: +0.027 [+0.021, +0.052] (n=5); random: +0.041 [+0.030, +0.086] (n=5)
- fraction of objects where target patch increased height: 0.4

Follow index near +1 in direction A and near +1 in direction B means height follows the donor.
Target increases in both directions point to a general box-size effect.
