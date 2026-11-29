# Regression-channel contributions to the type-5 offsets under the joint 53+72 swap: pilot

Discovery pairs: 1762 from 46 images. Validation untouched.
Verification: sum of 672 contributions vs measured offset change, max abs error 8.21e-06.

## into_inactive, dw

- channel 229: +0.0811 [+0.0652, +0.0981]
- remainder (all other channels): -0.9335 [-1.1211, -0.7557]
- total: -0.8524 [-1.0400, -0.6828]
- images where the remainder reverses 229: 42 of 46
- top opposing channels (image-averaged): 173 (-0.2391), 621 (-0.1383), 596 (-0.1059), 43 (-0.0999), 554 (-0.0795)
- top ranked by signed effect in 229's direction: 653 (+0.0733), 332 (+0.0144), 626 (+0.0141), 634 (+0.0136), 222 (+0.0107)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.2805244801836452, '3': 0.5668878358579345, '5': 0.7773008340350062}
- images where no channel opposes 229: 1

## into_inactive, dh

- channel 229: +0.0601 [+0.0483, +0.0727]
- remainder (all other channels): -1.0983 [-1.3262, -0.8739]
- total: -1.0382 [-1.2709, -0.8308]
- images where the remainder reverses 229: 42 of 46
- top opposing channels (image-averaged): 173 (-0.2653), 43 (-0.1772), 65 (-0.1185), 135 (-0.1140), 484 (-0.1094)
- top ranked by signed effect in 229's direction: 634 (+0.0173), 296 (+0.0158), 554 (+0.0146), 626 (+0.0143), 621 (+0.0124)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.2555484661506549, '3': 0.5403485486175222, '5': 0.7554824694434467}
- images where no channel opposes 229: 1

## into_active, dw

- channel 229: -0.3009 [-0.3399, -0.2636]
- remainder (all other channels): +1.5128 [+1.3599, +1.6805]
- total: +1.2120 [+1.0876, +1.3476]
- images where the remainder reverses 229: 46 of 46
- top opposing channels (image-averaged): 173 (+0.3924), 621 (+0.2138), 43 (+0.1832), 255 (+0.1591), 554 (+0.1223)
- top ranked by signed effect in 229's direction: 653 (-0.0859), 332 (-0.0261), 222 (-0.0244), 634 (-0.0190), 577 (-0.0185)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.3238061994925315, '3': 0.651436568702763, '5': 0.8836490529413905}
- images where no channel opposes 229: 0

## into_active, dh

- channel 229: -0.2230 [-0.2519, -0.1954]
- remainder (all other channels): +1.7237 [+1.5451, +1.9140]
- total: +1.5008 [+1.3463, +1.6697]
- images where the remainder reverses 229: 46 of 46
- top opposing channels (image-averaged): 173 (+0.4354), 43 (+0.3252), 255 (+0.1831), 65 (+0.1522), 135 (+0.1280)
- top ranked by signed effect in 229's direction: 577 (-0.0328), 634 (-0.0242), 554 (-0.0225), 621 (-0.0192), 94 (-0.0167)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.29013153329775976, '3': 0.6288404790197042, '5': 0.8155502686168871}
- images where no channel opposes 229: 0

## Agreement across directions

- dw: correlation of the other channels' image-averaged contributions between directions -0.969; channels in both top-5 opposing lists: 4 [43, 173, 554, 621]
- dh: correlation of the other channels' image-averaged contributions between directions -0.967; channels in both top-5 opposing lists: 4 [43, 65, 135, 173]

A negative correlation means the same channels move the offsets in opposite directions when the gate reverses.
