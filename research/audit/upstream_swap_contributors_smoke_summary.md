# Regression-channel contributions to the type-5 offsets under the joint 53+72 swap: smoke

Discovery pairs: 21 from 1 images. Validation untouched.
Verification: sum of 672 contributions vs measured offset change, max abs error 3.38e-06.

## into_inactive, dw

- channel 229: +0.2237 [+0.2237, +0.2237]
- remainder (all other channels): -1.5551 [-1.5551, -1.5551]
- total: -1.3315 [-1.3315, -1.3315]
- images where the remainder reverses 229: 1 of 1
- top opposing channels (image-averaged): 173 (-0.3984), 621 (-0.2576), 43 (-0.1899), 596 (-0.1666), 554 (-0.1342)
- top ranked by signed effect in 229's direction: 653 (+0.1290), 626 (+0.0307), 332 (+0.0245), 222 (+0.0217), 634 (+0.0192)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.2992127075658868, '3': 0.6353167834842821, '5': 0.8612658316303848}
- images where no channel opposes 229: 0

## into_inactive, dh

- channel 229: +0.1657 [+0.1657, +0.1657]
- remainder (all other channels): -1.6764 [-1.6764, -1.6764]
- total: -1.5106 [-1.5106, -1.5106]
- images where the remainder reverses 229: 1 of 1
- top opposing channels (image-averaged): 173 (-0.4420), 43 (-0.3370), 484 (-0.2182), 596 (-0.1448), 65 (-0.1434)
- top ranked by signed effect in 229's direction: 296 (+0.0576), 626 (+0.0311), 577 (+0.0287), 6 (+0.0248), 554 (+0.0247)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.2926013769125702, '3': 0.6601484264552465, '5': 0.8509085275291687}
- images where no channel opposes 229: 0

## into_active, dw

- channel 229: -0.3627 [-0.3627, -0.3627]
- remainder (all other channels): +2.2671 [+2.2671, +2.2671]
- total: +1.9044 [+1.9044, +1.9044]
- images where the remainder reverses 229: 1 of 1
- top opposing channels (image-averaged): 173 (+0.5689), 621 (+0.3174), 43 (+0.2655), 255 (+0.2474), 554 (+0.1818)
- top ranked by signed effect in 229's direction: 653 (-0.0994), 626 (-0.0628), 222 (-0.0377), 577 (-0.0360), 332 (-0.0344)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.29872747009960215, '3': 0.6048379976514754, '5': 0.8301957159452047}
- images where no channel opposes 229: 0

## into_active, dh

- channel 229: -0.2688 [-0.2688, -0.2688]
- remainder (all other channels): +2.3613 [+2.3613, +2.3613]
- total: +2.0926 [+2.0926, +2.0926]
- images where the remainder reverses 229: 1 of 1
- top opposing channels (image-averaged): 173 (+0.6312), 43 (+0.4712), 255 (+0.2847), 65 (+0.1867), 484 (+0.1862)
- top ranked by signed effect in 229's direction: 577 (-0.0638), 626 (-0.0636), 296 (-0.0595), 158 (-0.0486), 94 (-0.0408)
- share of remainder from the top 1, 3, 5 opposing channels: {'1': 0.3016339836157983, '3': 0.6628987830784354, '5': 0.84110280086432}
- images where no channel opposes 229: 0

## Agreement across directions

- dw: correlation of the other channels' image-averaged contributions between directions -0.961; channels in both top-5 opposing lists: 4 [43, 173, 554, 621]
- dh: correlation of the other channels' image-averaged contributions between directions -0.956; channels in both top-5 opposing lists: 4 [43, 65, 173, 484]

A negative correlation means the same channels move the offsets in opposite directions when the gate reverses.
