# FCOS route-gap C3 × C4 interaction (records only)

Locked retrospective follow-up on previously scored images. This records-only secondary analysis of `fcos_fpn_route_gap_eval/trace__v1` was not prespecified in either lock, so it is descriptive. No model was loaded and no image was opened. Recipient centerness comes from the native scale × translation records (`fcos_scale_shift_eval/evaluation__v1`).

With C5 as the common baseline, on the identical candidate keys of each replay row (one person, one offset, one recipient direction): interaction = joint(C5+C3+C4) − (C5+C3) − (C5+C4) + C5 on raw person logits. The additive prediction for the joint arm is (C5+C3) + (C5+C4) − C5, so observed − additive equals the interaction. Scores use the FCOS engine formula sqrt(sigmoid(person logit) · sigmoid(centerness)) with recipient centerness fixed, as in the detection replays. Intervals are 95% percentile bootstraps over contributing images (5000 draws, seed 17); candidates are pooled within each resample.

C3 does not feed P4. On every P4 candidate the C3 arms were bitwise equal to their C3-free counterparts, so every P4 interaction term is exactly 0. **Main tables use P3 candidates**; pooled P3+P4 values are given for comparison with the route-gap report.

## Checks before scoring

- Rows: 624 replay rows from 57 images; every row reproduced the route-gap scorer's saved per-row SSE in `cases.csv` (624 rows).
- Candidate alignment: in every row the keys are unique and equal the person's 1.00×-mapped P3/P4 member cells in the native record. They are identical in both recipient directions, and every arm is aligned with them.
- Recipient direction: recipient logits equal the native arm at the recipient scale and offset (12760 joined candidates, exact), donor logits equal the opposite scale (12760 joined, exact), and the two directions swap recipient and donor exactly. The two scales differ at 12536 of these keys, so the check can tell the directions apart. The no-op arm equals the recipient logits everywhere.
- Offsets: (−8,0), (0,0) and (+8,0) only, each joined to the native arm with the same [scale, dx, dy]. Identity: every row's person is eligible in the native record with the same cohort label.
- Saved native scores equal the formula within 6.74e-08. Score decomposition identity holds within 1.1e-16. P4 maximum |interaction| is 0, and 0 candidates lie within 1e-06 of the 0.50 threshold.

## Raw-logit interaction on P3 candidates

| Cohort | Recipient | Candidates / rows / people / images | Signed mean | Mean abs | RMS | RMS joint effect (joint − C5) | RMS interaction / RMS joint effect |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | 1650 / 102 / 34 / 23 | +0.0054 [-0.0083, +0.0205] | 0.0680 [0.0563, 0.0809] | 0.0961 [0.0782, 0.1129] | 0.425 [0.370, 0.480] | 0.226 [0.191, 0.264] |
| resize_only | 1.20x recipient | 1650 / 102 / 34 / 23 | +0.0080 [-0.0033, +0.0201] | 0.0662 [0.0558, 0.0779] | 0.0901 [0.0750, 0.1050] | 0.409 [0.354, 0.469] | 0.221 [0.185, 0.265] |
| resize_only | both directions | 3300 / 204 / 34 / 23 | +0.0067 [-0.0047, +0.0196] | 0.0671 [0.0564, 0.0788] | 0.0932 [0.0774, 0.1078] | 0.417 [0.365, 0.470] | 0.223 [0.194, 0.259] |
| neither | 1.00x recipient | 2688 / 180 / 60 / 42 | +0.0081 [-0.0040, +0.0185] | 0.0685 [0.0598, 0.0775] | 0.0933 [0.0800, 0.1062] | 0.382 [0.328, 0.441] | 0.244 [0.217, 0.275] |
| neither | 1.20x recipient | 2688 / 180 / 60 / 42 | +0.0141 [+0.0002, +0.0264] | 0.0686 [0.0593, 0.0786] | 0.0926 [0.0792, 0.1058] | 0.372 [0.319, 0.425] | 0.249 [0.223, 0.278] |
| neither | both directions | 5376 / 360 / 60 / 42 | +0.0111 [-0.0012, +0.0218] | 0.0685 [0.0599, 0.0777] | 0.0929 [0.0804, 0.1050] | 0.377 [0.326, 0.430] | 0.247 [0.222, 0.274] |

## Main effects on P3 candidates (RMS, logits)

| Cohort | Recipient | C3 added to C5 | C4 added to C5 | Interaction |
| --- | --- | ---: | ---: | ---: |
| resize_only | 1.00x recipient | 0.1823 [0.1562, 0.2110] | 0.3403 [0.2883, 0.3915] | 0.0961 [0.0782, 0.1129] |
| resize_only | 1.20x recipient | 0.1899 [0.1628, 0.2214] | 0.3217 [0.2758, 0.3682] | 0.0901 [0.0750, 0.1050] |
| resize_only | both directions | 0.1861 [0.1601, 0.2158] | 0.3311 [0.2836, 0.3779] | 0.0932 [0.0774, 0.1078] |
| neither | 1.00x recipient | 0.1767 [0.1490, 0.2081] | 0.3068 [0.2616, 0.3574] | 0.0933 [0.0800, 0.1062] |
| neither | 1.20x recipient | 0.1748 [0.1453, 0.2048] | 0.3084 [0.2601, 0.3603] | 0.0926 [0.0792, 0.1058] |
| neither | both directions | 0.1757 [0.1486, 0.2051] | 0.3076 [0.2626, 0.3542] | 0.0929 [0.0804, 0.1050] |

## Additive prediction versus observed joint arm (P3)

| Cohort | Recipient | Additive R² for the joint effect | R² vs native change: C5 | Observed joint | Additive | Joint − additive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | 0.9488 [0.9302, 0.9633] | 0.572 [0.392, 0.681] | 0.9798 [0.9719, 0.9849] | 0.9557 [0.9331, 0.9678] | +0.0240 [+0.0130, +0.0432] |
| resize_only | 1.20x recipient | 0.9513 [0.9300, 0.9659] | 0.629 [0.465, 0.728] | 0.9596 [0.9254, 0.9793] | 0.9466 [0.9129, 0.9662] | +0.0130 [+0.0060, +0.0227] |
| resize_only | both directions | 0.9500 [0.9332, 0.9625] | 0.601 [0.429, 0.700] | 0.9697 [0.9497, 0.9813] | 0.9512 [0.9277, 0.9649] | +0.0185 [+0.0115, +0.0306] |
| neither | 1.00x recipient | 0.9404 [0.9246, 0.9530] | 0.594 [0.451, 0.697] | 0.9285 [0.8576, 0.9707] | 0.9147 [0.8455, 0.9551] | +0.0138 [+0.0020, +0.0283] |
| neither | 1.20x recipient | 0.9380 [0.9227, 0.9503] | 0.589 [0.439, 0.684] | 0.9346 [0.8745, 0.9706] | 0.9038 [0.8349, 0.9459] | +0.0307 [+0.0188, +0.0486] |
| neither | both directions | 0.9392 [0.9252, 0.9509] | 0.592 [0.453, 0.685] | 0.9315 [0.8671, 0.9702] | 0.9093 [0.8403, 0.9498] | +0.0223 [+0.0151, +0.0320] |

Additive R² for the joint effect is 1 − Σ(joint − additive)² / Σ(joint − C5)². R² against native change scores each arm against the native donor − recipient person logit, as in the route-gap report.

## Pooled P3+P4 candidates (P4 contributes exact zeros)

| Cohort | Recipient | Candidates | Signed mean | Mean abs | RMS | R² native: joint | R² native: additive |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | 2442 | +0.0036 [-0.0055, +0.0144] | 0.0459 [0.0355, 0.0577] | 0.0790 [0.0627, 0.0944] | 0.9837 [0.9756, 0.9885] | 0.9695 [0.9547, 0.9787] |
| resize_only | 1.20x recipient | 2442 | +0.0054 [-0.0023, +0.0139] | 0.0447 [0.0353, 0.0550] | 0.0741 [0.0607, 0.0871] | 0.9713 [0.9473, 0.9848] | 0.9636 [0.9389, 0.9778] |
| resize_only | both directions | 4884 | +0.0045 [-0.0031, +0.0136] | 0.0453 [0.0356, 0.0560] | 0.0766 [0.0623, 0.0900] | 0.9775 [0.9627, 0.9862] | 0.9666 [0.9485, 0.9772] |
| neither | 1.00x recipient | 4050 | +0.0054 [-0.0026, +0.0126] | 0.0454 [0.0376, 0.0541] | 0.0760 [0.0646, 0.0871] | 0.9517 [0.9093, 0.9783] | 0.9435 [0.9015, 0.9686] |
| neither | 1.20x recipient | 4050 | +0.0094 [+0.0003, +0.0179] | 0.0455 [0.0370, 0.0551] | 0.0754 [0.0638, 0.0872] | 0.9557 [0.9180, 0.9786] | 0.9374 [0.8937, 0.9648] |
| neither | both directions | 8100 | +0.0074 [-0.0007, +0.0148] | 0.0455 [0.0374, 0.0545] | 0.0757 [0.0646, 0.0863] | 0.9537 [0.9140, 0.9783] | 0.9405 [0.8980, 0.9663] |

## By offset (P3, descriptive)

| Cohort | Recipient | Offset | Candidates | Signed mean | Mean abs | RMS | RMS / joint effect | Score interaction RMS | Observed − additive score RMS | Nonlinearity RMS | Crossings up / down |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | -8,+0 | 550 | +0.0055 | 0.0730 | 0.1019 | 0.243 | 0.01125 | 0.01065 | 0.00272 | 1 / 1 |
| resize_only | 1.00x recipient | +0,+0 | 550 | +0.0026 | 0.0658 | 0.0944 | 0.226 | 0.01051 | 0.01024 | 0.00213 | 2 / 1 |
| resize_only | 1.00x recipient | +8,+0 | 550 | +0.0080 | 0.0650 | 0.0918 | 0.210 | 0.00972 | 0.00939 | 0.00184 | 3 / 0 |
| resize_only | 1.20x recipient | -8,+0 | 550 | +0.0123 | 0.0693 | 0.0956 | 0.229 | 0.01089 | 0.01117 | 0.00227 | 5 / 4 |
| resize_only | 1.20x recipient | +0,+0 | 550 | +0.0004 | 0.0630 | 0.0831 | 0.217 | 0.00866 | 0.00884 | 0.00151 | 0 / 4 |
| resize_only | 1.20x recipient | +8,+0 | 550 | +0.0112 | 0.0662 | 0.0914 | 0.215 | 0.00948 | 0.00947 | 0.00173 | 0 / 3 |
| neither | 1.00x recipient | -8,+0 | 896 | +0.0059 | 0.0668 | 0.0903 | 0.222 | 0.00919 | 0.00878 | 0.00209 | 3 / 2 |
| neither | 1.00x recipient | +0,+0 | 896 | +0.0085 | 0.0633 | 0.0860 | 0.248 | 0.00872 | 0.00849 | 0.00158 | 2 / 1 |
| neither | 1.00x recipient | +8,+0 | 896 | +0.0098 | 0.0752 | 0.1028 | 0.263 | 0.01048 | 0.01006 | 0.00226 | 1 / 0 |
| neither | 1.20x recipient | -8,+0 | 896 | +0.0122 | 0.0673 | 0.0917 | 0.232 | 0.00981 | 0.00981 | 0.00198 | 1 / 0 |
| neither | 1.20x recipient | +0,+0 | 896 | +0.0170 | 0.0671 | 0.0907 | 0.277 | 0.00925 | 0.00931 | 0.00140 | 1 / 1 |
| neither | 1.20x recipient | +8,+0 | 896 | +0.0132 | 0.0713 | 0.0953 | 0.245 | 0.00971 | 0.00965 | 0.00184 | 3 / 1 |

## By pyramid level (descriptive)

| Cohort | Recipient | Level | Candidates | Signed mean | Mean abs | RMS | RMS joint effect |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | P3 | 1650 | +0.0054 | 0.0680 | 0.0961 | 0.425 |
| resize_only | 1.00x recipient | P4 | 792 | +0.0000 | 0.0000 | 0.0000 | 0.311 |
| resize_only | 1.20x recipient | P3 | 1650 | +0.0080 | 0.0662 | 0.0901 | 0.409 |
| resize_only | 1.20x recipient | P4 | 792 | +0.0000 | 0.0000 | 0.0000 | 0.262 |
| neither | 1.00x recipient | P3 | 2688 | +0.0081 | 0.0685 | 0.0933 | 0.382 |
| neither | 1.00x recipient | P4 | 1362 | +0.0000 | 0.0000 | 0.0000 | 0.264 |
| neither | 1.20x recipient | P3 | 2688 | +0.0141 | 0.0686 | 0.0926 | 0.372 |
| neither | 1.20x recipient | P4 | 1362 | +0.0000 | 0.0000 | 0.0000 | 0.249 |

## Scoring: logit interaction, score interaction, and the nonlinearity term (P3, scored candidates)

Every quantity in a row uses the same scored candidates. Score interaction = observed − additive score + nonlinearity term, exactly. The nonlinearity term is the score interaction that additive logits would produce.

| Cohort | Recipient | Scored / candidates | Logit interaction RMS | Score interaction: mean | RMS | Observed − additive score: mean | RMS | Nonlinearity: mean | RMS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | 1650 / 1650 | 0.0961 [0.0782, 0.1129] | +0.00103 [-0.00059, +0.00281] | 0.01051 [0.00801, 0.01309] | +0.00075 [-0.00078, +0.00253] | 0.01011 [0.00768, 0.01261] | +0.00028 [+0.00001, +0.00057] | 0.00226 [0.00132, 0.00316] |
| resize_only | 1.20x recipient | 1584 / 1650 | 0.0895 [0.0741, 0.1048] | +0.00130 [+0.00019, +0.00255] | 0.00970 [0.00804, 0.01143] | +0.00101 [-0.00021, +0.00234] | 0.00986 [0.00818, 0.01161] | +0.00029 [+0.00002, +0.00055] | 0.00186 [0.00124, 0.00250] |
| resize_only | both directions | 3234 / 3300 | 0.0929 [0.0770, 0.1077] | +0.00116 [-0.00013, +0.00263] | 0.01012 [0.00811, 0.01229] | +0.00088 [-0.00039, +0.00233] | 0.00999 [0.00801, 0.01212] | +0.00029 [+0.00002, +0.00055] | 0.00207 [0.00129, 0.00284] |
| neither | 1.00x recipient | 2688 / 2688 | 0.0933 [0.0800, 0.1062] | +0.00141 [+0.00027, +0.00249] | 0.00949 [0.00789, 0.01104] | +0.00115 [+0.00003, +0.00222] | 0.00914 [0.00777, 0.01049] | +0.00026 [+0.00008, +0.00047] | 0.00200 [0.00118, 0.00278] |
| neither | 1.20x recipient | 2569 / 2688 | 0.0923 [0.0789, 0.1058] | +0.00209 [+0.00090, +0.00322] | 0.00959 [0.00830, 0.01098] | +0.00179 [+0.00047, +0.00298] | 0.00958 [0.00835, 0.01087] | +0.00031 [+0.00011, +0.00055] | 0.00175 [0.00122, 0.00227] |
| neither | both directions | 5257 / 5376 | 0.0928 [0.0803, 0.1049] | +0.00174 [+0.00068, +0.00280] | 0.00954 [0.00815, 0.01096] | +0.00146 [+0.00034, +0.00255] | 0.00936 [0.00811, 0.01064] | +0.00028 [+0.00012, +0.00047] | 0.00188 [0.00128, 0.00247] |

The nonlinearity term follows the local curvature of the score: g''(C5) · (C3 effect) · (C4 effect) has the same sign on 97.0% of 8491 P3 candidates and second-order R² 0.914. g'' is negative when sigmoid(logit) > 1/3, so the sign depends on the candidate's logit as well as on whether C3 and C4 push in the same direction.

## Candidate threshold disagreements at 0.50 (scored candidates)

Observed joint arm versus the additive-logit prediction, per candidate. These are candidate threshold crossings, not detection outcomes. The additive prediction has no detection replay, and a final detection also depends on per-level top-k, NMS, the cap and assignment.

| Cohort | Recipient | Level | Scored candidates | Joint ≥ 0.50, additive < 0.50 | Joint < 0.50, additive ≥ 0.50 | Joint ≥ 0.50 | Additive ≥ 0.50 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | P3 | 1650 | 6 | 2 | 81 | 77 |
| resize_only | 1.00x recipient | P4 | 792 | 0 | 0 | 25 | 25 |
| resize_only | 1.20x recipient | P3 | 1584 | 5 | 11 | 66 | 72 |
| resize_only | 1.20x recipient | P4 | 782 | 0 | 0 | 19 | 19 |
| neither | 1.00x recipient | P3 | 2688 | 6 | 3 | 25 | 22 |
| neither | 1.00x recipient | P4 | 1362 | 0 | 0 | 10 | 10 |
| neither | 1.20x recipient | P3 | 2569 | 5 | 2 | 31 | 28 |
| neither | 1.20x recipient | P4 | 1333 | 0 | 0 | 50 | 50 |

| Image | Person | Cohort | Recipient | dx | Level/loc | C5 | C5+C3 | C5+C4 | Joint | Additive | Ctr | Score joint | Score additive |
| ---: | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 21839 | 2154524 | neither | 1.20x recipient | +8 | P3/10495 | -0.743 | -0.695 | -0.433 | -0.325 | -0.385 | 0.467 | 0.5077 | 0.4989 |
| 119641 | 1691100 | neither | 1.00x recipient | -8 | P3/10689 | -0.318 | -0.395 | -0.348 | -0.374 | -0.424 | 0.466 | 0.5005 | 0.4930 |
| 119641 | 1691100 | neither | 1.20x recipient | -8 | P3/10825 | -0.260 | -0.265 | -0.356 | -0.296 | -0.360 | 0.440 | 0.5093 | 0.4999 |
| 119641 | 1691100 | neither | 1.00x recipient | +0 | P3/10825 | -0.324 | -0.390 | -0.299 | -0.367 | -0.365 | 0.449 | 0.4998 | 0.5001 |
| 119641 | 1691100 | neither | 1.00x recipient | +8 | P3/10690 | -0.301 | -0.368 | -0.338 | -0.341 | -0.405 | 0.436 | 0.5023 | 0.4930 |
| 119641 | 1691100 | neither | 1.20x recipient | +8 | P3/10827 | -0.265 | -0.299 | -0.394 | -0.358 | -0.427 | 0.516 | 0.5077 | 0.4972 |
| 132375 | 263934 | resize_only | 1.20x recipient | -8 | P3/1750 | -0.322 | -0.312 | -0.224 | -0.178 | -0.214 | 0.214 | 0.5020 | 0.4971 |
| 136715 | 1297603 | resize_only | 1.20x recipient | -8 | P3/4446 | -0.449 | -0.357 | -0.499 | -0.460 | -0.407 | 0.520 | 0.4927 | 0.5006 |
| 136715 | 1297603 | resize_only | 1.00x recipient | +8 | P3/4449 | -0.709 | -0.867 | -0.573 | -0.686 | -0.731 | 1.084 | 0.5002 | 0.4928 |
| 136715 | 1324823 | resize_only | 1.00x recipient | -8 | P3/2996 | -0.823 | -0.877 | -0.623 | -0.796 | -0.677 | 1.163 | 0.4867 | 0.5066 |
| 136715 | 1324823 | resize_only | 1.20x recipient | -8 | P3/3147 | -0.947 | -0.808 | -0.903 | -0.805 | -0.764 | 1.367 | 0.4963 | 0.5032 |
| 136715 | 1324823 | resize_only | 1.20x recipient | +0 | P3/2845 | -0.958 | -0.796 | -0.765 | -0.700 | -0.602 | 1.065 | 0.4968 | 0.5130 |
| 136715 | 1324823 | resize_only | 1.20x recipient | +0 | P3/3148 | -1.288 | -1.151 | -0.870 | -0.778 | -0.733 | 1.328 | 0.4988 | 0.5066 |
| 136715 | 1324823 | resize_only | 1.20x recipient | +0 | P3/3149 | -1.302 | -1.156 | -0.845 | -0.736 | -0.699 | 1.167 | 0.4969 | 0.5032 |
| 136715 | 1324823 | resize_only | 1.20x recipient | +8 | P3/2998 | -0.912 | -0.791 | -0.907 | -0.827 | -0.786 | 1.393 | 0.4937 | 0.5007 |
| 136715 | 1324823 | resize_only | 1.20x recipient | +8 | P3/3150 | -1.019 | -0.853 | -0.853 | -0.752 | -0.686 | 1.266 | 0.4999 | 0.5111 |
| 138639 | 2029391 | resize_only | 1.00x recipient | +8 | P3/9123 | -0.370 | -0.409 | 0.008 | 0.042 | -0.030 | -0.029 | 0.5015 | 0.4925 |
| 140286 | 1711189 | resize_only | 1.00x recipient | +0 | P3/7119 | -0.347 | -0.361 | -0.453 | -0.593 | -0.467 | 0.771 | 0.4934 | 0.5132 |
| 140286 | 1711189 | resize_only | 1.20x recipient | +0 | P3/7244 | -1.092 | -0.966 | -0.912 | -0.954 | -0.786 | 1.453 | 0.4747 | 0.5036 |
| 140286 | 1711189 | resize_only | 1.20x recipient | +8 | P3/7120 | -1.015 | -0.902 | -0.675 | -0.660 | -0.562 | 0.936 | 0.4947 | 0.5107 |
| 159791 | 2010031 | resize_only | 1.20x recipient | -8 | P3/11905 | -0.864 | -0.948 | -0.843 | -0.684 | -0.928 | 1.715 | 0.5331 | 0.4900 |
| 159791 | 2010031 | resize_only | 1.20x recipient | -8 | P3/12041 | -0.952 | -1.060 | -0.831 | -0.719 | -0.938 | 1.534 | 0.5191 | 0.4810 |
| 159791 | 2010031 | resize_only | 1.00x recipient | +0 | P3/11905 | -0.889 | -1.087 | -0.734 | -0.743 | -0.932 | 1.478 | 0.5124 | 0.4796 |
| 159791 | 2010031 | resize_only | 1.00x recipient | +8 | P3/11906 | -0.811 | -0.952 | -0.724 | -0.728 | -0.865 | 1.552 | 0.5184 | 0.4945 |
| 163314 | 1752931 | neither | 1.00x recipient | -8 | P3/10890 | -0.559 | -0.568 | -0.493 | -0.416 | -0.501 | 0.585 | 0.5052 | 0.4922 |
| 199236 | 259682 | neither | 1.00x recipient | +0 | P3/7721 | -0.915 | -0.835 | -0.852 | -0.656 | -0.772 | 1.162 | 0.5102 | 0.4906 |
| 199236 | 259682 | neither | 1.20x recipient | +0 | P3/8026 | -1.259 | -0.876 | -0.834 | -0.376 | -0.451 | 0.578 | 0.5107 | 0.4993 |
| 199236 | 259682 | neither | 1.20x recipient | +0 | P3/8176 | -1.072 | -0.761 | -0.791 | -0.599 | -0.480 | 0.717 | 0.4882 | 0.5068 |
| 199236 | 259682 | neither | 1.20x recipient | +8 | P3/7722 | -0.281 | -0.420 | -0.674 | -0.718 | -0.813 | 1.347 | 0.5100 | 0.4939 |
| 218997 | 542670 | neither | 1.00x recipient | -8 | P3/1966 | -0.815 | -0.526 | -0.388 | -0.194 | -0.100 | 0.180 | 0.4961 | 0.5088 |
| 218997 | 542670 | neither | 1.00x recipient | -8 | P3/2070 | -0.956 | -0.568 | -0.448 | -0.207 | -0.060 | 0.183 | 0.4947 | 0.5145 |
| 218997 | 1274370 | neither | 1.00x recipient | -8 | P3/1913 | -0.684 | -0.715 | -0.497 | -0.410 | -0.529 | 0.596 | 0.5071 | 0.4889 |
| 275749 | 1213166 | neither | 1.20x recipient | +8 | P3/3583 | -1.744 | -1.565 | -0.941 | -1.003 | -0.762 | 1.306 | 0.4594 | 0.5004 |
| 295316 | 513030 | resize_only | 1.00x recipient | -8 | P3/6144 | -0.272 | -0.199 | -0.346 | -0.139 | -0.274 | 0.287 | 0.5156 | 0.4968 |
| 295316 | 513030 | resize_only | 1.20x recipient | -8 | P3/6005 | -0.221 | -0.308 | -0.357 | -0.502 | -0.444 | 0.626 | 0.4956 | 0.5045 |
| 295316 | 513030 | resize_only | 1.00x recipient | +0 | P3/6008 | -0.446 | -0.370 | -0.489 | -0.316 | -0.413 | 0.442 | 0.5066 | 0.4923 |
| 396903 | 209417 | resize_only | 1.20x recipient | -8 | P3/11613 | -0.431 | -0.769 | -0.231 | -0.495 | -0.570 | 0.784 | 0.5099 | 0.4980 |
| 396903 | 209417 | resize_only | 1.20x recipient | -8 | P3/11614 | -0.500 | -0.856 | -0.303 | -0.590 | -0.659 | 0.922 | 0.5052 | 0.4939 |
| 432898 | 1758095 | resize_only | 1.20x recipient | -8 | P3/5995 | -0.245 | -0.393 | -0.295 | -0.500 | -0.443 | 0.639 | 0.4971 | 0.5059 |
| 554002 | 2032379 | neither | 1.00x recipient | +0 | P3/2394 | -1.011 | -1.030 | -0.595 | -0.559 | -0.615 | 0.895 | 0.5082 | 0.4992 |

## Centerness join coverage

Recipient centerness comes from the same person's native arm at the recipient scale and offset, using every cell that record saved (fixed members, mapped members, neighbourhood best, winner). Candidates without a saved cell are left unscored in the score analysis and kept in the logit analysis.

| Cohort | Recipient | Level | Candidates | Scored | Coverage |
| --- | --- | --- | ---: | ---: | ---: |
| resize_only | 1.00x recipient | P3 | 1650 | 1650 | 100.0% |
| resize_only | 1.00x recipient | P4 | 792 | 792 | 100.0% |
| resize_only | 1.20x recipient | P3 | 1650 | 1584 | 96.0% |
| resize_only | 1.20x recipient | P4 | 792 | 782 | 98.7% |
| neither | 1.00x recipient | P3 | 2688 | 2688 | 100.0% |
| neither | 1.00x recipient | P4 | 1362 | 1362 | 100.0% |
| neither | 1.20x recipient | P3 | 2688 | 2569 | 95.6% |
| neither | 1.20x recipient | P4 | 1362 | 1333 | 97.9% |

| Cohort | Recipient | Replay rows | Rows with every candidate scored |
| --- | --- | ---: | ---: |
| resize_only | 1.00x recipient | 111 | 111 |
| resize_only | 1.20x recipient | 111 | 70 |
| neither | 1.00x recipient | 201 | 201 |
| neither | 1.20x recipient | 201 | 134 |

Sensitivity: restricting the score analysis to fully scored rows (P3).

| Cohort | Recipient | Candidates | Score interaction RMS | Observed − additive RMS | Nonlinearity RMS | Crossings up / down |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| resize_only | 1.00x recipient | 1650 | 0.01051 [0.00801, 0.01309] | 0.01011 [0.00768, 0.01261] | 0.00226 [0.00132, 0.00316] | 6 / 2 |
| resize_only | 1.20x recipient | 843 | 0.00834 [0.00716, 0.00953] | 0.00841 [0.00725, 0.00957] | 0.00151 [0.00119, 0.00186] | 2 / 5 |
| neither | 1.00x recipient | 2688 | 0.00949 [0.00789, 0.01104] | 0.00914 [0.00777, 0.01049] | 0.00200 [0.00118, 0.00278] | 6 / 3 |
| neither | 1.20x recipient | 1445 | 0.00887 [0.00795, 0.00983] | 0.00876 [0.00789, 0.00965] | 0.00145 [0.00113, 0.00175] | 3 / 1 |

## Files

- `candidates.csv.gz`: one row per candidate with all four arms, the additive prediction, interaction terms, recipient centerness (blank if not joined), engine scores and threshold flags.
- `score.json`: every table above with intervals. `manifest.json`: input hashes, checks and settings.
