# Backbone contributors to channel 229, discovery pairs: smoke

Layout verified: features.0[-1] = Conv2d 1x1 (112 -> 672, no bias) + BatchNorm2d + Hardswish.
Reconstruction vs real features.0 output, max abs error 2.51e-06.
dz identity (sum of contributions vs logged difference), max error 1.6653345369377348e-16.
Pairs: 21. Sign flip rate of the Hardswish (dz vs dpost): 0.0.
Correlation dz vs dpost: 0.9953239082262305. Correlation patch-mean change vs centre change: -0.2790660439588193.

Inputs most often in the top five across images (pre-nonlinearity):

| input | images in top 5 | same-sign share |
|---|---|---|
| 53 | 1 | 1.00 |
| 72 | 1 | 1.00 |
| 88 | 1 | 1.00 |
| 32 | 1 | 1.00 |
| 74 | 1 | 1.00 |

Per image (mean dz and top pre-nonlinearity inputs):

- image 136355: 21 pairs, mean dz +0.128; top inputs 53 (+0.052), 72 (+0.016), 88 (+0.013), 32 (+0.010), 74 (+0.010)

Contradicting pairs (top pre-nonlinearity input opposes dz): 2 of 21; panels saved for 2.
Crops: /home/aryan/Repos/wsp-replication/research/audit/backbone_contributor_crops/smoke.
