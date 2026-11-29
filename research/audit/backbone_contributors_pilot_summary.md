# Backbone contributors to channel 229, discovery pairs: pilot

Layout verified: features.0[-1] = Conv2d 1x1 (112 -> 672, no bias) + BatchNorm2d + Hardswish.
Reconstruction vs real features.0 output, max abs error 3.95e-06.
dz identity (sum of contributions vs logged difference), max error 3.885780586188048e-16.
Pairs: 1762. Sign flip rate of the Hardswish (dz vs dpost): 0.0.
Correlation dz vs dpost: 0.9974624914266679. Correlation patch-mean change vs centre change: 0.3760413232021342.

Inputs most often in the top five across images (pre-nonlinearity):

| input | images in top 5 | same-sign share |
|---|---|---|
| 53 | 45 | 1.00 |
| 72 | 31 | 1.00 |
| 48 | 18 | 1.00 |
| 35 | 15 | 1.00 |
| 40 | 14 | 0.57 |
| 74 | 13 | 1.00 |
| 75 | 11 | 1.00 |
| 59 | 11 | 1.00 |
| 106 | 11 | 0.73 |
| 50 | 9 | 1.00 |

Per image (mean dz and top pre-nonlinearity inputs):

- image 2431: 2 pairs, mean dz +0.068; top inputs 53 (+0.081), 48 (+0.037), 75 (+0.037), 30 (+0.036), 40 (-0.034)
- image 3255: 84 pairs, mean dz +0.057; top inputs 53 (+0.021), 72 (+0.017), 35 (-0.007), 106 (+0.007), 74 (+0.006)
- image 30504: 49 pairs, mean dz +0.043; top inputs 53 (+0.027), 74 (+0.012), 72 (+0.011), 106 (+0.006), 86 (-0.005)
- image 41990: 47 pairs, mean dz -0.002; top inputs 53 (+0.014), 40 (-0.009), 30 (-0.009), 48 (+0.008), 59 (-0.007)
- image 42102: 18 pairs, mean dz +0.054; top inputs 53 (+0.030), 35 (-0.012), 74 (+0.010), 88 (+0.008), 48 (+0.007)
- image 45070: 19 pairs, mean dz +0.087; top inputs 53 (+0.026), 50 (+0.012), 72 (+0.010), 75 (+0.009), 48 (+0.009)
- image 55072: 49 pairs, mean dz +0.017; top inputs 59 (-0.009), 95 (+0.006), 75 (+0.006), 53 (+0.006), 72 (+0.005)
- image 60449: 61 pairs, mean dz +0.060; top inputs 53 (+0.021), 72 (+0.013), 106 (+0.012), 88 (+0.006), 75 (+0.006)
- image 67616: 47 pairs, mean dz +0.093; top inputs 53 (+0.018), 72 (+0.013), 90 (+0.010), 40 (+0.010), 88 (+0.010)
- image 76731: 5 pairs, mean dz +0.071; top inputs 74 (+0.022), 53 (+0.020), 72 (+0.013), 59 (-0.010), 75 (+0.010)
- image 109827: 36 pairs, mean dz +0.042; top inputs 53 (+0.027), 48 (+0.013), 59 (-0.010), 72 (+0.009), 40 (-0.009)
- image 109916: 17 pairs, mean dz +0.045; top inputs 53 (+0.037), 48 (+0.021), 72 (+0.017), 40 (-0.016), 35 (-0.016)
- image 128658: 73 pairs, mean dz +0.103; top inputs 53 (+0.033), 72 (+0.020), 48 (+0.011), 74 (+0.009), 97 (+0.009)
- image 133645: 58 pairs, mean dz +0.032; top inputs 53 (+0.020), 48 (+0.005), 59 (-0.005), 18 (+0.004), 5 (-0.004)
- image 136334: 82 pairs, mean dz +0.021; top inputs 53 (+0.013), 72 (+0.010), 40 (+0.008), 30 (-0.007), 90 (-0.004)
- image 136355: 21 pairs, mean dz +0.128; top inputs 53 (+0.052), 72 (+0.016), 88 (+0.013), 32 (+0.010), 74 (+0.010)
- image 168619: 71 pairs, mean dz +0.076; top inputs 53 (+0.031), 72 (+0.019), 106 (+0.011), 40 (+0.010), 110 (-0.008)
- image 173799: 43 pairs, mean dz +0.048; top inputs 53 (+0.013), 72 (+0.013), 88 (+0.008), 90 (+0.007), 35 (-0.007)
- image 181542: 28 pairs, mean dz +0.063; top inputs 53 (+0.017), 72 (+0.013), 48 (+0.006), 35 (-0.005), 75 (+0.005)
- image 187734: 60 pairs, mean dz +0.005; top inputs 53 (+0.013), 30 (-0.012), 90 (-0.011), 35 (-0.008), 74 (+0.006)
- image 214753: 48 pairs, mean dz +0.158; top inputs 53 (+0.035), 72 (+0.023), 88 (+0.012), 90 (+0.011), 107 (+0.010)
- image 233238: 14 pairs, mean dz +0.057; top inputs 53 (+0.042), 30 (-0.014), 50 (+0.012), 106 (-0.009), 40 (+0.009)
- image 263796: 68 pairs, mean dz +0.070; top inputs 53 (+0.038), 72 (+0.016), 74 (+0.008), 75 (+0.005), 50 (+0.005)
- image 263966: 49 pairs, mean dz +0.083; top inputs 53 (+0.024), 72 (+0.017), 48 (+0.010), 59 (-0.006), 35 (-0.006)
- image 289229: 24 pairs, mean dz -0.018; top inputs 59 (-0.011), 75 (+0.010), 50 (+0.008), 30 (-0.008), 97 (+0.008)
- image 290163: 3 pairs, mean dz +0.006; top inputs 53 (+0.079), 74 (+0.029), 106 (-0.025), 40 (-0.020), 50 (+0.017)
- image 311950: 70 pairs, mean dz +0.015; top inputs 53 (+0.015), 72 (+0.013), 30 (-0.007), 35 (-0.007), 3 (-0.007)
- image 325031: 23 pairs, mean dz +0.106; top inputs 53 (+0.035), 72 (+0.031), 48 (+0.016), 90 (+0.014), 25 (+0.013)
- image 331817: 3 pairs, mean dz +0.156; top inputs 53 (+0.075), 72 (+0.040), 95 (-0.023), 106 (-0.023), 3 (-0.018)
- image 347693: 69 pairs, mean dz +0.110; top inputs 53 (+0.031), 72 (+0.013), 74 (+0.010), 106 (+0.009), 50 (+0.009)
- image 357567: 59 pairs, mean dz +0.017; top inputs 53 (+0.008), 35 (-0.007), 72 (+0.006), 59 (-0.006), 48 (+0.005)
- image 367386: 33 pairs, mean dz +0.079; top inputs 53 (+0.018), 72 (+0.017), 106 (+0.008), 40 (+0.007), 50 (+0.006)
- image 426795: 34 pairs, mean dz +0.105; top inputs 53 (+0.031), 72 (+0.019), 106 (+0.011), 74 (+0.009), 69 (-0.008)
- image 459634: 59 pairs, mean dz +0.087; top inputs 53 (+0.034), 72 (+0.022), 40 (+0.006), 107 (-0.006), 90 (+0.005)
- image 474028: 49 pairs, mean dz +0.007; top inputs 53 (+0.018), 35 (-0.007), 64 (-0.006), 88 (+0.006), 40 (-0.005)
- image 476770: 19 pairs, mean dz -0.054; top inputs 35 (-0.013), 53 (+0.011), 19 (-0.010), 48 (+0.009), 86 (-0.008)
- image 499266: 8 pairs, mean dz -0.021; top inputs 40 (-0.020), 48 (+0.016), 53 (+0.014), 64 (-0.011), 90 (-0.010)
- image 512476: 34 pairs, mean dz +0.068; top inputs 53 (+0.027), 72 (+0.012), 48 (+0.010), 74 (+0.008), 25 (+0.008)
- image 519338: 51 pairs, mean dz +0.060; top inputs 53 (+0.031), 72 (+0.013), 35 (-0.009), 40 (-0.007), 32 (+0.007)
- image 523100: 5 pairs, mean dz +0.122; top inputs 53 (+0.052), 74 (+0.041), 50 (+0.024), 75 (+0.016), 64 (-0.016)
- image 545007: 35 pairs, mean dz +0.015; top inputs 53 (+0.016), 59 (-0.012), 106 (+0.011), 35 (-0.010), 75 (+0.009)
- image 545594: 22 pairs, mean dz +0.114; top inputs 53 (+0.032), 72 (+0.018), 25 (+0.013), 88 (+0.011), 107 (+0.010)
- image 551794: 71 pairs, mean dz -0.006; top inputs 53 (+0.016), 35 (-0.007), 59 (-0.006), 48 (+0.005), 64 (-0.005)
- image 560911: 14 pairs, mean dz +0.043; top inputs 72 (+0.017), 53 (+0.016), 48 (+0.009), 90 (+0.008), 75 (+0.007)
- image 579655: 4 pairs, mean dz +0.034; top inputs 72 (+0.039), 53 (+0.032), 35 (-0.031), 48 (+0.021), 32 (+0.021)
- image 581615: 24 pairs, mean dz +0.004; top inputs 53 (+0.016), 50 (+0.012), 59 (-0.007), 69 (-0.006), 19 (-0.006)

Contradicting pairs (top pre-nonlinearity input opposes dz): 392 of 1762; panels saved for 3.
Crops: /home/aryan/Repos/wsp-replication/research/audit/backbone_contributor_crops/pilot.
