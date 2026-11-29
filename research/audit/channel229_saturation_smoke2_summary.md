# Channel 229 saturation diagnostic: summary

Sigma of channel 229 at features.0: 0.0641.
3x3 depthwise kernel sum for channel 229: +1.4535 (median over all 672 channels: -0.0024).
Manual pipeline check, max error vs head output: 0.00e+00.

| condition | rows | below 0 | above 6 | responsive | mean |post change| | mean |coord change| dx,dy,dw,dh |
|---|---|---|---|---|---|---|
| baseline | 12 | 0.67 | 0.00 | 0.33 | 0.0000 | 0.0000, 0.0000, 0.0000, 0.0000 |
| uniform_plus | 12 | 0.42 | 0.00 | 0.58 | 0.8634 | 0.0425, 0.0300, 0.4151, 0.3157 |
| uniform_minus | 12 | 1.00 | 0.00 | 0.00 | 0.2066 | 0.0074, 0.0051, 0.0689, 0.0528 |
| center_plus | 12 | 0.58 | 0.00 | 0.42 | 0.1095 | 0.0048, 0.0034, 0.0469, 0.0356 |
| center_minus | 12 | 0.67 | 0.00 | 0.33 | 0.0928 | 0.0030, 0.0021, 0.0275, 0.0212 |

Zero crossings (baseline pre-activation <= 0 vs perturbed > 0):
- uniform_plus: baseline off 8 of 12 rows; crossed on 3 (fraction of off 0.38); crossed off 0
- uniform_minus: baseline off 8 of 12 rows; crossed on 0 (fraction of off 0.00); crossed off 4
- center_plus: baseline off 8 of 12 rows; crossed on 1 (fraction of off 0.12); crossed off 0
- center_minus: baseline off 8 of 12 rows; crossed on 0 (fraction of off 0.00); crossed off 0

Post moved (>0.01) but coordinates barely changed (<0.001): 0 rows.
