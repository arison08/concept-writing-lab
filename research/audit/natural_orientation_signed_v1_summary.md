# Signed natural orientation dose sweep (v1)

184 texture-rich windows on 38 previously evaluated images. Removal results are reused from the saved run.
Adds the exact signed opposite of the removal perturbation, with the same per-pair RMS and RGB headroom.
Odd = (add − remove)/2, the symmetric directional component. Even = (add + remove)/2, the deviation from symmetry.
Intervals are paired image bootstraps. [4000:5000] stayed sealed.

| Dose | Input-53 readout | Addition | Removal | Odd | Even |
|---|---|---:|---:|---:|---:|
| 0.5 | horizontal | +0.0065 [+0.0009, +0.0120] | -0.0032 [-0.0083, +0.0020] | +0.0049 [+0.0004, +0.0092] | +0.0017 [-0.0012, +0.0047] |
| 0.5 | vertical | -0.0053 [-0.0089, -0.0016] | -0.0032 [-0.0078, +0.0007] | -0.0011 [-0.0033, +0.0013] | -0.0043 [-0.0075, -0.0012] |
| 0.5 | horizontal_minus_vertical | +0.0119 [+0.0052, +0.0182] | -0.0000 [-0.0064, +0.0073] | +0.0059 [+0.0011, +0.0103] | +0.0059 [+0.0014, +0.0108] |
| 1.0 | horizontal | +0.0118 [+0.0002, +0.0232] | -0.0050 [-0.0146, +0.0050] | +0.0084 [+0.0004, +0.0162] | +0.0034 [-0.0039, +0.0107] |
| 1.0 | vertical | -0.0164 [-0.0236, -0.0090] | -0.0123 [-0.0232, -0.0029] | -0.0020 [-0.0062, +0.0024] | -0.0143 [-0.0225, -0.0071] |
| 1.0 | horizontal_minus_vertical | +0.0282 [+0.0141, +0.0416] | +0.0073 [-0.0058, +0.0214] | +0.0105 [+0.0022, +0.0181] | +0.0177 [+0.0069, +0.0293] |
| 2.0 | horizontal | +0.0199 [-0.0007, +0.0396] | -0.0055 [-0.0225, +0.0119] | +0.0127 [+0.0007, +0.0242] | +0.0072 [-0.0072, +0.0216] |
| 2.0 | vertical | -0.0378 [-0.0558, -0.0224] | -0.0389 [-0.0659, -0.0169] | +0.0005 [-0.0080, +0.0103] | -0.0383 [-0.0593, -0.0219] |
| 2.0 | horizontal_minus_vertical | +0.0577 [+0.0323, +0.0843] | +0.0334 [+0.0067, +0.0620] | +0.0122 [-0.0005, +0.0247] | +0.0455 [+0.0232, +0.0709] |

2× width_via229, horizontal minus vertical, addition +0.0354 [+0.0117, +0.0637], removal +0.0257 [+0.0034, +0.0549].

2× head_width_via53, horizontal minus vertical, addition -0.0902 [-0.1387, -0.0397], removal -0.0566 [-0.1148, -0.0012].

2× head_width_direct, horizontal minus vertical, addition -0.2308 [-0.3709, -0.0966], removal -0.0606 [-0.1871, +0.0588].

Mean target-band energy increases by arm and dose {'0.5': {'horizontal': 0.3894301607362848, 'vertical': 0.33448296259146737}, '1.0': {'horizontal': 0.8609054888822263, 'vertical': 0.7329076057279924}, '2.0': {'horizontal': 1.8539504205043416, 'vertical': 1.5614695284655646}}.
