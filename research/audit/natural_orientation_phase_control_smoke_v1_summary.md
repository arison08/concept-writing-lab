# Natural texture phase control (smoke_v1)

6 windows from 2 reused images. Mean matched pixel RMS 0.01500.
Aligned edits use the patch's own Fourier phase. Shuffled edits keep the band magnitudes before retapering and use a deterministic random phase. All four arms share a no-clipping RMS cap.
The even component averages the positive and negative changes. The odd component is half their difference.
Primary diagnostic: aligned minus shuffled vertical even response of input 53.
All intervals are paired image bootstraps. Head comparisons are exploratory and pointwise.
Readouts are raw anchor offsets and class margins, with no decoding or AP. [4000:5000] stayed sealed.
Integrity checks {'rms_spread': 1.862645149230957e-09, 'absolute_edit_mean': 1.303851610012785e-10, 'range_error': 0.0}.

| Input-53 contrast | Even | Odd |
|---|---:|---:|
| aligned_horizontal | -0.0509 [-0.0948, -0.0070] | +0.0523 [+0.0247, +0.0800] |
| shuffled_horizontal | -0.0709 [-0.1495, +0.0077] | +0.0056 [-0.0020, +0.0131] |
| aligned_vertical | -0.0378 [-0.0581, -0.0175] | +0.0329 [-0.0080, +0.0737] |
| shuffled_vertical | -0.0082 [-0.0737, +0.0573] | -0.0349 [-0.0392, -0.0306] |
| vertical_phase | -0.0296 [-0.0749, +0.0156] | +0.0677 [+0.0312, +0.1043] |
| horizontal_phase | +0.0200 [-0.0148, +0.0547] | +0.0468 [+0.0266, +0.0669] |
| aligned_orientation | -0.0131 [-0.0367, +0.0105] | +0.0195 [+0.0063, +0.0327] |
| shuffled_orientation | -0.0627 [-0.0758, -0.0496] | +0.0404 [+0.0372, +0.0437] |

## Width and classification at anchor type 5

| Route and component | Contrast | dw | Person margin | Baseline top-class margin |
|---|---|---:|---:|---:|
| direct:even | vertical_phase | +0.2407 [-0.0733, +0.5546] | -0.0215 [-0.0977, +0.0547] | -0.0527 [-0.0977, -0.0076] |
| direct:even | horizontal_phase | +0.0189 [-0.1913, +0.2292] | +0.0239 [-0.0253, +0.0731] | -0.0010 [-0.0750, +0.0731] |
| direct:even | aligned_orientation | +0.0819 [+0.0032, +0.1607] | -0.1061 [-0.1359, -0.0762] | -0.0629 [-0.0762, -0.0497] |
| direct:even | shuffled_orientation | +0.3037 [+0.1212, +0.4861] | -0.1515 [-0.2470, -0.0559] | -0.1146 [-0.2470, +0.0178] |
| direct:odd | vertical_phase | -0.0161 [-0.1585, +0.1264] | -0.0321 [-0.0500, -0.0142] | -0.0477 [-0.0813, -0.0142] |
| direct:odd | horizontal_phase | -0.1535 [-0.2023, -0.1047] | +0.0264 [-0.0305, +0.0833] | -0.0337 [-0.1506, +0.0833] |
| direct:odd | aligned_orientation | -0.2573 [-0.4382, -0.0765] | +0.1514 [+0.0623, +0.2405] | +0.0694 [+0.0623, +0.0764] |
| direct:odd | shuffled_orientation | -0.1199 [-0.2071, -0.0327] | +0.0929 [-0.0352, +0.2210] | +0.0553 [-0.0352, +0.1457] |
| via53:even | vertical_phase | +0.0558 [-0.0131, +0.1248] | -0.0076 [-0.0184, +0.0031] | -0.0097 [-0.0184, -0.0010] |
| via53:even | horizontal_phase | -0.0287 [-0.0792, +0.0218] | +0.0191 [-0.0033, +0.0415] | +0.0007 [-0.0033, +0.0047] |
| via53:even | aligned_orientation | -0.0279 [-0.0306, -0.0252] | +0.0070 [+0.0058, +0.0081] | +0.0062 [+0.0058, +0.0066] |
| via53:even | shuffled_orientation | +0.0567 [+0.0355, +0.0778] | -0.0198 [-0.0302, -0.0093] | -0.0042 [-0.0093, +0.0009] |
| via53:odd | vertical_phase | -0.1065 [-0.1203, -0.0926] | +0.0242 [+0.0220, +0.0264] | +0.0109 [-0.0002, +0.0220] |
| via53:odd | horizontal_phase | -0.0632 [-0.0736, -0.0529] | +0.0136 [+0.0089, +0.0183] | +0.0043 [-0.0004, +0.0089] |
| via53:odd | aligned_orientation | -0.0029 [-0.0256, +0.0198] | -0.0023 [-0.0024, -0.0022] | -0.0040 [-0.0056, -0.0024] |
| via53:odd | shuffled_orientation | -0.0462 [-0.0723, -0.0200] | +0.0083 [+0.0059, +0.0106] | +0.0027 [-0.0053, +0.0106] |
