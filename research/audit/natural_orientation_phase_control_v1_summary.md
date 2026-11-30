# Natural texture phase control (v1)

184 windows from 38 reused images. Mean matched pixel RMS 0.01511.
Aligned edits use the patch's own Fourier phase. Shuffled edits keep the band magnitudes before retapering and use a deterministic random phase. All four arms share a no-clipping RMS cap.
The even component averages the positive and negative changes. The odd component is half their difference.
Primary diagnostic: aligned minus shuffled vertical even response of input 53.
All intervals are paired image bootstraps. Head comparisons are exploratory and pointwise.
Readouts are raw anchor offsets and class margins, with no decoding or AP. [4000:5000] stayed sealed.
Mean fraction of final edit power inside the targeted band {'aligned_horizontal': 0.8690731664714606, 'shuffled_horizontal': 0.7799881152484728, 'aligned_vertical': 0.8778021196308343, 'shuffled_vertical': 0.7915526259204616}.
Integrity checks {'rms_spread': 1.862645149230957e-09, 'absolute_edit_mean': 2.98023217215615e-10, 'range_error': 0.0}.

| Input-53 contrast | Even | Odd |
|---|---:|---:|
| aligned_horizontal | +0.0072 [-0.0073, +0.0215] | +0.0127 [+0.0008, +0.0243] |
| shuffled_horizontal | +0.0012 [-0.0129, +0.0135] | +0.0019 [-0.0073, +0.0115] |
| aligned_vertical | -0.0383 [-0.0593, -0.0219] | +0.0005 [-0.0080, +0.0103] |
| shuffled_vertical | -0.0381 [-0.0588, -0.0208] | -0.0035 [-0.0099, +0.0026] |
| vertical_phase | -0.0002 [-0.0082, +0.0083] | +0.0041 [-0.0069, +0.0166] |
| horizontal_phase | +0.0060 [-0.0045, +0.0167] | +0.0108 [-0.0012, +0.0226] |
| aligned_orientation | +0.0455 [+0.0231, +0.0709] | +0.0122 [-0.0005, +0.0247] |
| shuffled_orientation | +0.0393 [+0.0195, +0.0629] | +0.0054 [-0.0068, +0.0178] |

## Width and classification at anchor type 5

| Route and component | Contrast | dw | Person margin | Baseline top-class margin |
|---|---|---:|---:|---:|
| direct:even | vertical_phase | +0.0084 [-0.0520, +0.0718] | -0.0321 [-0.0632, -0.0022] | -0.0059 [-0.0323, +0.0221] |
| direct:even | horizontal_phase | +0.0024 [-0.0509, +0.0526] | -0.0117 [-0.0431, +0.0172] | -0.0093 [-0.0418, +0.0210] |
| direct:even | aligned_orientation | -0.1451 [-0.2243, -0.0625] | -0.0686 [-0.1381, -0.0041] | -0.0223 [-0.0804, +0.0313] |
| direct:even | shuffled_orientation | -0.1391 [-0.2410, -0.0436] | -0.0889 [-0.1641, -0.0235] | -0.0188 [-0.0853, +0.0406] |
| direct:odd | vertical_phase | +0.0588 [-0.0034, +0.1259] | -0.0146 [-0.0588, +0.0228] | -0.0072 [-0.0435, +0.0272] |
| direct:odd | horizontal_phase | -0.0162 [-0.0721, +0.0413] | +0.0309 [-0.0089, +0.0704] | -0.0153 [-0.0560, +0.0250] |
| direct:odd | aligned_orientation | -0.0850 [-0.1911, +0.0140] | +0.0513 [-0.0108, +0.1136] | +0.0089 [-0.0404, +0.0554] |
| direct:odd | shuffled_orientation | -0.0100 [-0.0728, +0.0553] | +0.0058 [-0.0457, +0.0519] | +0.0170 [-0.0080, +0.0428] |
| via53:even | vertical_phase | +0.0002 [-0.0229, +0.0202] | -0.0014 [-0.0051, +0.0026] | -0.0001 [-0.0025, +0.0027] |
| via53:even | horizontal_phase | -0.0167 [-0.0418, +0.0073] | +0.0040 [-0.0023, +0.0105] | +0.0018 [-0.0021, +0.0057] |
| via53:even | aligned_orientation | -0.0733 [-0.1167, -0.0314] | +0.0268 [+0.0138, +0.0428] | +0.0040 [-0.0019, +0.0099] |
| via53:even | shuffled_orientation | -0.0564 [-0.0863, -0.0295] | +0.0214 [+0.0106, +0.0357] | +0.0021 [-0.0017, +0.0061] |
| via53:odd | vertical_phase | +0.0043 [-0.0166, +0.0263] | +0.0016 [-0.0028, +0.0066] | +0.0010 [-0.0013, +0.0037] |
| via53:odd | horizontal_phase | -0.0290 [-0.0491, -0.0082] | +0.0043 [-0.0016, +0.0104] | +0.0009 [-0.0021, +0.0042] |
| via53:odd | aligned_orientation | -0.0168 [-0.0489, +0.0159] | +0.0048 [-0.0022, +0.0118] | -0.0001 [-0.0032, +0.0031] |
| via53:odd | shuffled_orientation | +0.0164 [-0.0113, +0.0450] | +0.0021 [-0.0032, +0.0074] | +0.0001 [-0.0033, +0.0036] |
