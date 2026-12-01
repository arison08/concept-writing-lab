# SE-gain mediation of the centre-by-surround interaction

Protocol `research/se_gain_protocols/surround_se_gains.toml` (sha256 e327046606a9), stimuli from `research/visual_protocols/input53_pixel_hypotheses.toml` (sha256 fa44d813b427). Split `discovery`: 46 images [2431, 3255, 30504, 41990, 42102, 45070, 55072, 60449, 67616, 76731, 109827, 109916, 128658, 133645, 136334, 136355, 168619, 173799, 181542, 187734, 214753, 233238, 263796, 263966, 289229, 290163, 311950, 325031, 331817, 347693, 357567, 367386, 426795, 459634, 474028, 476770, 499266, 512476, 519338, 523100, 545007, 545594, 551794, 560911, 579655, 581615], cells [[5, 5], [5, 14], [14, 5], [14, 14], [8, 8], [8, 11], [11, 8], [11, 11]], surround settings [[90, 0.06], [90, 0.12], [90, 0.24], [0, 0.06], [0, 0.12], [0, 0.24]]. 368 units (image × cell × surround setting).

Exposure: 46 boundary-pilot discovery images, previously used for gate and cue discovery and measured with these surround stimuli by the visual pilot (pilot_v1); not fresh. Sealed: [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read.

## Checks before interpretation

- **Identity gain replacement** (all five blocks given the image's own gains) reproduced the full forward (projection inputs, feat0, gate, all logits and offsets): max abs 0.00e+00.
- **Capture hooks** (hooked, nothing replaced) versus the unhooked forward: max abs 0.00e+00 (same batches). Sentinel unhooked forward after all arms of a cell: 0.00e+00. For scale, running the control alone instead of in a batch changes the float32 outputs by up to 4.4e-05 (readouts 2.0e-05); this is not a hook effect.
- **Hooks removed:** after every arm batch, forward hooks and pre-hooks remaining in the model (plus global hooks): max 0; after each cell 0.
- **Applied gain provenance:** every arm records, per block, the source condition and the fingerprint of the vector actually multiplied in. Replaced blocks matched their donor's natural gains to max abs 0.0e+00. Blocks left to recompute shifted from the image's natural gains by up to 0.11 (downstream recomputation is active).
- **Cells passing all checks:** 368/368.

## Input 53 (primary): signed centre-by-surround interaction, 3×3 mean

Intact interaction I = -1.3031 [-1.3760, -1.2295]; centre-present surround effect CS − C = -0.9215 [-1.0049, -0.8353]; centre-absent surround effect S − ctrl = +0.3817 [+0.3068, +0.4556].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -1.3177 [-1.3915, -1.2424] | +1.01 [+1.01, +1.01] | -0.0264 [-0.0313, -0.0215] | +0.02 [+0.02, +0.02] | +0.0121 [+0.0082, +0.0161] | -0.01 [-0.01, -0.01] | case3 |
| se5 | -1.3394 [-1.4181, -1.2594] | +1.03 [+1.02, +1.04] | +0.0055 [-0.0031, +0.0142] | -0.00 [-0.01, +0.00] | +0.0393 [+0.0278, +0.0516] | -0.03 [-0.04, -0.02] | case3 |
| se6 | -1.2606 [-1.3314, -1.1862] | +0.97 [+0.95, +0.98] | +0.0155 [+0.0028, +0.0292] | -0.01 [-0.02, -0.00] | -0.0375 [-0.0553, -0.0203] | +0.03 [+0.02, +0.04] | case3 |
| se11 | -1.2850 [-1.3565, -1.2127] | +0.99 [+0.97, +1.00] | +0.0063 [-0.0165, +0.0303] | -0.00 [-0.02, +0.01] | -0.0013 [-0.0160, +0.0128] | +0.00 [-0.01, +0.01] | case3 |
| se12 | -1.2760 [-1.3398, -1.2089] | +0.98 [+0.97, +0.99] | -0.0552 [-0.0729, -0.0384] | +0.04 [+0.03, +0.05] | -0.0137 [-0.0281, +0.0005] | +0.01 [-0.00, +0.02] | case3 |
| all5 | -1.2750 [-1.3442, -1.2059] | +0.98 [+0.96, +1.00] | +0.0090 [-0.0251, +0.0433] | -0.01 [-0.03, +0.02] | -0.0046 [-0.0309, +0.0211] | +0.00 [-0.02, +0.02] | case3 |

Swap components for input 53 (G_f = first − third column; G_r = second − fourth):

| SE set | C ← CS gains | CS − (CS ← C gains) | ctrl ← S gains | S − (S ← ctrl gains) |
|---|---:|---:|---:|---:|
| se4 | -0.0207 [-0.0258, -0.0158] | +0.0061 [+0.0009, +0.0112] | +0.0056 [+0.0032, +0.0081] | -0.0060 [-0.0124, +0.0006] |
| se5 | +0.0164 [+0.0077, +0.0247] | +0.0151 [+0.0005, +0.0312] | +0.0109 [+0.0067, +0.0154] | -0.0242 [-0.0347, -0.0137] |
| se6 | +0.0124 [-0.0007, +0.0260] | +0.0179 [+0.0008, +0.0360] | -0.0031 [-0.0078, +0.0014] | +0.0554 [+0.0362, +0.0760] |
| se11 | +0.0465 [+0.0232, +0.0712] | +0.0610 [+0.0432, +0.0798] | +0.0402 [+0.0300, +0.0514] | +0.0623 [+0.0404, +0.0861] |
| se12 | -0.0473 [-0.0661, -0.0295] | -0.0239 [-0.0428, -0.0050] | +0.0079 [+0.0007, +0.0153] | -0.0102 [-0.0211, +0.0006] |
| all5 | +0.0629 [+0.0266, +0.1001] | +0.0822 [+0.0446, +0.1216] | +0.0539 [+0.0426, +0.0659] | +0.0868 [+0.0497, +0.1260] |

## Secondary readouts

### input 53, centre cell (`x53_center`)

Intact interaction I = -0.7651 [-0.8655, -0.6627]; centre-present surround effect CS − C = -1.4585 [-1.5903, -1.3271]; centre-absent surround effect S − ctrl = -0.6934 [-0.8116, -0.5766].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.7597 [-0.8609, -0.6544] | +0.99 [+0.98, +1.00] | -0.0149 [-0.0206, -0.0089] | +0.02 [+0.01, +0.03] | -0.0052 [-0.0119, +0.0017] | +0.01 [-0.00, +0.02] | case3 |
| se5 | -0.8185 [-0.9202, -0.7162] | +1.07 [+1.05, +1.10] | -0.0034 [-0.0148, +0.0085] | +0.00 [-0.01, +0.02] | +0.0640 [+0.0491, +0.0788] | -0.08 [-0.11, -0.06] | case3 |
| se6 | -0.6389 [-0.7400, -0.5343] | +0.84 [+0.79, +0.88] | +0.0011 [-0.0159, +0.0178] | -0.00 [-0.02, +0.02] | -0.1153 [-0.1461, -0.0862] | +0.15 [+0.11, +0.19] | between |
| se11 | -0.7807 [-0.8793, -0.6756] | +1.02 [+0.99, +1.05] | -0.0227 [-0.0530, +0.0097] | +0.03 [-0.01, +0.07] | -0.0197 [-0.0404, +0.0013] | +0.03 [-0.00, +0.05] | case3 |
| se12 | -0.7430 [-0.8321, -0.6516] | +0.97 [+0.94, +1.00] | -0.0574 [-0.0808, -0.0351] | +0.08 [+0.05, +0.10] | -0.0112 [-0.0300, +0.0075] | +0.01 [-0.01, +0.04] | case3 |
| all5 | -0.6704 [-0.7634, -0.5720] | +0.88 [+0.82, +0.93] | -0.0311 [-0.0731, +0.0122] | +0.04 [-0.02, +0.09] | -0.0984 [-0.1394, -0.0592] | +0.13 [+0.08, +0.18] | case3 |

### input 72 (3×3 mean) (`x72`)

Intact interaction I = -0.6245 [-0.7046, -0.5373]; centre-present surround effect CS − C = +0.2284 [+0.1347, +0.3218]; centre-absent surround effect S − ctrl = +0.8530 [+0.7811, +0.9286].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.6316 [-0.7140, -0.5424] | +1.01 [+1.00, +1.02] | +0.0025 [-0.0019, +0.0069] | -0.00 [-0.01, +0.00] | +0.0085 [+0.0031, +0.0136] | -0.01 [-0.02, -0.01] | case3 |
| se5 | -0.6502 [-0.7292, -0.5659] | +1.04 [+1.02, +1.06] | +0.0138 [+0.0071, +0.0208] | -0.02 [-0.03, -0.01] | +0.0211 [+0.0109, +0.0319] | -0.03 [-0.05, -0.02] | case3 |
| se6 | -0.5486 [-0.6335, -0.4584] | +0.88 [+0.83, +0.92] | +0.0291 [+0.0120, +0.0478] | -0.05 [-0.08, -0.02] | -0.0775 [-0.1008, -0.0559] | +0.12 [+0.09, +0.17] | case3 |
| se11 | -0.6029 [-0.6920, -0.5116] | +0.97 [+0.92, +1.01] | +0.0025 [-0.0198, +0.0258] | -0.00 [-0.04, +0.03] | -0.0072 [-0.0261, +0.0115] | +0.01 [-0.02, +0.04] | case3 |
| se12 | -0.7389 [-0.8286, -0.6525] | +1.18 [+1.13, +1.25] | +0.0775 [+0.0498, +0.1084] | -0.12 [-0.18, -0.08] | +0.0940 [+0.0710, +0.1190] | -0.15 [-0.20, -0.11] | case3 |
| all5 | -0.6693 [-0.7729, -0.5716] | +1.07 [+1.00, +1.15] | +0.1414 [+0.0968, +0.1890] | -0.23 [-0.33, -0.15] | +0.0112 [-0.0204, +0.0444] | -0.02 [-0.07, +0.03] | case3 |

### channel 229 gate before ReLU6 (`g229_pre`)

Intact interaction I = -0.5399 [-0.7519, -0.3387]; centre-present surround effect CS − C = -3.1183 [-3.2995, -2.9324]; centre-absent surround effect S − ctrl = -2.5784 [-2.7736, -2.3957].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.5457 [-0.7589, -0.3432] | +1.01 [+0.99, +1.03] | -0.0397 [-0.0526, -0.0263] | +0.07 [+0.05, +0.12] | +0.0023 [-0.0073, +0.0122] | -0.00 [-0.02, +0.02] | case3 |
| se5 | -0.4555 [-0.6618, -0.2602] | +0.84 [+0.75, +0.89] | -0.1234 [-0.1470, -0.1000] | +0.23 [+0.16, +0.36] | -0.0498 [-0.0692, -0.0316] | +0.09 [+0.06, +0.15] | between |
| se6 | -0.4031 [-0.6116, -0.2073] | +0.75 [+0.59, +0.84] | -0.1030 [-0.1457, -0.0647] | +0.19 [+0.13, +0.28] | -0.1181 [-0.1620, -0.0762] | +0.22 [+0.14, +0.36] | between |
| se11 | -0.6050 [-0.7998, -0.4221] | +1.12 [+1.02, +1.30] | +0.1330 [+0.0637, +0.2032] | -0.25 [-0.52, -0.10] | +0.0033 [-0.0319, +0.0396] | -0.01 [-0.10, +0.05] | case3 |
| se12 | -0.3799 [-0.5788, -0.1943] | +0.70 [+0.53, +0.81] | -0.1641 [-0.2230, -0.1076] | +0.30 [+0.20, +0.46] | -0.1630 [-0.2160, -0.1132] | +0.30 [+0.21, +0.45] | between |
| all5 | -0.1428 [-0.3291, +0.0411] | +0.26 [-0.11, +0.46] | -0.2865 [-0.4001, -0.1814] | +0.53 [+0.37, +0.76] | -0.3610 [-0.4537, -0.2743] | +0.67 [+0.49, +1.00] | between |

### channel 229 width contribution (`route229_dw`)

Intact interaction I = -0.1908 [-0.3144, -0.0852]; centre-present surround effect CS − C = -0.2897 [-0.4177, -0.1851]; centre-absent surround effect S − ctrl = -0.0989 [-0.1539, -0.0539].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.1927 [-0.3161, -0.0870] | +1.01 [+1.00, +1.03] | -0.0174 [-0.0267, -0.0084] | +0.09 [+0.04, +0.20] | +0.0000 [+0.0000, +0.0000] | -0.00 [-0.00, +0.00] | case3 |
| se5 | -0.1933 [-0.3181, -0.0866] | +1.01 [+0.99, +1.04] | -0.0482 [-0.0722, -0.0270] | +0.25 [+0.16, +0.47] | +0.0000 [+0.0000, +0.0000] | -0.00 [-0.00, +0.00] | case3 |
| se6 | -0.1976 [-0.3253, -0.0894] | +1.04 [+1.01, +1.07] | -0.0762 [-0.1131, -0.0447] | +0.40 [+0.27, +0.70] | +0.0000 [+0.0000, +0.0000] | -0.00 [-0.00, +0.00] | case3 |
| se11 | -0.2190 [-0.3352, -0.1184] | +1.15 [+1.02, +1.48] | +0.0852 [+0.0345, +0.1422] | -0.45 [-1.22, -0.15] | +0.0000 [+0.0000, +0.0000] | -0.00 [-0.00, +0.00] | case3 |
| se12 | -0.1558 [-0.2596, -0.0659] | +0.82 [+0.65, +0.99] | -0.0817 [-0.1303, -0.0376] | +0.43 [+0.24, +0.75] | +0.0000 [+0.0000, +0.0000] | -0.00 [-0.00, +0.00] | between |
| all5 | -0.1595 [-0.2638, -0.0737] | +0.84 [+0.64, +1.15] | -0.1417 [-0.2267, -0.0699] | +0.74 [+0.53, +1.12] | +0.0000 [+0.0000, +0.0000] | -0.00 [-0.00, +0.00] | between |

### full type-5 width (level 0) (`L0t5:dw`)

Intact interaction I = -1.1120 [-1.5948, -0.6505]; centre-present surround effect CS − C = +1.3989 [+1.2120, +1.5811]; centre-absent surround effect S − ctrl = +2.5109 [+2.0475, +2.9781].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -1.1106 [-1.5942, -0.6466] | +1.00 [+0.99, +1.00] | +0.0423 [+0.0148, +0.0709] | -0.04 [-0.08, -0.01] | -0.0040 [-0.0085, +0.0005] | +0.00 [-0.00, +0.01] | case3 |
| se5 | -1.0967 [-1.5747, -0.6400] | +0.99 [+0.98, +0.99] | +0.2667 [+0.2155, +0.3228] | -0.24 [-0.41, -0.16] | -0.0010 [-0.0097, +0.0078] | +0.00 [-0.01, +0.01] | case3 |
| se6 | -1.1613 [-1.6444, -0.6986] | +1.04 [+1.02, +1.09] | +0.1054 [+0.0569, +0.1569] | -0.09 [-0.19, -0.05] | +0.0584 [+0.0351, +0.0829] | -0.05 [-0.10, -0.03] | case3 |
| se11 | -1.0552 [-1.5305, -0.5961] | +0.95 [+0.89, +0.99] | -0.1888 [-0.3165, -0.0674] | +0.17 [+0.07, +0.30] | +0.0154 [-0.0031, +0.0329] | -0.01 [-0.04, +0.00] | case3 |
| se12 | -1.1038 [-1.5816, -0.6437] | +0.99 [+0.95, +1.03] | -0.0691 [-0.1903, +0.0469] | +0.06 [-0.05, +0.16] | +0.0035 [-0.0098, +0.0170] | -0.00 [-0.02, +0.01] | case3 |
| all5 | -1.1053 [-1.5787, -0.6522] | +0.99 [+0.94, +1.05] | +0.1029 [-0.0852, +0.2800] | -0.09 [-0.35, +0.06] | +0.0819 [+0.0488, +0.1166] | -0.07 [-0.15, -0.04] | case3 |

### type-5 person − background (`L0t5:person_margin`)

Intact interaction I = +2.2995 [+1.9681, +2.6164]; centre-present surround effect CS − C = +1.5461 [+1.1859, +1.9093]; centre-absent surround effect S − ctrl = -0.7534 [-1.0742, -0.4279].

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | reading |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | +2.3753 [+2.0291, +2.7081] | +1.03 [+1.02, +1.05] | -0.1090 [-0.1379, -0.0794] | -0.05 [-0.06, -0.03] | -0.0741 [-0.1006, -0.0480] | -0.03 [-0.04, -0.02] | case3 |
| se5 | +2.4702 [+2.1244, +2.7957] | +1.07 [+1.05, +1.10] | +0.0419 [-0.0100, +0.0916] | +0.02 [-0.00, +0.04] | -0.1646 [-0.2137, -0.1183] | -0.07 [-0.10, -0.05] | case3 |
| se6 | +2.0093 [+1.6917, +2.3085] | +0.87 [+0.84, +0.91] | +0.1959 [+0.1146, +0.2870] | +0.09 [+0.05, +0.12] | +0.2529 [+0.1775, +0.3327] | +0.11 [+0.08, +0.14] | case3 |
| se11 | +1.9969 [+1.6871, +2.3046] | +0.87 [+0.82, +0.92] | +0.0399 [-0.0926, +0.1648] | +0.02 [-0.04, +0.07] | +0.2332 [+0.1338, +0.3351] | +0.10 [+0.06, +0.14] | case3 |
| se12 | +2.5184 [+2.1622, +2.8653] | +1.10 [+1.04, +1.16] | -0.0586 [-0.2065, +0.0762] | -0.03 [-0.09, +0.03] | -0.2647 [-0.3761, -0.1510] | -0.12 [-0.17, -0.06] | case3 |
| all5 | +2.0597 [+1.7170, +2.4258] | +0.90 [+0.81, +0.98] | +0.1889 [-0.0075, +0.3732] | +0.08 [-0.00, +0.16] | +0.1395 [-0.0225, +0.3055] | +0.06 [-0.01, +0.13] | case3 |

## SE gain vectors

Natural gains per condition are saved per cell in `shards/image_<id>.npz` (keys `r<row>c<col>|<condition>|<block>`). Averages over units:

| block | mean gain (ctrl) | mean abs(g_CS − g_C) | mean abs(g_S − g_ctrl) | mean abs(gain interaction) | max abs(gain interaction) |
|---|---:|---:|---:|---:|---:|
| 4.block.2 | 0.4865 | 8.95e-03 | 8.90e-03 | 8.99e-04 | 6.61e-03 |
| 5.block.2 | 0.3209 | 9.91e-03 | 1.10e-02 | 2.19e-03 | 1.35e-02 |
| 6.block.2 | 0.3320 | 1.30e-02 | 1.33e-02 | 2.88e-03 | 1.57e-02 |
| 11.block.2 | 0.0992 | 8.24e-03 | 7.44e-03 | 4.80e-03 | 6.55e-02 |
| 12.block.2 | 0.1864 | 9.12e-03 | 7.95e-03 | 6.00e-03 | 1.08e-01 |

## How to read the three cases

Bars (provisional, set before any detector measurement; to be frozen with the primary contrast after the pilot's surround result): retained ≤ 0.5 counts as reduced, retained ≥ 0.8 as largely intact, and recreated ≥ 0.5 in a direction as recreated. With intervals, the whole interval must clear a bar.

1. **Clamp reduces, reciprocal swap recreates (case1).** clamping reduces the interaction and the reciprocal swap recreates it in both directions: SE gains at this set carry the interaction. The SE gains at that set are sufficient and necessary for the interaction under this stimulus. Next: compare single blocks to find which block carries it; the per-block clamps let downstream blocks recompute, so a block whose clamp alone removes the effect is upstream of or equal to the carrier.
2. **Clamp reduces, swap fails (case2).** clamping reduces the interaction but the swap does not recreate it in at least one direction: the gains are needed but act jointly with the pixel change (not sufficient on their own). The gain change multiplies features that only exist when the pixels also change (for example the centre's own response), so transplanting gains into the unchanged image does too little. Check which direction fails in the swap-component table: a failing forward swap (C ← CS gains ≈ ctrl ← S gains) with a working reverse swap means a gain × feature product, as in the toy's conj network. A clamp that over-reduces (retained < 0) means the clamp itself is a large intervention; read it alongside the swaps rather than alone.
3. **Clamp leaves it largely intact (case3).** clamping leaves the interaction largely intact: it travels mainly by the local spatial path, not these gains. The interaction is computed by overlapping convolutional receptive fields and the pointwise nonlinearities (Hardswish, residual sums). Next: trace the direct spatial path (window patches at the depthwise stages) rather than the gains.
- **no_interaction:** the intact interaction is not distinguishable from zero, so there is nothing to mediate. Do not interpret clamp or swap ratios when I is near zero: they divide by I. Without intervals (smoke), check that |I| is large relative to the main effects first.

