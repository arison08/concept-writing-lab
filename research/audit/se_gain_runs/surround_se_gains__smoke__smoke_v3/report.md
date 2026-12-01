# SE-gain mediation of the centre-by-surround interaction — smoke

Protocol `research/se_gain_protocols/surround_se_gains.toml` (sha256 c33c0bfc29b7), stimuli from `research/visual_protocols/input53_pixel_hypotheses.toml` (sha256 fa44d813b427). Split `discovery`: 2 images [2431, 3255], cells [[8, 8], [11, 11]], surround settings [[90, 0.24]]. 4 units (image × cell × surround setting).

Exposure: 46 boundary-pilot discovery images, previously used for gate and cue discovery and measured with these surround stimuli by the visual pilot (pilot_v1); not fresh. Sealed: [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read.

**Smoke run.** This checks the intervention machinery on two images. Values are descriptive; no intervals (fewer than five images), no verdict.

**Full scoring pending.** The primary surround contrast for the full experiment is chosen after the pilot's surround result (`[decision]` in the protocol).

## Checks before interpretation

- **Toy check:** pass. gain: expected case1, got case1 (I +13.907, clamp +0.000, G_f +13.907, G_r +13.907; per set {'se1': 'case1', 'se2': 'case2', 'all': 'case1'}); local: expected case3, got case3 (I +5.333, clamp +5.333, G_f +0.000, G_r +0.000; per set {'se1': 'case3', 'se2': 'case3', 'all': 'case3'}); conj: expected case2, got case2 (I +3072.000, clamp +1024.000, G_f +0.000, G_r +2048.000; per set {'se1': 'case2', 'se2': 'case3', 'all': 'case2'})
- **SE modules:** pass. Upstream of the projection inputs: `4.block.2` (72 ch, Hardsigmoid), `5.block.2` (120 ch, Hardsigmoid), `6.block.2` (120 ch, Hardsigmoid), `11.block.2` (480 ch, Hardsigmoid), `12.block.2` (672 ch, Hardsigmoid); global pools in that stack: 5. Downstream (never hooked): ['0.2', '1.block.2', '2.block.2'] in features[1]. Forcing each upstream gain to 1 moved input 53 by 4.block.2 0.529, 5.block.2 0.641, 6.block.2 0.589, 11.block.2 3.83, 12.block.2 3.27 (mean abs over the map). Forcing `features[1].0.2` left the projection inputs unchanged (max 0) and moved the box outputs by 7.21.
- **Identity gain replacement** (all five blocks given the image's own gains) reproduced the full forward (projection inputs, feat0, gate, all logits and offsets): max abs 0.00e+00.
- **Capture hooks** (hooked, nothing replaced) versus the unhooked forward: max abs 0.00e+00 (same batches). Sentinel unhooked forward after all arms of a cell: 0.00e+00. For scale, running the control alone instead of in a batch changes the float32 outputs by up to 2.3e-05 (readouts 6.2e-06); this is not a hook effect.
- **Hooks removed:** after every arm batch, forward hooks and pre-hooks remaining in the model (plus global hooks): max 0; after each cell 0.
- **Applied gain provenance:** every arm records, per block, the source condition and the fingerprint of the vector actually multiplied in. Replaced blocks matched their donor's natural gains to max abs 0.0e+00. Blocks left to recompute shifted from the image's natural gains by up to 0.0981 (downstream recomputation is active).
- **Cells passing all checks:** 4/4.
- **Stimulus reuse:** natural control, centre, surround and centre+surround readouts versus the pilot's saved rows (`research/audit/visual_runs/input53_pixel_hypotheses__discovery__pilot_v1`) for the same images and cells: 16 rows, 16 readouts each, max abs 3.98e-07; pixel accounting max abs 0.00e+00 (pass, tolerance 0.0001).

## Input 53 (primary): signed centre-by-surround interaction, 3×3 mean

Intact interaction I = -0.9844; centre-present surround effect CS − C = -0.4233; centre-absent surround effect S − ctrl = +0.5611.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.9696 | +0.98 | -0.0379 | +0.04 | -0.0165 | +0.02 | case3 |
| se5 | -1.0032 | +1.02 | +0.0307 | -0.03 | +0.0231 | -0.02 | case3 |
| se6 | -1.0132 | +1.03 | -0.0146 | +0.01 | +0.0348 | -0.04 | case3 |
| se11 | -1.0735 | +1.09 | -0.1649 | +0.17 | +0.1068 | -0.11 | case3 |
| se12 | -0.9921 | +1.01 | -0.0406 | +0.04 | +0.0096 | -0.01 | case3 |
| all5 | -1.1249 | +1.14 | -0.1145 | +0.12 | +0.1580 | -0.16 | case3 |

Swap components for input 53 (G_f = first − third column; G_r = second − fourth):

| SE set | C ← CS gains | CS − (CS ← C gains) | ctrl ← S gains | S − (S ← ctrl gains) |
|---|---:|---:|---:|---:|
| se4 | -0.0177 | -0.0328 | +0.0202 | -0.0163 |
| se5 | +0.0406 | -0.0087 | +0.0099 | -0.0317 |
| se6 | -0.0306 | +0.0353 | -0.0160 | +0.0005 |
| se11 | -0.1735 | -0.0560 | -0.0086 | -0.1628 |
| se12 | -0.0466 | -0.0228 | -0.0060 | -0.0324 |
| all5 | -0.1312 | -0.0110 | -0.0167 | -0.1690 |

## Secondary readouts

### input 53, centre cell (`x53_center`)

Intact interaction I = +0.0699; centre-present surround effect CS − C = -0.8346; centre-absent surround effect S − ctrl = -0.9045.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | +0.1231 | +1.76 | -0.0279 | -0.40 | -0.0532 | -0.76 | case3 |
| se5 | +0.0791 | +1.13 | +0.0207 | +0.30 | +0.0011 | +0.02 | case3 |
| se6 | +0.0812 | +1.16 | -0.0067 | -0.10 | +0.0029 | +0.04 | case3 |
| se11 | -0.1433 | -2.05 | -0.1467 | -2.10 | +0.1282 | +1.83 | case2 |
| se12 | +0.0832 | +1.19 | -0.0628 | -0.90 | -0.0152 | -0.22 | case3 |
| all5 | -0.0200 | -0.29 | -0.1370 | -1.96 | +0.0612 | +0.88 | case2 |

### input 72 (3×3 mean) (`x72`)

Intact interaction I = -0.4660; centre-present surround effect CS − C = +0.2878; centre-absent surround effect S − ctrl = +0.7539.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.4634 | +0.99 | +0.0022 | -0.00 | +0.0014 | -0.00 | case3 |
| se5 | -0.4793 | +1.03 | +0.0165 | -0.04 | -0.0019 | +0.00 | case3 |
| se6 | -0.5193 | +1.11 | +0.0184 | -0.04 | +0.0470 | -0.10 | case3 |
| se11 | -0.4572 | +0.98 | -0.0337 | +0.07 | +0.0598 | -0.13 | case3 |
| se12 | -0.4508 | +0.97 | +0.0248 | -0.05 | +0.0014 | -0.00 | case3 |
| all5 | -0.6011 | +1.29 | +0.0749 | -0.16 | +0.1777 | -0.38 | case3 |

### channel 229 gate before ReLU6 (`g229_pre`)

Intact interaction I = -0.8291; centre-present surround effect CS − C = -1.7999; centre-absent surround effect S − ctrl = -0.9708.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.7571 | +0.91 | -0.0401 | +0.05 | -0.0697 | +0.08 | case3 |
| se5 | -0.8318 | +1.00 | +0.0280 | -0.03 | +0.0214 | -0.03 | case3 |
| se6 | -0.7322 | +0.88 | -0.0827 | +0.10 | -0.0839 | +0.10 | case3 |
| se11 | -0.8279 | +1.00 | -0.2049 | +0.25 | +0.0358 | -0.04 | case3 |
| se12 | -0.8511 | +1.03 | +0.0210 | -0.03 | -0.0001 | +0.00 | case3 |
| all5 | -0.6006 | +0.72 | -0.3107 | +0.37 | -0.1119 | +0.13 | between |

### channel 229 width contribution (`route229_dw`)

Intact interaction I = -0.2060; centre-present surround effect CS − C = -0.2060; centre-absent surround effect S − ctrl = +0.0000.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.2133 | +1.04 | -0.0169 | +0.08 | +0.0000 | -0.00 | case3 |
| se5 | -0.2040 | +0.99 | +0.0406 | -0.20 | +0.0000 | -0.00 | case3 |
| se6 | -0.2094 | +1.02 | -0.1321 | +0.64 | +0.0000 | -0.00 | case3 |
| se11 | -0.2447 | +1.19 | -0.1874 | +0.91 | +0.0000 | -0.00 | case3 |
| se12 | -0.2232 | +1.08 | +0.0094 | -0.05 | +0.0000 | -0.00 | case3 |
| all5 | -0.2141 | +1.04 | -0.1914 | +0.93 | +0.0000 | -0.00 | case3 |

### full type-5 width (level 0) (`L0t5:dw`)

Intact interaction I = -0.6226; centre-present surround effect CS − C = +0.9547; centre-absent surround effect S − ctrl = +1.5773.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | -0.6670 | +1.07 | +0.0947 | -0.15 | +0.0305 | -0.05 | case3 |
| se5 | -0.7171 | +1.15 | +0.1781 | -0.29 | +0.0449 | -0.07 | case3 |
| se6 | -0.8274 | +1.33 | -0.0155 | +0.02 | +0.1605 | -0.26 | case3 |
| se11 | -0.3045 | +0.49 | -0.0332 | +0.05 | -0.2323 | +0.37 | case2 |
| se12 | -0.9308 | +1.49 | -0.1333 | +0.21 | +0.2939 | -0.47 | case3 |
| all5 | -0.8154 | +1.31 | +0.2934 | -0.47 | +0.1781 | -0.29 | case3 |

### type-5 person − background (`L0t5:person_margin`)

Intact interaction I = +4.7785; centre-present surround effect CS − C = +0.1494; centre-absent surround effect S − ctrl = -4.6291.

| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | point reading (descriptive) |
|---|---:|---:|---:|---:|---:|---:|---|
| se4 | +4.9598 | +1.04 | -0.1837 | -0.04 | -0.1575 | -0.03 | case3 |
| se5 | +4.7028 | +0.98 | -0.1070 | -0.02 | +0.1196 | +0.03 | case3 |
| se6 | +4.7072 | +0.99 | +0.6217 | +0.13 | +0.1358 | +0.03 | case3 |
| se11 | +4.5392 | +0.95 | +0.8612 | +0.18 | +0.2080 | +0.04 | case3 |
| se12 | +5.3097 | +1.11 | -0.4050 | -0.08 | -0.0285 | -0.01 | case3 |
| all5 | +4.9767 | +1.04 | +0.8631 | +0.18 | +0.1793 | +0.04 | case3 |

## SE gain vectors

Natural gains per condition are saved per cell in `shards/image_<id>.npz` (keys `r<row>c<col>|<condition>|<block>`). Averages over units:

| block | mean gain (ctrl) | mean abs(g_CS − g_C) | mean abs(g_S − g_ctrl) | mean abs(gain interaction) | max abs(gain interaction) |
|---|---:|---:|---:|---:|---:|
| 4.block.2 | 0.4941 | 7.36e-03 | 7.46e-03 | 9.21e-04 | 5.54e-03 |
| 5.block.2 | 0.3196 | 8.78e-03 | 9.61e-03 | 2.49e-03 | 1.34e-02 |
| 6.block.2 | 0.3338 | 9.25e-03 | 1.01e-02 | 4.01e-03 | 1.76e-02 |
| 11.block.2 | 0.0972 | 1.03e-02 | 8.52e-03 | 6.07e-03 | 6.99e-02 |
| 12.block.2 | 0.1812 | 1.00e-02 | 7.16e-03 | 7.18e-03 | 1.18e-01 |

## How to read the three cases

Bars (provisional, set before any detector measurement; to be frozen with the primary contrast after the pilot's surround result): retained ≤ 0.5 counts as reduced, retained ≥ 0.8 as largely intact, and recreated ≥ 0.5 in a direction as recreated. With intervals, the whole interval must clear a bar.

1. **Clamp reduces, reciprocal swap recreates (case1).** clamping reduces the interaction and the reciprocal swap recreates it in both directions: SE gains at this set carry the interaction. The SE gains at that set are sufficient and necessary for the interaction under this stimulus. Next: compare single blocks to find which block carries it; the per-block clamps let downstream blocks recompute, so a block whose clamp alone removes the effect is upstream of or equal to the carrier.
2. **Clamp reduces, swap fails (case2).** clamping reduces the interaction but the swap does not recreate it in at least one direction: the gains are needed but act jointly with the pixel change (not sufficient on their own). The gain change multiplies features that only exist when the pixels also change (for example the centre's own response), so transplanting gains into the unchanged image does too little. Check which direction fails in the swap-component table: a failing forward swap (C ← CS gains ≈ ctrl ← S gains) with a working reverse swap means a gain × feature product, as in the toy's conj network. A clamp that over-reduces (retained < 0) means the clamp itself is a large intervention; read it alongside the swaps rather than alone.
3. **Clamp leaves it largely intact (case3).** clamping leaves the interaction largely intact: it travels mainly by the local spatial path, not these gains. The interaction is computed by overlapping convolutional receptive fields and the pointwise nonlinearities (Hardswish, residual sums). Next: trace the direct spatial path (window patches at the depthwise stages) rather than the gains.
- **no_interaction:** the intact interaction is not distinguishable from zero, so there is nothing to mediate. Do not interpret clamp or swap ratios when I is near zero: they divide by I. Without intervals (smoke), check that |I| is large relative to the main effects first.

