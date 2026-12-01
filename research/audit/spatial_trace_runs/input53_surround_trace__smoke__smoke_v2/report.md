# Spatial trace and activation patching — engineering smoke (PASS)

Protocol `research/spatial_trace_protocols/input53_surround_trace.toml` (sha256 76c759940428), v1. Primary surround: angle 0, contrast 0.24. Clamp: every arm gets the matched control's natural gain vectors at 4.block.2, 5.block.2, 6.block.2, 11.block.2, 12.block.2. Images [2431, 3255]; cells [[5, 5], [5, 14], [14, 5], [14, 14], [8, 8], [8, 11], [11, 8], [11, 11]].

Split role: engineering smoke (discovery images). Exposure: 46 boundary-pilot discovery images: gate and cue discovery, visual pilot fitting (surround stimuli measured), SE gain run surround_se_gains__discovery__v1 (these exact arms and the all-five clamp); not fresh. Sealed: [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read.

Run time 5.0 min. Effects below are **descriptive**: two discovery images, no intervals, and a provisional candidate chosen from these same two images. They are engineering output, not evidence.

## Stage-by-stage checks

| # | stage | value | tolerance | pass |
|---:|---|---|---|---|
| 1 | protocol, pins, SE code | 10 pinned files match; SE runner code matches its discovery manifest (17 files) |  | pass |
| 2 | SE module verification (frozen se_gain_runner.detector.verify_se) | paths ['4.block.2', '5.block.2', '6.block.2', '11.block.2', '12.block.2']; downstream gain->1 moves x by 0.0e+00; hooks left 0 |  | pass |
| 3 | Hooked capture vs unhooked forward (same batch) | 0.0e+00 | 0 | pass |
| 4 | Stimulus replay vs visual pilot rows (64 natural arm rows, pixel accounting) | 4.0e-07; pixel 0.0e+00 | 1.0e-04 | pass |
| 5 | Natural readouts vs SE run natural rows | 0.0e+00 | 1.0e-04 | pass |
| 6 | Gain source: this run's control gains vs SE run's saved control vectors (5 blocks) | 0.0e+00 | 1.0e-04 | pass |
| 7 | Exact gain-source replacement: applied vs control gain, every arm and block | 0.0e+00 | 0 | pass |
| 8 | Clamped readouts vs SE run `@ all5 <- ctrl` rows | 0.0e+00 | 1.0e-04 | pass |
| 9 | Clamped and natural interactions vs SE saved unit values (I, all5:Iclamp) | 0.0e+00; natural 0.0e+00 | 1.0e-04 | pass |
| 10 | Clamped ctrl vs natural ctrl (full outputs) | 0.0e+00 | 1.0e-05 | pass |
| 11 | Tap consistency: b12 channel 53 core interaction vs x53 readout interaction | 2.1e-07 | 1.0e-05 | pass |
| 12 | Geometry: perturb everything outside rf at each of 20 taps → x53 change | 0.0e+00 | 1e-6 | pass |
| 13 | Geometry: perturb only rf's outer ring → x53 change (rf not overstated) | min 5.5e-06 | > 1e-6 | pass |
| 14 | Identity patch parity at every tap (core, all channels, all arms) | 0.0e+00 | 0 | pass |
| 15 | Candidate identity patch vs clamped intact (full outputs) | 0.0e+00 | 0 | pass |
| 16 | Patch geometry: realized = requested window; inside = donor; outside = original | windows match yes; 0.0e+00; 0.0e+00 | 0 | pass |
| 17 | Unpatched arms in patch batches vs clamped intact | 0.0e+00 | 0 | pass |
| 18 | Both patch directions exercised (patches applied per batch) | identity 64, removal 32, recreation 32, off_removal 32, off_recreation 32 | removal, recreation > 0 | pass |
| 19 | Off-centre control: available / overlaps candidate | 16/16 units; overlaps 0 | no overlap | pass |
| 20 | Hook cleanup: hooks left after every forward and cell; sentinel natural batch | 0; sentinel 0.0e+00 | 0 | pass |
| 21 | Determinism: patch-stage clamped readouts and traces vs trace stage | 0.0e+00 | 0 | pass |
| 22 | Per-cell checks (16 trace + 16 patch units) | 16/16, 16/16 | all | pass |

Gain provenance: every arm records, per block, source `ctrl` from the natural batch of this run, the fingerprint of the applied vector and its deviation from the donor (0). The clamp moved C, S and CS gains from their own natural values by up to 0.133.

## Trace at block boundaries (descriptive)

| tap | map (C×H×W) | core | RMS I core | RMS (C−ctrl) core | RMS (S−ctrl) core | ρ core | Δρ | core share of rf energy | rings to 80% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| input | 3×320×320 | 48×48 | 0.0e+00 | 3.2e-01 | 2.9e-01 | +0.000 | – | – | – |
| b0 | 16×160×160 | 24×24 | 7.9e-03 | 4.8e-01 | 4.8e-01 | +0.008 | +0.008 | +0.616 | 1 |
| b1 | 16×160×160 | 24×24 | 3.0e-02 | 5.7e-01 | 5.3e-01 | +0.027 | +0.019 | +0.390 | 3 |
| b2 | 24×80×80 | 12×12 | 7.4e-02 | 5.3e-01 | 4.7e-01 | +0.074 | +0.047 | +0.504 | 2 |
| b3 | 24×80×80 | 12×12 | 4.4e-01 | 8.5e-01 | 8.4e-01 | +0.259 | +0.185 | +0.494 | 2 |
| b4 | 40×40×40 | 6×6 | 4.9e-01 | 7.4e-01 | 6.4e-01 | +0.355 | +0.096 | +0.553 | 1 |
| b5 | 40×40×40 | 6×6 | 8.4e-01 | 1.0e+00 | 9.3e-01 | +0.424 | +0.069 | +0.585 | 1 |
| b6 | 40×40×40 | 6×6 | 1.2e+00 | 1.4e+00 | 1.2e+00 | +0.468 | +0.044 | +0.581 | 1 |
| b7 | 80×20×20 | 3×3 | 8.2e-01 | 8.6e-01 | 6.9e-01 | +0.532 | +0.064 | +0.779 | 1 |
| b8 | 80×20×20 | 3×3 | 1.0e+00 | 1.1e+00 | 8.5e-01 | +0.543 | +0.011 | +0.714 | 1 |
| b9 | 80×20×20 | 3×3 | 1.2e+00 | 1.2e+00 | 9.8e-01 | +0.541 | -0.002 | +0.681 | 1 |
| b10 | 80×20×20 | 3×3 | 1.4e+00 | 1.5e+00 | 1.2e+00 | +0.543 | +0.002 | +0.650 | 1 |
| b11 | 112×20×20 | 3×3 | 4.8e-01 | 4.6e-01 | 3.7e-01 | +0.575 | +0.031 | +0.767 | 1 |
| b12 | 112×20×20 | 3×3 | 1.1e+00 | 1.0e+00 | 8.3e-01 | +0.605 | +0.030 | +1.000 | 0 |

ρ core = RMS of the interaction CS − S − C + ctrl over all channels of the core footprint divided by the summed RMS of the two main effects there. Δρ is the change from the preceding block boundary; for fine taps inside block i it is the change from the block input b(i−1), and fine taps never enter the nomination. With every SE gain fixed, each block is affine except its ReLU/Hardswish activations, so the interaction can only be created at activations and is otherwise transported linearly. Core = positions whose geometric centre lies in the three target cells' 48 px tiles; rf = all positions the target 3×3 window can read. Rings count positions outward from the core.

**Provisional smoke candidate (two images, descriptive):** tap `b3`, channels all, window = core + 2 rings (holds +0.965 of the rf interaction energy; bar 0.8). Δρ = +0.185. Ranking by Δρ: b3 +0.185, b4 +0.096, b5 +0.069, b7 +0.064, b2 +0.047. Informational: largest mean core interactions at this tap are channels [13, 18, 17, 14, 9, 19, 22, 12, 11, 16] (+0.87 of the squared channel means).

### Finer taps around the provisional block (patch stage, same clamped forwards)

| tap | map (C×H×W) | core | RMS I core | RMS (C−ctrl) core | RMS (S−ctrl) core | ρ core | Δρ | core share of rf energy | rings to 80% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| b2 | 24×80×80 | 12×12 | 7.4e-02 | 5.3e-01 | 4.7e-01 | +0.074 | +0.047 | +0.504 | 2 |
| b3.expand_pre | 72×80×80 | 12×12 | 3.1e-02 | 2.1e-01 | 1.9e-01 | +0.075 | +6.0e-04 | +0.496 | 2 |
| b3.expand | 72×80×80 | 12×12 | 3.2e-02 | 1.7e-01 | 1.5e-01 | +0.102 | +0.028 | +0.482 | 2 |
| b3.dw_conv | 72×80×80 | 12×12 | 2.9e-02 | 1.0e-01 | 8.9e-02 | +0.156 | +0.082 | +0.473 | 2 |
| b3.dw_pre | 72×80×80 | 12×12 | 9.7e-02 | 3.0e-01 | 2.9e-01 | +0.166 | +0.092 | +0.512 | 2 |
| b3.dw_post | 72×80×80 | 12×12 | 1.2e-01 | 2.0e-01 | 2.0e-01 | +0.296 | +0.222 | +0.506 | 2 |
| b3.proj | 24×80×80 | 12×12 | 4.1e-01 | 5.8e-01 | 6.1e-01 | +0.346 | +0.272 | +0.488 | 2 |
| b3 | 24×80×80 | 12×12 | 4.4e-01 | 8.5e-01 | 8.4e-01 | +0.259 | +0.185 | +0.494 | 2 |

Forward order through block 3. For fine taps Δρ is the change from the block's input (b2); the last row is the block output after the residual add.

## Reciprocal patches on the provisional candidate (descriptive)

Candidate tap `b3`, channels all, window rule {'kind': 'core', 'rings': 2}. Removal patches CS with C's window and S with ctrl's window; recreation patches C with CS's window and ctrl with S's window. All five gains stay at the control's values in every patch arm. Image-weighted means over the smoke units; Δ = patched interaction − clamped intact interaction; recreated G = [R(C←CS) − R(C)] − [R(ctrl←S) − R(ctrl)].

| readout | I natural | I clamped | identity Δ | I after removal | removal Δ | recreated G | I after recreation | off-centre removal Δ | off-centre G | removal Δ − off | G − off |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| input 53, 3×3 mean (primary) | -1.4183 | -1.3495 | +0.0000 | -0.5122 | +0.8373 | -1.1026 | -0.2469 | +0.1259 | -0.2093 | +0.7114 | -0.8933 |
| input 72, 3×3 mean | -0.4726 | -0.5129 | +0.0000 | -0.3317 | +0.1812 | -0.2910 | -0.2219 | +0.0006 | -0.0835 | +0.1805 | -0.2075 |
| channel 229 before ReLU6 | -0.7537 | -0.4085 | +0.0000 | -0.5804 | -0.1719 | -0.4936 | +0.0851 | -0.0965 | +0.1889 | -0.0754 | -0.6825 |
| channel 229 after ReLU6 | -0.2130 | -0.2070 | +0.0000 | -0.2070 | +0.0000 | -0.2070 | +0.0000 | +0.0000 | -0.0990 | +0.0000 | -0.1080 |
| channel 229 raw type-5 width contribution | -0.2481 | -0.2411 | +0.0000 | -0.2411 | +0.0000 | -0.2411 | +0.0000 | +0.0000 | -0.1153 | +0.0000 | -0.1258 |
| full raw type-5 width (level 0) | +0.0188 | +0.0583 | +0.0000 | -0.2395 | -0.2977 | -0.3278 | +0.3861 | -0.0512 | -0.8125 | -0.2465 | +0.4847 |
| type-5 person − background | +3.2776 | +3.1718 | +0.0000 | +2.0868 | -1.0850 | +3.5844 | -0.4125 | -0.0348 | +0.7917 | -1.0502 | +2.7926 |


### Realized windows

| image | cell | tap map | candidate window (y0, y1, x0, x1) | rf | off-centre window | direction | inside rf | overlaps candidate |
|---:|---|---|---|---|---|---|---:|---|
| 2431 | [5, 5] | 24×80×80 | [12, 27, 12, 27] | [0, 56, 0, 56] | [12, 27, 28, 43] | right | +1.00 | no |
| 2431 | [5, 14] | 24×80×80 | [12, 27, 48, 63] | [0, 56, 20, 79] | [12, 27, 64, 79] | right | +1.00 | no |
| 2431 | [14, 5] | 24×80×80 | [48, 63, 12, 27] | [20, 79, 0, 56] | [48, 63, 28, 43] | right | +1.00 | no |
| 2431 | [14, 14] | 24×80×80 | [48, 63, 48, 63] | [20, 79, 20, 79] | [48, 63, 64, 79] | right | +1.00 | no |
| 2431 | [8, 8] | 24×80×80 | [24, 39, 24, 39] | [0, 68, 0, 68] | [24, 39, 40, 55] | right | +1.00 | no |
| 2431 | [8, 11] | 24×80×80 | [24, 39, 36, 51] | [0, 68, 8, 79] | [24, 39, 52, 67] | right | +1.00 | no |
| 2431 | [11, 8] | 24×80×80 | [36, 51, 24, 39] | [8, 79, 0, 68] | [36, 51, 40, 55] | right | +1.00 | no |
| 2431 | [11, 11] | 24×80×80 | [36, 51, 36, 51] | [8, 79, 8, 79] | [36, 51, 52, 67] | right | +1.00 | no |
| 3255 | [5, 5] | 24×80×80 | [12, 27, 12, 27] | [0, 56, 0, 56] | [12, 27, 28, 43] | right | +1.00 | no |
| 3255 | [5, 14] | 24×80×80 | [12, 27, 48, 63] | [0, 56, 20, 79] | [12, 27, 64, 79] | right | +1.00 | no |
| 3255 | [14, 5] | 24×80×80 | [48, 63, 12, 27] | [20, 79, 0, 56] | [48, 63, 28, 43] | right | +1.00 | no |
| 3255 | [14, 14] | 24×80×80 | [48, 63, 48, 63] | [20, 79, 20, 79] | [48, 63, 64, 79] | right | +1.00 | no |
| 3255 | [8, 8] | 24×80×80 | [24, 39, 24, 39] | [0, 68, 0, 68] | [24, 39, 40, 55] | right | +1.00 | no |
| 3255 | [8, 11] | 24×80×80 | [24, 39, 36, 51] | [0, 68, 8, 79] | [24, 39, 52, 67] | right | +1.00 | no |
| 3255 | [11, 8] | 24×80×80 | [36, 51, 24, 39] | [8, 79, 0, 68] | [36, 51, 40, 55] | right | +1.00 | no |
| 3255 | [11, 11] | 24×80×80 | [36, 51, 36, 51] | [8, 79, 8, 79] | [36, 51, 52, 67] | right | +1.00 | no |

Shards: `trace/shards/` and `patch/shards/` (`.json.gz` per image with every arm's readouts, gain provenance, geometry and checks; `.npz` with per-channel core statistics, compact core windows of the interaction at every tap and the control gain vectors). `smoke.json` holds the full check record.
