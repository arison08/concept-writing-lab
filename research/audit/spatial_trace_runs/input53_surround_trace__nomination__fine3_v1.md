# Discovery trace and nomination

Protocol `research/spatial_trace_protocols/input53_surround_trace.toml` (sha256 76c759940428), v1. Primary surround: angle 0, contrast 0.24. Clamp: every arm gets the matched control's natural gain vectors at 4.block.2, 5.block.2, 6.block.2, 11.block.2, 12.block.2. Images 46 images; cells [[5, 5], [5, 14], [14, 5], [14, 14], [8, 8], [8, 11], [11, 8], [11, 11]].

Split role: trace and nomination. Exposure: 46 boundary-pilot discovery images: gate and cue discovery, visual pilot fitting (surround stimuli measured), SE gain run surround_se_gains__discovery__v1 (these exact arms and the all-five clamp); not fresh. Sealed: [4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split (far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read.

368 units in 46 images; per-cell checks failed: 0. Replay against the SE run: natural 0.0e+00, clamped 0.0e+00, control gains 0.0e+00, saved Iclamp 0.0e+00 (tolerance 1.0e-04); against the visual pilot 4.8e-07.

## Interaction along features[0] under the all-five clamp

| tap | map (C×H×W) | core | RMS I core | RMS (C−ctrl) core | RMS (S−ctrl) core | ρ core | Δρ | core share of rf energy | rings to 80% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| input | 3×320×320 | 48×48 | 0.0e+00 | 3.2e-01 | 2.9e-01 | +0.000 | – | – | – |
| b0 | 16×160×160 | 24×24 | 7.9e-03 | 4.8e-01 | 4.8e-01 | +0.008 | +0.008 | +0.616 | 1 |
| b1 | 16×160×160 | 24×24 | 3.0e-02 | 5.7e-01 | 5.3e-01 | +0.027 | +0.019 | +0.390 | 3 |
| b2 | 24×80×80 | 12×12 | 7.4e-02 | 5.3e-01 | 4.7e-01 | +0.074 | +0.047 | +0.504 | 2 |
| b3 | 24×80×80 | 12×12 | 4.4e-01 | 8.5e-01 | 8.4e-01 | +0.259 | +0.185 | +0.494 | 2 |
| b4 | 40×40×40 | 6×6 | 4.9e-01 | 7.4e-01 | 6.4e-01 | +0.355 | +0.096 | +0.554 | 1 |
| b5 | 40×40×40 | 6×6 | 8.3e-01 | 1.0e+00 | 9.2e-01 | +0.420 | +0.065 | +0.583 | 1 |
| b6 | 40×40×40 | 6×6 | 1.2e+00 | 1.4e+00 | 1.2e+00 | +0.466 | +0.046 | +0.581 | 1 |
| b7 | 80×20×20 | 3×3 | 8.1e-01 | 8.5e-01 | 6.8e-01 | +0.527 | +0.061 | +0.782 | 1 |
| b8 | 80×20×20 | 3×3 | 1.0e+00 | 1.0e+00 | 8.4e-01 | +0.540 | +0.013 | +0.723 | 1 |
| b9 | 80×20×20 | 3×3 | 1.2e+00 | 1.2e+00 | 9.6e-01 | +0.540 | +3.1e-04 | +0.687 | 1 |
| b10 | 80×20×20 | 3×3 | 1.4e+00 | 1.4e+00 | 1.1e+00 | +0.540 | -7.1e-05 | +0.655 | 1 |
| b11 | 112×20×20 | 3×3 | 4.7e-01 | 4.4e-01 | 3.7e-01 | +0.573 | +0.033 | +0.763 | 1 |
| b12 | 112×20×20 | 3×3 | 1.1e+00 | 9.8e-01 | 8.2e-01 | +0.600 | +0.026 | +1.000 | 0 |
| b3.expand_pre | 72×80×80 | 12×12 | 3.1e-02 | 2.1e-01 | 1.9e-01 | +0.075 | +6.0e-04 | +0.496 | 2 |
| b3.expand | 72×80×80 | 12×12 | 3.2e-02 | 1.7e-01 | 1.5e-01 | +0.102 | +0.028 | +0.482 | 2 |
| b3.dw_conv | 72×80×80 | 12×12 | 2.9e-02 | 1.0e-01 | 8.9e-02 | +0.156 | +0.082 | +0.473 | 2 |
| b3.dw_pre | 72×80×80 | 12×12 | 9.7e-02 | 3.0e-01 | 2.9e-01 | +0.166 | +0.092 | +0.512 | 2 |
| b3.dw_post | 72×80×80 | 12×12 | 1.2e-01 | 2.0e-01 | 2.0e-01 | +0.296 | +0.222 | +0.506 | 2 |
| b3.proj | 24×80×80 | 12×12 | 4.1e-01 | 5.8e-01 | 6.1e-01 | +0.346 | +0.272 | +0.488 | 2 |

ρ core = RMS of the interaction CS − S − C + ctrl over all channels of the core footprint divided by the summed RMS of the two main effects there. Δρ is the change from the preceding block boundary; for fine taps inside block i it is the change from the block input b(i−1), and fine taps never enter the nomination. With every SE gain fixed, each block is affine except its ReLU/Hardswish activations, so the interaction can only be created at activations and is otherwise transported linearly. Core = positions whose geometric centre lies in the three target cells' 48 px tiles; rf = all positions the target 3×3 window can read. Rings count positions outward from the core.

**Nomination (registered rule):** tap `b3`, channels all, window = core + 2 rings (holds +0.965 of the rf interaction energy; bar 0.8). Δρ = +0.185. Ranking by Δρ: b3 +0.185, b4 +0.096, b5 +0.065, b7 +0.061, b2 +0.047. Informational: largest mean core interactions at this tap are channels [13, 18, 17, 14, 9, 19, 22, 12, 11, 16] (+0.87 of the squared channel means).


The nomination is a discovery choice. `freeze` records it with the protocol's reading bars before any evaluation image is patched; an override needs a written reason and is recorded beside the rule's choice.
