# Independent phase grid: proposed follow-up and frozen mixed-harmonic predictions

Settings: [two_grating_phase_grid.toml](two_grating_phase_grid.toml). Analyzer: [phase_tagging/README.md](../phase_tagging/README.md). Frozen predictions: `research/audit/phase_tagging/two_grating_phase_grid__proposal__v1.json`. Status: **proposed; no detector run of this grid exists.**

## Why a new grid

The frozen evaluation `two_grating_phase__discovery__unseen_v1` sets A's phase to 0 or π only. On that 2 × 4 grid, the four mixed second-order bins (±1, ±1) collapse to their cosine part c(1, k) + c(−1, k). That is an A-polarity contrast against B's first harmonic. Terms in sin φ_A are invisible, and A's second harmonic is confounded with the mean. The analyzer can still read that limited phase contrast once the run has its frozen score.

A full two-dimensional phase spectrum needs both phases swept independently. On this protocol's 5 × 5 grid every second-order mixed bin is resolved, with the nearest alias at order 5. In the ReLU toy, unresolved harmonics leak 2.5% (relative) into those bins, against 7.5% on the 2 × 4 grid.

## Design

- **Pairs:** `sf` (horizontal 32 px + horizontal 16 px) and `ori` (horizontal + vertical 32 px), in the visual pilot's gray-filled taper. Both share headroom and the same taper.
- **Amplitudes:** contrast 0.06 and 0.12 per component. Both are clip-free for any photo; the largest wave sum is 0.339 against the 0.5 limit.
- **Phases:**
  - φ_A ∈ {0.3, 1.9, 3.5, 5.1, 6.7}/8 cycle and rel ∈ {0, 1.6, 3.2, 4.8, 6.4}/8.
  - This gives a 5 × 5 Cartesian grid for both pairs: ori φ_B ∈ {0.3 + 1.6m}/8, sf φ_B ∈ {0.6 + 1.6m}/8.
  - No A phase is an integer eighth, so every joint stimulus is new. Earlier runs measured only integer-eighth A phases.
- **Contexts:** all 46 boundary-pilot discovery images × cells (8, 8), (8, 11), (11, 8) and (11, 11). That gives 184 contexts per pair and amplitude, and 18,400 joint arms. The validation images stay reserved.
- **Engine:**
  - The unchanged phase engine with `--device cuda`, with taps input, stem_bn, b3, b6, b9, b12 and proj_bn.
  - For each cell, predictions are sealed from the isolated arms before the joint arms are forwarded.
  - The engine's own frozen joint-MAE endpoints (E1, E2, phase profile) also apply, because the run covers the full split.
- **Smoke:** A phase 0.5 (off the grid) with rel {0.8, 4.0}, on two images and one cell.

## Frozen predictions (written before any measurement of this grid)

| id | readout and family | prediction | why |
|---|---|---|---|
| P0 | all | Every engine check passes. Nothing clips. All 184 contexts have complete grids. The shards cover exactly the 46 images. | Validity |
| P1 | gate after ReLU6, (±1, ±1) | The b12 superposition explains a positive share of the measured mixed energy (95% image-bootstrap lower bound > 0), but less than 0.8 | The engine composes the gate's Hardswish and ReLU6 exactly but assumes additivity at b12. In the smoke it explained 17–51% of the gate's B-harmonic interaction |
| P2 | filter 229 after Hardswish (centre), (±1, ±1) | Transmission (the measured z229 interaction × Hardswish′ at the control) explains ≥ 0.8, and more than the engine (lower bound > 0) | In the smoke, ≥ 99.8% of the filter's interaction was transmitted from z229, and the engine explained under 4% |
| P3 | z229 (pre-Hardswish), (±1, ±1) | Engine RMS ≤ 10⁻³ × measured RMS | z is affine in b12, so superposition there predicts no interaction. In the smoke it was at float zero (3e−8 against 0.04) |
| P4 | z229 and f229 centre, (±1, ±1) | For each pair, the measured RMS ratio at contrast 0.06 versus 0.12 lies in [0.15, 0.40] | A second-order product term scales as (½)² = 0.25 when both amplitudes halve |

P1 and P2 are mechanism predictions. Together they say that most of the filter's mixed harmonics arise *upstream* of the projection inputs, while the gate's ReLU6 adds harmonics that the b12 composition partly captures. Third-order families, g229_pre, the ReLU6 transmission, inputs 53/72, type-5 width and the tap residuals are reported descriptively. Third order is descriptive because its nearest alias is adjacent (82% leakage on the ReLU toy).

**Disclosure:** I wrote these predictions after running the analyzer on the two-image CPU smoke of `two_grating_phase` (discovery phases, 1 × 4 grid). That smoke shows only the mean and B-harmonic families. No mixed harmonic has been observed anywhere. A CUDA replay of the 2 × 4 unseen evaluation (`two_grating_phase__discovery__unseen_cuda_v1`) had already been scored by another session. Its results were not read before the freeze; I saw only the status-page headline.

## Checks before measuring (done)

- **Stimulus:** `research/audit/phase_tagging/stimulus__two_grating_phase_grid__unseen__v1.md`
  - spatial FFT: rendered carrier phases, magnitude and power invariance, taper cross term
  - pixel and post-preprocessing four-arm identity on all 46 photos and four cells
  - clipping
  - stride lattice: aperture offset and carrier folding per tap
- **Toys and grid support:** `research/audit/phase_tagging/toys__v1.md`.
- **GPU:** the engine's CUDA path reproduced the CPU smoke within 3.1e−5 and passed every check. See `research/audit/phase_tagging/gpu_equivalence__v1.json`.

## Commands (pending; run when the GPU is otherwise idle)

```fish
.venv/bin/python research/phase_test.py smoke research/phase_protocols/two_grating_phase_grid.toml --tag v1 --device cuda
.venv/bin/python research/phase_test.py freeze research/phase_protocols/two_grating_phase_grid.toml --tag v1 --device cuda
.venv/bin/python research/phase_test.py measure research/phase_protocols/two_grating_phase_grid.toml --split discovery --phases unseen --tag v1 --frozen research/audit/phase_runs/two_grating_phase_grid__frozen__v1.json --device cuda --hours 2
.venv/bin/python research/phase_test.py score research/phase_protocols/two_grating_phase_grid.toml --run research/audit/phase_runs/two_grating_phase_grid__discovery__unseen_v1 --label v1 --frozen research/audit/phase_runs/two_grating_phase_grid__frozen__v1.json
.venv/bin/python research/phase_tag.py analyze --run research/audit/phase_runs/two_grating_phase_grid__discovery__unseen_v1 --tag v1 --proposal research/audit/phase_tagging/two_grating_phase_grid__proposal__v1.json
```

- **Runtime:** expect about 40 GPU minutes, based on the CPU-calibrated cost and the measured 6× GPU speed-up. Rerun the `measure` line unchanged to resume.
- **Analysis:** `analyze --proposal` refuses unless all of these hold:
  - the analyzer code matches its frozen hashes
  - the protocol and phase set match
  - the run was measured under the engine freeze on CUDA
  - the shards cover exactly the 46 images

The limited phase contrast of the 2 × 4 grid can be read from its scored CUDA replay. The original CPU run `unseen_v1` stopped unscored, and the analyzer refuses it:

```fish
.venv/bin/python research/phase_tag.py analyze --run research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v1 --tag v1
```
