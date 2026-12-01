# Frequency-tagging analyzer

`research/phase_tag.py` analyses the two-grating phase study in the frequency-tagging sense of [the reading note](../optics_and_signal_reading.md) (sections 1, 3 and 6). It is standalone and read-only on phase-engine runs. It lives outside `research/phase_engine/`, whose files are hash-frozen by the runs measured under them. It imports `phase_engine.stimuli` and `visual_runner.families` only to re-render exactly the engine's stimuli. Outputs go to `research/audit/phase_tagging/`.

## Two different Fourier transforms

| transform | over | answers |
|---|---|---|
| spatial FFT (`stimulus`) | pixels of one rendered image | Is the stimulus what was intended: carrier phases and amplitudes, no intermodulation in the input, no clipping? |
| phase DFT (`analyze`) | the experimental settings (φ_A, φ_B) of one readout | How does the detector combine the gratings? Mixed coefficients c(k_A, k_B) with k_A, k_B ≠ 0 |

The spatial check shows that the phase setting lives in the *phase* of each carrier's spatial coefficient. In the proposed grid, carrier magnitudes change by ≤0.5% and total power by ≤0.2% across settings, and the taper cross term is ≤0.1%. For the f + 2f pair, the difference frequency f_B − f_A equals f_A, so intermodulation cannot be read from the joint image's spectrum. The pixel four-arm residual J − A − B + C is the stimulus-side check.

## The four-arm interaction and what a grid supports

For every unit (image, cell, pair, contrast) and readout, I(φ_A, φ_B) = R(A+B) − R(A) − R(B) + R(0) from the shards. The analyzer compares it with:

- the engine's sealed `tap:b12` joint prediction converted to an interaction (`engine`)
- the phase-blind baseline (`power`); `additive` is I = 0 by definition
- for post-activation readouts, `transmission`: the measured interaction just before the activation times the activation's slope at the control. This tests whether mixed harmonics arise upstream or in the activation itself.

On N uniform settings with offset o, the DFT bin r holds Σ_{k ≡ r (mod N)} c(k) e^{i(k−r)o}. `grid.support` lists, for each component family, whether its bins are separate from each other and from every harmonic up to order 6. It also names the lowest-order intruders. A family is scored only when it is resolved, or when merged sign pairs leave its cosine part visible. Families that are unobservable or confounded with same- or lower-order harmonics are not scored.

| grid | A × B settings | mixed (±1, ±1) | third order (±2, ±1) |
|---|---|---|---|
| CPU smoke `discovery_v1` | 1 × 4 (A fixed) | unobservable: A has one setting | unobservable |
| frozen evaluation (`unseen_v1`, scored as the CUDA replay `unseen_cuda_v1`) | 2 × 4 (A ∈ {0, π}) | only the cosine part c(1, k) + c(−1, k): an A-polarity contrast against B's first harmonic; sin φ_A terms are invisible; nearest alias order 4 | confounded with first-order terms |
| proposed `two_grating_phase_grid` | 5 × 5 | all four bins resolved; nearest alias order 5 | resolved with order-4 aliases (adjacent) |

On the ReLU toy, harmonics the grid can't separate leak 2.5% (relative) into the (±1, ±1) bins on the 5 × 5 grid and 7.5% on the 2 × 4 grid. The 5 × 5 grid's third-order bins leak 82%, so third order is reported descriptively only. Full tables are in `research/audit/phase_tagging/toys__v1.md`.

## Commands

| command | reads | writes |
|---|---|---|
| `toys --tag T` | run manifests and protocols (no shards) | `toys__T.{json,md}`: note checks, alias bookkeeping, support tables, toy leakage per grid |
| `support (--run DIR \| --protocol P --phases S)` | manifest or protocol | prints |
| `stimulus P --phases S --tag T [--images N]` | protocol; photos for N discovery images (preprocessing only, no detector forward) | `stimulus__<id>__S__T.{json,md}` |
| `analyze --run DIR --tag T [--proposal F]` | the run's shards and sealed predictions (hash-checked) | `<run>__analysis__T/{analysis.json,report.md}` |
| `freeze-proposal P --tag T [--device cuda] [--gpu-evidence F]` | protocol, every phase-run manifest | `<id>__proposal__T.json` |

A run measured under a frozen manifest is refused until its frozen score exists, unless the frozen phase_tag proposal for that protocol is passed. In that case the analysis *is* that proposal's frozen scoring: it verifies analyzer code hashes, protocol, phase set, execution device and exact image coverage before applying the predictions.

## Verification

- **Toys (reading note, 32 × 32):**
  - The affine interaction is at the float floor.
  - Hardswish equals ab/3 within 1.9e−16, with four mixed coefficients of 0.025 and nothing else.
  - ReLU's RMS outside those four coefficients is 0.0999.
- **Alias bookkeeping:** a band-limited random trigonometric polynomial (order ≤ 6) matches the alias formula on every grid within 1.6e−14.
- **Stimulus checks:**
  - **Rendered phases:** within 2.2e−4 rad for each grating alone and 2.8e−3 rad in the joint image (taper crosstalk).
  - **Additivity:** the pixel four-arm residual is 6e−8 on fields and 8.9e−8 on photos. After `model.transform` it is 1.8e−7, and `model.transform` equals (x − 0.5)/0.5 exactly, with no resampling shift.
  - **Clipping:** both contrasts are clip-free for any photo.
- **Stride lattice:** the receptive-field arithmetic of every tap puts the aperture centre 7.5 px off the stride-16 lattice, identically for every cell, and the engine never moves the aperture. At stride 16 (b7–b12) the 32 px carrier sits exactly at Nyquist and the 16 px carrier folds to DC. A linear stage can move energy this way without producing a four-arm interaction.
- **Run shards:** on the CPU smoke the analyzer re-verifies every prediction hash and reads the engine's additivity and hook checks. It excludes clipped 0.24-contrast units and finds the engine's z229 interaction at the float floor (3e−8 against 0.04 measured), because z is affine in b12.

## GPU

Detector forwards use the engine's own `--device cuda` path (`research/phase_engine/device.py`). The analyzer is numpy over at most 25 points per unit and needs no GPU. Re-measuring the CPU smoke on the RTX 3050 reproduced every readout and sealed prediction within 3.1e−5 (tolerance 1e−4). Every engine check passed, and the measurement took 8.9 s against 54 s on the CPU. See `research/audit/phase_tagging/gpu_equivalence__v1.json`.

## Known issue

In `report.md`, group names contain `|`, which splits a column of the before/after activation table. `analysis.json` is correct. `report.py` is part of the analyzer hash frozen in `two_grating_phase_grid__proposal__v1.json`, so the formatting stays as it is until that proposal has been scored.

