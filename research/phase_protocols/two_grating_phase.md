# Two-grating relative phase: protocol for scoring unseen phases

Machine-readable settings: [two_grating_phase.toml](two_grating_phase.toml). Engine reference: [phase_engine/README.md](../phase_engine/README.md).

## Question

Two gratings differ in spatial frequency (`sf`: horizontal 32 px + horizontal 16 px) or orientation (`ori`: horizontal 32 px + vertical 32 px). Both sit in the visual pilot's gray-filled tapered aperture at 0.12 contrast each. The test asks whether superposing their isolated signed responses at the 112 projection inputs (`b12`) and running the saved detector from there predicts the joint arm better than a phase-blind power-only baseline, at relative phases never measured before. The tested readouts are channel 229's gate after ReLU6 and the 3 × 3 mean of projection filter 229 after Hardswish.

Total pixel power barely depends on relative phase. In the smoke, the taper cross term was at most 0.1% of the summed isolated power. A model that sees only power therefore predicts an almost flat phase profile. A model that composes the signed responses through the saved nonlinearities can predict phase dependence. The test measures how much of the network's actual phase dependence that composition recovers.

## Design (frozen before any non-smoke measurement)

- **Images:** the 46 boundary-pilot discovery images. They are previously used, but these stimuli have not been shown on them. Nothing in the engine is fitted, so the novelty under test is the phases.
- **Cells:** the visual pilot's eight cells.
- **Conditions per cell:** 2 pairs × contrast 0.12 × A phase {0, 4} × relative phase {1, 3, 5, 7}, in eighths of a cycle. That gives 16 joint arms per cell and 128 per image.
- **Never measured:** the joint relative phases and B's absolute phases. A's absolute phases {0, 4} are shared with the discovery phase set.
- **Arms:** control, A alone, B alone and joint. Pixel accounting records final power, RMS, clipping, and the joint-minus-isolated power mismatch, split into taper cross term and clipping. At 0.12 the wave sum is at most 0.339 < 0.5, so no arm can clip.
- **Predictors** (sealed per cell before its joint forward):
  - `tap:b12` (the engine)
  - `power` (the baseline): phase-averaged isolated changes, scaled by the joint's final pixel power over the mean isolated powers
  - `additive`, and superposition at every other tap (descriptive)
- **Validity:** every check in every image passes. The checks cover hook cleanup and sentinels, hooked versus unhooked forwards, identity propagation from every tap, additivity at the pixel-affine taps, input-tap propagation versus the real joint, b12 versus proj_bn, and sealed-prediction hashes. A failed check makes the run invalid; it is not scored for the endpoints.
- **Inclusion:** joints with no clipping in any of their four arms. None are expected at 0.12. Clipped arms are reported separately.

## Endpoints and bars

Errors are image-weighted absolute errors of the joint readout: the mean over joint arms within an image, then the mean over images. Intervals use 5,000 image-bootstrap resamples (seed 20261201).

| id | readout | joints | rule for "engine beats power-only" |
|---|---|---|---|
| E1 (primary) | `g229_post` | gate-informative: max of the pre-ReLU6 gate over C, A, B and the engine prediction > 0, all known before the joint forward | 95% upper bound of MAE(engine) − MAE(power) < 0 |
| E2 | `f229_mean3` | all included | same |
| Phase profile | `g229_pre` | all included | R² after removing each (image, cell, pair, contrast, A phase) group's mean ≥ 0.8; read with within-image and pooled R² |

Under the project's 0.8 reading rule, a phase-profile R² below 0.8 means the superposition at `b12` captures only part of the gate's relative-phase dependence, even if E1 passes. Beating the power-only baseline on E1 shows that the signed composition carries phase information, not that the circuit is complete.

**Sensitivity:** E1 and E2 are recomputed without the smoke images 2431 and 3255.

**Descriptive outputs:** results by pair, phase profiles, the tap sweep (where superposition breaks down with depth), secondary readouts (z229, route to type-5 width, inputs 53/72, type-5 width and person margin), and the pixel accounting.

## Exposure

- **Smoke `v1`:** discovery images 2431 and 3255, cells (8, 8) and (11, 11), relative phases {0, 2, 4, 6} and A phase 0, at contrasts 0.12 and 0.24. It ran after the TOML was written. Nothing was changed after it.
- **Code-path test before the smoke:** a debug run in a scratch directory outside `research/audit` measured the unseen relative phases {1, 3, 5, 7} at one cell (8, 8) of image 2431, for 16 joint arms. It was used only to exercise `freeze`, `measure --frozen` and `score --frozen`. No setting was changed afterwards. Image 2431 is in the sensitivity exclusion above.
- **Validation images:** the 46 validation images are untouched by this protocol and remain available for a later image-transfer test.
- **Reserved slice:** `[4000:5000]` is never computed or read.

## Commands (pending; for Aryan to launch)

```fish
.venv/bin/python research/phase_test.py freeze research/phase_protocols/two_grating_phase.toml --tag v1
.venv/bin/python research/phase_test.py measure research/phase_protocols/two_grating_phase.toml --split discovery --phases unseen --tag v1 --frozen research/audit/phase_runs/two_grating_phase__frozen__v1.json --hours 4
.venv/bin/python research/phase_test.py score research/phase_protocols/two_grating_phase.toml --run research/audit/phase_runs/two_grating_phase__discovery__unseen_v1 --label v1 --frozen research/audit/phase_runs/two_grating_phase__frozen__v1.json
```

- **Freeze:** records the protocol and code hashes, the 46 image IDs, the endpoints and bars, the clip bound, and every earlier phase run of this protocol with its phases. It refuses if any unseen relative phase appears in one of those runs.
- **Measure:** resumes when rerun unchanged. It refuses if the protocol or any engine, visual-runner or loader file has changed since the freeze.
- **Runtime:** expect about 13 s per cell at 4 threads, so roughly 1.5 h for all 46 images.
- **Score:** refuses an incomplete run and any run not measured under this freeze.
