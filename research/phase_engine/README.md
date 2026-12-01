# Two-grating phase engine

`research/phase_test.py` presents two gratings that differ in spatial frequency or orientation, alone and together, and asks whether the saved weights, applied to the isolated signed responses, predict the joint response as the gratings' relative phase changes. The first protocol is `research/phase_protocols/two_grating_phase.toml`. Its scoring plan for unseen phases is [two_grating_phase.md](../phase_protocols/two_grating_phase.md).

The package imports the visual runner and does not modify it. It reuses `ApertureGrating`'s geometry, control image and waveform, `pixel_stats`, the `Detector` transforms and fixed-anchor readouts, the split loader, and `shared_exec.hooks.hooks_left`. The visual runner's code hashes, and therefore its existing runs and frozen files, are unaffected.

## Steps

| Step | Command | Reads | Writes |
|---|---|---|---|
| validate | `phase_test.py validate P` | protocol | nothing; prints conditions per cell and each contrast's clip bound |
| replay | `phase_test.py replay P --tag T` | the visual pilot's saved discovery rows | `phase_runs/<id>__replay__T/result.json` |
| measure | `phase_test.py measure P --split S --phases discovery\|unseen --tag T [--images N] [--hours H] [--frozen F]` | the split's images | `phase_runs/<id>__S__<phases>_T/` (resumable) |
| score | `phase_test.py score P --run DIR --label L [--frozen F]` | shards and sealed predictions only | `DIR/score__L.json`, `DIR/report__L.md` |
| freeze | `phase_test.py freeze P --tag T` | protocol, code, earlier phase runs | `phase_runs/<id>__frozen__T.json` |
| smoke | `phase_test.py smoke P --tag T` | validate, replay, two discovery images, score | all of the above with tag T |

`--phases unseen` is accepted only with `--frozen`, and only if the protocol and every code file still match the frozen hashes. `freeze` refuses if any unseen relative phase was already measured by a run of this protocol. `score --frozen` refuses a run that was not measured under that frozen file. Scoring requires exact image coverage.

## Arms and phases

- **Four arms per condition:** control C (the photo blended toward gray by `fill × aperture`), A alone, B alone, and the joint J = C + field_A + field_B. Isolated components shared by several conditions are rendered and forwarded once.
- **Phase convention:** phases are in eighths of a cycle at the aperture centre. B's phase is `(period_A / period_B) × phase_A + rel`, so a common translation of a same-orientation harmonic pair leaves `rel` unchanged.
- **Contrast:** the nominal contrast of each component is the aperture-weighted RMS of its wave, as in `aperture_grating`. A fed pixel is `(1 − f) × photo + f × (0.5 + w)`, so `|w_A + w_B| ≤ 0.5` guarantees no clipping for any photo. At 0.12 the largest sum is 0.339 (clip-free). At 0.24 it is 0.677, so those arms can clip.

## Pixel accounting (every arm, on the image actually fed)

- **Standard visual-runner fields:** RMS over the aperture and the square, band power and fraction, clipped fraction, and clip excursion.
- **Power:** final power (mean squared luminance change over the aperture square), the same before clamping, the power the clamp removed, taper-weighted RMS, worst excursion beyond [0, 1], and power in each component's band.
- **Joint arms only:** the isolated power sum and the power mismatch between the joint and that sum (absolute and as a fraction). The mismatch is split into the analytic taper cross term `2·mean(field_A·field_B)`, which is zero for an infinite field with distinct frequencies but not inside a tapered aperture, and the part due to clipping. The isolated power ratio B/A is also recorded.

## Predictors (sealed before the joint arm is forwarded)

| name | prediction of the joint readout | uses |
|---|---|---|
| `tap:<t>` | superpose `A_t + B_t − C_t` over the full map at tap t, then run the saved detector from t | isolated full maps, saved modules |
| `additive` | `A + B − C` at the readout itself | isolated readouts |
| `power` | `C + s·(mean_phase ΔA + mean_phase ΔB)`, with `s` the joint's final pixel power over the mean isolated power of its two component specs | isolated readouts averaged over their phases, joint pixels only |

The primary engine is `tap:b12`. It superposes at the 112 projection inputs and runs projection filter 229, then Hardswish, then the gate's depthwise conv and BN, then ReLU6, which is the circuit of the earlier crossing and hinge tests. Errors are prediction minus J. With C, A and B measured, this also equals the error on the interaction `J − A − B + C`. The additive predictor's absolute error is the interaction magnitude.

## Taps

`input` (transformed image, pre-hook on the stem conv), `stem_bn` (stem conv+BN before its in-place Hardswish), `b0`–`b12` (block outputs; `b12` = projection inputs), `proj_bn` (projection conv+BN = z, before its in-place Hardswish). Hooks exist only inside `taps.Capture` and are removed on exit or exception. Each hook clones its tensor before the in-place activation. `downstream(t, S)` runs the remaining saved modules directly, so only additivity at t is assumed.

## Checks (per cell; any failure invalidates the run)

- **Hook cleanup:** no hook left after the isolated, identity and joint forwards, or at image end. A sentinel forward at the start and end of each image must match exactly. The hooked forward of the isolated arms must equal an unhooked rerun of the same batch. Replay also raises an exception inside a fully hooked context and confirms that every hook was removed.
- **Identity propagation:** running `downstream` from the control's own map at every tap reproduces the control's outputs. `taps.finish` must equal `Detector.from_x`, and the explicit saved-weight gate formula (`Circuit.explicit`) must equal the module gate.
- **Additivity at affine taps:** on unclipped joints, |J_t − (A_t + B_t − C_t)| is checked at `input` and `stem_bn` over the full map. Propagating from the `input` superposition must reproduce the real joint forward. Predictions from `b12` and `proj_bn` must agree, because z is affine in b12. Clipped joints report their affine residual descriptively.
- **Sealing:** each cell's predictions are written atomically, read back, and hashed before its joint forward. The image shard records each hash, and scoring re-verifies it. A resumed image must regenerate byte-identical predictions, or the run stops.

## Replay on already-used discovery inputs

`replay` re-renders the visual pilot's `aperture_grating` control and single-grating edits (32 px horizontal, 16 px horizontal, 32 px vertical at 0.24, four phases) for discovery images 2431 and 3255 at cells (8, 8) and (11, 11). Rendered pixels must equal `ApertureGrating.render` exactly, and adding an all-zero second grating must change nothing. All 76 saved readouts, the fixed classes, and the saved pixel accounting must match `input53_pixel_hypotheses__discovery__pilot_v1`.

## Store

`research/audit/phase_runs/<id>__<split>__<phases>_<tag>/` holds `manifest.json`, `predictions/image_<id>__r<r>c<c>.json.gz` (sealed), `shards/image_<id>.json.gz` and `.lock`. Gzip is written with `mtime=0`, so identical content gives identical bytes. A rerun with the same tag resumes. A changed protocol, code file or split refuses to resume.
