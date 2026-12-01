# SE gains and the centre-by-surround interaction in input 53

**Question.** With the centre grating held fixed and the surround changed, do MobileNetV3's squeeze-and-excitation (SE) gains carry the change in input 53?

**Status.** The runner, toy check and smoke are complete. The visual pilot is complete. Protocol v2 fixes the primary comparison at cross-oriented surround (angle 0), contrast 0.24. Full measurement and scoring are pending.

## Design

- **Stimuli.** These are the visual pilot's `surround` family, used unchanged. The runner loads `research/visual_protocols/input53_pixel_hypotheses.toml` read-only, pins its sha256, and renders with `visual_runner.families.Surround`.
  - Centre: horizontal 32 px grating at contrast 0.24, radius 20.
  - Surround: an annulus from 24 to 64 px at angle 90 (iso-oriented) or 0 (cross-oriented), with contrast 0.06, 0.12 or 0.24.
  - Background: a gray-filled aperture on the photo.
- **Four conditions** per image × cell × surround setting: control (ctrl), centre only (C), surround only (S), and centre + surround (CS).
- **Primary quantity.** The interaction I = R(CS) − R(S) − R(C) + R(ctrl), where R is the 3×3 mean of input 53 at the cell. The report lists it first, signed.
- **Secondary readouts:**
  - input 53 at the centre cell
  - input 72
  - channel 229's gate before ReLU6, and its type-5 width contribution
  - full type-5 width (level 0)
  - type-5 person − background margin
- **SE modules.** The paths `4.block.2`, `5.block.2`, `6.block.2`, `11.block.2` and `12.block.2` inside `backbone.features[0]` are the only SE modules (and the only global pools) upstream of the 112 projection inputs. The three SE modules in `features[1]` are downstream and are never hooked. The hook replaces the Hardsigmoid output, which is the per-channel gain vector that multiplies every spatial position.
- **Interventions.** Each runs for every block alone (`se4` … `se12`) and for all five jointly (`all5`). Blocks that an arm does not replace recompute from their input, so downstream SE gains respond to an upstream clamp.
  - *Clamp:* C, S and CS run with the control's gains at the set. I_clamp = R(CS|ctrl) − R(S|ctrl) − R(C|ctrl) + R(ctrl).
  - *Swap, centre present:* C runs with CS's gains, and CS runs with C's gains.
  - *Swap, centre absent:* ctrl runs with S's gains, and S runs with ctrl's gains.
  - The forward swap is G_f = [R(C|CS) − R(C)] − [R(ctrl|S) − R(ctrl)].
  - The reverse swap is G_r = [R(CS) − R(CS|C)] − [R(S) − R(S|ctrl)].
  - If the gains carried everything, I_clamp = 0 and G_f = G_r = I.
- **Scoring.** Units are averaged within each image first, and images are resampled for 95% intervals (5,000 replicates).
  - retained = I_clamp / I
  - recreated_fwd = G_f / I
  - recreated_rev = G_r / I
  - These are ratios of image-weighted means.

## Checks required before interpretation

All checks are computed on every run and printed at the top of the report.

1. **Toy check** (`toy.py`). Three small networks built from torchvision's SqueezeExcitation have closed-form answers, one for each of the three cases. They also confirm exact identity replacement, hook removal, and recomputation of a block downstream of a clamped one.
2. **SE verification.** Checks the five paths, channel counts and Hardsigmoid. There must be no other global pooling in the stack. Forcing each upstream gain to 1 must move the projection inputs. Forcing a `features[1]` gain must leave them bit-identical.
3. **Identity replacement.** Giving all five blocks the image's own gains must reproduce the full forward: projection inputs, feat0, gate, all logits and offsets (tolerance 1e-5).
4. **Capture hooks and sentinel.** A hooked forward with nothing replaced must equal the unhooked forward of the same batches. An unhooked forward after all arms must equal the one before them.
5. **Hook removal.** No forward hooks or pre-hooks may remain anywhere in the model after each arm batch and after each cell. Arms are batched, so up to 16 arms share one hooked forward, and hooks are removed when it finishes.
6. **Provenance.** Each arm records, per block, the source condition, the fingerprint of the applied vector, its deviation from the donor (must be 0), and its shift from the image's own natural gain.
7. **Stimulus reuse.** Natural readouts and pixel accounting must match the pilot's saved discovery rows for the same images and cells (tolerance 1e-4).

## Reading the three cases

The bars are provisional: retained ≤ 0.5 counts as reduced, retained ≥ 0.8 as largely intact, and G/I ≥ 0.5 as recreated. They are frozen together with the primary contrast. With intervals, the whole interval must clear the bar. If I's interval includes zero, the reading is *no interaction* and the ratios are not interpreted.

1. **Clamping reduces the effect and the reciprocal swap recreates it.** Here G_f ≈ G_r ≈ I. The SE gains at that set are necessary and sufficient for the interaction under this stimulus. Compare the single-block arms to locate the carrier.
2. **Clamping reduces it, but the swap fails to recreate it.** The gains are needed, but they act on features that exist only when the pixels also change, so they are not sufficient alone. In the toy, a failing forward swap with a partly working reverse swap is the signature of a gain × feature product. The direction that fails tells you which one.
3. **Clamping leaves it largely intact.** The interaction travels by the local spatial path: overlapping receptive fields, Hardswish and residual sums. Next, trace window patches through the depthwise stages, not the gains.

## Splits

The full run uses the 46 boundary-pilot discovery images. They were previously used, and the visual pilot measured them with these stimuli, so this split is not fresh. The smoke uses the first two of them (2431 and 3255). The pilot's validation images are not used. Image IDs come only from `far_background_cues_pilot.json`, so the val2017 shuffle is never formed. `[4000:5000]` and `[3000:3200]` stay sealed.

## Commands (fish)

Smoke, already run, with the toy, SE verification, two images and two cells at iso 0.24:

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/se_gain_test.py validate research/se_gain_protocols/surround_se_gains.toml
.venv/bin/python research/se_gain_test.py toy research/se_gain_protocols/surround_se_gains.toml
.venv/bin/python research/se_gain_test.py verify research/se_gain_protocols/surround_se_gains.toml
.venv/bin/python research/se_gain_test.py smoke research/se_gain_protocols/surround_se_gains.toml --tag smoke_v3
```

The full run uses the recorded v2 settings and unchanged reading bars. Cross-oriented contrast 0.24 had the largest measured negative interaction in the pilot (−1.2601) and the largest shortfall of model C (prediction −0.4411). Selection is pilot-guided, and the earlier iso-oriented smoke is descriptive. The full run covers 46 images × 8 cells × 6 surround settings, about 1,700 hooked forwards per image. That is roughly 1–1.5 h on CPU at 2 threads. Run it after the pilot finishes. `measure` resumes if rerun unchanged.

```fish
cd ~/Repos/wsp-replication
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="SE gain surround" .venv/bin/python research/se_gain_test.py measure research/se_gain_protocols/surround_se_gains.toml --split discovery --tag v1 --hours 3 >> research/audit/se_gain_runs/surround_se_gains_v1.log 2>&1 &
.venv/bin/python research/se_gain_test.py score research/se_gain_protocols/surround_se_gains.toml --run research/audit/se_gain_runs/surround_se_gains__discovery__v1
```

## Outputs

Outputs go to `research/audit/se_gain_runs/<id>__<split|smoke>__<tag>/`:

- `manifest.json`: protocol, pilot-protocol and code hashes, IDs, settings, decision
- `shards/image_<id>.json.gz`: every arm's readouts and per-block gain provenance, unit effects, and per-cell checks
- `shards/image_<id>.npz`: natural gain vectors for each condition and block
- `score.json` and `report.md`

The new code is in `research/se_gain_runner/` and `research/se_gain_test.py`. It lives outside `research/visual_runner/`, whose files the pilot hashes, and imports from that package without modifying it.
