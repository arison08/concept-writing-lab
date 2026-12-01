# Block 8–9 sign flip: frozen stimulus-transfer test

Protocol: [`block89_transfer.toml`](block89_transfer.toml) · Script: [`research/block89_transfer.py`](../block89_transfer.py)

## Question

The discovery boundary sweep ([report](../audit/spatial_trace_runs/block_boundary_reset__discovery_v1.md)) started every arm from the full-receptive-field additive block 3 replay and reset the combined arm to additivity at one later block output. A reset at block 8 left input 53's interaction at −0.529 [−0.588, −0.469], a reset at block 9 left +0.260 [+0.202, +0.314], and the paired b9 − b8 difference was +0.789 [+0.748, +0.830]. That used one surround: cross-oriented (angle 0), period 32 px, phase 0, contrast 0.24, on the images that nominated it.

This test asks whether that sign pattern belongs to the computation or to the nominating grating. It uses surround gratings at orientations, periods and phases never rendered in this design, on the disjoint validation images.

## Design

Per image, cell and condition:

1. Render `ctrl, C, S, CS` with the visual pilot's surround family (centre: horizontal 32 px grating, RMS 0.24, radius 20; surround annulus 24–64 px; gray-filled aperture). Only the surround grating changes between conditions.
2. Run the natural batch once per cell and take the control arm's gain vectors at all five SE blocks. **Those gains are used for all four arms in every condition at that cell.** The control image does not depend on the surround, so every condition at a cell shares one gain set.
3. Capture block 3 under the clamp and form the **full-receptive-field additive start**: in a common control image, patch `C`, `S` and `C + S − ctrl` over input 53's block 3 receptive field (as in `block_boundary_reset.py`).
4. From that same start, independently replace the combined arm with `C + S − ctrl` inside input 53's receptive field at **b8**, then separately at **b9**. A **b12** reset is run as a check and must zero the input-53 interaction.
5. Read `I = CS − S − C + ctrl` at input 53 (3×3 mean) for the intact clamped arms, the additive baseline, and each reset. The other secondary readouts are saved as descriptive records.

### Conditions

| Name | Surround angle | Period | Phase | Contrast | Role |
|---|---:|---:|---:|---:|---|
| replay | 0 | 32 | 0 | 0.24 | Nominating grating. Replay and positive control, outside the verdict |
| a45 | 45 | 32 | 0 | 0.24 | New orientation |
| a135 | 135 | 32 | 0 | 0.24 | New orientation |
| p16 | 0 | 16 | 0 | 0.24 | New period |
| p48 | 0 | 48 | 0 | 0.24 | New period |
| ph90 | 0 | 32 | 90° | 0.24 | New phase |
| ph180 | 0 | 32 | 180° | 0.24 | New phase |
| nat / shuf | photo texture / phase-shuffled twin | — | — | 0.12 | Conditional natural texture |

Previously rendered surrounds in this family were angles 0 and 90 only, always at the centre's 32 px period and phase 0, with contrasts 0.06–0.24. Each grid condition changes one factor from the replay grating.

**Natural texture.** The S arm restores the photo's own luminance texture inside the annulus (the pixels the gray fill removes). That texture is centred and scaled with the grating's masked normalisation to RMS 0.12, and the same luminance change is added to all three channels. The matched control phase-randomises the same centred texture over the 128 px square with a seeded generator, then applies the same masking, centring and scaling. Per cell, both textures must pass four pre-set checks:

- native RMS ≥ 0.03;
- channel values outside [0, 1] ≤ 0.5% of the square in every arm;
- annulus RMS of the fed (clipped) image within 5% of the unclipped construction in every surround arm;
- shuffled-to-natural in-band (24–48 px) power fraction within [0.8, 1.25].

The condition is reported only if ≥ 90% of evaluation cells pass. It is then scored on the passing cells and never enters the primary verdict. The report always shows unconditional natural rows, labelled descriptive.

### Pixel accounting

Every arm of every condition records the following for the fed (clipped) image and the unclipped construction, as luminance deltas from the control:

- annulus RMS and whole-square RMS;
- total and in-band power per pixel, and in-band power fraction;
- clipped fraction and maximum excursion.

The pilot's whole-disk `pixel_stats` record is also kept.

## Frozen prediction

Written into the TOML before any evaluation forward. The readout is input 53, image-weighted, with a 5,000-replicate image bootstrap (seed 20261203).

- **Primary:** for each cell, the mean over the six grid conditions of
  - `I_b8`, predicted **negative**;
  - `I_b9`, predicted **positive**;
  - `D = I_b9 − I_b8`, paired within the cell, predicted **positive**.
- **Holds** if the upper bound of `I_b8` < 0, the lower bound of `I_b9` > 0 and the lower bound of `D` > 0. A statistic **fails** if its interval lies entirely on the opposite side. Otherwise the result is **inconclusive**.
- **Per condition:** the same rule, pointwise, reported as the count of grid conditions meeting all three, without multiplicity correction. A condition whose additive baseline interval includes zero is flagged. It still counts in the pooled primary.
- **The replay grating** on evaluation images is a positive control and does not enter the verdict.

## Images and exposure

- **Smoke:** the first two boundary discovery images (2431, 3255), eight cells each. Nothing is scored there.
- **Evaluation:** the 46 boundary-pilot **validation** images, disjoint from discovery and the only other group the split notes allow without computing the val2017 shuffle. **They are not fresh.** They were used for:
  - far-background cue validation;
  - natural texture attenuation, dose, signed and phase-control edits;
  - the long orientation context sweep;
  - the visual pilot's evaluation, which rendered the replay surround and an iso-oriented surround at 0.06–0.24 and from which the replay setting was selected;
  - the frozen block 3 window patch test under this same SE clamp.

  No additive block 3 replay, boundary reset, grid surround or natural surround has been run on them.
- `[3000:3200]` and `[4000:5000]` are never computed or read.

## Checks

Every cell must pass:

- The hooked natural forward equals the unhooked forward.
- The replay grating and every centre arm render identically to the pilot family.
- The clamped control equals the natural control within 1e−5.
- Identity resets at b8 and b9 (joint arm patched with itself) equal the baseline exactly.
- Each reset leaves the other three arms exactly unchanged.
- The b12 reset zeroes the input-53 interaction within 1e−5.
- No hooks remain afterwards, and a sentinel natural forward matches.

The smoke also requires:

- **Replay:** baseline, b8, b9 and b12 readouts (all 16 keys) match the saved `block_boundary_reset__discovery_v1` rows, and match `block_boundary_reset.reset_cell` recomputed on the same inputs, within 1e−6. Control gains match the fine-trace shards, classes match, and reset windows equal the saved windows.
- **Geometry:** with the block 3 start in place, noise outside input 53's receptive field at b8 or b9 moves x53 by ≤ 1e−6, and noise on the receptive field's outer ring moves it.

## Discovery smoke

- `smoke_v1` stopped at the first geometry check because of an unpacking bug. Its directory holds only a manifest.
- `smoke_v2` passed every check on the code before the guide hash was separated.
- `smoke_v3` is the reference smoke for `freeze`. See [`block89_transfer__smoke__smoke_v3/report.md`](../audit/spatial_trace_runs/block89_transfer__smoke__smoke_v3/report.md).
- Each image took about 72 s (8 cells × 9 conditions), so the 46 evaluation images need roughly 55 minutes.

**Natural texture is likely to be excluded.** On the two smoke images, its matched controls passed in 10 of 16 cells. All six failures were the shuffled/natural in-band power ratio (observed range 0.68–1.81). There was no clipping and no low-texture failure. A single phase-shuffle draw over the square, followed by annulus masking, does not keep the 24–48 px fraction close enough. The 90% inclusion bar was set before the smoke and has not been changed. The control construction would need a redesign and a new smoke before `freeze` if the natural condition is wanted.

## Commands (fish)

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/block89_transfer.py freeze --smoke research/audit/spatial_trace_runs/block89_transfer__smoke__smoke_v3 --tag v1
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="block 8-9 transfer" nice -n 10 .venv/bin/python research/block89_transfer.py run --manifest research/audit/spatial_trace_runs/block89_transfer__frozen__v1.json --tag v1 --hours 2 >> research/audit/spatial_trace_runs/block89_transfer__evaluation__v1.log 2>&1 &
.venv/bin/python research/block89_transfer.py score --run research/audit/spatial_trace_runs/block89_transfer__evaluation__v1
```

To repeat the smoke, use a fresh tag: `.venv/bin/python research/block89_transfer.py smoke --tag smoke_v4`.

- `freeze` refuses unless the smoke passed with the current script and protocol hashes. The reading guide's hash is recorded at freeze and does not gate it.
- `run` refuses unless the script, protocol and evaluation ids match the frozen manifest. Rerun the same `run` line unchanged to resume.
- `score` runs once, on a complete run in which every check passed.

## Reading

- **Holds:** the b8-negative / b9-positive pattern from additive inputs generalises across these surround variants on new images. The flip belongs to the block 9 → 12 computation rather than to the nominating grating. It is still an intervention-specific statement. Independent resets do not decompose the final effect into per-block shares.
- **Fails or inconclusive:** the per-condition rows show which factor (orientation, period or phase) breaks it.
- **Replay on evaluation:** separates a stimulus failure from an image-group failure.
