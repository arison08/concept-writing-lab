# Spatial trace and reciprocal patching of input 53's surround suppression

**Question.** At the registered cross-oriented surround (angle 0, contrast 0.24), input 53 kept 98% of its centre-by-surround interaction when all five upstream SE gains were fixed to the matched control's values ([SE run](../audit/se_gain_runs/surround_se_gains__discovery__v1/report.md)). Which local spatial computation carries the suppression that survives that clamp?

**Status.** The runner and the two-image engineering smoke are complete ([smoke report](../audit/spatial_trace_runs/input53_surround_trace__smoke__smoke_v1/report.md)). The discovery trace, nomination, freeze and evaluation have not been run.

The protocol is `input53_surround_trace.toml` (same folder). The code is in `research/spatial_trace_runner/` and the entry point is `research/spatial_trace_test.py`. It imports the frozen SE runner (`se_gain_runner.gains`, `.detector`, `.store`, `.analysis`, `.cli.load_detector`) and `visual_runner` read-only. Every command checks two things. The SE protocol, the SE run's manifest, score and reports, and the pilot artifacts must still match their pinned sha256. Every SE runner file must still match the hash recorded in the SE run's manifest. The runner never writes under `se_gain_runs/` or `visual_runs/`. `research/shared_exec/` was not used: it captures and replaces gains and taps windows, but it has no activation patching.

## Design

- **Arms.** These are the SE run's control, centre-only (C), surround-only (S) and centre + surround (CS) images. The pilot's surround family renders them unchanged, at the primary setting only, for the SE run's eight cells.
- **Clamp.** Each cell runs two batches with the same layout, [ctrl, C, S, CS].
  - The natural batch N captures every arm's SE gains.
  - In the clamped batch T, every arm (ctrl included) gets ctrl's natural gain vectors at `4/5/6/11/12.block.2`.
  - Each arm records, per block, the gain source, the fingerprint of the vector actually applied, its deviation from the donor (must be 0), and its shift from the arm's own natural gain.
- **Same forwards for all taps.** Every tap is captured inside the single clamped forward T, and the fixed-anchor readouts come from the same T.
- **Taps.** The default taps are the transformed image (`input`) and the 13 block boundaries `b0` … `b12`; `b12` is x, the 112 projection inputs.
  - `--fine-block i` adds taps inside block i:
    - expansion before and after its activation
    - the depthwise conv output, its BN output (pre-activation) and its activation
    - the SE output
    - the projection before the residual add
    - the block output after it
  - With every gain fixed, each block is affine except its ReLU/Hardswish activations. The interaction can therefore only be created at activations; elsewhere it is transported linearly.
- **Geometry.** Each conv in `features[0]` has symmetric padding, so output o of a stride-s conv is centred on input o·s. Target cell (r, c) is centred on position (r·f, c·f) at a tap of resolution 20f, which is pixel 16r. The stimulus is centred at 16r + 8, and both are recorded. At every tap and cell the runner records three windows:
  - *core*: the positions whose geometric centre lies in the three target cells' 48 px tiles (3×3 at 20×20, 6×6 at 40×40, 12×12 at 80×80, 24×24 at 160×160, 48×48 at the input)
  - *rf*: the receptive field of the 3×3 target window, propagated backwards through every downstream conv's kernel, stride and padding
  - Chebyshev rings outward from the core
- **Trace record** per tap and unit:
  - the interaction I = CS − S − C + ctrl, and both main effects, over all channels
  - RMS of I in the core and in rf
  - ρ_core = RMS(I) / (RMS(C − ctrl) + RMS(S − ctrl)) in the core
  - interaction energy per ring
  - per-channel core means of I and of all four arms
  - the compact core window of I (float16, `.npz`)
- **Nomination** (registered before any trace):
  - Tap: the block boundary with the largest image-weighted increase in ρ_core from the preceding boundary.
  - Window: the core plus the smallest number of rings that holds 80% of that tap's rf interaction energy.
  - Channels: all.
  - The trace report lists every tap, so a different choice can be argued from the same table. `freeze` accepts an override only with a written reason, and records it beside the rule's choice.
- **Reciprocal patches** at the frozen tap and window, with all five gains fixed in every arm. Donor windows come from T.
  - *Identity*: each arm patched with its own window. Must equal T exactly.
  - *Removal*: CS ← C window, S ← ctrl window. d_rem = I_rem − I; removed share = −d_rem / I.
  - *Recreation*: C ← CS window, ctrl ← S window. G_rec = [R(C←CS) − R(C)] − [R(ctrl←S) − R(ctrl)]; recreated share = G_rec / I. The interaction recomputed with the patched arms is I − G_rec.
  - *Off-centre*: the same two patches at an equal-size window shifted by its own width or height. The runner tries right, left, down, then up. The window must lie in the map, be disjoint from the candidate, and have at least half its area inside rf; otherwise the unit records why the control is unavailable.
  - Each patch records its realized coordinates, its channels, whether the control window overlaps the candidate, and three audit values. Inside the window the patched values must equal the donor exactly; outside it they must equal the recipient's own values exactly; and the audit records how much the window actually changed. Unpatched arms of a patch batch must equal T exactly.
- **Readouts** are scored on the same forwards:
  - Primary: input 53's 3×3 mean.
  - Secondary: input 72; channel 229 before and after ReLU6; its raw type-5 width contribution; full raw type-5 width; type-5 person − background at the same fixed anchor.
  - For each, the report gives intact (clamped) and patched interactions, absolute paired changes, off-centre comparisons, and on the full run 95% image-bootstrap intervals (5,000 replicates).
  - Ratios are reported only when I is separated from zero: its interval excludes 0 and |mean| ≥ 2 × the interval half-width. Channel 229's clamped pre-ReLU6 interaction (−0.143 [−0.329, +0.041] in the SE run) is expected to fail this, so its ratios will not be shown.

## Reading (frozen with the candidate; primary readout, evaluation split)

| label | removed share lower bound ≥ 0.5 | recreated share lower bound ≥ 0.5 |
|---|---|---|
| carries_and_recreates | yes | yes |
| necessary_not_sufficient | yes | no |
| sufficient_not_necessary | no | yes |
| neither | no | no |

`no_separated_interaction` applies when the clamped interaction fails the separation rule. Off-centre specificity is reported separately: the candidate-minus-off-centre interval must exclude 0 in the direction of the effect. These bars were written before any trace.

## Splits and exposure

- **Discovery (trace and nomination):** the 46 boundary-pilot discovery images. They were previously used for gate and cue discovery and for fitting the visual pilot. The SE run measured these exact arms and this clamp on them. Not fresh.
- **Evaluation (frozen patch test):** the 46 boundary-pilot validation images, disjoint from discovery.
  - Earlier uses: cue validation; attenuation, dose, signed and phase-control edits; the long context sweep; and the visual pilot's evaluation, which measured these surround stimuli on them.
  - The primary surround setting was selected from that evaluation report, so the setting is not independent of these images.
  - No SE clamp, spatial trace or activation patch has been run on them. Not fresh.
- **Smoke:** discovery images 2431 and 3255, all eight cells, primary setting.
- Image IDs come only from `far_background_cues_pilot.json`. The val2017 shuffle is never formed. `[4000:5000]` and `[3000:3200]` stay sealed.

## Commands (fish)

Smoke (done, `smoke_v1`):

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/spatial_trace_test.py validate research/spatial_trace_protocols/input53_surround_trace.toml
.venv/bin/python research/spatial_trace_test.py smoke research/spatial_trace_protocols/input53_surround_trace.toml --tag smoke_v1
```

Discovery trace. It is resumable: rerun the same line unchanged.

```fish
cd ~/Repos/wsp-replication
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="spatial trace" .venv/bin/python research/spatial_trace_test.py trace research/spatial_trace_protocols/input53_surround_trace.toml --split discovery --tag v1 --hours 3 >> research/audit/spatial_trace_runs/input53_surround_trace__trace_discovery__v1.log 2>&1 &
```

Nominate from the finished trace. This writes `…__nomination__v1.json` and a trace report `.md`, and replays every unit against the SE run.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/spatial_trace_test.py nominate research/spatial_trace_protocols/input53_surround_trace.toml --trace research/audit/spatial_trace_runs/input53_surround_trace__trace_discovery__v1 --tag v1
```

Optional: if the nominated block stands out, trace its internals on discovery under a fresh tag before freezing, here for block 3:

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/spatial_trace_test.py trace research/spatial_trace_protocols/input53_surround_trace.toml --split discovery --tag fine3_v1 --fine-block 3
```

Freeze, then evaluate once. `freeze` takes the rule's choice. Add `--tap b3.dw_post --rings 4 --reason "…"` only to override it with a written reason.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/spatial_trace_test.py freeze research/spatial_trace_protocols/input53_surround_trace.toml --nomination research/audit/spatial_trace_runs/input53_surround_trace__nomination__v1.json --tag v1
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="spatial patch eval" .venv/bin/python research/spatial_trace_test.py evaluate research/spatial_trace_protocols/input53_surround_trace.toml --frozen research/audit/spatial_trace_runs/input53_surround_trace__frozen__v1.json --tag v1 --hours 3 >> research/audit/spatial_trace_runs/input53_surround_trace__patch_evaluation__v1.log 2>&1 &
```

`evaluate` scores automatically when every image is measured. To rescore without new forwards:

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/spatial_trace_test.py score research/spatial_trace_protocols/input53_surround_trace.toml --run research/audit/spatial_trace_runs/input53_surround_trace__patch_evaluation__v1
```

`evaluate` refuses to start in any of these cases:
- the protocol, any code file, or the evaluation IDs differ from the frozen manifest
- the nomination's trace shards changed before freezing
- discovery and evaluation overlap

## Outputs

All outputs go under `research/audit/spatial_trace_runs/`:

- `input53_surround_trace__trace_discovery__<tag>/`
  - `manifest.json`
  - `shards/image_<id>.json.gz`: every arm's natural and clamped readouts, gain provenance, per-tap geometry and trace statistics, and per-cell checks
  - `shards/image_<id>.npz`: per-channel core statistics, compact core windows of I, and the control gain vectors
- `…__nomination__<tag>.json` and `.md`: the trace table, the rule's choice, the replays, and the trace shard hashes
- `…__frozen__<tag>.json`: the candidate, any override, the reading bars and scoring rule, the evaluation IDs and exposure, and the protocol, code and pin hashes
- `…__patch_evaluation__<tag>/`: shards with every patch arm's readouts and patch audits, plus `score.json` and `report.md`
- `…__smoke__<tag>/`: `trace/` and `patch/` stores, `nomination_provisional.json`, `smoke.json` and `report.md`
