# Reproducibility

Run commands from the repository root unless a command changes directory. Aryan normally launches experiments himself. Use a new tag for retries and preserve prior records.

## Detector environment and data

The verified local detector environment used Python 3.12, Torch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 2.5.5, SciPy 1.18.1, pycocotools 2.0.11, and Pillow 13.0.0. Install a matching Torch/torchvision pair for the chosen CPU or CUDA runtime, then install the remaining packages into `.venv`. Several scripts expect `Path.home() / "data/coco"`. The pretrained checkpoint comes from torchvision’s `SSDLite320_MobileNet_V3_Large_Weights.COCO_V1`. Preserve the detector checkpoint and transform when comparing with saved results.

| Local input | Expected path |
|---|---|
| COCO val2017 images | `~/data/coco/val2017/` |
| COCO instance annotations | `~/data/coco/annotations/instances_val2017.json` |
| Optional fine-tune images | `~/data/coco/train_subset/`, prepared by `comparison/prepare_train_subset.py` |
| Optional MOT17 archive | `~/data/mot17/MOT17.zip` |
| Torch checkpoint cache | `~/.cache/torch/hub/checkpoints/` by default |

Use motmetrics 1.4.0 for the existing tracking script. It calls `np.asfarray`, which NumPy 2 removed. The saved audit used a temporary `np.asarray(..., dtype=float)` compatibility shim in that process. A clean tracking-only environment using NumPy 1.26 is another option. The saved tracking scores use a local visibility filter.

## Reserved COCO slices

Sort the image IDs and shuffle with Python `random.Random(0)`. Use zero-based slices.

| Slice | Use |
|---|---|
| `[0:500]` | Detector tuning, channel ranking and local-intervention calibration |
| `[500:1500]` | Original held-out detector test |
| `[1500:2500]` | Independent detector audit reserve |
| `[2500:2600]` | Fixed-anchor group ablation |
| `[2600:2700]` | Occlusion and patching pilot |
| `[2700:2800]` | Height-donor pilot |
| `[2800:2850]` | Foreground cue discovery |
| `[2850:2900]` | Foreground cue validation |
| `[2900:3000]` | Boundary pilot, subdivided by image for far-background discovery and validation |
| `[3000:3200]` | Fresh test of the corrected three-channel shortlist. Registered before scoring and evaluated in `shortlist_fresh_v1`. This slice is now used. |
| `[3200:4000]` | Fresh confirmation of the frozen ROME target (person / L0 / tall 1:3 usable-box small misses) and the fixed +1.5 oracle boost. Registered before scoring and evaluated in `rome_fresh_v1`. This slice is now used. |
| `[4000:5000]` | Reserved for evaluating a later fitted rank-one edit. Recorded by bounds and SHA-256 in the confirmation manifest. Do not read it for fitting, tuning or target selection. |

The far-background analysis selects annotated background at distance ≤ −24 px, then splits eligible images using seed 0 and matches within images. Use the same helper for downstream reanalysis. Treat its unscored validation half as reserved. Verify actual IDs before registering a new split. COCO train2017 dissection uses a separate 5,000-image subset.

## Fresh-image test of the corrected shortlist

`research/shortlist_fresh_test.py` scores the frozen fit `research/audit/shortlist_validation_residual_fit_v1.json` on `[3000:3200]`. Nothing is refitted. The manifest records the image IDs, the freshness scan, the fit's SHA-256, the constants, and the primary endpoint: paired image-weighted MAE, corrected minus direction-only, for `into_active:dw`. Run the discovery smoke first. It replays the 46 discovery images through the same code and must match the saved boundary records, the frozen fit rows and constants, and the discovery MAEs. It reads no fresh image.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/shortlist_fresh_test.py --discovery-smoke --tag discovery_smoke 2>&1 | tee research/audit/shortlist_fresh_discovery_smoke_log.txt
```

```fish
cd ~/Repos/wsp-replication
systemd-inhibit --what=sleep:idle:handle-lid-switch --why="shortlist fresh test" .venv/bin/python research/shortlist_fresh_test.py --manifest research/audit/shortlist_fresh_manifest_v1.json --tag v1 2>&1 | tee research/audit/shortlist_fresh_v1_log.txt
```

The fresh run stops before scoring if the 672-channel sum, the explicit forward, or the identity swap disagrees with the real head by more than 1e-4. Each tag can be written only once.

## Frozen cancellation test on the saved fresh rows

`research/cancellation_frozen_test.py` asks one question, which was chosen after the discovery analysis in `research/audit/cancellation_sign_errors_v1.json`. Among nonzero raw shortlist predictions (|S| ≥ 0.05) for `into_active:dw`, does flagging 20% by smallest normalized cancellation |S| / Σ|c| catch more opposite-sign reversals than flagging by smallest |S|?

It reuses the saved `[3000:3200]` rows in `research/audit/shortlist_fresh_v1.json` and loads no image or model.

**Prior exposure of those rows:** MAE and aggregate sign agreement only. The test is therefore the first evaluation of this endpoint, on a slice already used for a different question.

**Order of steps:**

1. `--discovery-check` must reproduce the discovery counts.
2. `--write-manifest` records the rule, the exposure, the hashes, and the discovery check. It reads only the image IDs, row count, and field names of the evaluation rows.
3. `--manifest` verifies the hashes, stops if |S − Σc| > 1e-4, and scores once.

The decision rule uses a 5,000-replicate paired image bootstrap on cancellation minus magnitude.

## Reversal channels: nominate on discovery, evaluate on [3000:3200]

`research/reversal_channels.py` asks whether the omitted remainder R = M − S in into_active:dw reversals comes from a few recurring channels.

1. `--extract-discovery` replays the 46 discovery images and saves all 672 contributions per pair. It must match the saved discovery rows and the head within 1e-4.
2. `--nominate` uses the saved records only. It ranks the omitted channels by their image-weighted share of R, requires a positive share in at least 60% of reversal images and a mean share of at least 0.02, and freezes up to 5 channels. It also freezes a magnitude control: the 5 largest omitted channels regardless of reversal.
3. `--write-manifest` records the frozen lists, hashes, rule, and prior exposure, and reads only the evaluation pair list.
4. `--manifest` replays the saved `[3000:3200]` pairs, stops if they disagree with the saved rows, and scores once.

The primary readout is the list's image-weighted share of R. It counts as substantial if the lower 95% bound is at least 0.25 and minor if the upper bound is below 0.10. Specificity is the list share minus the control share. `[4000:5000]` is never loaded. Cancellation is better if the lower bound is above 0, magnitude is better if the upper bound is below 0, and otherwise there is no detectable difference. The test needs at least 30 reversals in at least 10 images.

## Frozen channel-229 ReLU6 evaluation

`research/channel229_hinge_fresh.py` completed as `v1`. The discovery smoke, manifest and exact commands are in [the causal protocol](../research/channel229_causal_protocol.md). The manifest freezes the primary into_inactive:dw prediction, informative-pair rule, and gate tolerance. The run reused [3000:3200] joint-swap pairs and made new single and control swap measurements. [4000:5000] was not loaded. See the [manifest](../research/audit/channel229_hinge_manifest_v1.json), [summary](../research/audit/channel229_hinge_v1_summary.md), and [log](../research/audit/channel229_hinge_v1_log.txt). This run did not include the eight-channel transfer endpoint.

## Eight-channel shortlist transfer to single-input swaps

`research/shortlist_single_swap_transfer.py` replays only the 53 and 72 single-input swaps on the saved [3000:3200] hinge pairs in both donor directions. It checks the recomputed gates, channel-229 contributions, and full 672-channel sums against the frozen hinge records. It uses the original reversal manifest's channel lists and reports image-weighted MAE and sign agreement with paired image bootstrap intervals. The comparison is post hoc because the hinge run already measured these swaps for another endpoint. [4000:5000] remains sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/shortlist_single_swap_transfer.py --limit 2 --tag smoke_v1
.venv/bin/python research/shortlist_single_swap_transfer.py --tag v1
```

Use fresh tags for a rerun. The run saves per-pair measurements and predictions in JSON and a Markdown summary under `research/audit/`.

## Synthetic visual tuning of inputs 53 and 72

`research/upstream_visual_tuning.py` sweeps 12 grating directions, four spatial periods, two RMS contrasts and eight phases. Discovery and check use interleaved phases. Each stimulus is processed through the standard model transform once. The analysis reads the upstream 3×3 feature window at cell (10, 10) and patches selected channels into the same cell on a gray recipient, with an identity check. It loads the detector checkpoint and no COCO images.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/upstream_visual_tuning.py --smoke --tag smoke_v1
.venv/bin/python research/upstream_visual_tuning.py --tag v1
```

Use fresh tags for reruns. The [summary](../research/audit/upstream_visual_tuning_v1_summary.md) and [records](../research/audit/upstream_visual_tuning_v1.json) preserve the phase check and per-stimulus responses.

## Transfer of grating orientation across locations and contexts

`research/upstream_visual_transfer.py` uses the pilot's fixed 32 px period, RMS contrast of 0.24 before aperture blending, and horizontal/vertical orientations at four new cells. It averages four matched phases and compares the two orientations within each cell and background. The gray-aperture recipient controls for replacing background texture locally. Image bootstrap intervals use 46 previously used upstream discovery images. The script obtains IDs from the saved discovery records and keeps [4000:5000] sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/upstream_visual_transfer.py --smoke --tag smoke_v1
.venv/bin/python research/upstream_visual_transfer.py --tag v1
```

Use fresh tags for reruns. [Summary](../research/audit/upstream_visual_transfer_v1_summary.md) · [Records](../research/audit/upstream_visual_transfer_v1.json)

## Naturally occurring orientation cue

`research/natural_orientation_cue.py` uses the existing 46/46 discovery and validation image lists in `far_background_cues_pilot.json`. It reads 16 fixed windows per image and compares two discovery-fitted least-squares models of image-centered input-53 activation. The baseline uses location, luminance, RMS and 24–48 px spectral energy. The extension adds horizontal–vertical balance. The smoke uses four discovery and three validation images. The full run reuses those images without changing the analysis. The evaluation uses resized photos with no added stimuli and does not load [4000:5000].

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_orientation_cue.py --smoke --tag smoke_v1
.venv/bin/python research/natural_orientation_cue.py --tag v1
```

Use fresh tags for reruns. [Summary](../research/audit/natural_orientation_cue_v1_summary.md) · [Records](../research/audit/natural_orientation_cue_v1.json)

## Matched attenuation of natural directional texture

`research/natural_orientation_attenuation.py` subtracts tapered horizontal or vertical luminance components at wavelengths of 24–48 px. Each paired edit is individually mean-centered and uses the same RMS. All arms use the same RGB headroom. The primary outcome is the paired difference in the mean 3×3 activation of input 53. Secondary readouts compare downstream effects through an isolated input-53 patch with the head's response to the fully edited image. The smoke uses two discovery images. The full test uses the saved 46-image boundary validation list, with no shuffle or [4000:5000] access. Image bootstrap intervals account for sampling multiple cells per photo.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_orientation_attenuation.py --smoke --tag smoke_v1
.venv/bin/python research/natural_orientation_attenuation.py --tag v1
```

Use fresh tags for reruns. [Summary](../research/audit/natural_orientation_attenuation_v1_summary.md) · [Records](../research/audit/natural_orientation_attenuation_v1.json)

## Dose sweep on high-texture natural windows

`research/natural_orientation_dose.py` selects the top quartile by matched pixel-edit RMS from the previous attenuation records, then runs paired 0.5×, 1×, and nominal 2× removals at the same windows. The strongest dose is capped per pair to prevent clipping. The 1× responses must reproduce the original run. The comparison uses previously scored images and keeps [4000:5000] sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_orientation_dose.py --tag v1
```

Use a fresh tag for a rerun. [Summary](../research/audit/natural_orientation_dose_v1_summary.md) · [Records](../research/audit/natural_orientation_dose_v1.json)

## Signed doses and multi-head readouts

The signed-dose runner reuses the removal measurements and applies the exact opposite pixel perturbation at each matching dose. It separates the odd response (add minus remove, divided by two) from the even response (add plus remove, divided by two). The multi-head runner replays both signs at the largest dose, measuring all four raw offsets and two fixed classification margins for all six first-level anchors, both directly and with only input 53 patched. The margins are the person logit and the baseline top COCO foreground logit, each minus background. The sample is the same 184 selected windows. The intervals are paired by image and pointwise. Neither run loads [4000:5000].

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_orientation_signed.py --tag v1
.venv/bin/python research/natural_orientation_multihead.py --tag v1
```

Use fresh tags for reruns. [Signed summary](../research/audit/natural_orientation_signed_v1_summary.md) · [Multi-head summary](../research/audit/natural_orientation_multihead_v1_summary.md)

## Matched phase control for natural texture

`research/natural_orientation_phase_control.py` reuses the 184 dose-sweep windows. The four edit arms are aligned and phase-shuffled horizontal and vertical components. Each arm is applied in both signs with shared per-window RMS and a no-clipping cap. The pre-taper band magnitudes are shared between aligned and shuffled constructions. Final in-band power fractions are reported because tapering and normalization can change them. The primary readout is the difference in the even component of input 53 for aligned versus shuffled vertical edits. Exploratory readouts cover both heads and all six first-level anchors, direct and via input 53. [4000:5000] remains sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_orientation_phase_control.py --smoke --tag smoke_v1
.venv/bin/python research/natural_orientation_phase_control.py --tag v1
```

Use fresh tags for reruns. [Summary](../research/audit/natural_orientation_phase_control_v1_summary.md) · [Records](../research/audit/natural_orientation_phase_control_v1.json)

## Classification readout decomposition of the vertical phase contrast

`research/natural_phase_classification_trace.py` replays the two vertical phase arms and both edit signs from the saved phase-control rows. It validates the real type-5 person-minus-background margin, then decomposes that contrast into 672 classification-head contributions. A seeded disjoint split chooses eight channels on 19 images and checks their additive reconstruction on the remaining 19. All 38 images were used in the original phase study. [4000:5000] remains sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_phase_classification_trace.py --tag v1
```

Use a fresh tag for a rerun. [Summary](../research/audit/natural_phase_classification_trace_v1_summary.md) · [Records](../research/audit/natural_phase_classification_trace_v1.json)

## Circuit test runner

`research/circuit_test.py` runs a protocol written in TOML (`research/circuit_protocols/`; field reference in `research/circuit_runner/PROTOCOL_FORMAT.md`) through four steps:

1. `validate`
2. `smoke`: the toy self-test, plus a limited replay compared with saved records, a full-map forward, and the frozen `measure_image`
3. `freeze`: a manifest with protocol, code, and artifact hashes, split IDs, and seeds
4. `run`

`chain` runs all four for toy and discovery splits. Reserved splits need an explicit `freeze` and then `run --manifest`. Outputs go to `research/audit/circuit_runs/`, and existing tags are never overwritten. The hinge protocol re-expresses the frozen channel-229 test and calls `channel229_hinge_fresh.score_all` unchanged. Its discovery run must reproduce the saved discovery smoke and the protocol's stated values. No source computes the val2017 shuffle, so `[4000:5000]` stays sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/toy_signed_paths.toml --split toy --tag v1
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/channel229_hinge.toml --split discovery --tag v1
```

The first new protocol, `channel229_crossing.toml`, asks where channel 229 opens. It applies fractional swaps of 53+72, 53, and 72 at strengths 0, 0.25, 0.5, 0.75, and 1, predicts the pre-ReLU6 gate at the intermediate strengths by linear interpolation between the endpoints, and scores the predicted open/closed state. The bars were set in the protocol before any fractional swap was measured. It uses discovery only.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/channel229_crossing.toml --split discovery --tag v1
```

`channel229_hardswish_crossing.toml` asks whether Hardswish accounts for the straight line's misses. It interpolates channel 229's projection at each of the nine window positions between the two endpoint windows, applies Hardswish, then the frozen depthwise kernel and folded BatchNorm. It scores the prediction against the gates saved by the crossing run, and a leakage check guarantees that no intermediate activation enters the prediction. The full run must reproduce the saved line counts.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/channel229_hardswish_crossing.toml --split discovery --tag v1
```

`texture_edit_paths.toml` adds image-edit interventions. It regenerates the 184 matched phase-control edits exactly, then copies the edited 3×3 window of selected projection inputs (53 and 72), their complement (the other 110), a matched control (40 and 74), or all 112 inputs into the unedited image. It asks which windows carry the vertical aligned-minus-shuffled contrast into type-5 width and person margin. The full-window patch must equal the saved edit effects and a full forward of the edited image. These are previously used images, so this is not a confirmatory split.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/texture_edit_paths.toml --split phase_windows --tag v1
```

The upstream narrowing runs in two stages on disjoint image groups of the same 38 images. The groups come from the seeded permutation in the protocols: 19 rank images with 85 cells, and 19 test images with 99 cells. `margin_input_ranking.toml` patches each of the 112 projection inputs alone on the rank group and freezes their order by mean absolute person-margin contrast. `margin_input_sets.toml` patches the nested top 1, 2, 4, 8, and 16 inputs and 20 same-size random controls per size on the test group, then scores per-cell reproduction of the full-edit contrast. Run the ranking first: freezing stage 2 records the ranking's hash.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/margin_input_ranking.toml --split rank --tag v1
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/margin_input_sets.toml --split test --tag v1
```

`margin_input_set_curve.toml` is a follow-up on the same exposed test images. It keeps the stage-1 ranking frozen, patches the nested top 1 through top 64 inputs, their complements, and 20 random same-size sets drawn from all 112 inputs, and measures each ranked set's interaction with its complement. A steady R² gain with size, with ranked sets close to random ones, points to a distributed response. A large set × complement interaction points to groups that single-input ranking cannot see.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/margin_input_set_curve.toml --split test --tag v1
```

## Larger upstream sets, complements, and ranking comparison

Both size-curve protocols replay 99 previously scored windows on the same 19 test images. They test top 8, 16, 32, 64 and 96 sets, their complements, and 20 same-size random controls drawn from all 112 inputs. The magnitude protocol reuses the original rank artifact. The residual protocol generates a second ranking from saved singleton patches on the 19 rank images, greedily minimizing remaining image-weighted squared error with fixed unit coefficients. The comparison reads only the paired replay records and resamples images. Both reserved slices stay untouched.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/margin_input_size_curve.toml --split test --tag v1
.venv/bin/python research/margin_residual_ranking.py --tag v1
.venv/bin/python research/circuit_test.py chain research/circuit_protocols/margin_residual_size_curve.toml --split test --tag v1
.venv/bin/python research/compare_margin_rankings.py --tag v1
```

Use fresh tags for reruns and update protocol artifact references explicitly when using a different ranking. [Paired comparison](../research/audit/circuit_runs/margin_ranking_comparison_v1.md)

## Long multi-head orientation context sweep

`research/orientation_context_sweep.py` averages matched horizontal versus vertical perturbations over 144 interior locations and four phases at five periods and two RMS contrasts. The 46 photographs are the previously used boundary validation group. It measures inputs 53 and 72, channel 229, all six first-level anchors' offsets and classification margins under the full edit and isolated input-53 or input-72 patches. The primary diagnostic is the input-53 orientation contrast at 32 px and 0.24 RMS. Other conditions are descriptive. The CPU job writes each completed image atomically and updates its summary. A run on the same tag resumes pending images if the input and code hashes match. The time limit applies per invocation. The partial summary uses complete, deterministically ordered images. Neither reserved slice is loaded.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/orientation_context_sweep.py --smoke --tag smoke_v1
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="orientation context sweep" nice -n 10 .venv/bin/python research/orientation_context_sweep.py --tag office_v1 --hours 4.9 >> research/audit/orientation_context_sweep_office_v1.log 2>&1 &
```

The one-cell smoke took about two seconds for measurement. Multiplying by locations and images suggests approximately 3.7 hours, subject to sustained throughput. Results appear in `research/audit/orientation_context_sweep_office_v1/`. The full `office_v1` sweep completed all 46 images. See the [summary](../research/audit/orientation_context_sweep_office_v1/summary.md) and [log](../research/audit/orientation_context_sweep_office_v1.log).

## Eight-channel width shortlist under pixel edits

`research/orientation_width_shortlist.py` uses all 46 photos and the same waveforms as the long context sweep, restricted to the fixed sites (5,5), (5,14), (14,5), (14,14). It scores the paired horizontal-minus-vertical type-5 encoded width for each of four phases, both contrasts and all five periods. The regression channel sets come from the earlier reversal manifest. Each all-channel sum must agree with the actual head. Both reserved slices stay sealed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/orientation_width_shortlist.py --smoke --tag smoke_v1
.venv/bin/python research/orientation_width_shortlist.py --tag v1
```

Use fresh tags for reruns. [Summary](../research/audit/orientation_width_shortlist_v1_summary.md) · [Records](../research/audit/orientation_width_shortlist_v1.json)

## Visual-hypothesis runner

`research/visual_test.py` is resumable and multi-head; its reference is `research/visual_runner/README.md`. The first protocol, `research/visual_protocols/input53_pixel_hypotheses.toml`, compares nested explicit pixel features on how well they predict input 53 (with input 72 secondary) under controlled edits: A is the existing cue predictor, B adds quadrature oriented energy, C adds surround-normalized energy, and L adds signed cosine and sine responses. Ridge regularization is chosen within the 46 boundary discovery images by image, and the coefficients are frozen. The model is then scored on the 46 previously used validation images. The same rows also record channel 229's gate and route and both heads at every level, for full edits and for 53-only, 72-only, joint, complement, and whole-window patches.

Pilot fitting and evaluation require exact coverage of the declared run manifest and matching protocol, code, and split metadata. Only the explicit smoke chain uses the smaller smoke manifest. The pre-fix pilot manifest remains compatible when the exact predecessor wrapper hashes and every measurement input match. Ridge scales are fitted on each fold's training images during regularization selection and on all discovery images for the final fit. The pilot measures all six anchor types at level 0 and type 5 only at levels 1–5. The phase control uses one deterministic shuffle per image, cell, and orientation. Read C versus B on signed natural edits as the primary predictive comparison and the center-by-surround interaction as the normalization diagnostic.

`replay` must reproduce the saved gratings, the natural signed edits, and the context-sweep smoke before measurements count. The edit families are full-field gratings, natural texture removal and addition with exact opposites, aperture gratings across orientation, period, phase, and contrast, seeded phase-shuffled controls matched in final in-band power, and a centre-with-surround normalization test. Each arm records pixel RMS, in-band power, clipping, aperture, and position. `[4000:5000]` is never computed.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/visual_test.py smoke research/visual_protocols/input53_pixel_hypotheses.toml --tag v1
```

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/visual_test.py measure research/visual_protocols/input53_pixel_hypotheses.toml --split discovery --tag pilot_v1 --hours 4
.venv/bin/python research/visual_test.py fit research/visual_protocols/input53_pixel_hypotheses.toml --run research/audit/visual_runs/input53_pixel_hypotheses__discovery__pilot_v1 --tag pilot_v1
.venv/bin/python research/visual_test.py measure research/visual_protocols/input53_pixel_hypotheses.toml --split validation --tag pilot_v1 --hours 4
.venv/bin/python research/visual_test.py evaluate research/visual_protocols/input53_pixel_hypotheses.toml --frozen research/audit/visual_runs/input53_pixel_hypotheses__frozen__pilot_v1.json --run research/audit/visual_runs/input53_pixel_hypotheses__validation__pilot_v1 --tag pilot_v1
```

Rerun a `measure` line unchanged to resume it. Fit only after the discovery measurement has finished; the frozen file records the hash of the discovery shards.

## SE gain swaps for the visual surround test

The standalone [SE protocol note](../research/se_gain_protocols/surround_se_gains.md) documents the checks and launch commands. The `smoke_v3` run passed on two discovery images using the pilot's unchanged stimuli. Protocol v2 uses the pilot's cross-oriented surround at contrast 0.24 as the primary setting. This setting was selected after reading the visual pilot and before the full gain intervention. A clamp tests the effect of holding gain vectors fixed in the tested contexts. Reciprocal transplants test how much of the effect those vectors can carry across the matched contexts. Retention after clamping leaves the identity of the remaining pathway open. [Smoke report](../research/audit/se_gain_runs/surround_se_gains__smoke__smoke_v3/report.md)

## Spatial trace and reciprocal patching under the SE clamp

`research/spatial_trace_test.py` asks which local spatial computation carries input 53's surround suppression when all five upstream SE gains are fixed. It uses a separate package, `research/spatial_trace_runner/`, and imports the frozen SE runner read-only. Every command checks the SE protocol, the run artifacts and the runner code against pinned hashes.

Every arm uses the matched control's gains at all five blocks. One clamped forward per cell taps the transformed image and the 13 block boundaries, and records the local interaction in geometry-mapped core and receptive-field windows. The discovery trace nominates a tap and window by the registered rule. `freeze` records the nomination, the reading bars and the evaluation exposure. `evaluate` then runs identity, removal, recreation and off-centre patches once on the 46 boundary validation images.

Those images are disjoint from discovery but previously used. The visual pilot measured these surround stimuli on them, and the primary setting was chosen from that evaluation. The smoke on discovery images 2431 and 3255 is `smoke_v1`. Commands, design and bars are in the [protocol note](../research/spatial_trace_protocols/input53_surround_trace.md).

## Block 3 depthwise ReLU intervention

`research/block3_activation_interaction.py` uses the complete discovery fine trace and its saved control gain vectors. It compares the intact response with two post-ReLU patches inside the nominated core-plus-two-ring window. If `z` denotes pre-ReLU activation, the first patch subtracts `ReLU(z_C + z_S - z_ctrl) - ReLU(z_C) - ReLU(z_S) + ReLU(z_ctrl)` from the combined arm. The second sets the combined arm so its interaction is zero inside the window. Both leave the other three arms and the area outside the window intact. The first contrast isolates interaction generated from additive inputs under this choice of reference. Both patches are synthetic activation interventions. The discovery analysis uses the previously selected surround setting and neither evaluates natural-image transfer nor scores final detections.

```fish
.venv/bin/python research/block3_activation_interaction.py --smoke --tag smoke_v2
.venv/bin/python research/block3_activation_interaction.py --tag discovery_v2
```

## Downstream regeneration from block 3 main effects

`research/block3_downstream_regeneration.py` replays the discovery fine trace with its saved control gains. At the block 3 output it constructs the additive combined activation `C + S - ctrl`. It compares a local combined-arm patch in the original image context with factorial patches into a common control context. The common-context patches use the nominated core plus two rings or the full block 3 receptive field for the input-53 3×3 readout. Transplanting the four original receptive-field windows reproduces the input-53 readouts and verifies this spatial coverage. Secondary head readouts are descriptive because the receptive field is defined for input 53.

```fish
.venv/bin/python research/block3_downstream_regeneration.py --smoke --tag smoke_v3
.venv/bin/python research/block3_downstream_regeneration.py --tag discovery_v2
```

To trace the same full receptive-field additive arm through the internal stages of blocks 4–12, add `--trace-downstream` and use fresh tags, such as `trace_smoke_v2` and `trace_discovery_v2`. The JSON stores per-cell core interaction RMS and main-effect-normalized RMS at each tap. The traced block 12 channel-53 interaction must agree with the head runner's input-53 readout.

## Block 4 ReLU intervention during additive block 3 replay

`research/block4_relu_interaction.py` first reproduces the full receptive-field additive block 3 arm. In the combined arm, it subtracts the interaction produced by applying each ReLU to additive pre-activation inside the input-53 receptive field. The expansion-only and depthwise-only tests use the unmodified replay as their reference. The joint test recomputes the depthwise subtraction after the expansion intervention. All arms use the saved control SE gains. The script checks patch geometry, exact identity and preservation of the other three arms and saves per-arm readouts and paired image intervals.

```fish
.venv/bin/python research/block4_relu_interaction.py --smoke --tag smoke_v2
.venv/bin/python research/block4_relu_interaction.py --tag discovery_v2
```

## Independent backbone boundary resets

`research/block_boundary_reset.py` starts every condition from the same full-receptive-field additive block 3 replay with fixed SE gains. It independently resets the combined arm to `C + S - ctrl` at each block output from 4 through 12, within input 53’s receptive field at that boundary. Each test keeps the other three arms and the area outside the patch intact. The tests are independent, so differences between adjacent resets do not decompose the final output into additive block contributions. The terminal reset must zero the interaction at input 53. Head readouts use the same forwards and are descriptive.

```fish
.venv/bin/python research/block_boundary_reset.py --smoke --tag smoke_v2
.venv/bin/python research/block_boundary_reset.py --tag discovery_v2
```

## Block 8–9 stimulus transfer (frozen, evaluation complete)

`research/block89_transfer.py` tests whether the discovery sign pattern transfers to new surround stimuli: a b8 reset leaves a negative input-53 interaction, a b9 reset leaves a positive one, and b9 − b8 is positive. Each condition starts from the full-receptive-field additive block 3 patch, with the matched control's five SE gain vectors applied to all four arms. The conditions are:

- the nominating grating, as a replay control;
- six previously untested surround gratings: angles 45 and 135; periods 16 and 48 px; phases 90° and 180°;
- a natural-texture surround, included only if its matched phase-shuffled controls pass.

The prediction is frozen in the [protocol](../research/spatial_trace_protocols/block89_transfer.toml), and the [reading guide](../research/spatial_trace_protocols/block89_transfer.md) records the exposure. Evaluation uses the 46 previously used boundary validation images. The discovery smoke `smoke_v3` replays the saved boundary-reset rows exactly. Neither reserved slice is read.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/block89_transfer.py freeze --smoke research/audit/spatial_trace_runs/block89_transfer__smoke__smoke_v3 --tag v1
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="block 8-9 transfer" nice -n 10 .venv/bin/python research/block89_transfer.py run --manifest research/audit/spatial_trace_runs/block89_transfer__frozen__v1.json --tag v1 --hours 2 >> research/audit/spatial_trace_runs/block89_transfer__evaluation__v1.log 2>&1 &
.venv/bin/python research/block89_transfer.py score --run research/audit/spatial_trace_runs/block89_transfer__evaluation__v1
```

## Natural-surround matched controls (draft; detector evaluation pending)

`research/natural_surround_controls.py` is standalone and reads `block89_transfer` code and artifacts without writing to them. It keeps block89's natural annulus and replaces the phase-shuffled twin with `annulus_matched`:

- the amplitude spectrum of the tapered annulus texture with random Fourier phase;
- five amplitude/taper projections;
- a final scale that matches the clipped annulus RMS.

Seeds are drawn in a fixed order within a retry budget. Selection uses pixel statistics only, and every draw and failure is saved. The `pixels` command loads images with two threads, as the detector does; with one thread, the resize differs in the last bit. It makes no detector forward.

The block89 smoke cells reproduce the old control exactly: identical rendered images and 10/16 passing. On 352 cells from the 44 other discovery images, the redesign with the registered 16-draw budget accepted 84.4%, below the 90% bar. A post hoc 64-draw budget accepted 90.1%. The [comparison](../research/audit/natural_surround_runs/comparison__v3.md) has the full results. The `v1`, `v2` and `dev_p*` pixel runs are development records with identical constructions. The [draft protocol](../research/spatial_trace_protocols/natural_surround_draft.md) needs two decisions before freezing.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/natural_surround_controls.py pixels --set smoke16 --tag v3
.venv/bin/python research/natural_surround_controls.py pixels --set subset --tag v3
.venv/bin/python research/natural_surround_controls.py pixels --set subset --tag posthoc_b64_v3 --budget 64
.venv/bin/python research/natural_surround_controls.py report --smoke16 research/audit/natural_surround_runs/pixels__smoke16__v3.json --subset research/audit/natural_surround_runs/pixels__subset__v3.json --posthoc research/audit/natural_surround_runs/pixels__subset__posthoc_b64_v3.json --tag v3
.venv/bin/python research/natural_surround_controls.py detector-smoke --pixels research/audit/natural_surround_runs/pixels__smoke16__v3.json --tag smoke_v1
```

Use fresh tags for reruns. `detector-smoke` refuses while a `block89_transfer.py run` process is active.

## Frozen natural surround pixel gate

`research/natural_surround_pixel_gate.py` applies the redesigned shuffle to all eight prespecified cells on each of the 46 boundary validation images. The manifest records the 64-draw budget selected on discovery, the original 90% all-cell bar, and exposure to the original natural arm in block89 v1. The gate reports overall pass rate and the rate among cells whose natural arm passes. It does not run a detector forward.

```fish
.venv/bin/python research/natural_surround_pixel_gate.py freeze --tag v2
.venv/bin/python research/natural_surround_pixel_gate.py run --tag v2
```

The shared-headroom follow-up matches unclipped RMS, then applies one scale capped by RGB headroom in both surround arms for both textures. It preserves the all-cell bar and adds a fed annulus RMS floor of 0.06. The result remains pixel-only.

```fish
.venv/bin/python research/natural_surround_headroom_gate.py freeze --tag v2
.venv/bin/python research/natural_surround_headroom_gate.py run --tag v2
```

## Shared-headroom natural-surround detector comparison

`research/natural_surround_headroom_detector.py` uses the frozen `headroom_gate__v1` pixel selection. Each accepted pair is recreated from its recorded seed and scales, and its pixel statistics must reproduce exactly. The matched control supplies all five SE gain vectors for both textures and every intervention. The primary estimand is the image-weighted paired difference in the clamped input-53 interaction, natural minus shuffled. Full width, the channel-229 route, person margin and the block 9 minus block 8 reset contrast are secondary. The original unscaled natural arm was scored on these images in block89 v1. The estimate applies to the 333 eligible cells.

```fish
.venv/bin/python research/natural_surround_headroom_detector.py smoke --tag smoke_v2
.venv/bin/python research/natural_surround_headroom_detector.py freeze --tag v2
.venv/bin/python research/natural_surround_headroom_detector.py run --tag v2
```

## Block 8–9 flip predictor (frozen; new grid unscored)

`research/b9_flip_predictor.py` compares three predictors of input 53's interaction after the block 9 reset, and of block 9 minus block 8: a constant, ridge on surround angle, period and phase, and ridge on Gabor-bank pixel features of the rendered surround. Development is records-only, using the seven grating conditions of the scored `block89_transfer` v1 evaluation with whole conditions held out; the natural and shuffled rows are never loaded. Neither stimulus model beat the constant in development, while per-cell offsets learned from other conditions did. The final fits and their predictions for a nine-condition grid of new orientations and phases were saved before any detector run on that grid. `selftest` reproduced the block89 smoke replay exactly, using the replay grating only. See the [protocol](../research/spatial_trace_protocols/b9_flip_predictor.md), [development report](../research/audit/b9_flip_predictor/development__v3.md) and [frozen predictions](../research/audit/b9_flip_predictor/frozen__v1.md).

```fish
cd ~/Repos/wsp-replication
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="b9 flip grid" nice -n 10 .venv/bin/python research/b9_flip_predictor.py evaluate --frozen research/audit/b9_flip_predictor/frozen__v1.json --tag v1 --hours 2 >> research/audit/b9_flip_predictor/evaluation__v1.log 2>&1 &
.venv/bin/python research/b9_flip_predictor.py score --run research/audit/spatial_trace_runs/b9_flip_grid__evaluation__v1
```

## Reciprocal width-route patches on matched natural surrounds

`research/natural_surround_width_routes.py` replays the 333 eligible cells from the scored headroom experiment with fixed SE gains. At the final projection input, it transplants the matched donor's 3×3 window into the surround-only and combined arms, with center-only and control preserved. Patches separately use input 53, input 72, both, their complements and all 112 inputs. Full patches must reproduce the donor readouts. The result is a post hoc attribution on previously scored cells. The per-direction contrasts, their average and the exact isolation-plus-complement interaction are saved with pointwise image-bootstrap intervals.

```fish
.venv/bin/python research/natural_surround_width_routes.py --smoke --tag smoke_v2
.venv/bin/python research/natural_surround_width_routes.py --tag v2
```

## Regression-channel accounting for the input 72 texture swap

`research/natural_surround_width_channels.py` replays the matched natural-texture patch run. It measures all 672 post-ReLU6 regression contributions through the actual trained head and checks their sum and the saved raw width against the patch replay. It compares the fixed eight-channel list with the frozen magnitude-control list on the same oriented contrasts.

```fish
.venv/bin/python research/natural_surround_width_channels.py --smoke --tag smoke_v2
.venv/bin/python research/natural_surround_width_channels.py --tag v2
```

## Input 72 width shortlist, records only (exploratory)

`research/input72_width_shortlist_eval.py` reads the saved 672-channel vectors and measured width changes in `headroom_width_channels__v1`. It loads no image or model. Before scoring it checks:

- coverage of 333 cells in 46 images;
- that both lists equal the frozen lists;
- that the 672-channel sum reconstructs the measured width within 1e−5.

It then compares the fixed eight-channel sum with the frozen magnitude-control sum, zero, and a leave-one-image-out constant (an image-weighted median for each direction). The primary readout is the mean absolute error over the two reciprocal directions. The pairs were already scored, so the result is exploratory. The report proposes a decision rule for a new audited image group. [Report](../research/audit/input72_width_shortlist/eval__v2.md)

```fish
.venv/bin/python research/input72_width_shortlist_eval.py --tag v3
```

## Input 72 shortlist on new images (frozen evaluation complete)

`research/input72_newimage_test.py` tests whether the measured contributions of the fixed eight-channel shortlist account for input 72's natural-versus-shuffle type-5 width change on images new to this study. It is a channel-accounting test, not a pixel-to-width forecast.

- **Images:** the [audit](../research/audit/input72_newimage/audit__v2.md) chose the first 100 IDs of `[500:1500]`, the original held-out detector test, which has AP-only exposure. It rejected every ID that appears in any scanned record and kept `[4000:5000]` sealed.
- **Gate and intervention:** reused unchanged from the shared-headroom pixel gate (64 draws, 0.06 fed-RMS floor) and the input-72 swap with fixed SE gains.
- **Scoring:** reused unchanged; `parity__v1` reproduces `eval__v2` exactly.
- **Smoke:** `smoke__v1`, on discovery images 2431 and 3255, passed.
- **Bars:** at least 90% of all cells, at least 40 images and at least 250 cells before measurement.
- **Pass condition:** each of shortlist − control, shortlist − zero and shortlist − constant must have an upper 95% bound below 0.

The [protocol](../research/spatial_trace_protocols/input72_newimage_test.md) has the full design.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/input72_newimage_test.py freeze --audit research/audit/input72_newimage/audit__v2.json --smoke research/audit/input72_newimage/smoke__v1 --parity research/audit/input72_newimage/parity__v1.json --tag v1
.venv/bin/python research/input72_newimage_test.py gate --frozen research/audit/input72_newimage/frozen__v1.json
.venv/bin/python research/input72_newimage_test.py measure --frozen research/audit/input72_newimage/frozen__v1.json
.venv/bin/python research/input72_newimage_test.py score --frozen research/audit/input72_newimage/frozen__v1.json
```

## Input 72 pixel-to-width development

`research/input72_pixel_width.py` reconstructs the saved swap on the 46 boundary validation images and records the rendered pixel features, two input-72 3×3 deltas and both measured width changes. The same local trained head verifies the width targets. Nested image folds compare pixel ridge against zero and a training-image median. A secondary comparison passes predicted changes through the actual measured recipient windows, so it uses detector activations at evaluation time.

```fish
.venv/bin/python research/input72_pixel_width.py --smoke --tag smoke_v2
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_pixel_width.py --tag development_v2
```

The recipient-state test reuses these shards and the checkpoint’s local head. It opens no images. The fixed perturbation and fixed recipient are constructed from other images in each fold.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_recipient_state.py --tag v2
```

To score the same fixed-change experiment with frozen channel sets and the 0.01 MAE margin against the full conditional estimate, run the records-only shortlist check with a fresh tag.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_recipient_shortlist.py --tag v2
```

## Local sensitivity engine for the box head (records only)

`research/box_head_sensitivity.py` provides `LocalHead`, an engine that computes in float64. Given a recipient window of the 112 projection inputs over 3×3, an additive change to chosen input channels, and regression readout rows, it returns:

- the exact per-channel readout change;
- the first-order response;
- the per-channel sensitivity to each of the nine positions;
- the starting state: gate value g0 (ReLU6 off, linear or saturated) and the Hardswish slope.

`channel_sums` adds any fixed channel set and its complement. The inputs (72, 53, …) and rows (the type-5 dx, dy, dw, dh offsets are rows 20–23) are arguments.

The `develop` step uses the 333 saved development cells and passed every check:

- exact response matches the saved widths within 2.1e−6;
- the first-order response matches `input72_recipient_state`'s `both_local` within 1.1e−6;
- finite differences agree within a relative 3.6e−6 away from activation boundaries;
- it reproduces `input72_recipient_shortlist` (full 0.2309 versus shortlist 0.2324).

The first-order response is close for the fold-median change (0.015 MAE from exact) but not for the measured swaps (0.096). Per-cell sensitivity targets are saved in `targets.npz`. [Report](../research/audit/natural_surround_runs/input72_pixel_width/sensitivity__v2/report.md)

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/box_head_sensitivity.py develop --tag v3
```

The crossed sensitivity test pairs saved recipient windows with input-72 patterns from other held-out donor images. It compares exact responses with local sensitivity models at quarter, original and double strengths. Intervals resample recipient images conditional on the perturbation bank.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_crossed_sensitivity.py --tag v2
```

The pixel-to-gate check reuses rendered features and the sensitivity targets, learns gate probabilities by image fold, and scores the fixed crossed donor bank without opening images.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_pixel_gates.py --tag v2
```

The depth-gate test asks how early in the backbone the eight starting gates can be estimated well enough to predict small input-72 changes. `research/input72_depth_gates.py capture` replays the saved development renders with the same SE clamp. For each unperturbed recipient arm (shuffle and natural recipients × S and CS), it captures the geometry-matched core window at `input`, `b1`, `b3`, `b6`, `b10` and `b12` (= x). Each cell must reproduce the saved x window, pixel features and sensitivity-target gates. The step also writes `cost.json` with full-map MACs, window MACs under fixed SE gains, and CPU timings. `score` fits the `input72_pixel_gates` ridge at each depth with one row per recipient-arm window, inside the same image folds. It checks that the pixel-gate estimates are reproduced exactly and scores every gate set on the saved crossed donor bank. The primary readout is quarter-strength width MAE; gate Brier/misclassification and cost are reported separately. Development images only. The final cohort is read as an ID list for disjointness. The two-image smoke (`capture__smoke_v1`, `score__smoke_v1`) passed: replay was exact, and pixel-gate parity was 0.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_depth_gates.py capture --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_depth_gates.py score --capture research/audit/natural_surround_runs/input72_pixel_width/depth_gates/capture__v1 --tag v1
```

The intervention-choice test (`research/input72_intervention_choice.py`) is records-only development evidence for choosing a fixed-anchor width edit.

- **Candidates:** each of the 1,332 recipient windows in the 333 cells is offered pairs of input-72 patterns from other held-out donor images in the crossed bank. Each candidate is rescaled to a quarter of the training-fold median change RMS, so both candidates in a pair have the same RMS.
- **Freezing:** `freeze` fixes the pair rule and seed (up to six pairs per window, seed 20261202) before any response is computed. `run` regenerates the pairs and requires them to match.
- **Replay:** the run replays the saved crossed rows with that script's own functions. It also rebuilds them from single-window exact responses.
- **Choices:** random, training-average sensitivity, eight measured gates with training-average Hardswish slopes, and full local sensitivity. Each chooses separately for widening and narrowing.
- **Scoring:** regret, the share of edits moving width as intended, and a separate no-edit option. Intervals resample recipient images conditional on the bank.

End-to-end detection evaluation is pending.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_intervention_choice.py freeze --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_intervention_choice.py run --frozen research/audit/natural_surround_runs/input72_pixel_width/intervention_choice/frozen__v1.json --tag v1
```

## Input-72 box edits on tuning images (oracle-guided fixed-anchor test)

`research/input72_box_edit.py` asks whether quarter-strength input-72 edits can improve real small-object boxes at a fixed level-0 type-5 anchor. It uses only the already-used tuning images `[0:500]`. The rules are in the [protocol](../research/input72_box_edit_protocol.md):

- **Targets:** non-crowd COCO objects with area ≤ 32². The anchor is the level-0 type-5 anchor with the highest decoded IoU, which must be ≥ 0.30 and on an interior cell. The width error must be ≥ max(1 px, 10%). For shared anchors, the object with the higher IoU is kept.
- **Candidates:** 12 per target, six patterns drawn from the 92-pattern development bank at common quarter-strength RMS, each with ± sign, plus no edit. They are frozen with seed 20261203 before any response is computed.
- **Direction:** ground truth supplies the desired width direction.
- **Scoring:** exact changes in all four offsets are decoded and clipped through the detector's box coder. Class scores stay fixed.
- **Endpoint:** paired decoded IoU change versus no edit, with an image bootstrap.

`score` checks, for every target and candidate:

- the zero-edit identity;
- agreement of `LocalHead` with the full patched forward and with the real head on the patched window;
- that only input 72 inside the window changed;
- the no-edit box against the detector.

Final detection, NMS and held-out scoring are pending.

```fish
cd ~/Repos/wsp-replication
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_edit.py targets --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_edit.py freeze --targets research/audit/input72_box_edit/targets__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_edit.py score --frozen research/audit/input72_box_edit/frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_edit.py targets --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_edit.py freeze --targets research/audit/input72_box_edit/targets__v1.json --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_edit.py score --frozen research/audit/input72_box_edit/frozen__v1.json --tag v1
```

## Choosing a whole-box input-72 edit without ground truth (tuning evidence)

`research/input72_box_choice.py` asks whether the detector can choose among the frozen input-72 candidates without ground truth. It uses the 500 already-used tuning images. The rules are in the [protocol](../research/input72_box_choice_protocol.md).

1. **`detect`:** finds eligible person detections from unedited outputs only. A detection is eligible with score ≥ 0.30, an interior level-0 type-5 source anchor, and original-frame area ≤ 96². No annotation is read.
2. **`freeze`:** fixes the 12 candidates per detection (same bank, amplitude and draw rule as `input72_box_edit`), five image folds, the neighbor rule and the learned-chooser specification.
3. **`score` stage 1, responses and checks:**
   - computes exact local-head boxes for every option;
   - reproduces `input72_box_edit` `score__v1`;
   - checks every option against a patched full forward, plus the zero-edit identity and preservation.
4. **`score` stage 2, ground truth:** reads annotations only after stage 1. It matches detections to ground truth, then fits two choosers inside the folds:
   - neighbor agreement with nearby same-class pre-NMS boxes;
   - a small ridge chooser.

   It then verifies that withholding or permuting held-out ground truth leaves fits and choices identical.

Outputs go to `research/audit/input72_box_choice/`. End-to-end detection and held-out runs are pending.

```fish
cd ~/Repos/wsp-replication
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_choice.py detect --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_choice.py freeze --detect research/audit/input72_box_choice/detect__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_choice.py score --frozen research/audit/input72_box_choice/frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_choice.py detect --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_choice.py freeze --detect research/audit/input72_box_choice/detect__v1.json --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_choice.py score --frozen research/audit/input72_box_choice/frozen__v1.json --tag v1
```

## Oracle census of input-72 box edits by score band (tuning only)

`research/input72_box_census.py` keeps the `input72_box_choice` eligibility rules, lowers the score floor to 0.10, and splits detections into bands [0.10, 0.20), [0.20, 0.30) and ≥ 0.30. The rules are in the [protocol](../research/input72_box_census_protocol.md).

- **Bands:** membership uses unedited outputs. Ground truth is read only after the responses are verified.
- **Candidates:** every detection gets the frozen bank and draw rule, so the ≥ 0.30 band reproduces the `input72_box_choice` v1 candidates, boxes, match flags and IoUs exactly.
- **Measures:** per band, coverage (eligible, matched and unmatched detections and images). On matched detections: baseline IoU, best-candidate gain and the fraction gaining ≥ 0.01.

Outputs go to `research/audit/input72_box_census/`, and the v1 outputs of the earlier tests are read only. Chooser training, NMS and held-out detection scoring are pending.

```fish
cd ~/Repos/wsp-replication
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_census.py detect --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_census.py freeze --detect research/audit/input72_box_census/detect__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_census.py score --frozen research/audit/input72_box_census/frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_census.py detect --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_census.py freeze --detect research/audit/input72_box_census/detect__v1.json --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_census.py score --frozen research/audit/input72_box_census/frozen__v1.json --tag v1
```

## Oracle input-72 edits through NMS and matching (tuning only)

`research/input72_box_nms.py` applies oracle-chosen census candidates through the normal detector path. The rules are in the [protocol](../research/input72_box_nms_protocol.md).

- **Plan (`plan`):** ground truth is used only here, to choose the edits. Census detections matched at IoU 0.50 are edited toward their object, and borderline unmatched ones (IoU in [0.40, 0.50) with a person) toward that person.
- **Scoring (`score`):**
  - patches every planned edit in an image into input 72 together;
  - takes all regression outputs from that forward, keeping class logits fixed;
  - re-runs decoding, NMS and the 300 cap;
  - matches one-to-one at IoU 0.50 and 0.75 over all 500 tuning images.
- **Attribution:** each gain or loss is credited to a moved box, NMS or reassignment. NMS entries and exits are also counted separately.

Held-out scoring is pending.

```fish
cd ~/Repos/wsp-replication
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_nms.py plan --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_nms.py score --plan research/audit/input72_box_nms/plan__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_nms.py plan --tag v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_nms.py score --plan research/audit/input72_box_nms/plan__v1.json --tag v1
```

The direct box-edit control (`research/input72_box_direct.py`, [protocol](../research/input72_box_direct_protocol.md)) uses the same plan.

- **Edit:** each target anchor's decoded box is replaced by its planned box. Every other box and all class logits stay at baseline.
- **Pipeline:** the same NMS and matching as the activation-patch run, at IoU 0.50 and 0.75.
- **Comparison:** paired per-image differences against the activation-patch run.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_direct.py score --plan research/audit/input72_box_nms/plan__smoke_v1.json --patch-run research/audit/input72_box_nms/score__smoke_v1 --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/input72_box_direct.py score --plan research/audit/input72_box_nms/plan__v1.json --patch-run research/audit/input72_box_nms/score__v1 --tag v1
```

## Small-object box oracle versus score oracle (ground-truth-guided diagnostics)

`research/small_object_oracle.py` compares two oracles on the 500 tuning images. The rules are in the [protocol](../research/small_object_oracle_protocol.md).

- **Box oracle:** for misses without a usable box, the census-selected anchor's decoded box is replaced with the ground-truth box. Scores stay fixed.
- **Score oracle:** for misses with a usable box, that anchor's target-class logit gets the fixed ROME +1.5. Boxes stay unchanged.
- **Freeze (`freeze`):** checks that the saved census reproduces `research/audit/small_object_oracle_planning.md`, then applies the per-oracle shared-anchor rule and records exclusions.
- **Score (`score`):**
  - checks baseline parity against `model([image])` and the census;
  - checks that both identity edits reproduce the baseline;
  - checks that each oracle changes only its intended entries;
  - runs each oracle jointly per image through top-k, NMS, the cap and one-to-one matching at IoU 0.50 and 0.75.

Held-out scoring is pending.

```fish
cd ~/Repos/wsp-replication
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_oracle.py freeze --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_oracle.py score --frozen research/audit/small_object_oracle/frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_oracle.py freeze --tag tune_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_oracle.py score --frozen research/audit/small_object_oracle/frozen__tune_v1.json --tag tune_v1
```

`research/small_object_factorial.py` crosses the two oracles on one frozen target set. The rules are in the [protocol](../research/small_object_factorial_protocol.md).

- **Targets:** the union of the `tune_v1` box and score targets, after a cross-group shared-anchor rule.
- **Conditions:** baseline, box-only, score-only (+1.5) and both, each applied jointly per image through normal postprocessing.
- **Per target:** records whether it is recovered by box alone, score alone, either, or only by both.
- **Run level:** reports net matches and COCO small-object AP for each condition.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_factorial.py freeze --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_factorial.py score --frozen research/audit/small_object_oracle/factorial_frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_factorial.py freeze --tag tune_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_factorial.py score --frozen research/audit/small_object_oracle/factorial_frozen__tune_v1.json --tag tune_v1
```

`research/small_object_dose.py` asks how much correction is enough, on the same 1,188 targets and anchors. The rules are in the [protocol](../research/small_object_dose_protocol.md).

- **Box correction:** α ∈ {0, 0.25, 0.5, 0.75, 1} moves the encoded offsets that fraction of the way to ground truth.
- **Score boost:** δ ∈ {0, 0.25, 0.5, 1.0, 1.5} on the target-class logit.
- **Grid:** all 25 settings run through normal postprocessing. They include the box-only and score-only arms, and the three factorial corners, which must replay exactly.
- **Outputs:** small-object AP, recovered targets, gross gains and losses, and the size of the change each recovered target needed.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_dose.py freeze --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_dose.py score --frozen research/audit/small_object_oracle/dose_frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_dose.py freeze --tag tune_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_dose.py score --frozen research/audit/small_object_oracle/dose_frozen__tune_v1.json --tag tune_v1
```

`research/small_object_reach.py` compares the required corrections with what the network can produce. The rules are in the [protocol](../research/small_object_reach_protocol.md).

- **Targets:** the 689 dose-recovered targets with interior level-0 anchors.
- **Required correction:** each target's smallest recovering dose setting, i.e. four encoded box offsets plus the target-class logit.
- **Sensitivity:** the exact local Jacobian of those five outputs with respect to input 72, input 53 and both. It comes from float64 copies of the detector's own modules.
- **Edit design:** each arm gets the same L2 budget, the full-strength natural input-72 change. The edit is the budget-limited least-squares solution toward the required correction. It is verified through a patched full forward.
- **Postprocessing:** the promising arm runs through normal postprocessing, with boxes and scores taken from the network. It is compared against writing the required correction directly.

```fish
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_reach.py freeze --smoke --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_reach.py score --frozen research/audit/small_object_oracle/reach_frozen__smoke_v1.json --tag smoke_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_reach.py freeze --tag tune_v1
env OPENBLAS_NUM_THREADS=1 .venv/bin/python research/small_object_reach.py score --frozen research/audit/small_object_oracle/reach_frozen__tune_v1.json --tag tune_v1
```

## Two-grating relative-phase engine (smoke complete; unseen-phase evaluation pending)

`research/phase_test.py` renders four arms per condition in the visual pilot's tapered aperture: control, each grating alone, and both together. The two gratings differ in spatial frequency (horizontal 32 + 16 px) or orientation (horizontal + vertical 32 px), and their relative phase varies. Before forwarding the joint arm, the engine seals its predictions for every cell to disk. They come from the isolated arms through three routes:

- superposition of full maps at a tap, propagated through the saved detector (primary tap `b12`, the projection inputs)
- a phase-specific additive prediction
- a phase-blind power-only baseline

It records final power, RMS, clipping and the taper/clipping power mismatch for every arm. It verifies additivity at the pixel-affine taps, hook removal (including on exceptions), identity propagation from every tap, and replay of the visual pilot's saved discovery rows. The package imports `research/visual_runner` without modifying it, so existing visual runs and frozen files keep their hashes. [Engine reference](../research/phase_engine/README.md) · [Unseen-phase protocol](../research/phase_protocols/two_grating_phase.md)

The smoke ran on discovery images 2431 and 3255 at cells (8, 8) and (11, 11), with contrasts 0.12 and 0.24 and relative phases {0, 2, 4, 6}/8:

```fish
.venv/bin/python research/phase_test.py smoke research/phase_protocols/two_grating_phase.toml --tag v1
```

The frozen evaluation uses relative phases {1, 3, 5, 7}/8 and A phases {0, 4}/8 at contrast 0.12, on all 46 discovery images and the pilot's eight cells. Use fresh tags for reruns.

```fish
.venv/bin/python research/phase_test.py freeze research/phase_protocols/two_grating_phase.toml --tag v1
.venv/bin/python research/phase_test.py measure research/phase_protocols/two_grating_phase.toml --split discovery --phases unseen --tag v1 --frozen research/audit/phase_runs/two_grating_phase__frozen__v1.json --hours 4
.venv/bin/python research/phase_test.py score research/phase_protocols/two_grating_phase.toml --run research/audit/phase_runs/two_grating_phase__discovery__unseen_v1 --label v1 --frozen research/audit/phase_runs/two_grating_phase__frozen__v1.json
```

Rerun the `measure` line unchanged to resume it. The measurement refuses if the protocol or any hashed code file changed after the freeze. Before the smoke, a scratch-directory code-path test measured the unseen phases at one cell of image 2431. The protocol records this exposure, and 2431 falls in the frozen sensitivity exclusion. The validation images and `[4000:5000]` are not read.

## Reproduce the completed upstream contribution diagnostic

The upstream contribution diagnostic has completed. These commands reproduce it. Use fresh tags for reruns that should preserve the original artifacts. The next experiment is described in [Research status](STATUS.md).

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/backbone_contributors.py --source research/audit/boundary_preference_smoke2.json --tag smoke
```

After the smoke check passes, run the discovery pilot.

```fish
cd ~/Repos/wsp-replication
systemd-inhibit --what=sleep:idle:handle-lid-switch --why="backbone contributors pilot" .venv/bin/python research/backbone_contributors.py --source research/audit/boundary_preference_pilot.json --tag pilot 2>&1 | tee research/audit/backbone_contributors_pilot_log.txt
```

Check reconstruction after both the folded projection and Hardswish, the sum of per-channel contributions to the pre-activation change, pair and image counts, and whether leading signed contributions repeat across images. Read center-cell and 3×3 patch results separately. The smoke input may yield one discovery image. For later runs, change the tag to preserve archived evidence.

## Provenance

- The local MinAtar evaluator, parser, and Claude runner came from the original `~/Projects/weight-space-programming/wsp/`. The completed Claude reply, run record, policy, and metrics are in `breakout_replication/claude/`. The original Claude PDF is in `notes/`.
- The full public Experiment 5 reference slice is in `breakout_replication/reference/exp5_write_from_scratch/`. It is attributed to the [authors’ public repository at commit 4d09ba6](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f). Other published experiments remain available from that pinned upstream. The included upstream license and the MinAtar GPL license cover the copied reference files.
- The old project directories and public clone remain available locally. This repository contains the local research code, reports, run metadata, numerical evidence, and the reference needed to replay Experiment 5. It omits the bulk public archive, environment directories, raw diagnostic sessions from failed Claude runs, dataset images, generated crop grids, and trained detector/SAE binaries. The tracked unfinished Astra logs are labeled as incomplete.
- Historical JSON files and PDFs can contain the original absolute machine paths. Use the new commands and locations in the README for current runs.

### Two-grating phase engine on CUDA

The CUDA path renders and normalizes stimuli on CPU, runs the detector and tap continuations in float32 on the GPU, and copies batched readouts back for scoring. CUDA runs record the GPU and PyTorch/CUDA/cuDNN versions in both manifests. Resume with the same device, versions, and tag. The original CPU artifacts retain their original code hashes.

The CUDA replay keeps the original frozen grid and endpoints and records the original manifest hash. Some of the phases were already measured by the original CPU run.

```fish
.venv/bin/python research/phase_test.py smoke research/phase_protocols/two_grating_phase.toml --tag cuda_smoke_v2 --device cuda
.venv/bin/python research/phase_test.py freeze research/phase_protocols/two_grating_phase.toml --tag cuda_v2 --device cuda --replay-of research/audit/phase_runs/two_grating_phase__frozen__v1.json
.venv/bin/python research/phase_test.py measure research/phase_protocols/two_grating_phase.toml --split discovery --phases unseen --tag cuda_v2 --device cuda --frozen research/audit/phase_runs/two_grating_phase__frozen__cuda_v2.json
.venv/bin/python research/phase_test.py score research/phase_protocols/two_grating_phase.toml --run research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v2 --label cuda_v2 --frozen research/audit/phase_runs/two_grating_phase__frozen__cuda_v2.json
```

The records-only phase stage audit checks coverage and sealed predictions, then compares adjacent tap errors with paired image bootstraps. It reads no images and runs no detector forwards.

```fish
.venv/bin/python research/phase_stage_audit.py --run research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v1 --label v2
```

### Frequency-tagging analyzer and the independent phase grid (proposed)

`research/phase_tag.py` is standalone and read-only on phase runs, and lives outside the hash-frozen `research/phase_engine/`. It computes the four-arm interaction R(A+B) − R(A) − R(B) + R(0) and its DFT over the experimental phase settings, scoring only the component families that the run's grid can resolve. A separate spatial FFT of the rendered input checks the stimulus. It also checks clipping, the tensor identity after `model.transform`, and the stride lattice. A frozen phase run is refused until its frozen score exists. [Reference](../research/phase_tagging/README.md)

```fish
.venv/bin/python research/phase_tag.py toys --tag v1
.venv/bin/python research/phase_tag.py stimulus research/phase_protocols/two_grating_phase_grid.toml --phases unseen --tag v1 --images 46
.venv/bin/python research/phase_tag.py freeze-proposal research/phase_protocols/two_grating_phase_grid.toml --tag v1 --device cuda --gpu-evidence research/audit/phase_tagging/gpu_equivalence__v1.json
```

The follow-up `two_grating_phase_grid` sweeps both phases on an independent 5 × 5 grid at contrasts 0.06 and 0.12, on all 46 discovery images and four cells, on CUDA. Its mixed-harmonic predictions were frozen before any measurement of the grid. The detector run completed under tag `v2`. Commands and predictions are in the [follow-up protocol](../research/phase_protocols/two_grating_phase_grid.md).

### Block 2 ReLU replay

The replay uses the completed CUDA phase grid's discovery images, cells, and conditions. It predicts the channel 229 pre-ReLU6 gate by propagating three block 2 outputs through the same downstream layers. The outputs are the sum of isolated block 2 responses, the depthwise stage applied to summed expansion responses, and the entire block applied to summed block 1 responses. The first and third reproduce the saved b2 and b1 predictions. The middle condition tests the depthwise ReLU with the expansion still treated as additive. All comparisons use the same controls and jointly measured targets. Phase errors are centered within each relative-phase profile before scoring, with paired image bootstrap intervals.

```fish
.venv/bin/python research/phase_block2.py --source research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v1 --tag smoke_v2 --smoke
.venv/bin/python research/phase_block2.py --source research/audit/phase_runs/two_grating_phase__discovery__unseen_cuda_v1 --tag v2
```

### Independent phase grid CUDA run

The first attempt (`v1`) exceeded the GPU memory budget during the first image's residual calculation and saved no completed image shard. The `v2` engine releases duplicated tap captures and computes the same residuals in batches. Its freeze references the original `v1` freeze, with the same phase grid, image IDs and endpoints. The standalone analyzer uses the original proposal and its original frozen predictions.

```fish
.venv/bin/python research/phase_test.py measure research/phase_protocols/two_grating_phase_grid.toml --split discovery --phases unseen --tag v2 --frozen research/audit/phase_runs/two_grating_phase_grid__frozen__v2.json --device cuda --hours 2
.venv/bin/python research/phase_test.py score research/phase_protocols/two_grating_phase_grid.toml --run research/audit/phase_runs/two_grating_phase_grid__discovery__unseen_v2 --label v2 --frozen research/audit/phase_runs/two_grating_phase_grid__frozen__v2.json
.venv/bin/python research/phase_tag.py analyze --run research/audit/phase_runs/two_grating_phase_grid__discovery__unseen_v2 --tag v2 --proposal research/audit/phase_tagging/two_grating_phase_grid__proposal__v1.json
.venv/bin/python research/phase_block2.py --source research/audit/phase_runs/two_grating_phase_grid__discovery__unseen_v2 --tag grid_v4
```

### Block 2 transfer to separate images

The transfer protocol fixes the original 5×5 spatial-frequency grid at both contrasts and the same four sites. It uses the 46 boundary-validation images, which are disjoint from block 2 development and were used in earlier detector studies. The transfer verdict requires a paired image-bootstrap upper bound below zero for each successive MSE reduction and a both-ReLU phase-profile R² of at least 0.80. The joint block 1 replay is an accounting check. The transfer protocol pins the replay script hash.

```fish
.venv/bin/python research/phase_test.py smoke research/phase_protocols/phase_block2_image_transfer.toml --tag v1 --device cuda
.venv/bin/python research/phase_test.py freeze research/phase_protocols/phase_block2_image_transfer.toml --tag v1 --device cuda
.venv/bin/python research/phase_test.py measure research/phase_protocols/phase_block2_image_transfer.toml --split validation --phases unseen --tag v1 --device cuda --frozen research/audit/phase_runs/phase_block2_image_transfer__frozen__v1.json
.venv/bin/python research/phase_test.py score research/phase_protocols/phase_block2_image_transfer.toml --run research/audit/phase_runs/phase_block2_image_transfer__validation__unseen_v1 --label v1 --frozen research/audit/phase_runs/phase_block2_image_transfer__frozen__v1.json
.venv/bin/python research/phase_block2.py --source research/audit/phase_runs/phase_block2_image_transfer__validation__unseen_v1 --frozen research/audit/phase_runs/phase_block2_image_transfer__frozen__v1.json --tag transfer_v1
```

Resume an interrupted measurement with its original command. Use a new replay tag to regenerate the transfer readout from completed measurements.

The early-layer replay moves the summation point across block 1's depthwise ReLU and the stem Hardswish. It scores isolated-arm predictions against already saved joint gate measurements on the validation images.

```fish
.venv/bin/python research/phase_early_replay.py --source research/audit/phase_runs/phase_block2_image_transfer__validation__unseen_v1 --tag v2
```

### Early channel restoration for the spatial-frequency phase interaction

`research/phase_early_channels.py` tests whether a few early channels carry the two-grating phase interaction into channel 229's pre-ReLU6 gate. It lives outside the hash-frozen `research/phase_engine/` and imports its stimulus generation, CUDA detector, taps, store and scoring helpers unchanged. Protocol: [phase_early_channels.toml](../research/phase_protocols/phase_early_channels.toml). Decision rule: [phase_early_channels_rule.toml](../research/phase_protocols/phase_early_channels_rule.toml).

**Sites.** Each site starts from the superposition of isolated responses (A + B − C) and runs the real detector downstream to the fixed-cell gate.

- **Stem:** start from the sum of the isolated post-Hardswish stem maps. The selected channels take Hardswish of the summed pre-activation instead.
- **Block 1:** the stem stays additive. Start from the sum of the isolated depthwise outputs. The selected channels take the exact depthwise ReLU of the summed stem state. Then apply the pointwise projection and add the residual.

The empty set equals additivity at the site. All 16 channels reproduce [the early replay](../research/audit/phase_runs/phase_early_replay__v1/report.md). Predictions use the control and isolated arms only. The joint arm is used only as a target.

**Sets.** Every arm evaluates, at each site:

- the empty set, the full set and all 16 single channels
- 16 fixed random sets of sizes 2, 4 and 8, seeded by the protocol
- after ranking, the nested top 1, 2, 4 and 8 by solo gain, and the same sizes by correction magnitude

Solo gain is the image-weighted reduction in phase-centered gate MSE on discovery images. Correction magnitude is the image-weighted mean squared correction and uses no targets. Size-1 random sets are the 16 single channels.

**Data roles.**

- **Ranking:** 46 discovery images, 32/16 px rows of `two_grating_phase_grid__discovery__unseen_v2`, against saved joint gates.
- **Descriptive replay:** the previously scored 32/16 px records on the 46 boundary-validation images. These are checked against the saved tap predictions and the early replay rows.
- **Prospective test:** a new 24/48 px pair on the same validation images, with the same 5 × 5 grid, four cells and contrasts 0.06/0.12.

These validation images were reused in earlier studies. The orientation context sweep showed single 24 and 48 px gratings on them, but no two-grating 24/48 px stimulus has been measured. `freeze` scans all phase-run manifests and refuses if one has. The smoke measured 24/48 px only on discovery image 2431. Reserved slices are not read.

**Endpoint.** The primary endpoint is image-weighted phase-centered MSE of the pre-ReLU6 gate. The runner also reports:

- phase-profile R²
- the fraction of the full-restoration MSE gain that each set recovers
- the ranked-minus-random and ranked-minus-magnitude differences

All intervals are paired image bootstraps. A site is flagged when full restoration removes less than 10% of the additive MSE or its interval touches zero.

**Frozen rule** (written from discovery data before any validation computation):

- Primary size is 4. Each site gets its own verdict, with 97.5% intervals.
- A site passes when full restoration is informative and the ranked top-4 gain has a lower bound above zero.
- The recovered-fraction lower bound must also be at least 0.80, and the set must beat the mean of the 16 equal-size random sets.
- Other sizes and the magnitude sets are descriptive.

**Execution.** CUDA float32 with TF32 disabled and deterministic convolutions. Downstream continuations run in batches of 50, one cell's full grid. Measured on the RTX 3050 Laptop GPU:

- about 12.5 s per cell for 142 sets, so about 40 min per 46-image stage
- 1.5 GB peak GPU memory

Every stage resumes by image: rerun the same command. New-pair predictions for each cell are sealed to disk before any joint arm is rendered.

**Smoke and nomination (completed).**

- The smoke checks that the empty set reproduces additivity at both sites (≤ 2.1e−6) and that all channels reproduce the exact replays (0.0).
- It checks that unselected channels are unchanged and selected channels exact (both 0.0), and that the gate-only continuation equals the full detector (0.0).
- Predictions are byte-identical with the joint targets hidden. Resume skips completed images, and the full 24/48 px path runs.
- The discovery nomination matched the saved isolated gates and `tap:stem_bn` predictions exactly. It matched the joint gates within 5.9e−6.

```fish
.venv/bin/python research/phase_early_channels.py smoke --tag smoke_v1
.venv/bin/python research/phase_early_channels.py nominate --tag v1
```

**Validation commands.** The freeze and both measurements are complete for `v1`. The 24/48 px score carries the frozen verdict. The descriptive 32/16 px replay is also scored for `v1`.

```fish
.venv/bin/python research/phase_early_channels.py freeze --nomination research/audit/phase_runs/phase_early_channels__nominate__v1 --rule research/phase_protocols/phase_early_channels_rule.toml --tag v1
systemd-inhibit --what=sleep:idle --why="early channels prior replay" .venv/bin/python research/phase_early_channels.py measure --frozen research/audit/phase_runs/phase_early_channels__frozen__v1.json --stimulus prior --tag v1
.venv/bin/python research/phase_early_channels.py score --run research/audit/phase_runs/phase_early_channels__validation__prior_v1 --label v1
systemd-inhibit --what=sleep:idle --why="early channels 24/48 measurement" .venv/bin/python research/phase_early_channels.py measure --frozen research/audit/phase_runs/phase_early_channels__frozen__v1.json --stimulus new --tag v1
.venv/bin/python research/phase_early_channels.py score --run research/audit/phase_runs/phase_early_channels__validation__new_v1 --label v1
```

Outputs:

- `phase_early_channels__nominate__v1/`: `nomination.json`, `discovery_score.json`, `report.md`, per-arm `rows.json.gz`, and `pass1/`/`pass2/` shards with predictions, targets and correction magnitudes
- `phase_early_channels__frozen__v1.json`: the frozen file
- `phase_early_channels__validation__{prior,new}_v1/`: `shards/`, sealed `predictions/` (new pair only), and `score__v1.json`, `report__v1.md` and `rows__v1.json.gz` after scoring

All paths are under `research/audit/phase_runs/`.

### Greedy circuit search against the frozen channel sets

`research/phase_circuit_search.py` adapts [ACDC](https://arxiv.org/abs/2304.14997)
to pruning channel corrections. It starts at full restoration at each of the two
early sites. Each round tries removing every remaining channel and keeps the set
with the lowest discovery image-weighted phase MSE. Ties prefer the
lexicographically first set. Stem Hardswish and block 1 depthwise ReLU are
searched separately. A channel correction is the unit of intervention.

The comparison uses sizes 1, 2, 4 and 8 and includes solo-gain ranks,
correction-magnitude ranks, matched random draws and empty/full restoration.
Discovery uses the registered discovery images and 32/16 px pair. Evaluation
reuses saved joint targets and baseline predictions from the original
measurements and replays only new sets plus a full-stem invariant check. The
24/48 px stimuli have been started under the original protocol, so this is a
retrospective method comparison on those measurements. It leaves the original
frozen analysis and reserved fitted-edit split intact.

Run from the repository root. Discovery is resumable by image and pruning round
under the same tag. The GPU discovery run evaluates 15 pruning rounds and logs
seconds per image. The search runner defaults to 10 downstream arms and 8 isolated
images per batch to reduce GPU memory use. Run it after the original 24/48 px
measurement finishes on a shared GPU. If either batch size changes, use a fresh
tag for discovery to keep the batch settings consistent with the checkpoint.

```fish
.venv/bin/python research/phase_circuit_search.py discover --tag acdc_v2
and .venv/bin/python research/phase_circuit_search.py evaluate --tag acdc_v2 --source research/audit/phase_runs/phase_early_channels__validation__prior_v1 --source research/audit/phase_runs/phase_early_channels__validation__new_v1
```

The output under `research/audit/phase_runs/phase_circuit_search__acdc_v2/`
includes the discovery selection and candidate losses, resumable evaluation
shards and a Markdown report plus JSON metrics per stimulus pair. Positive
paired MSE reduction in the JSON favors pruning.

### Spatial-frequency boundary transfer

`research/phase_frequency_boundary.py` uses the registered phase grid and
aperture, with 48 px and 24 px horizontal gratings assigned to the left and
right sides of an 8 px cosine crossfade. Both mixed orders and both
same-frequency controls share the left and right carrier phases. The
compact prediction uses the fixed stem four and block 1 pair from the
combined replay. Predictions are sealed before the corresponding joint
images are rendered. Full stem restoration must reproduce those joint gates
within the original tolerance.

The primary readout is the matched coarse-left minus fine-left gate
contrast. The score compares compact prediction MSE against predicting
zero and reports paired image-bootstrap intervals. Order energy and the
signed mixed-minus-same-frequency contrast are descriptive. This uses new
spatial layouts on the reused boundary-validation images.

```fish
.venv/bin/python research/phase_frequency_boundary.py --smoke --device cpu --tag smoke_cpu_v1
.venv/bin/python research/phase_frequency_boundary.py --tag v1
```

The CUDA measurement resumes by image with the same tag. Its score is
`research/audit/phase_runs/phase_frequency_boundary__v1/score.json`.
