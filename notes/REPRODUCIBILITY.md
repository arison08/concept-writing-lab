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

### Fresh-image transfer of the six-channel replay and block 1 switching

`research/phase_fresh_transfer.py` asks whether stem [1, 3, 14, 15] plus block 1 [3, 15] recover most of the 24/48 px phase-MSE gain on unused val2017 images, and whether block 1 switching positions still carry most of the pair's gain. It imports the stimulus, replay, mask and scoring code of `phase_early_channels.py`, `phase_combined_replay.py` and `phase_switch_replay.py` unchanged. It also imports the exposure scanner of `input72_newimage_test.py`. The decision rule is [phase_fresh_transfer_rule.toml](../research/phase_protocols/phase_fresh_transfer_rule.toml), written before any fresh prediction.

- **Images:** `audit` takes the first 46 IDs of `[500:1500]` in the project's shuffle order that pass the checks below. That slice is the original held-out detector test, with AP-only exposure.
  - It rejects the 100 `input72_newimage` and 100 `pixel_width_group` IDs, both far-background halves, and every phase-run manifest ID.
  - It also rejects any ID found in a scanned text, gzip, top-level or `.npz` ID array record.
  - `[4000:5000]` stays sealed. `[1500:2500]` and `[2900:3000]` lie outside the candidate positions.
  - The [audit](../research/audit/phase_runs/phase_fresh_transfer__audit__v1.md) chose positions 706–755. It rejected 200 earlier new-image draws and 10 IDs with other record hits. Box-edit and small-object held-out scoring on this slice is still pending; this test fits and chooses nothing on these images.
- **Design:** the stimulus, phase grid, cells and contrasts are copied from the `phase_early_channels__validation__new_v1` manifest. The mask rule is unchanged from `phase_switch_replay.py`.
  - Each cell's predictions are sealed before its joint arms are rendered.
  - Conditions: both sites additive, partial stem only, switching-only pair, non-switching-only pair, full pair, native block 1 and full stem. The pair with the other 14 channels at switching or non-switching positions is descriptive.
- **Rule:** 97.5% paired image bootstraps. The verdict is "transfers" only if all three hold:
  - H1: the compact fraction of the full-stem gain has a lower bound ≥ 0.80;
  - H2: the switching-only fraction of the pair gain has a lower bound ≥ 0.75;
  - H3: MSE(non-switching) − MSE(switching) has a lower bound > 0.
  - Validity requires full stem within 1e−4 of the joint gate on every arm. All-true and all-false masks must match the independent `partial_gate` path, and decomposed native block 1 must match the module path.
- **Smoke:** `smoke_v1`, on far-background discovery image 2431 (4 cells, 200 arms), passed.
  - Full stem matched the joint gate within 4.5e−6, and every mask and decomposition check was 0.
  - The target and the both-additive and native predictions were bit-identical to the earlier `phase_early_channels` smoke on that image.
  - Resume skipped the completed image. It ran in about 1.4 s per cell on the RTX 3050.
- **Freeze:** pins the image list, the audit, the smoke, model checkpoint and code hashes, the design and the rule text. It rescans all records for the chosen IDs and refuses on any new hit. `measure` and `score` refuse if any of these changed. Editing the runner requires a new smoke before freezing.

```fish
.venv/bin/python research/phase_fresh_transfer.py smoke --tag smoke_v1
.venv/bin/python research/phase_fresh_transfer.py audit --tag v1
.venv/bin/python research/phase_fresh_transfer.py freeze --audit research/audit/phase_runs/phase_fresh_transfer__audit__v1.json --smoke research/audit/phase_runs/phase_fresh_transfer__smoke_v1 --tag v1
systemd-inhibit --what=sleep:idle --why="fresh-image phase transfer" .venv/bin/python research/phase_fresh_transfer.py measure --frozen research/audit/phase_runs/phase_fresh_transfer__frozen__v1.json
.venv/bin/python research/phase_fresh_transfer.py score --frozen research/audit/phase_runs/phase_fresh_transfer__frozen__v1.json
```

The smoke and audit for `v1` are complete. Rerunning `measure` resumes by image. Outputs are under `research/audit/phase_runs/`: `phase_fresh_transfer__frozen__v1.json`, then `phase_fresh_transfer__measure__v1/` with `shards/`, sealed `predictions/`, `score.json`, `report.md` and `phase_profile.csv`.

### MOT17 phase-transfer replay

The MOT17 runner reads JPEGs directly from `~/data/mot17/MOT17.zip`. It
uses one copy of each sequence (FRCNN archive paths). The sequence
previously used for tracking is the smoke sequence. The frozen cohort samples four
frames at fixed eighths of each of the other 13 sequences. The exposure scan
covers named sequence references in the repository's tracking, research and
notes directories. Frame order and archive member checksums are recorded.
The existing overlapping 24/48 px stimulus and transfer bars are reused.
Phase MSE is computed within frame and averaged within sequence. Inference
resamples whole sequences and reports per-sequence MSE.

```fish
.venv/bin/python research/phase_mot_transfer.py smoke --device cpu --tag mot_smoke_v1
.venv/bin/python research/phase_mot_transfer.py freeze --tag mot_v1
systemd-inhibit --what=sleep:idle --why="MOT17 phase transfer" .venv/bin/python research/phase_mot_transfer.py measure --tag mot_v1
.venv/bin/python research/phase_mot_transfer.py score --tag mot_v1
```

The measurement resumes by frame under the same tag. The result is
`research/audit/phase_runs/phase_mot_transfer__mot_v1/score.json`.

## Frozen FCOS augmentation pilot

`research/fcos_aug_pilot.py` asks whether one mild full-image brightness, contrast or scale change lifts low-confidence person detections of pretrained Torchvision FCOS (`FCOS_ResNet50_FPN_Weights.COCO_V1`) over the operating threshold. Outputs go under `research/audit/fcos_aug/`.

- **Arms:** baseline plus one change at a time on the whole image. Brightness and contrast use torchvision's `adjust_brightness` and `adjust_contrast` on the [0, 1] image. Scale multiplies the model transform's 800/1333 px resize target. The model's own postprocess maps boxes back to original coordinates. No ground-truth crops. The default discovery grid is 0.8, 0.9, 1.1 and 1.2 for each kind.
- **Cohort and matching:** a non-crowd person annotation whose original-image detection matches it one-to-one (greedy by score, IoU ≥ 0.5) with a score in [band_lo, threshold). Every arm uses the same diagnostic floor (`score_thresh`, default 0.05) and the same matcher over the full image. Each arm follows the cohort by annotation ID. Unmatched detections covering a crowd region are ignored, as in COCO.
- **Saved per arm:** person detections, match score and IoU for each annotation, clip fraction, and the best pre-filter person candidate at IoU ≥ 0.5. Pre-filter means every location, before the floor, top-k and NMS. Baseline misses are labelled `no_localized_candidate`, `candidate_removed_in_postprocess` or `claimed_by_other_annotation` for the later miss audit.
- **Readouts:** recovered fraction of the entire baseline cohort (primary), lost-match rate, score change for retained matches, change in false positives per image, lost and gained operating-threshold matches per image, and net operating true positives per image. Intervals are paired image bootstraps. Net true positives is the guard against regression to the mean: noise moves scores both ways.
- **Checks before each run:** the explicit forward reproduces `model()`, and baseline repeats exactly. Identity arms (brightness 1.0, contrast 1.0, scale 1.0) reproduce baseline boxes and scores. For scale, the input size, ground-truth round trip and detection round trip agree within 1e−3 px. Every postprocessed detection is a pre-filter candidate. A synthetic two-nearby-people matching case and a real overlapping-people image give order-independent annotation assignments.
- **Images:** smoke and discovery use eligible `[0:500]` tuning images (a non-crowd person and a local file; `--ids` is checked against the slice). `register` takes the first `--n` (default 300) eligible IDs of `[500:1500]` in shuffle order. It applies the phase-fresh-transfer exposure scan and explicit exclusions, and reads annotations only. A trial run reached position 1338 and rejected 148 IDs. Coincidental integer hits inside this study's own tuning shards and lock files are dropped only after a structural check. `[4000:5000]` and the other reserves are not read.
- **Lock and evaluate:** `lock` records, from a complete discovery run, the arm, band, threshold, primary endpoint, minimum recovery, false-positive and lost-match budgets, minimum cohort, bootstrap settings and the hashes of the script, weights, discovery manifest and discovery shards. `evaluate` refuses if any of these changed, if the registration overlaps discovery, or if a rescan finds new record hits for the registered IDs. It then measures baseline and the locked arm, resumes by image, and scores once.

Verified on a trial run. The CPU smoke takes about 6 s per image. Discovery on the RTX 3050 takes about 1.5 s per image for 13 arms, roughly 7 minutes for the 277 eligible tuning images. Registration takes about 2.5 minutes.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/fcos_aug_pilot.py smoke --device cpu --tag smoke_v1
.venv/bin/python research/fcos_aug_pilot.py register --tag v1
.venv/bin/python research/fcos_aug_pilot.py discover --tag v1
```

`summarize --run research/audit/fcos_aug/discovery__v1 --band-lo B --threshold T` re-scores discovery at another band or threshold. After choosing from discovery, run `lock --tag v1 --discovery research/audit/fcos_aug/discovery__v1` with `--arm`, `--band-lo`, `--threshold`, `--min-recovery`, `--fp-budget`, `--lost-budget` and `--note`. Then run `evaluate --tag v1 --lock research/audit/fcos_aug/lock__v1.json --registration research/audit/fcos_aug/registration__v1.json`. Any edit to the script after the lock blocks evaluation.

### Detector follow-ups after FCOS confirmation

**FCOS scale tuning.** Compare nearby resize settings on the original tuning slice. The 300 confirmation images served the locked 1.2× test. Use separate registered images for confirming any newly selected setting.

```fish
.venv/bin/python research/fcos_aug_pilot.py discover --tag resize_grid_v1 --device cuda --arms scale:1.1 scale:1.15 scale:1.2 scale:1.25 scale:1.3
```

**SSDLite comparison.** The runner uses the same 277 tuning images and person-matching and scoring rules as FCOS discovery. Each model defines its cohort from its own baseline scores. SSDLite runs its original fixed 320 px transform and a fixed 384 px transform, with each feature grid generating its own default boxes. This compares each detector's response to its own 20% resize change. COCO reserves remain available for their registered uses. Output includes per-image rows, cohort rows, miss rows and a summary under `research/audit/ssdlite_aug/`.

```fish
.venv/bin/python research/ssdlite_aug_comparison.py --tag smoke_v1 --device cpu --limit 8
.venv/bin/python research/ssdlite_aug_comparison.py --tag tuning_v1 --device cuda
```

**FCOS weight tuning.** For the training comparison, start both arms from the same pretrained checkpoint. Use the same train2017 examples, optimization settings, update count and paired seeds. Keep inference at the baseline resize on original evaluation images. Compare net correct detections, false positives and losses at the same operating threshold. Choose training settings on development data before registering a separate evaluation cohort.

### Detector tests after the resize grid

These runners were built and smoke-tested on 2026-12-02. Their real runs are pending. `research/fcos_aug_pilot.py` is unchanged (SHA-256 `46a181e7…`, as pinned in `lock__v1.json`). The new runners import its matcher, crowd rule, scoring and miss census.

**FCOS 1.20× resize versus a matched-false-positive threshold** (`research/fcos_threshold_match.py`, outputs `research/audit/fcos_threshold_match/`). Records-only: it reads the saved baseline and `scale:1.2` predictions in `fcos_aug/discovery__resize_grid_v1` (tuning) and `fcos_aug/evaluation__v1` (evaluation).

- **Validation before any sweep:** the pilot's matcher and crowd rule are re-run on the saved detections. They must reproduce the saved per-detection status, the annotation assignments and the reported 0.50 TP and FP counts. Thresholding the saved matches must equal re-matching only the kept detections at 0.05–0.95 in steps of 0.05. The tuning check passes exactly: baseline 831 TP and 142 FP, 1.2× 854 TP and 184 FP. The resize-grid baseline is identical to the `discovery__v1` baseline on all 277 images.
- **Supported thresholds:** saved detections exist only above the 0.05 floor, and the sweep stops at 0.50. Every saved image hit the 100-detection cap. Thresholds therefore apply to the saved capped output, the postprocessing of the confirmed test. A rerun with that `score_thresh` is provably identical only for images with a saved person detection at or below the threshold. The selection and score files list the images where this cannot be shown. Per-level top-k boundaries are not recorded.
- **Selection (`select`, tuning only):** the candidates are every distinct saved baseline person score in (0.05, 0.50], plus 0.50. Each candidate keeps detections with score ≥ candidate. The rule picks the most true positives with false positives ≤ the 1.2× false positives at 0.50. Ties go to fewer false positives, then the higher threshold. The frozen value is the midpoint between the chosen candidate and the next lower saved score. `select` never opens the evaluation records. It saves the sweep, the threshold, the realized false-positive gap, the source hashes and the synthetic threshold-tie and crowd-ignored checks.
- **Evaluation (`evaluate`, descriptive):** refuses if the script, matcher, sweep or tuning records changed after selection. On the 300 previously scored images it applies 1.2× at 0.50 and the frozen threshold at the original resize. It reports paired 95% image-bootstrap intervals for ΔTP/image and ΔFP/image, the realized FP gap, who is found by each operating point, and gains on the original [0.30, 0.50) cohort. It saves `per_image.csv`, `score.json` and `report.md`.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/fcos_threshold_match.py check
.venv/bin/python research/fcos_threshold_match.py select --tag v1
.venv/bin/python research/fcos_threshold_match.py evaluate --tag v1 --select research/audit/fcos_threshold_match/select__v1.json
```

**SSDLite 320 vs 384 px confirmation** (`research/ssdlite_aug_comparison.py`, outputs `research/audit/ssdlite_aug/`). The file that produced `tuning_v1` (SHA-256 `ba15fe62…`) is kept at `research/audit/ssdlite_aug/source_snapshots/ssdlite_aug_comparison__ba15fe62.py`. The `tuning` stage keeps its measurement code and adds `per_image.csv`. The original `--tag X` invocation still means `tuning`.

- **`smoke`:** CPU, two tuning images. It checks the forward against `model()` at both sizes, repeat exactness and the pilot's matching case. It saves shards, per-image, cohort and miss records, and exercises the evaluation scorer with a throwaway lock.
- **`lock`:** from a complete tuning run. It fixes the [0.30, 0.50) cohort, the 0.50 threshold and the 0.05 floor, plus explicit `--min-recovery`, `--fp-budget` (added FP per image) and `--lost-budget` (lost 320 px confident matches per image) bounds and a minimum cohort. It records the script, matcher, weights and tuning-record hashes.
- **`register`:** audits every documented slice and runs the shared exposure scan over the used slices. Tuning, the pending SSDLite held-out slice `[500:1500]`, the audit reserve `[1500:2500]` and the sealed `[4000:5000]` are not eligible. A trial audit found that all used slices `[2500:4000]` have prior SSDLite exposure: 866 of 868 person images have record hits, 50 are far-background exclusions, and two are clean. It therefore writes `registration_audit__TAG.json/.md` with the conflict and leaves evaluation pending. Registering from a used slice needs `--slice A B --accept-prior-use "reason"`. The per-image record hits are then kept as declared exposure, and `evaluate` refuses only on hits that appear later.
- **`evaluate`:** refuses on changed hashes, overlap with tuning or new record hits. It measures 320 and 384 px, scores once against the lock, and saves `score.json`, `report.md`, `per_image.csv`, `cohort_rows.csv` and `miss_rows.csv`.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/ssdlite_aug_comparison.py smoke --tag smoke_v1 --device cpu
.venv/bin/python research/ssdlite_aug_comparison.py register --tag v1
```

After choosing the bounds, run `lock --tag v1 --tuning research/audit/ssdlite_aug/tuning_v1` with `--min-recovery`, `--fp-budget`, `--lost-budget` and `--note`. Run `evaluate --tag v1 --lock research/audit/ssdlite_aug/lock__v1.json --registration research/audit/ssdlite_aug/registration__v1.json` only after a registration exists.

**FCOS training augmentation** (`research/fcos_train_aug.py`, outputs `research/audit/fcos_train_aug/`). Both arms start from the same pretrained weights. They share the same train2017-subset examples in the same order, SGD (momentum 0.9), trainable layers (FPN and head by default; body frozen), update count, warmup and seed. `default` trains at 800/1333 px. `scale_aug` multiplies the resize target per update by a factor from a seeded schedule over `--scales` (default 0.8, 0.9, 1.0, 1.1, 1.2). The manifest saves the full example order, both schedules and the initial-weight digest.

- Training reads only `~/data/coco/train_subset`, and the runner checks that no training ID is a val2017 ID.
- Each arm saves its trainable parameters as `arms/ARM/checkpoint.pt` (git-ignored; the SHA-256 is in `train_summary.json`) and a per-update loss log. A reload check must reproduce the in-memory detections exactly.
- `evaluate` runs the pretrained model and both checkpoints on original tuning images at the default inference resize. It reports scale_aug vs default, default vs pretrained and scale_aug vs pretrained with the pilot's cohort, scoring and miss census. Treat it as development data. A held-out comparison needs a separately registered cohort.
- The CPU smoke passed: both arms trained two updates, reloaded exactly, differed after a non-default scale and were evaluated on two tuning images. A GPU probe with batch 2 at 1.2× peaked at 2.1 GB and took about 0.7 s per micro-batch. The default 2,000 updates × 2 micro-batches should take about 45 minutes per arm.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/fcos_train_aug.py smoke --tag smoke_v1 --device cpu --scales 0.8 1.2
```

Keep the real run pending until the threshold comparison is read. Then:

```fish
systemd-inhibit --what=sleep:idle --why="FCOS training augmentation" .venv/bin/python research/fcos_train_aug.py train --tag v1 --device cuda
.venv/bin/python research/fcos_train_aug.py evaluate --run research/audit/fcos_train_aug/train__v1 --tag dev_v1 --device cuda
```

### FCOS resize mechanism tests

`research/fcos_mechanism.py` (outputs `research/audit/fcos_mechanism/`) asks why the confirmed 1.20× resize recovers low-confidence people that the tuning-selected original-size threshold (0.482947, `fcos_threshold_match/select__v1.json`) does not. It imports the pilot's model loading, matcher, crowd rule, cohort tallies and miss census, and the threshold study's status counting. Neither locked runner is modified. Built and smoke-tested on 2026-12-02.

- **Replay engine.** `replay()` re-executes Torchvision 0.20.1 `FCOS.postprocess_detections` op for op on the raw head outputs. The steps are: score √(σ(class logit)·σ(centerness logit)), strict 0.05 floor, per-level top-1000 over location × class, decode and clip, class-wise `batched_nms` at 0.6, the first 100, then resize. Without overrides it must equal the native postprocess bit for bit (`torch.equal` on boxes, scores, labels and order; the trace aborts otherwise) and `model()` within 1e-5. Each recorded candidate gets its stage: `below_floor`, `topk_removed` (with level rank), `nms_suppressed`, `cap_removed` or `final`. Per run it also saves per-level top-k boundaries with tie counts and the cap boundary.
- **Suppressors.** A suppressor is the first NMS-kept same-class candidate, in kept order, with score ≥ the target's and IoU > 0.6. It is marked unreliable on a score tie or when any kept IoU lies within 1e-3 of 0.6. CUDA `batched_nms` uses the coordinate-offset path and CPU uses the per-class path, so near-threshold IoUs can differ in float32.
- **Objects.** The cohort is non-crowd people whose original greedy match (IoU ≥ 0.5) scores in [0.30, 0.50). Baseline misses form a separate diagnostic group with the pilot's census kind. Outcomes are resize only, threshold only, both or neither. Each object stores its original and 1.20× match, roles (winner, anchor, best-score and max-IoU candidates, top five IoU ≥ 0.5 candidates) and candidate records. A candidate record holds the ID `run/L{level}/loc{index}`, grid cell, center in original coordinates, person and centerness logits, score, box, IoU with the person, stage, suppressor and assigned annotation.
- **Correspondence (primary, prespecified).** The anchor is the resized winner: the matched 1.20× detection; else the best IoU ≥ 0.5 candidate; else the original anchor, with roles reversed. The counterpart is the nearest same-level cell center in original coordinates. A 1.20× resize puts every third row and column exactly between two original cells, so cells within 0.10 cell of the nearest count as center-tied. A tie goes to the original winner when it is among the tied cells (the only annotation influence beyond the anchor), otherwise to the higher box IoU. Statuses: `ambiguous` if box IoUs are within 0.01; `no_comparable_location` if the center is more than 0.75 cell away; `no_comparable_box` if the pair's box IoU is < 0.30 (a newly viable candidate). Defensible pairs are classed as same location, same-level shift (with cell distance), cross-level, or no original or resized candidate. **Sensitivity:** the highest box IoU among the 3 × 3 same-level cells, with no annotation input.
- **Swaps.** Both directions: resized values into the original run (forward, rescue) and original values back into the 1.20× run (reverse, undo). The candidate set is no-op, `cls`, `ctr`, `box`, all pairs and the triple, and `full` (all 91 logits, centerness and box). Region variants change every above-floor person candidate whose box overlaps the aligned box at IoU ≥ 0.5, each from its own counterpart. They exist because reverting one resized candidate is often masked by a neighbour that also clears 0.50. Two labelled oracles remove the aligned candidate's NMS suppressor. The person logit touches one candidate. Centerness and box are per-location, so they also move the location's other-class candidates; each swap records how many above-floor ones it touched. Boxes move through original coordinates; the round trip is about 6e-5 px against a 1e-3 tolerance. Every swap reruns the full postprocess and matcher.
- **Decision rule.** Stored in the script, score and lock. A factor is decisive when forward rescues and reverse undoes, at the candidate or region level. Unresolved correspondences go to joint/unresolved. `no_comparable_box` and recovered people with no original candidate go to geometry/new candidate. Location or level changes go to survival change, annotated with the decisive factor. At the same location, one decisive factor names the mechanism; otherwise the case falls to joint, context (survival change) or redundant resized candidates.
- **Saved-run check.** Every image is compared with `fcos_aug/discovery__resize_grid_v1` (tuning) or `fcos_aug/evaluation__v1` (evaluation): detections, 0.50 TP/FP, assignments, and an order-free pairing. On CPU the TP/FP and assignments match; near-tied low scores reorder, and about one detection per image can cross the 100 cap.
- **Smoke** (`smoke__smoke_v2`, CPU, 3 tuning images, script `a7ce2bf9…`). The synthetic suite passes: score-factor swaps and class scope, box transfer including clipping and a 4,000-box stress test, correspondence (exact, equidistant, tie toward the winner, tie by box, cross-level, no comparable box, box rule), the two-nearby-people suppression and rematch case, top-k and cap stages, the decision-rule branches and the pilot matching check. The real smoke gives replay = native in 6/6 runs, exact no-op replays in 32/32, unchanged boxes for 192/192 score-only swaps, all suppressors found and saved TP/FP reproduced. About 12 s per image on CPU.
- **Provisional `trace__v1`.** It ran on CUDA at 15:12 from a mid-development version whose source (`b9a51b23…`) no longer exists; it was scored later with different code. Its checks passed on all 277 images: replay = native in 554/554 runs, saved detections identical in 554/554, TP/FP 831/142 and 854/184 as saved, no-op exact in 824/824. It took about 6.5 minutes and 1.9 MB of shards. Use it to check scale, not for interpretation; rerun under `v2`.
- **Lock and evaluate.** `lock` needs a complete, scored tuning trace with all checks passing and unchanged code. It freezes the hypotheses, rule, correspondence, interventions, denominators, metrics, bootstrap settings and hashes. `evaluate` refuses changed code, selection, registration or tuning records, any overlap with tuning, or IDs outside `[500:1500]`. It then traces the 300 IDs in `fcos_aug/registration__v1.json` and labels the score a retrospective follow-up. `--dry-run` validates and stops before any evaluation image is opened. `trace` accepts only the registered 277 tuning IDs.

```fish
cd ~/Repos/wsp-replication
.venv/bin/python research/fcos_mechanism.py test
.venv/bin/python research/fcos_mechanism.py smoke --tag smoke_v3 --device cpu
.venv/bin/python research/fcos_mechanism.py trace --tag v2 --device cuda
.venv/bin/python research/fcos_mechanism.py score --run research/audit/fcos_mechanism/trace__v2
```

Optional retrospective follow-up, after reading the tuning report:

```fish
.venv/bin/python research/fcos_mechanism.py lock --tag v1 --run research/audit/fcos_mechanism/trace__v2 --note "frozen after tuning trace v2"
.venv/bin/python research/fcos_mechanism.py evaluate --tag v1 --lock research/audit/fcos_mechanism/lock__v1.json --device cuda --dry-run
.venv/bin/python research/fcos_mechanism.py evaluate --tag v1 --lock research/audit/fcos_mechanism/lock__v1.json --device cuda
```

### SSDLite missed-detection stage replay

`research/ssdlite_miss_trace.py` replays the 320 px baseline on images with a saved unmatched person. It checks the reconstructed postprocessing against the native output and the baseline assignments against the saved run. It reports the furthest stage achieved by any candidate box with IoU ≥ 0.50 for that person. Resize recovery comes from the saved 384 px output by annotation ID. This is a descriptive audit of existing runs.

```fish
.venv/bin/python research/ssdlite_miss_trace.py --run research/audit/ssdlite_aug/tuning_v1 --tag tuning_v1 --device cuda
```

### FCOS classification-only FPN feature-direction pilot

`research/fcos_fpn_direction.py` reuses the checked CUDA mechanism trace and restricts measurement to its 277 tuning images. A hash-ordered split with seed 17 assigns 184 images to fit and 93 to test. Fit averages the enlarged-minus-original feature differences within each resize-only case, then within each fit image, then across fit images. The normalized mean is one 256-channel direction shared across pyramid levels. The score file retains an image-paired comparison to the mean of four orthogonal random directions with the same per-cell edit magnitudes.

Each intervention covers the union of radius-five neighborhoods around overlapping person candidates. Donor feature cells are bilinearly sampled in original-image coordinates within the same pyramid level. Cells outside common image support are excluded. The classification tower recomputes the entire pyramid level with native GroupNorm. Replay inserts only the selected person logits, with recipient centerness, box geometry and other class logits fixed. The full donor feature patch, direct donor-logit swap and no-op are controls. The direction and norm-matched controls use the donor projection magnitude. The fixed-dose arm uses a fit-derived magnitude but still uses the diagnostic region and its common support. These are mediation tests. An exploratory v2 follow-up on the same split also tests the residual after subtracting the shared component, a four-direction basis fitted to the same fit-image vectors, and a seeded spatial shuffle that preserves the collection of feature changes within each patch. The same test can be rerun with the alternate alignment, and the score also reports the subset on which the two nominated candidate pairs agree.

```fish
.venv/bin/python research/fcos_fpn_direction.py fit --tag v2 --device cuda
.venv/bin/python research/fcos_fpn_direction.py evaluate --tag primary_v2 --fit research/audit/fcos_fpn_direction/fit__v2.json --device cuda
.venv/bin/python research/fcos_fpn_direction.py evaluate --tag sensitivity_v2 --fit research/audit/fcos_fpn_direction/fit__v2.json --rule sensitivity --device cuda
```

### FCOS GroupNorm controls for feature transfer

`research/fcos_fpn_groupnorm.py` uses the same 93-image development test split as the FPN direction pilot. It replays full and spatially shuffled donor patches with native normalization, with all four recipient GroupNorm layers held to their original statistics, and on clean recipient features with the patch-derived statistics. The fixed-statistics calculation is anchored to the exact native GroupNorm output. Its affine slope is the native reciprocal standard deviation times the learned scale. This avoids numerical error from re-evaluating the clean normalization formula across the four-layer tower.

The runner checks native-logit equality, clean fixed-statistics equality, and locality. With fixed moments, logits more than five cells from every patched cell must remain unchanged. With the same patch-derived moments, clean and patched features must also agree outside that radius. It reports per-case remote person-logit RMS and raw score crossings at 0.50. Counts are candidate-location exposures across cases and can count the same location more than once. Only selected person logits enter detection replay. Recipient centerness and geometry remain fixed. Intervals resample images and are descriptive on the reused development split.

```fish
.venv/bin/python research/fcos_fpn_groupnorm.py --tag smoke_v3 --device cuda --limit 5
.venv/bin/python research/fcos_fpn_groupnorm.py --tag primary_v1 --device cuda
.venv/bin/python research/fcos_fpn_groupnorm.py --tag sensitivity_v1 --device cuda --rule sensitivity
```

### FCOS person classification row edit

`research/fcos_person_row_edit.py` fits a gradient-free edit of the 2,304 values in the final 3×3 person-classification filter. It uses logit deltas from full FPN patches with recipient GroupNorm statistics fixed. The fitted row acts on original-size classification-tower receptive fields. Image-weighted preservation rows come from high-score competing locations, and a dual ridge solve sets the edit.

The original 277 tuning images are split into 122 fit, 62 calibration and 93 development test images. All locations and pyramid levels receive the same filter at inference, with other class logits, geometry and centerness held exact. The smoke compares the cached-tower replay to a temporary actual weight edit and verifies identical logits and native detections. The saved base checkpoint is untouched.

Calibration selects among doses 0.25, 0.5, 1 and 2, with at most 0.10 additional false positives per image and a required net true-positive gain over baseline. Comparator selection uses the edit's calibration false-positive count and includes a threshold grid, a norm-matched random row, an affine transformation of the existing row and a teacher-label shuffle. The untouched model is used if no eligible dose gains true positives. A fixed unit-dose diagnostic is saved in either case. Tests report realized false-positive counts and image-paired intervals. This is an image-disjoint development comparison on previously studied images.

```fish
.venv/bin/python research/fcos_person_row_edit.py --tag smoke_v2 --smoke --device cuda
.venv/bin/python research/fcos_person_row_edit.py --tag v1 --device cuda
```

The separate teacher-fidelity diagnostic uses enlarged inputs only to measure the patch target on development test images. The saved row is evaluated on original-size receptive fields. It reports an image-weighted squared error against a zero-change predictor.

```fish
.venv/bin/python research/fcos_person_row_edit_diagnostics.py --run research/audit/fcos_person_row_edit/v1 --device cuda
```

### FCOS classification tower replay

`research/fcos_tower_replay.py` reuses the same 93 development images as the feature and GroupNorm pilots. The teacher is the full aligned FPN patch with every recipient GroupNorm moment frozen. At the tower input and after each of four Conv–GroupNorm–ReLU blocks, it replaces either the union of selected candidate cells or the union of their 3×3 neighborhoods with teacher activations. The companion removal restores the clean values in those cells while leaving the rest of the teacher state in place. Threshold outcomes are always compared against the unpatched recipient. The logit R² uses the full teacher against predicting zero change as the baseline, with image-bootstrap intervals and equal weighting per case in the error sum.

The full convolutional support expands by one cell per block. Replaying that full support is an accounting check and must exactly reproduce the teacher within tolerance. The compact masks have the same definitions at every block. The final filter is also decomposed into its center tap and eight neighboring taps using float64 arithmetic on the measured activation differences. The report records the maximum discrepancy between this decomposition and the native final convolution. Only selected person logits enter postprocessing, with recipient geometry and centerness fixed. These are development interventions using annotated cases.

```fish
.venv/bin/python research/fcos_tower_replay.py --tag smoke_v2 --device cuda --limit 5
.venv/bin/python research/fcos_tower_replay.py --tag primary_v1 --device cuda
.venv/bin/python research/fcos_tower_replay.py --tag sensitivity_v1 --device cuda --rule sensitivity
```

### FCOS pyramid source replay

`research/fcos_fpn_sources.py` reuses the 93-image classification development split. It captures C3–C5 before FPN fusion, reproduces the native P3–P7 maps bit for bit, and splits P3–P5 into their source contributions. P3 contains its direct C3 lateral projection plus C4 and C5 transported by nearest-neighbor upsampling. P4 has direct C4 and transported C5. P5 uses direct C5. The smoothing convolutions are affine, so native readouts with sources successively added provide a telescoping split. The code checks the component sum before and after bilinear alignment in original-image coordinates. P6 and P7 use P5 as input and are kept as a separate coarse path because P7 includes an additional ReLU.

The replay transfers one feature-change component at a time over the same spatial support as the full FPN patch. Only selected person logits enter postprocessing, with recipient GroupNorm statistics, centerness and geometry fixed. A direct C3 arm is confined to P3; the C4/C5 union includes their contributions wherever present in P3–P5. Candidate-level coverage is reported. Intervals are paired image bootstraps on the development split. These are component-transfer results under measured alignment, rather than interventions on the original image or estimates of production gain.

```fish
.venv/bin/python research/fcos_fpn_sources.py --tag smoke_v1 --device cuda --limit 5
.venv/bin/python research/fcos_fpn_sources.py --tag primary_v1 --device cuda
.venv/bin/python research/fcos_fpn_sources.py --tag sensitivity_v1 --device cuda --rule sensitivity
```

### FCOS C5 content and top-down routing crossover

`research/fcos_c5_routing.py` crosses the projected C5 field and the native routing grids at the two resize settings. P3 and P4 are the only recipients. The clean arm uses native C5 and native sequential nearest upsampling. The values arm samples donor C5 at recipient coarse-grid positions and keeps recipient routing. The routing arm samples recipient C5 at donor coarse-grid positions and uses the donor router, then maps the routed map back into original-image coordinates. The joint arm uses donor C5 and donor routing. The round-trip arm resamples recipient C5 through the donor grid and back with native recipient routing as a resampling control. The P3/P4 lateral terms and C4 contribution are held fixed.

The replay uses patch cells supported in all arms, including each smoothing stencil. It applies the recipient's 3×3 FPN smoothing filter to the presmoothing change, then compares the joint condition with the original output-level C5 patch on the same support. Bilinear sampling is primary. The nearest sensitivity uses index selections on the cross-grid transfers and retains the bilinear output reference. The synthetic checks cover same-grid identity, cross-grid constant fields and sequential index replication. Both recipient directions retain original GroupNorm statistics, geometry and centerness. The reports show patch support, a paired fit contrast and the factorial interaction. The host images are the same 93-image development split as earlier replays.

```fish
.venv/bin/python research/fcos_c5_routing.py --tag smoke_v1 --device cuda --limit 5
.venv/bin/python research/fcos_c5_routing.py --tag primary_v1 --device cuda
.venv/bin/python research/fcos_c5_routing.py --tag sensitivity_v1 --device cuda --rule sensitivity
.venv/bin/python research/fcos_c5_routing.py --tag nearest_v1 --device cuda --interpolation nearest
```

### FCOS C5 residual-block replay

`research/fcos_c5_blocks.py` reuses the 93-image classification development split and tests which resized backbone states can reproduce the aligned C5 transfer. B0 is the C4 input to the three layer4 bottlenecks. B1–B3 are the post-ReLU outputs of those blocks. At each stage the donor is bilinearly transferred into original-image coordinates and the unchanged recipient suffix runs to C5. The B3 transfer is the reference. A round-trip recipient resampling control is scored at each stage. Separate pre-ReLU arms swap either the BN3 residual output, the skip output, or both. The both-branch arm measures the impact of aligning before the final ReLU versus aligning after it.

Every arm uses the recipient C5 projection, nearest-neighbor P3/P4 routing, and 3×3 FPN smoothing. All comparisons share support propagated through the relevant suffix, with unsupported smoothing stencils removed. The classification tower freezes the recipient GroupNorm moments. Only selected person logits enter postprocessing. The replay verifies native residual sums, exact clean suffix reconstruction, clean classification logits, and fixed box geometry and centerness. Intervals use image bootstrap. These targeted stage transfers measure how much of the final feature change is recoverable at each stage. They cannot identify where a feature was first generated when the translation between grids discards information.

```fish
.venv/bin/python research/fcos_c5_blocks.py --tag smoke_v1 --device cuda --limit 5
.venv/bin/python research/fcos_c5_blocks.py --tag primary_v1 --device cuda
.venv/bin/python research/fcos_c5_blocks.py --tag sensitivity_v1 --device cuda --rule sensitivity
```

### FCOS C5 block-2 operation order

`research/fcos_c5_commute.py` uses the same 93-image development split and asks whether layer4 block 2 commutes with the cross-grid alignment. For each recipient direction, arm A aligns the donor block-1 output and runs the recipient's block 2. Arm B runs block 2 on the donor grid and aligns its output. Intermediate arms move the alignment point through the explicit bottleneck states: input, after ReLU 1, after the 3×3 convolution, after ReLU 2, before the final ReLU, and output. The A − B gap therefore telescopes into ReLU 1, conv2, ReLU 2, residual addition and final ReLU terms. The aligned donor block-3 output is the teacher. The replay checks the explicit states against hook clones taken before in-place ReLUs or the residual add, and against the native block output. A paired skip swap must leave A unchanged. A main-path swap must equal the pre-final-ReLU arm.

The round-trip control moves the recipient's block-1 features to the donor grid, runs block 2 and block 3 there, and aligns them back, so it contains no natural resize change. One block-2 support is shared by every natural and round-trip arm under both bilinear and nearest alignment. It accounts for the donor and recipient 3×3 stencils, block 3, nearest routing and smoothing. This keeps fewer patch cells than the earlier block replay. Each run records coverage. Logit measures use the same candidates in every arm. Recipient routing, frozen classification GroupNorm moments, boxes, centerness and unselected logits stay fixed. Replays verify those invariants and native detections.

Float64 synthetic checks on the real block-2 weights cover constant fields, interior integer shifts with a padding-rim counterexample, same-grid identity, locality and linear-step commutation. They also confirm that nearest alignment commutes with every pointwise step. A translation control shifts the normalized original-size input by one C5 stride and aligns interior cells by indexing. Reports separate resize-only from comparison cases and both recipients. Image-paired bootstrap intervals cover the order error difference, its round-trip analogue and their difference. Threshold changes are secondary. `--compare` reads two finished runs with identical support and reports per-case agreement between interpolations. The guard rejects IDs outside the tuning slice or in the 300-image scored cohort.

```fish
.venv/bin/python research/fcos_c5_commute.py --tag smoke_v1 --device cuda --limit 5
.venv/bin/python research/fcos_c5_commute.py --tag primary_v1 --device cuda
.venv/bin/python research/fcos_c5_commute.py --tag sensitivity_v1 --device cuda --rule sensitivity
.venv/bin/python research/fcos_c5_commute.py --tag nearest_v1 --device cuda --interpolation nearest
.venv/bin/python research/fcos_c5_commute.py --compare primary_v1 nearest_v1
```

### FCOS fixed-canvas zoom replay

`research/fcos_fixed_canvas_zoom.py` tests whether increasing person scale still helps when the model's input dimensions, padding, pyramid grids and candidate centers are identical. It uses baseline low-confidence cases from the same 93-image development split, separating people recovered only by the original inference-resize experiment from those recovered by neither resize nor threshold lowering. Each diagnostic stimulus zooms the entire scene 1.20× around the annotated person's box center on the unchanged canvas. It transforms every annotation, excludes crops of the target box and compares with a reversible-scale resampling control. The control zooms in and back and restores original pixels where the crop removes support. Zoom changes background context as well as person scale. Target-centered stimuli and patches use annotations for diagnosis.

The replay transplants native C4/C5 activations by index on the common grids. Local arms use the union of candidate-centered, radius-one C5 neighborhoods, expanded to the corresponding finer cells for C4. Each arm replays the native remaining backbone and modifies the C5 route into the selected P3/P4 classification neighborhoods. Recipient GroupNorm moments, box predictions, centerness and nonselected logits stay fixed. The full C5 transfer supplies the reference for the local replay R². A separate comparison measures its fidelity to the actual native zoom logits on those same candidate locations. Intervals resample images. Stage scores for the resize-only cohort are conditional on the person also being rescued by fixed-canvas zoom.

```fish
.venv/bin/python research/fcos_fixed_canvas_zoom.py --tag smoke_v1 --device cuda --limit 5
.venv/bin/python research/fcos_fixed_canvas_zoom.py --tag v1 --device cuda
```

### FCOS person versus context on a fixed canvas

`research/fcos_person_context.py` (outputs `research/audit/fcos_person_context/`) separates person enlargement from surrounding-scene zoom. It uses the 93-image development split, frozen pretrained weights, 1.20× scale and the box-center target of the fixed-canvas zoom runner, whose warp, round trip, annotation zoom, capture, grid checks and C4/C5 replay it imports unchanged. Cohorts come from the saved trace v2 outcomes (low confidence, resize only versus neither). `cohort.json` fixes exclusions and the low-fill flag from masks and rendering only and is written before the model loads. The guard rejects IDs outside the 93-image split or in the 300-image registered cohort.

- **Arms.** Untouched; identity composite; person only; context only; person plus context; native whole-scene zoom (the v1 stimulus); the v1 native round trip; and a composite round trip that sends foreground, alpha and plate through the same zoom-in/zoom-out. Composites remove the target COCO mask plus a 3-px square-dilated ring, fill it with a deterministic push-pull pyramid (2× average pooling until every cell has support, bilinear upsampling into empty cells), and paste the person with a Gaussian-feathered mask (σ = 1 px, radius 3). Foreground and background are warped separately, so the context arm contains no second copy of the target. The ring never erases another non-crowd object's pixels, except containers holding ≥ 50% of the target's pixels (a person in a vehicle window).
- **Visible fill.** Per arm, Σ(1 − foreground alpha) × (warped fill indicator) in pixels and as a fraction of the target mask. The context arm always reveals a band around the original-size person, so the low-fill sensitivity keeps cases whose fill beyond the identity composite is ≤ 0.75 of the mask area in every stimulus.
- **Exclusions, in order:** missing mask; crop (the v1 rule); crowd (≥ 10% of the target mask inside a crowd region); overlap (another non-crowd object of any category has ≥ 10% and ≥ 10 px of its mask shared with the target or newly covered by the 1.20× target mask). Thresholds were set from mask geometry before any new detector output. On the full split this leaves 14 of 19 resize-only and 19 of 37 neither cases. Other annotations follow their own content: zoomed with the surroundings (v1 transform, clipped) and kept unchanged in the person-only arm. Image-level false positives are descriptive.
- **Measures.** Recovery is the same annotation ID matched by the pilot greedy matcher at score ≥ 0.50 and IoU ≥ 0.50 against that arm's transformed box; missing matches count as failures. Person logit, centerness and decoded-box IoU are read at the region members fixed from the untouched run. The 2×2 contrasts are person (at either context level), context (at either person level), joint and interaction (both − person − context + identity). The report shows identity − untouched, both − native zoom and both round-trip discrepancies beside them, flagged large when their case RMS is ≥ 0.5 × the joint-effect RMS or they flip ≥ 20% of outcomes. Intervals are paired 5,000-sample image bootstraps (seed 17).
- **Backbone trace.** For person, context and both stimuli, the C4 input to layer4 (B0) and the three block outputs are transplanted locally in both directions against the identity composite, plus the full C5 transfer. The candidate set and footprint follow the v1 convention. Recipient GroupNorm moments, geometry, centerness and nonselected logits stay fixed; only P3/P4 candidates are replayed. Rows keep every eligible case with P3/P4 candidates and report pooled and within-case R² against each stimulus's own C5 transfer (0.8 bar), threshold changes, and C5-transfer fidelity to the stimulus's native logit change. A conditional subgroup restricted to cases the stimulus recovered is labelled with its denominator.
- **Checks.** Synthetic (float64): warp identity and analytic zoom, fill invariance and range, oracle-plate composite algebra (identity = image, both = native zoom, 1e-12), no red target pixels outside the original-scale alpha in the context arm, neighbour-pixel protection, annotation transforms, and exclusion cases for overlap, crowd, crop, container and missing mask. Real, per case: deterministic rerendering (`torch.equal`), identity composite exact outside the feathered edit and within 1e-6 where the feather overlaps protected pixels, scaled-mask box within 2 px of the transformed annotation, equal input, padding, pyramid and anchor grids for all seven edited arms, exact native replay, clean C5 suffix and clean classification, unchanged geometry and centerness in every stage replay, and the native-zoom arm reproducing the v1 shard's target match. Failures abort.
- **Smoke** (`smoke_v1`, CUDA, IDs 504000 82085 342128 398028; built 2026-12-02): 7 eligible of 10 saved cases (2 crop, 1 overlap), all checks passing, 49 grid checks, native zoom equal to v1 in 7/7, 210 stage rows, about 2 s per case. Deleting a shard and rerunning reproduced it and the score byte for byte. Smoke numbers are not interpreted.

```fish
.venv/bin/python research/fcos_person_context.py --test
.venv/bin/python research/fcos_person_context.py --tag smoke_v1 --device cuda --ids 504000 82085 342128 398028 --panels -1
.venv/bin/python research/fcos_person_context.py --tag v1 --device cuda --panels -1
```

### FCOS compositing sensitivity for the person/context factorial

`research/fcos_composite_sensitivity.py` (outputs `research/audit/fcos_composite_sensitivity/`) re-renders the seven eligible cases of `fcos_person_context/smoke_v1` (IDs 504000 82085 342128 398028). It reads that smoke's cohort, verifies its hashes and leaves the factorial runner and its artifacts unchanged. Target, 1.20× scale, push-pull fill and eligibility are fixed. Four variants cross the removal ring (3 or 1 px) with the paste edge (σ = 1 px Gaussian feather or a hard mask). The hard mask's scaled alpha is the bilinearly warped mask thresholded at 0.5. `ring3_feather` is the existing pipeline. `ring1_feather` and `ring3_hard` are the prespecified sensitivity arms, and `ring1_hard` completes the factorial. Each variant renders its own identity, person, context and combined composites; untouched and native zoom are shared.

- **Identity decomposition.** In a feathered variant, identity − untouched splits exactly into three pixel components: removal-ring fill with a hard edge, a feather tail that restores original pixels over the ring, and fill bleeding into the mask edge. The float32 reconstruction must agree within 1e-6. Three extra arms add the components cumulatively (ring, then tail, then bleed); a separate arm adds the bleed alone. Each arm reports paired changes in the anchor candidate's person logit, centerness, box IoU and threshold status, plus the region-mean logit.
- **Single copy.** Per variant: no target-mask pixel survives in the plate, and the context arm differs from the zoomed plate only under the original-scale alpha. A halo-exposure count gives an upper bound on a possible partial outline. It counts pixels within 3 px of the mask that the ring keeps and that remain visible after the background zoom. A synthetic 2-px halo leaves no red pixels with 3-px rings and a detectable outline with 1-px rings.
- **Discrepancies.** Identity − untouched and combined − native zoom per variant. They use the factorial runner's flag: mean-logit RMS ≥ 0.5 × that variant's joint-effect RMS, or ≥ 20% threshold flips. A revised variant is usable only if neither discrepancy is flagged on the pooled cases.
- **Checks.** Deterministic rerendering, the composite identity and spill checks, equal grids (161), exact native replay, and the 3-px reference reproducing all 42 factorial smoke arm readouts. The hard 3-px identity must also agree with the ring-only component of the feathered 3-px pipeline. Each case folder holds PNG crops of arms, signed difference images (128 + 4·255·Δ) and visible-fill and halo masks, plus a JPEG sheet per variant.
- **Result (`smoke_v1`, 2026-12-02, 7 cases, descriptive).** The 3-px ring fill drove the existing identity shift: hard-edge ring fill alone moved the anchor logit by +0.639 and flipped 5/7 outcomes. The feather tail and bleed partly offset it (−0.101, −0.216), leaving +0.322 and 4/7 flips. A 1-px feathered ring cut the mean shift to +0.056 with 1/7 flips. Its per-case scatter remained comparable to the joint effect (mean-logit RMS 0.313 versus 0.356), so it is still flagged; its combined − native gap was unflagged (RMS 0.103, 1/7 flips). Hard-mask variants were flagged on both comparisons. No revised variant met the usability rule. The 1-px rings also leave up to 3 px of possible halo visible in the context arm. Person versus context is therefore exploratory, and the native scale × translation grid takes priority.

```fish
.venv/bin/python research/fcos_composite_sensitivity.py --test
.venv/bin/python research/fcos_composite_sensitivity.py --tag smoke_v1 --device cuda
```

### FCOS scale × translation grid on a fixed canvas

`research/fcos_scale_shift_grid.py` (outputs `research/audit/fcos_scale_shift_grid/`) tests whether the 1.20× fixed-canvas zoom gain is robust across nearby placements. It uses the 93-image development split, frozen pretrained weights and the saved trace v2 cohorts (low confidence, resize-only versus neither). Scales 1.00× and 1.20× (zoom about the target box center, as in `fcos_fixed_canvas_zoom.py`) are crossed with offsets of −8, 0 and +8 px per axis in FCOS's resized input coordinates. The offsets are converted to source pixels using each image's actual transform ratio. Each arm is one bilinear `grid_sample` from the original (`align_corners=False`, border fill), and the 1.00× zero-shift arm is the untouched image. Canvas, padded input, pyramid grids and anchors are checked to be identical in all 18 arms. Annotations, including crowd boxes, go through the same map and are clipped to the canvas. The target is matched by annotation ID with the existing matcher and crowd rule.

Eligibility is fixed from baseline boxes, baseline region-member cells and transform geometry, under one rule for all 18 arms. A person is excluded if the target box is cropped in any arm. A person is also excluded if any original member cell, mapped member cell or 3×3 mapped neighborhood falls outside the grid or the unpadded image, or samples outside the source pixel-center hull. Readouts kept separate: `fixed` = person logits at the original member cells; `mapped` = the nearest cell to each member's transformed anchor; `nbhd` = the maximum over 3×3 neighborhoods of the mapped cells. Mapped cells are computed in integer input pixels; the half-cell P4 tie at ±8 px rounds up. Each arm also records centerness, decoded IoU with the transformed target, postprocessing stage, and the winner's level, location and whether it lies in the fixed set or neighborhood. The per-person 1.20× − 1.00× effect is averaged over nine offsets before image bootstrap. The report also gives each offset, a shifted-only mean that drops the untouched pair, counts of people benefiting at most (≥5/9) versus a few offsets, translation SD within scale, interaction RMS, and a bootstrap-covariance Wald test of the mean interaction profile.

Checks: zero-shift 1.20× rendering and annotations equal the fixed-canvas runner bit for bit. On the same device its target and mean member-logit change equal the v1 shards. The untouched arm reproduces the saved baseline candidate. Rendering is repeated and compared exactly, and one forward is repeated per image. A same-size tensor shift of (+32, −32) px must put minimum logit mismatch at the predicted P3/P4/P5/C4 cell offset over interior cells ≥96 px from fill and padding, among 3×3 neighbors and an axis swap. The rendered ±8 px 1.00× arms must do the same at P3.

The `c4` stage runs only if the prespecified gate holds: resize-only mapped-logit interaction RMS ≥ 0.5 × |mean scale effect|. `--force` is for smoke only and is recorded. At offsets (0,0), (−8,0) and (+8,0) it compares 1.00× and 1.20× on the identical grid, swaps C4 (`b0_local`) and later layer4 states by native index at the mapped 1.00× member cells, and holds recipient GroupNorm, centerness and geometry fixed. It reports R² against the full C5 transfer and against the native logit difference between scales. At zero shift its rows equal the fixed-canvas v1 rows.

The CUDA smoke (5 images; `smoke_v1`, `c4_smoke_v1`) passed every check: 122 equal-grid arms, exact native replays, v1 zero-shift equality in 10/10 people (max diff 0.0), all stride and render-shift index checks, byte-identical resumed shards, and C4 zero-shift equality to v1 across 100 rows. Smoke numbers are not interpreted.

```fish
.venv/bin/python research/fcos_scale_shift_grid.py --tag smoke_v1 --device cuda --ids 504000 82085 342128 5586 507223
.venv/bin/python research/fcos_scale_shift_grid.py c4 --source smoke_v1 --tag c4_smoke_v1 --device cuda --force
.venv/bin/python research/fcos_scale_shift_grid.py --tag v1 --device cuda
.venv/bin/python research/fcos_scale_shift_grid.py c4 --source v1 --tag c4_v1 --device cuda
```

### FCOS scale × translation: locked retrospective follow-up

`research/fcos_scale_shift_eval.py` (outputs `research/audit/fcos_scale_shift_eval/`) repeats the grid on the 300 IDs in `fcos_aug/registration__v1.json`. Every output is labelled a locked retrospective follow-up on previously scored images. Cohorts (low confidence, resize-only versus neither) and baseline candidates come from the locked mechanism records in `fcos_mechanism/evaluation__v1`: 39 resize-only and 92 neither-recovered people on 77 images. The runner calls the development runner's `measure`, `c4_measure`, scoring and eligibility unchanged. Only the record and image loaders are swapped to the chosen source, so `fcos_scale_shift_grid.py` and its development guards and artifacts stay as they were.

- **Lock** (`lock --tag v1`, writes `lock__v1.json`, opens no image). It pins:
  - the 300 IDs in registration order, required to equal the mechanism evaluation IDs;
  - the split checks: all IDs in `[500:1500]`, none in tuning, the 93/184 development and fit splits, or `[4000:5000]`;
  - registration, cohort-source manifest, score, shard digest and mechanism lock hashes; the cohort rows;
  - weights, code, and the completed development `v1`/`c4_v1` manifests, scores and shards, plus the passed development gate;
  - the analysis settings: scales 1.00×/1.20×; offsets −8/0/+8 px per axis; threshold 0.50; IoU ≥ 0.50; the eligibility rule; denominators; 5,000 image-bootstrap samples with seed 17; C4 offsets (−8,0), (0,0), (+8,0) with no retrospective gate; device `cuda`.
- **Dry run** (`--dry-run` on `evaluate` or `c4`). It recomputes every pin under a guard that makes image opening raise, then reports `images_opened: 0`. `evaluate` and `c4` run the same validation before any work. Any changed code, weights, registration, cohort, development artifact or setting refuses the lock.
- **Primary endpoint.** Resize-only 1.20× − 1.00× recovery, averaged within person over the eight nonzero offsets (one resampling per arm), then over all eligible people. Unmatched targets count as failures, and the interval is a paired 95% image bootstrap. The report also gives the nine-offset estimate, each offset, people who benefit at most offsets, fixed/mapped/neighbourhood logits, candidate changes, exclusions by reason and sample sizes. The neither cohort is reported separately.
- **Zero-shift reference.** The untouched 1.00× zero-shift arm is compared with the source records' baseline candidate and score, and any discrepancy is listed. No fixed-canvas 1.20× render exists for these images. The zero-shift zoom is checked bit for bit against the fixed-canvas runner's code instead.
- **C4.** At the three locked offsets, both directions. The report puts C4 R² against the native scale-induced logit change first, then full C5 against native and C4 against C5. It also gives recoveries (1.00× recipient), reversals (1.20× recipient), per-offset n/eligible, summed candidate-location support and image-bootstrap intervals. A subgroup whose native 1.20× arm recovered is labelled conditional. The stage requires a finished native evaluation with the same lock and code.
- **Smoke** (2026-12-02, development fixture `lock__smoke_v1`, IDs 504000 82085 342128 5586 507223, CUDA).
  - `test`: synthetic warp, geometry and annotation checks; scoring fixtures with a hand-computed primary endpoint; C4 recovery, reversal and conditional counts; seven kinds of stale lock refused; split guards; no image opened.
  - The locked path reproduced the completed development `v1` shards and `c4_v1` shards (300 rows) byte for byte. It also kept 14/14 zero-shift baseline candidates and v1 zoom equality in 10/10 people.
  - Deleting a native and a C4 shard and rerunning reproduced the shards and both scores byte for byte; a finished tag is refused.
  - A scratch 300-image lock and both dry runs validated with zero images opened. The device and subset guards refuse changes, and the development command still rejects evaluation IDs.
  - Expected full runtime on the RTX 3050 is about 5–8 min native and 3–5 min C4.

```fish
.venv/bin/python research/fcos_scale_shift_eval.py test
.venv/bin/python research/fcos_scale_shift_eval.py lock --tag v1
.venv/bin/python research/fcos_scale_shift_eval.py evaluate --lock research/audit/fcos_scale_shift_eval/lock__v1.json --tag v1 --device cuda --dry-run
.venv/bin/python research/fcos_scale_shift_eval.py evaluate --lock research/audit/fcos_scale_shift_eval/lock__v1.json --tag v1 --device cuda
.venv/bin/python research/fcos_scale_shift_eval.py c4 --lock research/audit/fcos_scale_shift_eval/lock__v1.json --source v1 --tag v1 --device cuda
```

### FCOS C5-route gap: FPN sources, patch extent and GroupNorm

`research/fcos_fpn_route_gap.py` (outputs `research/audit/fcos_fpn_route_gap/`) asks why the C5-route transfer reproduces only part of the native person-logit change in the scale × translation replay. It uses the 93-image development split only and the saved cases, eligibility and mapped candidate cells of `fcos_scale_shift_grid/v1` at (−8,0), (0,0) and (+8,0). Within each offset the 1.00× and 1.20× renders share the identical grid, and both recipient directions run. The target is the actual native donor − recipient person logit at the same P3/P4 candidates as the earlier C5 replay. P5, P6 and P7 are unchanged in every arm, and no P5–P7 candidates are replayed; their member count is reported.

- **Source paths.** Each level's donor − recipient change is split by FPN path: inner-projection difference, nearest top-down transport, then the unbiased 3×3 smoothing convolution.
  - P3 receives C3 (lateral), C4 (top-down) and C5 (top-down). P4 receives C4 (lateral) and C5 (top-down). C4 here is this FPN path, not the earlier swap of C4 activations before layer4.
  - The C5 path uses the earlier replay's arithmetic, so the C5 arm is compared with it exactly.
  - The telescoped split of `fcos_fpn_sources.pyramid_parts` verifies native pyramid reconstruction (component sums ≤ 2e-5). The path deltas agree with it, and with the full donor map difference, within 1e-3 (float32 cancellation).
- **Arms.** No-op, C5, C3, C4, C3+C4, C5+C3, C5+C4 and C5+C3+C4 on the existing local patch (radius 5 cells, from `fcos_fpn_direction.geometry`) with recipient GroupNorm moments frozen. References are whole donor P3/P4 maps with frozen moments, the same with native moments recomputed, and the local all-source patch with native moments.
  - Every arm recomputes the classification head; joint arms are never summed. In synthetic features, summing single-source effects missed the joint effect by up to 0.28 logit.
  - With frozen moments the head reaches exactly the patch radius. Local and whole-level frozen arms can therefore differ only where the patch is clipped at the image edge.
- **Primary.** For resize-only cases, the share of C5-only squared error against native logit changes removed by adding C3+C4 on the same patch. It is pooled over candidates, offsets and directions, with a 95% image bootstrap. The report also gives:
  - R² against zero change, RMSE and MAE for every arm, and the paired contrasts;
  - the error reduction per offset and direction, a leave-one-offset-out estimate, and the units and people improved, with the top-5-person share of the reduction;
  - the GroupNorm effect on the local patch against the whole level (overlap, not additive shares);
  - candidate rescues (1.00× recipient) and reversals (1.20× recipient), using candidate person logits only.
  The neither cohort is kept separate.
- **Checks.**
  - Equal grids and zero anchor-center error; native logits at the saved members match the scale × translation run.
  - Native FPN reconstruction; exact no-op; the C5 arm exactly equal to a recomputed `fcz.replay_levels` row; every `c4_v1` c5_full row reproduced exactly (errors, before/after, support).
  - Whole-level native GroupNorm returning the donor's native logits (tolerance 2e-3; observed 0).
  - Detection replays leaving boxes, centerness and every non-person logit unchanged; identical candidate denominators across paired arms.
  - Synthetic CPU fixtures on the real FPN and head, including a hand-computed scoring case.
  - `trace` resumes by image; `score` refuses code that changed since the trace; IDs outside the development split and the 300-image cohort are rejected.
- **Smoke** (`smoke_v1`, CUDA, IDs 504000 82085 342128 5586 507223, 2026-12-02): every check passed, 60/60 reference rows exact, 720 replay invariants, about 33 s. A deleted shard regenerated byte-identically, and so did the score, report and cases. Smoke numbers are not interpreted.

```fish
.venv/bin/python research/fcos_fpn_route_gap.py test
.venv/bin/python research/fcos_fpn_route_gap.py trace --tag smoke_v1 --device cuda --ids 504000 82085 342128 5586 507223
.venv/bin/python research/fcos_fpn_route_gap.py score --tag smoke_v1
.venv/bin/python research/fcos_fpn_route_gap.py trace --tag v1 --device cuda
.venv/bin/python research/fcos_fpn_route_gap.py score --tag v1
```

### FCOS C5-route gap: locked retrospective follow-up

`research/fcos_fpn_route_gap_eval.py` (outputs `research/audit/fcos_fpn_route_gap_eval/`) repeats the development route-gap replay on the 300 registered images. Every output is labelled a locked retrospective follow-up on previously scored images. Cohorts, eligibility, mapped candidate cells and C5 reference rows come from the completed locked scale × translation sweep (`fcos_scale_shift_eval/evaluation__v1`, `c4__v1`): 38 resize-only and 68 neither-recovered eligible people on 58 images. The development `fcos_fpn_route_gap.measure` runs unchanged; only its sweep directories and the record/image loaders are swapped, so the development runner and its split guard stay as they were.

- **Lock** (`lock --tag v1`, opens no image). It pins the 300 IDs and split checks (via `fcos_scale_shift_eval.check_split`) and the registration. It pins the scale × translation lock, which it fully revalidates, and the mechanism lock. For the native sweep and the C4 replay it pins manifests, scores and shards, and checks that both used that lock and that the C4 replay used that sweep. It also pins the completed development route-gap `v1` run, whose checks must have passed (its resize-only R² values are recorded as the reference), plus code, weights and analysis settings:
  - offsets (−8,0), (0,0), (+8,0); both directions; the radius-5 P3/P4 patch with frozen recipient GroupNorm;
  - arms, the primary and secondary contrasts, the ordering rule, the development scorer's weighting, and 5,000 image-bootstrap samples with seed 17; device `cuda`.
- **Dry run** (`trace --dry-run`): recomputes every pin while image opening is blocked, then reports `images_opened: 0`. `trace` and `score` revalidate before any work.
- **Primary.** For resize-only people, the fraction of C5-only squared error against native person-logit changes removed by adding the C4 FPN path (C5 → C5+C4), pooled over candidates, offsets and directions.
- **Secondary:**
  - C3 after C4 (C5+C4 → C5+C4+C3), as both the absolute R² gain and the fraction of the C5+C4 residual removed;
  - the combined C5 → C5+C4+C3 comparison, per offset and direction, with leave-one-offset-out;
  - C3 first and C4 after C3;
  - the neither cohort;
  - rescues and reversals.
  An ordering rule is fixed in the lock: R² C5 < C5+C4 < C5+C4+C3, with intervals for the primary fraction and for the C3-after-C4 gain both excluding zero. The report also gives eligible and replayed people, people without P3/P4 candidates (listed), units, contributing images, and concentration (units and people improved, top-5 share).
- **Smoke** (2026-12-02, development fixture `lock__smoke_v1`, IDs 504000 82085 342128 5586 507223, CUDA):
  - The locked path reproduced the completed development route-gap records for 5/5 images byte for byte.
  - It reproduced all 60 C5 reference rows exactly. It passed native FPN reconstruction, 78/78 exact no-ops, whole-level native GroupNorm with difference 0, and 720 replays with boxes, centerness and non-person logits unchanged.
  - Stale locks are refused (code, weights, sweep, C4 replay, development run, registration, offsets, primary contrast or cohort), and so are wrong IDs.
  - A deleted shard and rescoring reproduced the records, score, report and cases byte for byte.
  - A scratch 300-image lock and dry run validated with zero image opens.
  - Expected full trace: about 5–7 min on the RTX 3050.
- **Run** (`lock__v1`, `trace__v1`, 2026-12-02, CUDA): the lock and dry run validated with zero image opens, and the trace took 304 s. 624/624 C5 reference rows matched exactly, along with 816/816 no-ops and 7,488 replay invariants; whole-level native GroupNorm matched the donor exactly. One person per cohort had no P3/P4 candidates (275749/1725937 resize-only, 187249/198698 neither).

```fish
.venv/bin/python research/fcos_fpn_route_gap_eval.py test
.venv/bin/python research/fcos_fpn_route_gap_eval.py lock --tag v1
.venv/bin/python research/fcos_fpn_route_gap_eval.py trace --lock research/audit/fcos_fpn_route_gap_eval/lock__v1.json --tag v1 --device cuda --dry-run
.venv/bin/python research/fcos_fpn_route_gap_eval.py trace --lock research/audit/fcos_fpn_route_gap_eval/lock__v1.json --tag v1 --device cuda
.venv/bin/python research/fcos_fpn_route_gap_eval.py score --tag v1
```

### FCOS route-gap C3 × C4 interaction (records only)

`research/fcos_route_gap_interaction.py` (outputs `research/audit/fcos_route_gap_interaction/<tag>/`) applies the paired-interaction method of `research/pairwise_interaction.py` to the saved locked retrospective route-gap replay (`fcos_fpn_route_gap_eval/trace__v1`). It joins the native scale × translation records (`fcos_scale_shift_eval/evaluation__v1`) for recipient centerness. It loads no model and opens no image. The analysis was not prespecified in either lock and is descriptive.

- **Interaction.** C5 is the common baseline. On the identical candidate keys of each replay row (person, offset, recipient direction), interaction = joint(C5+C3+C4) − (C5+C3) − (C5+C4) + C5 on raw person logits. The additive prediction is (C5+C3) + (C5+C4) − C5, so observed joint − additive equals the interaction. The runner reports signed mean, mean absolute value and RMS, the RMS of each main effect and of the joint effect, and the additive R² for the joint effect. It also gives R² against native donor − recipient change for the joint arm and for the additive prediction. Each summary has 95% image-clustered bootstrap intervals (5,000 draws, seed 17, contributing images resampled), by cohort and recipient direction. Offset and level breakdowns are point estimates.
- **P4 is structurally zero.** C3 does not feed P4. On the saved records every P4 C3 arm is bitwise equal to its C3-free counterpart; the runner asserts this. Main tables therefore use P3 candidates, with pooled P3+P4 rows for comparison with the route-gap report.
- **Scoring.** With recipient centerness t fixed (detection replays preserve it), g(z) = sqrt(sigmoid(z) · sigmoid(t)), the FCOS engine formula. For the same candidates the runner compares (1) the logit interaction, (2) the four-arm score interaction, and (3) g(joint) − g(additive). It also gives the nonlinearity term g(additive) − g(C5+C3) − g(C5+C4) + g(C5), so that score interaction = (3) + nonlinearity exactly. It also checks the nonlinearity against the local curvature prediction g''(C5) · ΔC3 · ΔC4.
- **Thresholds.** At 0.50 (score ≥ 0.50 counts as above), the runner counts candidate disagreements between the observed joint arm and the additive prediction in both directions and lists them. These are candidate crossings only: the additive prediction has no detection replay, and final outcomes depend on top-k, NMS, the cap and assignment.
- **Centerness join.** Centerness is read from the same person's native arm at the recipient scale and offset, using its fixed, mapped, neighbourhood-best and winner cells. A pre-build scan found 100% coverage for the 1.00× recipient and about 96% for the 1.20× recipient (P3: 1,584/1,650 resize-only, 2,569/2,688 neither; P4: 782/792 and 1,333/1,362). Unjoined candidates stay in the logit analysis and are unscored in the score analysis. Coverage is reported per cohort × direction × level, with a sensitivity restricted to fully scored rows.
- **Checks before scoring:**
  - lock hash, fixture and image IDs agree across the trace, lock and native run, and the lock records zero tuning, development and sealed overlap;
  - every row reproduces the route-gap `cases.csv` per-row SSE;
  - keys equal the person's 1.00×-mapped P3/P4 cells in both directions, with every arm aligned to them;
  - recipient logits equal the native recipient-scale arm exactly and donor logits equal the opposite scale, and the two directions swap recipient and donor exactly;
  - the no-op arm equals the recipient logits;
  - offsets are limited to (−8,0), (0,0) and (+8,0), and cohort labels agree;
  - saved native scores equal the formula within 1e-6;
  - the pooled P3+P4 joint-arm R² must reproduce the route-gap score (0.977 resize-only, 0.954 neither) within 1e-9.

  In the pre-build scan all joined recipient logits matched exactly, with zero no-op and zero P4 violations.
- **Synthetic `test`:**
  - exactly additive logits (−1, 0, 0, +1 with centerness logit 0) give zero logit interaction but a score interaction of −0.0287, equal to the hand calculation;
  - the curvature sign flips across sigmoid = 1/3;
  - threshold crossings are counted in both directions;
  - a synthetic join gives the P4 zero and one unscored candidate;
  - a single-image bootstrap is degenerate.

  Seven corrupted inputs are refused, each by the check it targets: swapped direction, C3 changing P4, misaligned keys, a missing offset arm, a cohort mismatch, an arm-length mismatch and unpaired directions.
- **Run** (`v1`, 2026-12-03, CPU, 1.7 s, no image opened). 624/624 rows reproduced `cases.csv`, and the pooled joint R² matched the route-gap score exactly in both cohorts. All 12,760 joined recipient and donor logits matched exactly; the two scales differ at 12,536 of those keys. Saved native scores matched the formula within 6.7e−8, and no candidate lay within 1e−6 of 0.50. Centerness coverage was 100% for 1.00× recipients and 95.6–98.7% for 1.20× recipients by cohort and level. Of the 1.20×-recipient rows, 70/111 resize-only and 134/201 neither rows were fully scored.

```fish
.venv/bin/python research/fcos_route_gap_interaction.py test
.venv/bin/python research/fcos_route_gap_interaction.py run --tag v1
```

### FCOS residual-miss replay on an expanded support

`research/fcos_residual_replay.py` (outputs `research/audit/fcos_residual_replay/<tag>/`) follows up the residual miss audit. Every output is labelled a retrospective analysis of previously scored images, and counts are person-offset cases. Cases are rebuilt from saved records only, with no image opened: the locked route-gap trace (`fcos_fpn_route_gap_eval/trace__v1`) and the native scale × translation sweep (`fcos_scale_shift_eval/evaluation__v1`). A case is a resize-only person at one of (−8,0), (0,0), (+8,0) where the native 1.00× recipient missed, exact donor person logits on the selected P3/P4 cells (route-gap arm `whole_native`) still missed, and native 1.20× zoom at the same offset succeeded. The runner refuses to continue unless it reproduces 111 → 90 → 69 → 22 cases, split 5 (donor winner outside the support, P3/P4) + 5 (outside, P5+) + 12 (inside, every localized replayed cell below 0.50 with donor logits and recipient centerness), with no inside case left over. The 22 cases are on 13 images; `test` lists them as `image/annotation/dx,dy`.

- **Reproduction first.** Per case: both native renders on the identical grid; native target outcomes, the donor winner and the recipient's mapped cells equal the saved sweep; support logits equal the route-gap records; the original-support exact-logit replay reproduces the route-gap `whole_native` outcome; and a self-transplant of logits, centerness and boxes on the expanded support leaves detections bit-identical.
- **Expanded support.** The original P3/P4 support plus the donor's native winning cell, dilated by Chebyshev radius 1 (3×3) on each cell's own level. Cells must lie on the grid with anchor centers inside the unpadded input. Keys are sorted, and each is tagged `original`, `winner`, `winner+original` or `neighborhood`.
- **Arms**, all on the shared 1.00×/1.20× grid with non-person logits fixed: `recipient`; `orig_logit` (donor person logits, original support); `exp_logit`; `exp_logit_ctr` (+ donor centerness); `exp_logit_box` (+ donor decoded box); `exp_all`. Centerness and boxes are per location in FCOS, so those arms also move non-person scores and boxes at touched cells; the report counts this and matching never uses them.
- **Box convention.** The regression output is (l, t, r, b) from the anchor center, normalized by anchor size (`BoxLinearCoder`, `normalize_by_size=True`). It decodes to pre-clip (x1, y1, x2, y2) in resized-input pixels, is clipped to the input size, then rescaled to original pixels. Both renders share the canvas and anchors, so a donor box is transplanted unchanged. The runner checks that anchors are equal, that the box decodes identically on the recipient anchors, and that it is finite with positive area before and after clipping. IoU is measured against the recipient's shifted 1.00× target. The donor box describes the 1.2×-zoomed person.
- **Readout.** For each case and arm, every expanded-support cell is recorded, plus every final person detection (the full set entering matching). Each record gives key, person logit, centerness logit, joint score, recipient-frame IoU, the first stage that removes it (`below_floor`, `topk_removed`, `nms_suppressed`, `cap_removed`, `final`), its assignment, and the 0.50 score and 0.50 IoU criteria. Case verdicts follow this order: success, `localization` (no person cell with IoU ≥ 0.50), `operating_threshold` (none of those reaches 0.50), then the stage that stopped the best qualifying candidate (`topk`, `nms`, `cap`) or `assignment`. The best localized candidate's stage, including the score floor, is kept separately. The report gives rescues by arm and coverage group, the minimal sufficient arm per case, cases needing centerness or geometry, cases needing all three, and each winner's provenance.
- **Smoke** (`smoke_v3`, CUDA, IDs 119641 136715 193162, 2026-12-03; 5 cases covering all three subgroups): 10/10 native outcomes and replays exact, 186 saved cells and 126 route-gap logits equal, 5/5 original-support outcomes equal to route-gap, 5/5 exact self-transplants, 30 replay invariants, 298 transplanted boxes valid with zero decode difference. A deleted shard and rescoring regenerated byte-identically. A finished tag and stale code are refused. Every matched target appears once among the saved survivors. `smoke_v1`, from the draft before survivors covered all final person detections, has the same outcomes. Smoke numbers are not interpreted. The full trace should take about a minute on the RTX 3050.

```fish
.venv/bin/python research/fcos_residual_replay.py test
.venv/bin/python research/fcos_residual_replay.py trace --tag smoke_v3 --device cuda --ids 119641 136715 193162
.venv/bin/python research/fcos_residual_replay.py score --tag smoke_v3
.venv/bin/python research/fcos_residual_replay.py trace --tag v1 --device cuda
.venv/bin/python research/fcos_residual_replay.py score --tag v1
```

### FCOS centerness versus person-logit swaps (records only)

`research/fcos_centerness_audit.py` (outputs `research/audit/fcos_centerness_audit/<tag>/`) is a retrospective analysis of previously scored images. It opens no image and loads no model. Its source is the locked native scale × translation sweep (`fcos_scale_shift_eval/evaluation__v1`). The 1.00× and 1.20× arms at one offset share the canvas, grid and anchors. A candidate is any cell stored in the recipient arm whose key is also stored in the donor arm at the same offset. Stored cells are the fixed members, mapped members, neighbourhood best and winner. Unjoined recipient cells are counted as coverage gaps by cohort, direction and level.

- **Scoring.** Score = sqrt(sigmoid(logit) · sigmoid(ctr)) is computed for four combinations: recipient values, centerness swap, logit swap, and both. The recipient box and its IoU with the recipient-frame target stay fixed. Among localized candidates (IoU ≥ 0.50), it records which swaps cross 0.50: upward from below, downward from at or above (score ≥ 0.50 counts as above). Directions are 1.00× recipient with 1.20× donor and the reverse. Cohorts are resize-only (38 eligible people) and neither (68). All nine offsets are included, and per-offset counts are given.
- **Intervals.** Crossing fractions get 95% percentile bootstraps over the 300 images (5,000 draws, seed 17). Units are person × offset × direction × cell; the same cell can recur across people and offsets.
- **Candidate outcomes only.** Top-k, NMS, the cap and assignment are not replayed. The 22-case residual replay (`fcos_residual_replay/v1`) is the detection reference.
- **Checks.** Stored scores follow the formula within 1e-6. Duplicated cells within an arm agree exactly. Route-gap trace logits (`fcos_fpn_route_gap_eval/trace__v1`) equal the joined logits at all 12,536 shared keys. Residual-replay recipient and donor values equal the joined values at all 459 shared cells, with IoU within 1e-9. A finished tag is refused.
- **Run** (`v1`, 2026-12-03, about 6 s).

```fish
.venv/bin/python research/fcos_centerness_audit.py test
.venv/bin/python research/fcos_centerness_audit.py run --tag v1
```

### FCOS tower localization of the C3 × C4 interaction

`research/fcos_tower_interaction.py` (outputs `research/audit/fcos_tower_interaction/<tag>/`) rebuilds the four local route-gap arms C5, C5+C3, C5+C4 and C5+C3+C4 for each saved development route-gap row. It uses the same patch and path deltas and frozen recipient GroupNorm moments, in the addition order of `fcos_fpn_route_gap.arm_logits`. It measures the signed contrast C = (C5+C3+C4) − (C5+C3) − (C5+C4) + C5 at the summed tower input, before and after each of the four tower ReLUs, and at the person logits.

- **Regions.** Each point is measured over its dependency region: cells within 5 (input), 4, 3, 2 and 1 (ReLU 1–4) of a candidate.
- **Expected zeros.** With frozen moments each block is conv → affine GroupNorm → ReLU, so C vanishes at the input and before ReLU 1 up to rounding. ReLU 1 is the earliest point where it can arise. P4 is the structural-zero control, because C3 does not feed P4.
- **ReLU accounting.** Per ReLU, units are classed by gate pattern across the four arms: all on (C passes unchanged, checked exactly), all off (C suppressed, output exactly 0) and switching. For each class the runner saves units and the sums of squares of inherited C, outgoing C and their change.
- **Two numerical paths.** The float32 native path keeps cuDNN defaults (TF32 included) and must reproduce the saved development route-gap arm logits bit for bit. A float64 tower replay on a crop of candidates ± 5 cells is built from float64 recipient maps and path deltas; there, input and pre-ReLU-1 C must be ≤ 1e−9. Gate disagreements between the paths are counted.
- **Reconstruction.** The post-ReLU-4 contrast through the bias-free person filter of `cls_logits` must reproduce the saved logit interaction: within 2e−3 for float32, and to 1e−9 for the float64 identity. The biases cancel because the contrast weights sum to zero.
- **Synthetic `test` (CPU).** It covers:
  - a hand-built ReLU where inherited and outgoing RMS are equal, but one unit is suppressed and one created;
  - a small FCOS-layout tower: P3-like zeros at the input and pre-ReLU 1, the contrast arising at ReLU 1, P4-like exact zeros, both reconstructions, the class identities and sums, and bitwise equality with `gn.logits`.
- **Smoke** (`smoke_v1`, CUDA, 2026-12-03, IDs 504000 82085 342128 5586 507223, about 30 s). PASS on 78 level replays (60 P3, 18 P4):
  - arms exact 78/78 and P4 exactly zero 18/18;
  - no saved row was missed;
  - P3 input and pre-ReLU-1 float64 max |C| was 1.9e−14, against a float32 TF32 floor of 5.5e−4 and max |C| 0.93 after ReLU 1;
  - float32 reconstruction error was 7.0e−4 and the float64 identity 1.4e−14;
  - float64 and native logits differed by at most 1.1e−3;
  - float32 and float64 gates disagreed on 305, 286, 230 and 116 units at ReLUs 1–4.

  Smoke numbers are not interpreted.
- **Frozen-gate replay.** Recipient GroupNorm moments stay fixed. In all four arms every ReLU gate is first fixed to the C5 arm's native pattern (`pre > 0`), which makes the tower the same affine map for every arm, so the all-frozen contrast L_0 must vanish. ReLUs 1–4 are released in forward order; at step s, ReLUs 1..s gate each arm's own pre-activation, later ReLUs multiply by the C5 masks, and downstream activations are recomputed. Per candidate the runner saves L_0…L_4 for the float32 path and the float64 crop. Its own float64 C5 gates are used on the crop.
  - Increments Δ_s = L_s − L_{s−1} telescope to L_4 − L_0.
  - The report gives each increment's RMS, its signed alignment Σ Δ_s·I / Σ I² (these add to 1 minus the all-frozen alignment), its cosine with I and float64 repeats. Each statistic has 95% image-bootstrap intervals (5,000 draws, seed 17), for all P3, by cohort and by cohort × recipient direction.
  - The increments depend on release order and are contributions under this intervention; their RMS values do not add.
  - Checks: all-frozen max |L_0| ≤ 1e−9 (float64) and ≤ 2e−3 (float32 TF32 path); the all-released arms equal the native arms bit for bit; the C5 arm is unchanged at every step; Σ Δ_s equals the saved interaction within 2e−3; P4 is exactly zero at every step.
  - Synthetic tests add these checks plus the alignment sum.
- **Stages.** `trace` writes shards: `--ids` for a smoke, all 93 development images by default. `score` writes the report and refuses code that changed since the trace.
- **Frozen-gate smoke** (`smoke_v2`, CUDA, 2026-12-03, same five IDs, 88 s trace): PASS.
  - All `smoke_v1` checks held again, and all 78 `smoke_v1` level rows were identical in `smoke_v2`. `smoke_v1` was traced with the pre-extension script; its manifest hash refers to that version.
  - Float64 max |L_0| was 2.2e−14 and the float32 maximum 9.5e−4. All-released arms were exact, the C5 arm was invariant, Σ Δ matched the saved interaction within 9.5e−4, and P4 was zero 18/18.
  - Float32 and float64 increments differed by 1e−4 to 1e−3 RMS.

  Smoke numbers are not interpreted. Expected full trace: about 25–35 min on the RTX 3050 (5 images took 88 s, one without eligible people).
- **Scored run (pending; Aryan launches it).** It covers the 93-image development split, so the reference full-interaction RMS is the one this run reports, not the 0.093 of the 300-image follow-up.

```fish
.venv/bin/python research/fcos_tower_interaction.py test
.venv/bin/python research/fcos_tower_interaction.py trace --tag smoke_v2 --device cuda --ids 504000 82085 342128 5586 507223
.venv/bin/python research/fcos_tower_interaction.py score --tag smoke_v2
.venv/bin/python research/fcos_tower_interaction.py trace --tag v1 --device cuda
.venv/bin/python research/fcos_tower_interaction.py score --tag v1
```

### SSDLite box ranking by image evidence (snake image-energy adaptation)

[Protocol](../research/phase_protocols/phase_view_image_energy.md) · [Development results](../research/phase_protocols/phase_view_image_energy_development.md) · runner `research/phase_view_image_energy.py`, outputs `research/audit/phase_runs/phase_view_image_energy/`.

- **What it is.** An offline adaptation of the image energy in Kass, Witkin and Terzopoulos (1988). It ranks fixed rectangles and does not fit a contour. The cues are an edge score (normal gradient on each side against parallel strips) and an inside–outside contrast score. Both are evaluated on the original photograph.
- **Candidates and cohorts.** The candidates are phase_view_selector's: the native box plus the valid view boxes. There are no detector forwards and no reserved images. The cohorts are the 22 development images and the 103 exposed engineering images (exploratory).
- **Freeze.** `frozen__dev_v2.json`. Development supported no useful rule, so `combined|margin=2.10537` is the single locked diagnostic. `smoke__v1`, `fit__dev_v1`, `frozen__dev_v1.json` and `*__dev_replay_v1` are superseded pre-release outputs. The engineering run's `decisions__v1` and `score__v1` are not among them.
- **Checks.** `smoke__v2` passed: synthetic peaks, flip symmetry, coordinate mapping, flagging, rule units, prediction parity on both cohorts, pixel parity and a deterministic decision stage. The development replay (`score__dev_replay_v2`) reproduces the fit.
- **Engineering run (completed as `v1`, 2026-12-04).** CPU only. `decide` takes about 1 minute for 103 images. [Score](../research/audit/phase_runs/phase_view_image_energy/score__v1/score.json)

```fish
.venv/bin/python research/phase_view_image_energy.py decide --frozen research/audit/phase_runs/phase_view_image_energy/frozen__dev_v2.json --cohort engineering --tag v1
.venv/bin/python research/phase_view_image_energy.py score --decisions research/audit/phase_runs/phase_view_image_energy/decisions__v1 --tag v1
```

### Frozen pairwise rankers at matched switching budgets

[Protocol](../research/phase_protocols/phase_view_rank_budget.md) · runner `research/phase_view_rank_budget.py`, outputs `research/audit/phase_runs/phase_view_rank_budget/`.

- **What it reuses.** The base (confidence + agreement) and base+combined logistic rankers from `phase_view_image_energy/frozen__dev_v2.json`, applied exactly as saved. Also that study's saved candidates and cue scores (`decisions__v1`, `decisions__dev_replay_v2`) and the fixed assignments. There is no refitting, no forwards and no pixel measurement.
- **Rule.** Each ranker nominates its top-logit view. Both use the same eligibility: at least one valid view and a saved combined cue.
- **Budgets.** Global quotas switch the top {0, 5, 10, 20, 30}% of all level-0 type-5 detections by nominee logit. The primary is 20%, fixed up front. The endpoint is full − base IoU on the 140 scored engineering detections.
- **Checks.** `smoke__v1` passed: unit cases, deterministic development decisions, shared eligibility, matched quotas, and development ranker parity reproducing the published concordances and intervals exactly. The development replay `score__dev_v1` is in-sample and is not interpreted.
- **Engineering run (completed as `v1`, 2026-12-04).** CPU, under a minute. [Score](../research/audit/phase_runs/phase_view_rank_budget/score__v1/score.json) `score` refuses to report policies unless the published engineering concordances (0.5948, 0.6391, +0.04436) reproduce exactly.

```fish
.venv/bin/python research/phase_view_rank_budget.py decide --cohort engineering --tag v1
.venv/bin/python research/phase_view_rank_budget.py score --decisions research/audit/phase_runs/phase_view_rank_budget/decisions__v1 --tag v1
```

## Global head channel map

Pending; runner built 2026-12-08, smoke not yet run. [Protocol](../research/phase_protocols/head_channel_map.md) · [runner](../research/head_channel_map.py). Tuning [0:500] only. Each channel's exact share of every head output's variance (6 levels × 6 anchors × dx, dy, dw, dh, person logit), with a frozen reading of channel 229's share of level-0 type-5 width.

```fish
.venv/bin/python research/run_lock.py --out research/audit/phase_runs/head_channel_map --log research/audit/phase_runs/head_channel_map/smoke__v1.log -- .venv/bin/python research/head_channel_map.py smoke --tag v1
.venv/bin/python research/run_lock.py --out research/audit/phase_runs/head_channel_map --log research/audit/phase_runs/head_channel_map/run__v1.log -- .venv/bin/python research/head_channel_map.py run --smoke research/audit/phase_runs/head_channel_map/smoke__v1.json --tag v1
```
