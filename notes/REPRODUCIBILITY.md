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
