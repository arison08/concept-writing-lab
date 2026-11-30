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
