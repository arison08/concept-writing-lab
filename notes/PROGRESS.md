# Progress log: detector weight-space + tracking

> **Historical (28–29 Nov 2026).** Superseded by the [overview](OVERVIEW.md) and the [status page](STATUS.md). Kept for the record.

Last updated: 2026-11-28, about 13:45 IST. Project: `~/Repos/wsp-replication`.
Resume with the skill `detector-wsp`, or read this file top to bottom.

## 0. Goal, in plain words

Show whether a pretrained SSDLite MobileNetV3 detector on COCO can be improved, especially on
small objects, by editing its weights directly (weight-space programming) instead of training it,
and whether that beats normal cheap fine-tuning at the same compute. A later goal is real-time
person tracking with better identity accuracy.

Nothing has been shown to improve yet. The only edits tested so far change AP by about 0.001.

## 1. Environment

- Machine: laptop, NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM. Disk: about 84 GB free on /home.
- Python venv: `~/Repos/wsp-replication/.venv` (Python 3.12).
- Installed: torch 2.5.1+cu121, torchvision 0.20.1+cu121, pycocotools 2.0.11.
- Not yet installed: `motmetrics` (needed by `tracking/evaluate.py`; it brings scipy).
  Command for the user: `UV_HTTP_TIMEOUT=900 uv pip install --python .venv/bin/python motmetrics`
- Long jobs: run with `nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="<name>" .venv/bin/python <script> > <log> 2>&1 &`
  so the laptop does not sleep. Watch with `tail -f <log>`.

## 2. Data

| Data | Location | Status |
|---|---|---|
| COCO val2017 (images + annotations) | `~/data/coco/val2017`, `~/data/coco/annotations` | complete |
| COCO train2017 annotations | `~/data/coco/annotations/instances_train2017.json` | complete |
| COCO train subset for fine-tuning (5,000 images) | `~/data/coco/train_subset/` | NOT created; run `comparison/prepare_train_subset.py` |
| Tuning / held-out split (from val2017, seed 0) | computed by `detector/baseline_eval.py::make_split` | tune = 500, test = 1,000, disjoint, verified |
| MOT17 (official zip, 5.86 GB) | `~/data/mot17/MOT17.zip` | downloaded, NOT extracted |
| MOT17-02-FRCNN (single sequence) | to extract: `unzip -q MOT17.zip "train/MOT17-02-FRCNN/*"` in `~/data/mot17` | not extracted |
| Shibuya Crossing video (CC BY-SA 4.0, Wikimedia) | `~/data/video/shibuya_crossing.webm` | FAILED: 0-byte file after HTTP 429 rate limit. Delete it and retry later. |
| 1906 "A Trip Down Market Street" (public domain) | `~/data/video/trip_down_market_street.mp4` (44 MB) | complete; has no labels, so it is only for watching |

Licences: COCO annotations CC BY 4.0 (images from Flickr with various licences). MOT17 is for
non-commercial research use only. Keep this in mind before publishing.

## 3. Results so far (all numbers from our runs)

### 3.1 Baseline (unedited pretrained SSDLite, `detector/baseline_eval.py`)

| Split | Images | AP | AP50 | AP75 | APs | APm | APl |
|---|---|---|---|---|---|---|---|
| tune | 500 | 0.2458 | 0.3801 | 0.2596 | 0.0184 | 0.2317 | 0.5122 |
| held-out test | 1000 | 0.2184 | 0.3465 | 0.2280 | 0.0123 | 0.1888 | 0.4825 |

Files: `detector/results/baseline_tune.json`, `detector/results/baseline_test.json`.
The held-out test split was scored once for the baseline and must not be used for choosing edits.

### 3.2 Probes: can each backbone layer read the fact? (`detector/probe_layers.py`)

Trained on 400 tuning images, scored on 100 (ROC AUC). Control = same probe on shuffled labels.

| Layer | C | person | ctrl | small object | ctrl | categories | ctrl |
|---|---|---|---|---|---|---|---|
| features.0 | 672 | 0.976 | 0.538 | 0.892 | 0.521 | 0.899 | 0.457 |
| features.1 | 480 | 0.986 | 0.452 | 0.901 | 0.558 | 0.873 | 0.513 |
| extra.0 | 512 | 0.961 | 0.527 | 0.852 | 0.572 | 0.875 | 0.522 |
| extra.1 | 256 | 0.956 | 0.478 | 0.847 | 0.526 | 0.844 | 0.477 |
| extra.2 | 256 | 0.928 | 0.420 | 0.778 | 0.472 | 0.828 | 0.528 |
| extra.3 | 128 | 0.846 | 0.503 | 0.796 | 0.557 | 0.794 | 0.519 |

No layer has constant (dead) channels. Caveat: probes are image-level and use pooled features.

File: `detector/results/probes_tune.json`.

### 3.3 Ablation: zero 10% of a layer's channels (`detector/ablate_layers.py`), tuning split

| Layer | zeroed | AP change | spread (3 draws) |
|---|---|---|---|
| features.0 | 67 / 672 | −0.026 | 0.001 |
| features.1 | 48 / 480 | −0.006 | 0.003 |
| extra.0 | 51 / 512 | −0.005 | 0.001 |
| extra.1 | 26 / 256 | −0.003 | 0.001 |
| extra.2 | 26 / 256 | −0.0005 | 0.0001 |
| extra.3 | 13 / 128 | −0.001 | 0.001 |

Caveat: zeroing features.0 also changes features.1 and the heads, so its drop is a total effect.

File: `detector/results/ablation_tune.json`.

### 3.4 Single-channel sweep of features.0 (`detector/sweep_features0.py`), tuning split

- Each of 672 channels zeroed alone. Ranking saved (full list in file).
- Top channels by drop: 222 (+0.01451), 255 (+0.01301), 173 (+0.01222), 43 (+0.00948), 494 (+0.00791),
  229 (+0.00730), 130 (+0.00600), 7 (+0.00465), 290 (+0.00453), 539 (+0.00408).
- Validation: zero top-20 together → AP 0.1824. Zero random-20 (mean of 3) → AP 0.2373.
  The ranking is real, but the same tuning images were used to rank and to check it.
- Effects overlap: the sum of the top-10 single drops (about 0.086) exceeds the top-20 joint drop (0.063).

Files: `detector/results/features0_sweep_tune.json`, `detector/results/sweep_log.txt`.

### 3.5 Weight-edit search (`detector/weight_edit_search.py`), tuning split. STILL RUNNING

- Edit type: scale one channel's BatchNorm gamma and beta in `backbone.features.0[-1][1]`
  by a factor. Factors: 0.5, 0.8, 1.2, 1.5.
- Candidates: the top-20 channels of the sweep (group "top"), and 20 random channels (group "control").
  160 tuning evaluations in total.
- Progress at 13:45: 82 of 160 done. The "top" group is finished. The "control" group is running.
- Results so far: every change is within about ±0.001 AP of the baseline 0.2458.
  Best +0.0004 (channel 670 ×0.5, channel 539 ×1.5), worst −0.0007 (channel 7 ×0.5).
  Mean change about −0.0001. This looks like noise.
- When it finishes it selects the single best edit on tuning and runs it once on the held-out split.
  Output: `detector/results/edit_search_result.json`. Partial results: `detector/results/edit_search_partial.json`.
- Log: `detector/results/edit_search_log.txt`. The process is wrapped in systemd-inhibit (PID 666796 at last check).

### 3.6 Tracking (set up, not run)

- `tracking/cache_dets.py`: runs the unedited detector once per frame on a MOT17 sequence and caches person detections.
- `tracking/trackers.py`: Kalman filter, Hungarian matching on IoU, SORT-style tracker, ByteTrack-style tracker. Written from scratch.
- `tracking/evaluate.py`: runs both trackers on the cache and scores them with motmetrics (IDF1, MOTA, ID switches, fragmentations).
- Not yet done: installing motmetrics, extracting MOT17-02, caching detections, running evaluation, and a synthetic sanity test of the trackers.

### 3.7 Comparison (matched budget), written, not run

- `comparison/prepare_train_subset.py`: picks 5,000 train2017 images (seed 0), downloads them, and writes `annotations/train_subset.json`.
- `comparison/finetune_head.py`: fine-tunes only the SSDLite heads for a fixed time (default 30 min, batch 8, SGD lr 0.005). Backbone frozen, backbone BatchNorm kept in eval mode.
  Output: `comparison/results/finetuned_head.pt`, `comparison/results/finetune_summary.json`.
- `comparison/compare_heldout.py`: scores the unchanged model, the fine-tuned model, and one edit on the same held-out images,
  in 50 random paired subsets of 500 images. Reports mean AP, the gain over no-change, and how often each arm wins.
  Output: `comparison/results/comparison_heldout.json`.
- Budget caveat: the fine-tune arm has a fixed time budget. The edit search's time is wall-clock and was not planned to match. Report both.

## 4. Literature checked

- Weight-space programming paper, arXiv 2611.09382 ("Exploring Weight-Space Programming"). Studies LLMs (Qwen3.5 0.8B and 9B), 16 editing trajectories.
  Localized edits (1,023 parameters) gave up to +29 points on MATH-500, but outcomes are uneven and 6 of 16 runs kept the original weights.
  Official repo: github.com/WSP-Scope/WSP-Scope-Project (not inspected).
  Note: no weight-space study on object detectors was found.
- SSDLiteX, Applied Sciences 13(21), 12001 (2023), doi 10.3390/app132112001. CC BY 4.0.
  Read from the user's copy at `/home/aryan/Downloads/applsci-13-12001.pdf` (9 pages). Verified facts:
  - Base: MobileNetV2 + SSDLite, input 320x320, MS COCO. Their own baseline (C0, original MobileNetV2) = AP 21.06 (Table 4).
  - Changes, in their configs C1–C5 (Table 3):
    - C1: use SSD's prior-box sizes/aspect ratios, and add detection from the 1/8-scale map.
    - C2: 256 output channels on the last auxiliary layer; no-padding stride-2 convs.
    - C3: pooling instead of strided conv. C4: add an fc6-style layer (dilated 3x3, depthwise+pointwise).
    - C5: auxiliary stage becomes depthwise 3x3 + 1x1 conv (Section 3.5, Figure 3c).
    - "More 1/8 layers" backbone: the stride-2 step from 1/8 to 1/16 moves from the 4th to the 5th bottleneck sequence (Table 2). Same blocks, same number of parameters (4.28M in Table 6), different stride placement.
  - Overall AP (Table 4): original backbone C0 21.06 → C5 21.52. More-1/8 backbone C0 21.73 → C5 22.86 (+1.13 over its own C0; paper's headline is about +1.5 on small objects).
  - Small objects (Table 5, AP_small):
    - Original + C0: 0.024
    - Original + C5 (head change only): **0.021** (lower)
    - More-1/8 + C0: 0.024
    - More-1/8 + C5 (both changes): **0.039** (+0.015)
    - AP_medium 0.156 → 0.187 and AP_large 0.384 → 0.390 for the same comparison (More-1/8 + C5 vs Original + C0).
  - Parameters: C0 4.28M (original) vs C5 4.09M; More-1/8 C5 4.15M. Computation rises from 0.79 to 1.29 GMAC.
  - Training: the paper I read does NOT describe the training recipe (epochs, learning rate, frozen parts, pretrained init). The data availability statement points to github.com/HyeongjuKang/SSDLiteX, where the trained models are said to be. That repo is the place to check the recipe. Not checked yet.
  - Reading of Table 5: the small-object gain appears only when the backbone change and the head change are combined. The head change alone did not help small objects in their experiment, which argues against "head-only training reproduces it".
- TinyDet, arXiv 2304.03428. Lightweight small-object detector, 13.5 AP_s at under 1 GFLOP. Different model; architecture and backbone changes.
- MobileNetV3, arXiv 1905.02244. Source of the SSDLite-MobileNetV3 model.
- Tiny-DSOD, arXiv 1807.11013. RefineDetLite, arXiv 1911.08855. NanoDet (GitHub SuperAI520/Light-Object-Detection). Background only.
- MOT17 benchmark: Dendorfer et al., IJCV 2021 (cite this if we publish). Official site motchallenge.net.

## 5. Decisions made and why

1. Use a fixed tuning / held-out split of val2017 from the start. Reason: the first edit ideas risk fitting the images they were chosen on.
2. Use gradient-free edits only (the paper's method). Edits are scored with AP on tuning images.
3. Probes and ablation before editing. Reason: find out which layers are readable and used, so edits target something.
4. Cheap channel ranking via a one-channel-at-a-time sweep, not random subsets. The user chose this after comparing the two. Overnight run.
5. Edit type: BatchNorm scaling of one channel. Deliberately small and easy to undo. Probably too small to matter; see section 6.
6. Tracking detections are cached once, so tracker experiments do not use the GPU.
7. MOT17 extraction plan: one sequence (MOT17-02-FRCNN). Official download only, not third-party mirrors (their licence is "other").
8. Notes are saved inside the project folder, as requested, not in ~/Documents.

## 6. Open problems and risks

- The weight-edit search so far has no measurable effect. Scaling one channel's BatchNorm is a very small change. Larger or more targeted edits (for example, the detection head weights for small-object scales) may be needed.
- "Exceptional results without training" is not supported yet. The honest test is the matched-budget comparison (section 3.7).
- Architecture changes like SSDLiteX add new weights. Those weights have no learned meaning until something trains them. Copying existing weights only preserves old outputs. Whether training the heads alone can reproduce the gain is the question the head fine-tune arm answers.
- Selection bias: every choice made on the tuning split may overfit it. Only held-out results count.
- Probe sample is small (100 validation images). Controls vary from 0.42 to 0.57, so differences under about 0.05 are noise.
- The SSDLiteX numbers are unverified (see section 4).
- The Shibuya video download failed. The 1906 video has no labels, so it cannot score tracking.
- MOT17 licence is non-commercial research only.

## 6c. Results added 2026-11-29 00:40

- Edit search: resumed from 127 candidates, finished `top`, running now. Top-group tuning deltas −0.0013 to +0.0011 AP (noise). Random-search baseline: 7/160 done.
- Channel 547 is **cow** (not sheep): own AP −0.0318, share 0.16, rank 2, IoU 0.079, on the train subset. Channel 80 is **donut**, no effect. Controls: median share 0.01, largest own drop −0.0119. Tuning-split check not run.
- Pairwise interaction (tuning): 69% of 45 top pairs negative (overlap), against 20% for controls. Top channels are partly redundant.
- Flow map (tuning, 200 images): the redundant group changes features.0 by 7.9% and later layers by under 1%. Top-20 changes features.0 by 27% vs 3–7% for controls, but not more than random by features.1.
- Earlier "547 (sheep)" and "80 (orange)" leads are wrong.

## 6b. Added 2026-11-28 (evening): Goodfire article and HN thread

Source 1: "Neural Networks Are Already Clean", Nick Cammarata (Goodfire). Read at https://already-clean.goodfire.com/ by a subagent. Only the first ~80k characters are verbatim; the rest was a model summary, so the points below marked [summary] are unverified. Source 2: the Hacker News thread on it (pasted by Aryan, filtered by Claude). Mostly opinion; treat as commentary only.

What it claims: the classic polysemanticity examples were misread. The "cat/car" neuron is a V-shape (pointed vs round) neuron; the "dog/car" circuit is generalized pose neurons. The author says superposition should be "far down the list" of explanations.

What it does NOT establish (the author's own words): no superposition circuit found in a real network since his original error; the Qwen3-32B split (about 90% / 7% / 2–4%) is "preliminary"; the claim that weak activations are mostly generalization is "I think", not a result. Our notes should keep the same caution.

Lessons for our work:
1. **Label validity.** Our dissection labels (e.g. features.0 channels 547 and 80 as sheep/orange) can be shape or pose detectors shared across categories. Check every label against shape-only and texture-only cases before reporting it.
2. **Checks to use on the detector** (adapted from the essay; the essay tested ImageNet classifiers, not detectors):
   - Negative pole: what does the channel suppress? Strong negatives matter, not only the top positives.
   - Upstream inputs and downstream readers: which earlier channels feed it, and which heads read it?
   - New-group test: propose the shared pattern, then test it on new images that share the pattern but not the category.
   - Checkpoint tracking: how a channel forms over training. (We have no early checkpoints for SSDLite, so this one needs a re-run or is dropped.)
3. **"Legible" is not "used".** The thread's strongest point. The ablation and edit results are the used-test; the dissection label alone is not evidence of use.
4. **Scope claims to the tuning split** until the held-out test is run once.
5. **Direction edits** (steering vectors) are an alternative to single-channel edits. Only worth trying if channel edits stay within ±0.001 AP.

Change to next step 3 (small objects): first, check whether the top small-object channels in `detector/results/dissection_features0_tune.json` also respond to large objects with the same shape. If they do, they are probably shape detectors, and small-object AP probably has to be fixed in later layers or heads.

Also recorded since 13:45:
- `detector/dissect.py` crashed with `KeyError: 0` at line 119–120. Cause: torchvision's SSD backbone returns an `OrderedDict` keyed "0"–"5", not a list. Fix: `sources = list(model.backbone(il.tensors).values())`. The fixed script was started by Aryan (not verified to finish at the time of writing).
- `detector/results/edit_search_log.txt` shows the search finished the `top` group, then was stopped by a HUP signal. `edit_search_result.json` was NOT written; only `edit_search_partial.json` (13:56) exists. Resume before reading any result.
- New files: `notes/research_track.md` (literature on superposition, SAEs, and polysemantic channels in CNNs; a gap noted for detection architectures), `notes/PROJECT_GUIDE.pdf`, `notes/experiments_explained.pdf`.

## 7. Next steps, in order

1. Wait for the edit search to finish. Read `detector/results/edit_search_log.txt` and `detector/results/edit_search_result.json`.
2. If the user supplies the SSDLiteX PDF path, read it and record its architecture change, training setup and ablation numbers here.
3. Extract MOT17-02:
   `cd ~/data/mot17 && unzip -q MOT17.zip "train/MOT17-02-FRCNN/*"`
   Then delete `~/data/video/shibuya_crossing.webm` (0 bytes).
4. Install motmetrics:
   `cd ~/Repos/wsp-replication && UV_HTTP_TIMEOUT=900 uv pip install --python .venv/bin/python motmetrics`
5. Build the tracking evaluation: `.venv/bin/python tracking/cache_dets.py --seq ~/data/mot17/train/MOT17-02-FRCNN`,
   then `.venv/bin/python tracking/evaluate.py --seq ~/data/mot17/train/MOT17-02-FRCNN`.
   Test the trackers on a synthetic scene first (a small script; no dependencies beyond numpy and scipy).
6. Matched-budget comparison, in this order (never run on the GPU at the same time as another GPU job):
   a. `.venv/bin/python comparison/prepare_train_subset.py --n 5000`
   b. `.venv/bin/python comparison/finetune_head.py --minutes 30`
   c. `.venv/bin/python comparison/compare_heldout.py --finetune comparison/results/finetuned_head.pt --edit-channel <C> --edit-factor <F>`
   Use `<C>` and `<F>` from the edit search result.
7. Deeper search, only if step 6 shows edits can matter: edit detection-head weights for the small-object scales, not only BatchNorm of one channel.
8. Publish nothing outward (no GitHub, no sharing) until the held-out comparison is done and the result is clear.

## 8. Commands cheat sheet

```bash
cd ~/Repos/wsp-replication

# baseline (already run)
.venv/bin/python detector/baseline_eval.py --split tune
.venv/bin/python detector/baseline_eval.py --split test

# probes, ablation, sweep (already run)
.venv/bin/python detector/probe_layers.py
.venv/bin/python detector/ablate_layers.py
.venv/bin/python detector/sweep_features0.py

# edit search (running; resumes from saved progress if restarted)
nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="features0 edit search" \
  .venv/bin/python detector/weight_edit_search.py > detector/results/edit_search_log.txt 2>&1 &
tail -f detector/results/edit_search_log.txt
pkill -f weight_edit_search.py      # stop it

# tracking (after step 3 and 4 above)
.venv/bin/python tracking/cache_dets.py --seq ~/data/mot17/train/MOT17-02-FRCNN
.venv/bin/python tracking/evaluate.py --seq ~/data/mot17/train/MOT17-02-FRCNN
```

## 9. Notes and skills

- `notes/detector_notes.pdf` (+ `.html`): detector concepts, results through the sweep, known limits, self-check.
- `notes/tracking_notes.pdf` (+ `.html`): how multi-object tracking works (Kalman, Hungarian matching, SORT, DeepSORT, ByteTrack, re-ID, metrics), self-check.
- `notes/PROGRESS.md`: this file.
- Skill: `~/.claude/skills/detector-wsp/SKILL.md`, which points to this file.
