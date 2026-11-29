---
name: detector-wsp
description: Use when Aryan continues the object-detector weight-space and interpretability work in ~/Repos/wsp-replication (SSDLite MobileNetV3 on COCO). Covers edit searches, planted-fault repair, discovery test, dissection, sparse autoencoders, interaction and flow tests, the features.0 atlas, tracking on MOT17, and the matched-budget comparison. Resumes progress, gives the next command, and enforces the tuning vs held-out rule.
---

# Detector weight-space and interpretability project

Project: `~/Repos/wsp-replication`. Read these first, in this order:
1. `notes/Test_Run_Guide.pdf`: every test, its command, time, output and how to read it.
2. `research/QUEUE.md`: the run queue with status.
3. `notes/PROJECT_GUIDE.pdf` and `notes/Understanding_the_Detector.pdf`: full background.
4. `notes/PROGRESS.md`: older log (up to 13:40 on 2026-11-28), kept for history.

## Rules (non-negotiable)

- **Aryan runs every GPU experiment himself.** Claude gives commands only and never starts a job. A pattern-based kill that stops Aryan's own processes counts as a breach. Claude has breached this rule once (ran `dissect.py` to test a fix).
- **Never sabotage or silently alter his research.** Do not kill, restart, overwrite or change his runs, data or results without asking. Flag problems and ask. (Saved as memory `feedback-no-sabotage-research`.)
- Choose every edit, ranking, threshold and label on the **tuning split** only. Score the **held-out split** once, for a single final choice.
- Report every result against its control (random channels, shuffled or shifted nulls, random searches). Differences under about 0.001 AP on 500 images are noise.
- Negative results are findings. Report them, do not drop them.
- Explain concepts top-down, with analogies and self-checks (Aryan's preference).

## Environment

- `.venv` with torch 2.5.1+cu121, torchvision 0.20.1, pycocotools 2.0.11, motmetrics (installed), scipy.
- GPU: RTX 3050 Laptop, 4 GB. Run one GPU job at a time.
- Long runs: `nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="<name>" .venv/bin/python <script> > <log> 2>&1 &`
- Data: COCO val2017 (`~/data/coco`), tuning = 500 images, held-out = 1,000, disjoint (seed 0). Train subset of 5,000 images at `~/data/coco/train_subset` with `annotations/train_subset.json`. MOT17 zip at `~/data/mot17/MOT17.zip` (not extracted).

## Baseline

Unedited SSDLite320 MobileNetV3 (COCO_V1): tuning AP **0.2458** (APs 0.018), held-out AP **0.2184** (APs 0.012).

## Results so far (all tuning unless stated)

**Early diagnosis**
- Probes: early layers read person and small-object information best (AUC 0.90 to 0.99); extra.3 weakest.
- Ablation (10% of channels): features.0 −0.026 AP; other layers under 0.006.
- Channel sweep (all 672 features.0 channels): top 20 together → 0.182; 20 random → 0.237.
- Geometry: distributed code (per-location Hoyer 0.31; 87 components for 90% variance; median pairwise |r| 0.08).

**Edits**
- Structured BatchNorm edit search: 160 candidates done. Best tuning +0.0013 (channel 146, ×1.5). Held-out 0.2184 → 0.2192 (+0.0009): noise.
- Random-search baseline: 160 candidates done. `research/compare_searches.py`: structured mean −0.00004, max +0.0013; random mean +0.00004, max +0.00071. Random held-out −0.00014. **No separation.**
- Direction removal on features.0 (`research/direction_removal_features0.py`): fold check passed (0.2457 vs 0.2458). Best pca_3 α0.2 +0.0011 (noise). pca_4 α0.2 −0.0028 (only real loss). Random directions within ±0.0006.
- Planted-fault repair (first version, 8 channels, outlier ×50): direction fault recovered fully by the known direction (+1.00 vs random −0.01). Outlier too easy (random resets +0.94). Dead fault too weak (cost 0.00–0.011 AP). Harder version is in the queue.

**Interaction, flow, sparse autoencoders, labels**
- Pairwise interaction (top 10, tuning): 69% redundant. Composition test (top 15 + 10 controls, `research/results/atlas_composition.jsonl`): top 105 pairs median −0.0004, 68% redundant; controls median +0.0003, 20% redundant. Strongest redundancy: 255+229 (singles 0.020, joint 0.005).
- Flow (backbone only, `flow_map_tune.json`): redundant group changes features.0 by 0.079 but later layers by under 0.01. Random groups propagate more.
- Flow with heads (`flow_with_heads_tune.json`): redundant group changes features.0 box regression by 0.29, classification by 0.016. Random groups change the later heads 0.03–0.17.
- Right-sizing (`right_sizing_tune.json`, zeroing outputs): features.0 keep50 −0.095 (ranked) vs −0.119 (random); features.0 removed → AP near 0. features.1 keep50 −0.016 vs −0.046 random. extra.2 and extra.3 removed: −0.0008 and −0.0009 (noise level). Overall AP only; large-object AP not measured.
- Dissection (features.0, tuning, `dissect_features0_tune.json`): 214 channels above fixed cut 0.04; shifted null (`dissect_features0_tune_shiftnull.json`): 15/672 channels pass 0.04 under the shifted null (so ~7% chance-level among real labels); shuffled null: 2. Top labels: cow 83, car 63, cup 60, chair 37, person 37.
- Specificity, features.0 tuning: no better than controls.
- Specificity, features.0 train subset (`dissect_features0_train_sheep_orange.json`): channel 547 labelled cow (own −0.032, rank 2, share 0.16); channel 80 donut (no effect). Controls median share 0.01. **Not yet confirmed on tuning.**
- Specificity, features.1 tuning (`dissect_features1_tune.json`): tested median rank 20 vs controls 63 (out of 80). Leads: channel 228 sandwich (own −0.018, rank 2), 438 fire hydrant (−0.009), 111 surfboard (−0.007). Overall AP barely moves. Instance counts for these categories not yet checked.
- Sparse autoencoders (features.0, features.1, extra.0; `research/results/sae_*.json`): dead features 43–72% despite resampling. Once dead units are excluded, SAE units are not cleaner than raw channels in any setting tried (lr 3e-4, expansion 2, both). **Stop this route.**

**Atlas (features.0, 672 channels)**
- Stage 1 weights (`atlas_weights.json`): median filter norm 0.53; median concentration 0.37 (channels read many inputs). Largest-norm channels (370, 78, 535 ...) are not the most important ones: weight size does not predict importance.
- Stage 2 patches (`research/results/atlas_patches/ch_000.png` … `ch_671.png`, index `atlas_patches_index.json`): done. Channel 222 patches are mixed (brown/white animal bodies plus a yellow helmet, skier, person in red).
- Stage 3 intervention (`atlas_intervention.jsonl`, 672 channels): done in 242 minutes. Harness reproduces the sweep (channels 43, 130, 7 match). Head-output change does not track AP loss (correlation −0.09). Per-category effects are dominated by categories with 3 to 9 tuning instances (parking meter 3, scissors 6, giraffe 8): **not interpretable yet**. Use the 5,000-image train subset for category-level checks.
- Stage 4 composition: done (see above).

## Not yet run (in order: see `research/QUEUE.md` and the run guide)

1. Test 1, confirm leads on the train subset (not run):
   `.venv/bin/python detector/dissect.py --layer features.1 --data train --channels 228,438,111 --controls 20 --tag leads_f1`
   `.venv/bin/python detector/dissect.py --layer features.0 --data train --channels 547 --controls 20 --tag lead_sheep`
2. Test 2, trace detections to features.0 channels (script written, `research/trace_detection.py`, not run):
   `.venv/bin/python research/trace_detection.py --images 20`
3. Discovery test (priority, written, not run): `.venv/bin/python research/discovery_test.py`
4. Planted-fault repair, harder version (written, not run): `.venv/bin/python research/planted_fault_repair.py`
5. Test 10, tracking on MOT17-02: extract `cd ~/data/mot17 && unzip -q MOT17.zip "train/MOT17-02-FRCNN/*"`, then `tracking/cache_dets.py` and `tracking/evaluate.py` with `--seq ~/data/mot17/train/MOT17-02-FRCNN`.
6. Test 11, matched budget (not run): `comparison/finetune_head.py --minutes 30`, `comparison/finetune_editable.py --minutes 30`, then `comparison/compare_heldout.py --finetune ... --finetune-editable ... --edit-channel 146 --edit-factor 1.5` (held-out, once).
7. Test 12, new-class edit test: proposed, not built.
8. Housekeeping (ask first): delete the empty file `~/data/video/shibuya_crossing.webm`.

## Git and GitHub (pending confirmation from Aryan)

- Local git repo initialised in `~/Repos/wsp-replication`, `.gitignore` excludes `.venv/`, `__pycache__/`, `*.pt`, `*.log`, `lm_understand-logs/` (another author's log repo; do not include). `harness/` is included.
- 68 files staged, **nothing committed**, no remote.
- Before committing, ask: visibility (private recommended), repo name (e.g. `wsp-detector`), identity (personal account arison08, arison.aryan@gmail.com, per memory), and commit message. Commit trailer: `Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>`.

## Documents

- `notes/Test_Run_Guide.pdf`: run guide for all tests.
- `notes/Understanding_the_Detector.pdf`: plain-language guide (includes convolution and matrix multiplication).
- `notes/PROJECT_GUIDE.pdf`: full project guide with decisions.
- `notes/Does_Editing_a_Detector_Help.pdf`: brief for expert review (written before the atlas and the latest tests; needs an update before sharing).
- `research/paper_notes.md`: summaries of the five papers read (Fan et al.; Balestriero et al.; Wang et al. on reparameterization; Ropinski & Kranz on editability; Salem on YOLO26).

## Open questions

- Does any edit beat random at the same budget? So far: no.
- Can a single detection be traced to a small set of channels? (Test 2.)
- Are the sandwich, fire hydrant and surfboard leads real? (Test 1.)
- Does a planted fault get repaired by a search that does not know the fault? (Discovery.)
- Does the matched-budget fine-tune beat the edit? (Test 11.)
- Is extra.2 or extra.3 unneeded for large objects? (Large-object AP check, not yet run.)
