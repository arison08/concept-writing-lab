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

The far-background analysis selects annotated background at distance ≤ −24 px, then splits eligible images using seed 0 and matches within images. Use the same helper for downstream reanalysis. Treat its unscored validation half as reserved. Verify actual IDs before registering a new split. COCO train2017 dissection uses a separate 5,000-image subset.

## Resume the current detector experiment

Smoke test the upstream contribution diagnostic and inspect its numerical reconstruction before drawing conclusions.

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
