# Detector microscope (v0)

Explains one SSDLite head cell: for an image and a fixed anchor (level, row, col, type), it shows how the detector produced dx, dy, dw, dh and the person logit, and traces that back to pixels. **Tooling for milestones M2–M3** ([FOCUS](../../notes/FOCUS.md)). It makes no claims and scores nothing.

**Images.** Only COCO val2017 tuning `[0:500]` or your own uploads. Every other val2017 image is refused in code, which includes the sealed slices `[500:1500]`, `[1500:2500]` and `[4000:5000]` (see `images.py`). Uploads under `~/data/coco/`, or named like a non-tuning val2017 ID, are refused too.

**Outputs.** Everything goes under `~/vct-runs/microscope/`, never into the repository.

## Commands

From the repository root:

```fish
.venv/bin/python research/microscope_cli.py check --tag v0_smoke
.venv/bin/python research/microscope_cli.py report --tuning-index 0 --level 0 --cell 10 10 --anchor 5
.venv/bin/python research/microscope_cli.py report --upload ~/Pictures/street.jpg --level 0 --cell 8 12 --anchor 5
```

- **`report`** writes `report.html`, `data.json` (every number, including all channel terms) and `maps.npz` (pixel maps) to `~/vct-runs/microscope/reports/<image>__L<l>_r<r>_c<c>_a<a>/`.
  - `--coco-id` takes a tuning image ID.
  - `--patch`, `--stride` and `--sigma` set the occlusion (defaults: 16, 8, 4).
  - `--no-occlusion` skips the roughly 3,000 forwards.
- **`check`** runs the v0 acceptance tests and writes to `~/vct-runs/microscope/checks/<tag>/`:
  - `checks.json`
  - the channel-229 worked-example report

  It exits non-zero on any failure and never overwrites a tag.

## What each part is

| Report section | Status | How |
|---|---|---|
| 1 · Output | exact, real model | Raw offsets and logit at the fixed anchor before NMS, the person softmax score, and the decoded box. Survival comes from a re-run of torchvision's post-processing that keeps anchor indices, checked equal to `model.postprocess_detections`. If the anchor is removed, the step that removed it is named. |
| 2 · Head decomposition | exact | `Y = Σ_c W[o,c]·post_c + b`, ranked by \|term\|. Each row has its ReLU6 state (closed / open / saturated) and pre-activation. The reconstruction error is shown and must be ≤ 1e-4. Zero-ablations of the top channels go through the real head at the head post-ReLU6 site and at the same-level feature site; both are exact predictions. |
| 4 · Receptive field | exact geometry, SE gains fixed | Intervals propagated back through every spatial conv. SE pools globally, so the true dependence is the whole image. |
| 4 · Occlusion, low-pass | causal, real forward | A patch of the 320×320 transformed input is filled with the image mean, or replaced by a Gaussian-blurred copy, and the model is rerun. |
| 4 · Gradient × input | secondary, not causal | A local linearization only |

## Acceptance tests (`check`)

1. **Head reconstruction** ≤ 1e-4 for every cell, anchor and level of the 4 smoke images (the first 4 tuning images). The same check covers:
   - the flattened anchor order
   - post equal to clamp(pre)
   - agreement with `head_channel_map.forward_image`
2. **Post-processing** with anchor indices equals torchvision's.
3. **Zero-ablation** changes the output by exactly the predicted head term (≤ 1e-4), at both sites.
4. **Level-0 receptive fields** equal `spatial_trace_runner.geometry.Geometry`.
5. **Randomization cascade:** readout, then head depthwise, then the level's producing conv. Head terms and occlusion maps must have |Spearman| < 0.5 against the trained model. Gradient maps are reported but not gated.
6. **Channel-229 worked example**, at the first tuning image with a level-0 type-5 matched-person cell where 229's reg ReLU6 is open:
   - its readout equals STATUS's −0.109, −0.079, +1.165, +0.863
   - the type-5 anchor is about 37 × 111 px
   - `shortlist_fresh_test.Circuit.explicit` agrees with the real head
   - ablating 229 moves the outputs by its predicted term

## Reused, not modified

- **`head_channel_map`:** `readout`, `head_blocks`, `tuning_ids`, `forward_image`, `spearman`, tolerances.
- **`shortlist_fresh_test.Circuit`:** the folded level-0 path, used as a cross-check.
- **`spatial_trace_runner.geometry.Geometry`:** a receptive-field cross-check.
- **`shared_exec.hooks.hooks_left`:** checks that no hook is left behind.

## Layout

| File | Role |
|---|---|
| `images.py` | tuning-only guard and uploads |
| `forward.py` | model, captured forward, anchor addressing, post-processing with indices |
| `head.py` | exact head decomposition and whole-image errors |
| `pixels.py` | receptive field, occlusion, gradient |
| `intervene.py` | head-site ablations with exact predictions |
| `explain.py` | one cell explanation with its checks |
| `report.py` | HTML, JSON, NPZ |
| `checks.py` | acceptance tests |

Still to come:
- **v1:** upstream decomposition and channel identity cards
- **v2:** interactive viewer and interventions
