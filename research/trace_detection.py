"""Test 2: trace individual detections back to features.0 channels.

For each of the first N tuning images:
  1. Run the unedited detector and keep its confident detections (score >= 0.5).
  2. For each features.0 channel c (all 672), zero that channel alone and run the detector again.
  3. For every baseline detection, find the matching detection in the new run (same label,
     IoU >= 0.5). Record its new score, or that it disappeared.

A channel is "needed" for a detection if removing it drops that detection's score by at least
half, or makes it disappear. Output: for each detection, the channels that are needed, ranked by
how much they hurt. This is a per-object causal trace, the single-detection version of the flow map.

Tuning split only. Light GPU use, about 10 to 20 minutes for 20 images.

Usage:
  .venv/bin/python research/trace_detection.py --images 20
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.ops import box_iou
from pycocotools.coco import COCO

DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
C0 = 672
MIN_SCORE = 0.5
KEEP_PER_IMAGE = 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=int, default=20)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights, score_thresh=0.05).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"][:args.images]

    block = model.backbone.features[0]
    state = {"mask": None}

    def apply_mask(m, i, o):
        if state["mask"] is None:
            return None
        return o * state["mask"].view(1, -1, 1, 1)

    block.register_forward_hook(apply_mask)

    def run(img, channel):
        if channel is None:
            state["mask"] = None
        else:
            m = torch.ones(C0, device=device)
            m[channel] = 0.0
            state["mask"] = m
        with torch.no_grad():
            return model([img])[0]

    traces = []
    for iid in ids:
        info = coco.loadImgs(iid)[0]
        img = read_image(str(ROOT / "val2017" / info["file_name"]),
                         mode=ImageReadMode.RGB).to(device).float() / 255.0
        base = run(img, None)
        keep = (base["scores"] >= MIN_SCORE).nonzero().flatten()[:KEEP_PER_IMAGE]
        if keep.numel() == 0:
            continue
        b_boxes = base["boxes"][keep]
        b_labels = base["labels"][keep]
        b_scores = base["scores"][keep]
        effects = {int(i): [] for i in range(keep.numel())}

        for c in range(C0):
            out = run(img, c)
            if out["boxes"].numel() == 0:
                for i in effects:
                    effects[i].append((c, 0.0))
                continue
            ious = box_iou(b_boxes, out["boxes"])                      # (kept, new)
            for i in range(keep.numel()):
                same = (out["labels"] == b_labels[i]) & (ious[i] >= 0.5)
                if same.any():
                    new_score = float(out["scores"][same].max())
                else:
                    new_score = 0.0
                effects[i].append((c, new_score))

        for i in range(keep.numel()):
            base_s = float(b_scores[i])
            hurt = sorted([(c, s) for c, s in effects[i] if s <= 0.5 * base_s], key=lambda t: t[1])
            traces.append({
                "image_id": iid, "label": int(b_labels[i]), "baseline_score": base_s,
                "box": [float(v) for v in b_boxes[i]],
                "needed_channels": [{"channel": c, "new_score": s} for c, s in hurt[:20]],
                "n_needed": len(hurt),
            })
            print(f"image {iid} label {int(b_labels[i])} score {base_s:.2f}: "
                  f"{len(hurt)} channels needed (score halved or lost)", flush=True)

    out_file = OUT / "trace_detection_tune.json"
    out_file.write_text(json.dumps({"weights": str(weights), "min_score": MIN_SCORE,
                                    "traces": traces}, indent=2))
    print(f"saved {len(traces)} traces: {out_file}")


if __name__ == "__main__":
    main()
