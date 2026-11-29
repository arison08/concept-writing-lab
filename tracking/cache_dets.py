"""Run the (unedited) SSDLite detector once on every frame of a MOT17 sequence
and save the person detections to JSON. Trackers then read this cache, so
tracker experiments run on the CPU in seconds and never touch the GPU.

Keeps every person detection with score >= 0.01 (low scores are needed by
ByteTrack's second association step).

Usage:
  .venv/bin/python tracking/cache_dets.py --seq ~/data/mot17/train/MOT17-02-FRCNN
"""
import argparse
import json
from pathlib import Path

import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)

PERSON_LABEL = 1  # COCO id for "person"
OUT = Path(__file__).parent / "results"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", required=True, help="path to a MOT17 sequence folder")
    args = p.parse_args()

    seq = Path(args.seq).expanduser()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights, score_thresh=0.01).to(device).eval()

    frames = sorted((seq / "img1").glob("*.jpg"))
    dets = {}
    with torch.no_grad():
        for i, fpath in enumerate(frames, start=1):
            # raw image: the model's own transform resizes internally and maps
            # boxes back to the original 1920x1080 frame
            img = read_image(str(fpath), mode=ImageReadMode.RGB).to(device).float() / 255.0
            out = model([img])[0]
            keep = out["labels"] == PERSON_LABEL
            boxes = out["boxes"][keep].cpu().tolist()
            scores = out["scores"][keep].cpu().tolist()
            dets[i] = [[*b, s] for b, s in zip(boxes, scores)]
            if i % 100 == 0 or i == len(frames):
                print(f"frame {i}/{len(frames)}  persons {len(dets[i])}", flush=True)

    name = seq.name
    out_file = OUT / f"dets_{name}.json"
    out_file.write_text(json.dumps({"sequence": name, "weights": str(weights),
                                    "image_size": [1920, 1080], "dets": dets}))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
