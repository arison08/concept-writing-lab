"""Fine-tune only the detection heads of the pretrained SSDLite, for a fixed time budget.

This is the "normal" cheap alternative to weight editing: same model, same images
source, gradients on the heads, stopped when the time budget runs out.

The backbone stays frozen, and its BatchNorm statistics are kept in eval mode.
Training images come from comparison/prepare_train_subset.py (train2017 only).

Usage:
  .venv/bin/python comparison/finetune_head.py --minutes 30
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"


def load_items(ann_file):
    data = json.loads(ann_file.read_text())
    anns = {}
    for a in data["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    items = []
    for im in data["images"]:
        if im["id"] not in anns:
            continue
        boxes, labels = [], []
        for a in anns[im["id"]]:
            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(a["category_id"])
        items.append((ROOT / "train_subset" / im["file_name"], boxes, labels))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device)

    # freeze the backbone; train only the heads
    for p_ in model.backbone.parameters():
        p_.requires_grad_(False)
    params = [p_ for p_ in model.head.parameters() if p_.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=4e-5)

    items = load_items(ROOT / "annotations/train_subset.json")
    print(f"training items: {len(items)}  trainable tensors: {len(params)}", flush=True)

    budget = args.minutes * 60
    start = time.time()
    step = 0
    seen = 0
    rng = random.Random(args.seed)

    while time.time() - start < budget:
        rng.shuffle(items)
        for i in range(0, len(items) - args.batch + 1, args.batch):
            if time.time() - start >= budget:
                break
            batch = items[i:i + args.batch]
            imgs, targets = [], []
            for path, boxes, labels in batch:
                img = read_image(str(path), mode=ImageReadMode.RGB).to(device).float() / 255.0
                imgs.append(img)
                targets.append({
                    "boxes": torch.tensor(boxes, dtype=torch.float32, device=device),
                    "labels": torch.tensor(labels, dtype=torch.int64, device=device),
                })

            model.train()
            model.backbone.eval()  # keep backbone BatchNorm statistics fixed
            losses = model(imgs, targets)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()

            step += 1
            seen += len(batch)
            if step % 50 == 0:
                elapsed = (time.time() - start) / 60
                print(f"step {step}  images {seen}  loss {loss.item():.3f}  "
                      f"elapsed {elapsed:.1f} min", flush=True)

    model.eval()
    out_file = OUT / "finetuned_head.pt"
    torch.save(model.state_dict(), out_file)
    summary = {"minutes": (time.time() - start) / 60, "steps": step, "images_seen": seen,
               "batch": args.batch, "lr": args.lr, "saved": str(out_file)}
    (OUT / "finetune_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
