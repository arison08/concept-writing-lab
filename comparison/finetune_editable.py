"""Editability-training arm for the matched-budget comparison (idea from Ropinski & Kranz, 2026:
training that rehearses the edits an editor will make, so that edits are less harmful).

Same budget and setup as comparison/finetune_head.py (heads trained, backbone frozen, same images,
same time), with one difference: during training, each batch first removes a random direction from
the features.0 output, with strength alpha drawn uniformly from [0, 0.2]:
    y <- y - alpha * u (u . y)      for a random unit vector u in channel space
The heads must then still detect objects. This is "edit-ready" rehearsal in the simplest form.
Evaluation runs without any removal (the edit is not applied at test time).

Saves comparison/results/finetuned_editable.pt, which compare_heldout.py can score as an arm.

Usage:
  .venv/bin/python comparison/finetune_editable.py --minutes 30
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
C0 = 672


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
    p.add_argument("--max-alpha", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    g = torch.Generator(device="cpu").manual_seed(args.seed)

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device)
    for p_ in model.backbone.parameters():
        p_.requires_grad_(False)
    params = [p_ for p_ in model.head.parameters() if p_.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=4e-5)

    state = {"active": False, "u": None, "alpha": 0.0}

    def remove_direction(m, i, o):
        if not state["active"]:
            return None
        u = state["u"]
        coef = torch.einsum("bchw,c->bhw", o, u)           # projection onto u at each location
        return o - state["alpha"] * coef[:, None] * u[None, :, None, None]

    model.backbone.features[0].register_forward_hook(remove_direction)

    items = load_items(ROOT / "annotations/train_subset.json")
    print(f"training items: {len(items)}", flush=True)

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
            u = torch.randn(C0, generator=g)
            state["u"] = (u / u.norm()).to(device)
            state["alpha"] = float(torch.rand(1, generator=g) * args.max_alpha)
            state["active"] = True

            model.train()
            model.backbone.eval()
            losses = model(imgs, targets)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()

            step += 1
            seen += len(batch)
            if step % 50 == 0:
                print(f"step {step}  images {seen}  loss {loss.item():.3f}  "
                      f"elapsed {(time.time() - start) / 60:.1f} min", flush=True)

    state["active"] = False
    model.eval()
    out_file = OUT / "finetuned_editable.pt"
    torch.save(model.state_dict(), out_file)
    summary = {"minutes": (time.time() - start) / 60, "steps": step, "images_seen": seen,
               "batch": args.batch, "lr": args.lr, "max_alpha": args.max_alpha,
               "saved": str(out_file)}
    (OUT / "finetune_editable_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
