"""Matched-budget comparison on the HELD-OUT test split.

Arms:
  noop      the pretrained model, unchanged
  finetune  heads fine-tuned for a fixed time (comparison/finetune_head.py)
  edit      one weight edit: BatchNorm gamma and beta of one features.0 channel scaled
            by a factor (the choice comes from the edit search, made on tuning images)

Each arm is scored on the same held-out images. To get error bars, we draw many
random subsets of the held-out images (the same subsets for every arm) and compute
AP on each. Paired differences against noop show whether an arm's gain is
consistent or just noise.

Usage:
  .venv/bin/python comparison/compare_heldout.py \
      --finetune comparison/results/finetuned_head.pt \
      --edit-channel 222 --edit-factor 1.5
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).parent.parent / "detector"))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"


def get_detections(model, preprocess, coco, img_ids, device):
    dets = []
    with torch.no_grad():
        for start in range(0, len(img_ids), 8):
            batch = img_ids[start:start + 8]
            imgs, infos = [], []
            for iid in batch:
                info = coco.loadImgs(iid)[0]
                img = read_image(str(ROOT / "val2017" / info["file_name"]),
                                 mode=ImageReadMode.RGB).to(device)
                imgs.append(preprocess(img))
                infos.append((iid, info))
            outs = model(imgs)
            for (iid, info), img_t, o in zip(infos, imgs, outs):
                h0, w0 = info["height"], info["width"]
                h1, w1 = img_t.shape[-2:]
                boxes = o["boxes"].cpu()
                boxes[:, [0, 2]] *= w0 / w1
                boxes[:, [1, 3]] *= h0 / h1
                for b, s, l in zip(boxes.tolist(), o["scores"].tolist(), o["labels"].tolist()):
                    x1, y1, x2, y2 = b
                    dets.append({"image_id": iid, "category_id": int(l),
                                 "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    return dets


def ap_on_subsets(coco, dets, subsets):
    """AP (0.5:0.95) for each image subset, using one loaded result set."""
    if not dets:
        return [0.0] * len(subsets)
    coco_dt = coco.loadRes(dets)
    vals = []
    for sub in subsets:
        ev = COCOeval(coco, coco_dt, "bbox")
        ev.params.imgIds = sub
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        vals.append(float(ev.stats[0]))
    return vals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--finetune", default=None, help="state dict from finetune_head.py")
    p.add_argument("--finetune-editable", default=None,
                   help="state dict from finetune_editable.py (editability-training arm)")
    p.add_argument("--edit-channel", type=int, default=None)
    p.add_argument("--edit-factor", type=float, default=None)
    p.add_argument("--subsets", type=int, default=50)
    p.add_argument("--subset-size", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    test_ids = make_split(coco, 500, 1000, 0)["test"]

    # the same random subsets of held-out images for every arm
    rng = np.random.default_rng(args.seed)
    subsets = [sorted(rng.choice(test_ids, size=args.subset_size, replace=False).tolist())
               for _ in range(args.subsets)]

    arms = {}

    def fresh_model():
        m = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
        return m

    # noop
    model = fresh_model()
    arms["noop"] = get_detections(model, preprocess, coco, test_ids, device)

    # finetune
    if args.finetune:
        model = fresh_model()
        model.load_state_dict(torch.load(args.finetune, map_location=device))
        model.eval()
        arms["finetune"] = get_detections(model, preprocess, coco, test_ids, device)

    # editability-training arm
    if args.finetune_editable:
        model = fresh_model()
        model.load_state_dict(torch.load(args.finetune_editable, map_location=device))
        model.eval()
        arms["finetune_editable"] = get_detections(model, preprocess, coco, test_ids, device)

    # single BatchNorm edit
    if args.edit_channel is not None and args.edit_factor is not None:
        model = fresh_model()
        bn = model.backbone.features[0][-1][1]
        with torch.no_grad():
            bn.weight[args.edit_channel] *= args.edit_factor
            bn.bias[args.edit_channel] *= args.edit_factor
        arms["edit"] = get_detections(model, preprocess, coco, test_ids, device)

    # paired subset scores
    scores = {name: ap_on_subsets(coco, dets, subsets) for name, dets in arms.items()}
    base = np.array(scores["noop"])

    report = {"subsets": args.subsets, "subset_size": args.subset_size, "arms": {}}
    print(f"{'arm':<10}{'mean AP':>10}{'std':>9}{'gain vs noop':>16}{'wins/subsets':>16}")
    for name, vals in scores.items():
        v = np.array(vals)
        diff = v - base
        wins = int((diff > 0).sum())
        entry = {"mean_AP": float(v.mean()), "std_AP": float(v.std()),
                 "gain_mean": float(diff.mean()), "gain_std": float(diff.std()),
                 "wins": wins, "subsets": len(v)}
        report["arms"][name] = entry
        print(f"{name:<10}{v.mean():>10.4f}{v.std():>9.4f}"
              f"{diff.mean():>+10.4f} ±{diff.std():.4f}{wins:>10}/{len(v)}")

    out_file = OUT / "comparison_heldout.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
