"""Baseline for the COCO-pretrained SSDLite MobileNetV3 detector.

Does two things on a fixed val2017 subset:
  1. COCO mAP (pycocotools) with the pretrained weights, unmodified.
  2. Compact per-layer activation summaries of the backbone (mean, std,
     dead-channel fraction). No raw tensors are saved.

Usage:
  .venv/bin/python detector/baseline_eval.py --split tune
  .venv/bin/python detector/baseline_eval.py --split test   # run once, at the end
"""
import argparse
import json
import random
from pathlib import Path

import torch
import torchvision
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

PERSON_ID = 1  # COCO category id for "person"


def make_split(coco, n_tune, n_test, seed):
    """Disjoint tuning and held-out sets from val2017.

    Tuning images are used to pick edits. Held-out images are touched only
    to confirm a final edit. The tuning set is the same 500 images the
    original baseline used, since the shuffle is unchanged.
    """
    ids = sorted(coco.getImgIds())
    random.Random(seed).shuffle(ids)
    return {
        "tune": ids[:n_tune],
        "test": ids[n_tune:n_tune + n_test],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(Path.home() / "data/coco"))
    p.add_argument("--split", choices=["tune", "test"], default="tune")
    p.add_argument("--n-tune", type=int, default=500)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = p.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()

    coco = COCO(str(root / "annotations/instances_val2017.json"))
    img_ids = make_split(coco, args.n_tune, args.n_test, args.seed)[args.split]

    # --- activation hooks on backbone stages ---------------------------------
    stats = {}  # layer -> running sums over images
    person_stats = {}
    hooks = []

    def make_hook(name):
        def hook(_mod, _inp, outp):
            if not torch.is_tensor(outp) or outp.dim() != 4:
                return
            # outp: (B, C, H, W) -> per-image channel means
            ch_abs = outp.abs().mean(dim=(2, 3))       # (B, C)
            s = stats.setdefault(name, {"sum": 0.0, "sq": 0.0, "n": 0,
                                        "chan_abs": torch.zeros(outp.shape[1], device=device)})
            s["sum"] += outp.sum().item()
            s["sq"] += (outp ** 2).sum().item()
            s["n"] += outp.numel()
            s["chan_abs"] += ch_abs.sum(0)
            s["imgs"] = s.get("imgs", 0) + outp.shape[0]
        return hook

    # SSDLite backbone = `features` (2 blocks, the first two detection maps)
    # plus `extra` (4 blocks, the remaining detection maps). Hook both groups.
    for i, block in enumerate(model.backbone.features):
        hooks.append(block.register_forward_hook(make_hook(f"backbone.features.{i}")))
    for i, block in enumerate(model.backbone.extra):
        hooks.append(block.register_forward_hook(make_hook(f"backbone.extra.{i}")))

    # --- inference -------------------------------------------------------------
    detections = []
    person_present = {}  # img_id -> bool

    with torch.no_grad():
        for start in range(0, len(img_ids), args.batch):
            batch_ids = img_ids[start:start + args.batch]
            imgs, metas = [], []
            for iid in batch_ids:
                info = coco.loadImgs(iid)[0]
                img = read_image(str(root / "val2017" / info["file_name"]),
                                 mode=ImageReadMode.RGB).to(device)
                imgs.append(preprocess(img))
                metas.append(iid)
                ann_cats = {a["category_id"] for a in coco.loadAnns(coco.getAnnIds(imgIds=iid))}
                person_present[iid] = PERSON_ID in ann_cats
            outs = model(imgs)
            for iid, img_t, o in zip(metas, imgs, outs):
                info = coco.loadImgs(iid)[0]
                h0, w0 = info["height"], info["width"]
                h1, w1 = img_t.shape[-2:]
                boxes = o["boxes"].cpu()
                # boxes are in the preprocessed image frame; rescale to original
                boxes[:, [0, 2]] *= w0 / w1
                boxes[:, [1, 3]] *= h0 / h1
                for b, s, l in zip(boxes.tolist(), o["scores"].tolist(), o["labels"].tolist()):
                    x1, y1, x2, y2 = b
                    detections.append({
                        "image_id": iid,
                        "category_id": int(l),
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(s),
                    })

    for h in hooks:
        h.remove()

    # --- mAP -------------------------------------------------------------------
    if detections:
        coco_dt = coco.loadRes(detections)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": [], "annotations": [], "categories": coco.dataset["categories"]}
        coco_dt.createIndex()
    ev = COCOeval(coco, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
    metrics = {n: round(float(ev.stats[i]), 4) for i, n in enumerate(names)}

    # --- compact activation summary -------------------------------------------
    layer_summary = {}
    for name, s in stats.items():
        n = s["n"]
        mean = s["sum"] / n
        var = s["sq"] / n - mean ** 2
        chan_abs = (s["chan_abs"] / s["imgs"]).cpu()
        dead = float((chan_abs < 1e-3).float().mean())
        layer_summary[name] = {
            "mean": round(mean, 4),
            "std": round(max(var, 0.0) ** 0.5, 4),
            "channels": int(chan_abs.numel()),
            "dead_channel_frac": round(dead, 4),
        }

    result = {
        "weights": str(weights),
        "split": args.split,
        "n_images": len(img_ids),
        "seed": args.seed,
        "device": str(device),
        "coco_metrics": metrics,
        "person_images": sum(person_present.values()),
        "layers": layer_summary,
    }
    out_file = out / f"baseline_{args.split}.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(json.dumps({"split": args.split, "coco_metrics": metrics, "saved": str(out_file)}, indent=2))


if __name__ == "__main__":
    main()
