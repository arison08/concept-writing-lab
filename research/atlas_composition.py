"""Stage 4 of the atlas: composition. How do channels combine?

Reads the single-channel losses from research/results/atlas_intervention.jsonl (stage 3), takes the
N most important channels by overall AP loss, and measures every pair jointly:
  interaction_ij = joint_loss_ij - (single_i + single_j)
    ~0       : additive (independent contributions)
    negative : redundant (joint loss smaller than the sum)
    positive : synergistic (joint loss larger than the sum)
Control: random pairs among low-importance channels (ranks 100+), with the same measurement.

Each pair is one full tuning evaluation (about 30 s). N = 15 gives 105 pairs plus 10 controls,
about 1 hour. Resumable: appends to research/results/atlas_composition.jsonl.

Requires stage 3 to be finished for at least the top channels.

Usage:
  .venv/bin/python research/atlas_composition.py --top 15 --controls 10
"""
import argparse
import contextlib
import io
import itertools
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

DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
ATLAS = OUT / "atlas_intervention.jsonl"
JSONL = OUT / "atlas_composition.jsonl"
C0 = 672
BATCH = 8
SEED = 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--controls", type=int, default=10)
    args = p.parse_args()

    atlas = {}
    for line in ATLAS.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            atlas[r["channel"]] = r["overall_AP"]
    if len(atlas) < C0:
        print(f"warning: atlas has {len(atlas)} of {C0} channels; top channels must be present")
    ranking = sorted(atlas, key=lambda c: atlas[c])  # lowest AP first = most important
    top = ranking[:args.top]
    rng = np.random.default_rng(SEED)
    low_pool = ranking[100:]
    controls = [tuple(int(x) for x in rng.choice(low_pool, size=2, replace=False))
                for _ in range(args.controls)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"]

    imgs_all = []
    for iid in ids:
        info = coco.loadImgs(iid)[0]
        imgs_all.append((iid, read_image(str(ROOT / "val2017" / info["file_name"]),
                                         mode=ImageReadMode.RGB).to(device).float() / 255.0))

    block = model.backbone.features[0]
    state = {"mask": None}

    def apply_mask(m, i, o):
        if state["mask"] is None:
            return None
        return o * state["mask"].view(1, -1, 1, 1)

    block.register_forward_hook(apply_mask)

    def overall_ap(zeroed):
        m = torch.ones(C0, device=device)
        if zeroed:
            m[list(zeroed)] = 0.0
        state["mask"] = m if zeroed else None
        dets = []
        with torch.no_grad():
            for start in range(0, len(imgs_all), BATCH):
                chunk = imgs_all[start:start + BATCH]
                outs = model([im for _, im in chunk])
                for (iid, _), o in zip(chunk, outs):
                    for b, s, l in zip(o["boxes"].tolist(), o["scores"].tolist(), o["labels"].tolist()):
                        x1, y1, x2, y2 = b
                        dets.append({"image_id": iid, "category_id": int(l),
                                     "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
        state["mask"] = None
        if not dets:
            return 0.0
        ev = COCOeval(coco, coco.loadRes(dets), "bbox")
        ev.params.imgIds = ids
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        return float(ev.stats[0])

    base_ap = overall_ap(None)
    print(f"baseline tune AP {base_ap:.4f}", flush=True)

    done = set()
    if JSONL.exists():
        for line in JSONL.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add(tuple(r["pair"]))
    pairs = [(a, b, "top") for a, b in itertools.combinations(top, 2)]
    pairs += [(a, b, "control") for a, b in controls]
    for a, b, group in pairs:
        key = (min(a, b), max(a, b))
        if key in done:
            continue
        single_a = base_ap - atlas[a]   # atlas stores the AP with the channel zeroed
        single_b = base_ap - atlas[b]
        joint = base_ap - overall_ap([a, b])
        row = {"pair": [a, b], "group": group, "single_sum": single_a + single_b,
               "joint_drop": joint, "interaction": joint - (single_a + single_b),
               "baseline_AP": base_ap}
        with open(JSONL, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{group:<8} ({a:>3},{b:>3})  singles {single_a + single_b:+.4f}  joint {joint:+.4f}  "
              f"interaction {row['interaction']:+.4f}", flush=True)
    print(f"done: {JSONL}")


if __name__ == "__main__":
    main()
