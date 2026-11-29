"""Flow map that includes the detection heads (fixes the gap in research/flow_map.py).

The detector's heads read all six backbone maps directly, including features.0. So for features.0,
the heads are its real downstream. This script zeroes the same configurations as flow_map.py and
measures how much each head's output changes, per source map:
  cls_rel  : relative change of the classification logits produced from that source
  reg_rel  : relative change of the box-regression outputs produced from that source

Per-source head outputs come from model.head.classification_head.module_list[i] and
model.head.regression_head.module_list[i], which are applied to backbone source i.

Configurations (same as flow_map.py):
  redundant, member_255, member_229, member_43, member_173, top20, control_0..control_3

Tuning images only (first 200).

Usage:
  .venv/bin/python research/flow_with_heads.py
"""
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

DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
SWEEP = DET / "results/features0_sweep_tune.json"
N_IMAGES = 200
BATCH = 8
REDUNDANT = [255, 229, 43, 173]
SOURCES = ["0", "1", "2", "3", "4", "5"]
NAMES = ["features.0", "features.1", "extra.0", "extra.1", "extra.2", "extra.3"]
SEED = 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"][:N_IMAGES]

    batches = []
    for start in range(0, len(ids), BATCH):
        imgs = []
        for iid in ids[start:start + BATCH]:
            info = coco.loadImgs(iid)[0]
            imgs.append(read_image(str(ROOT / "val2017" / info["file_name"]),
                                   mode=ImageReadMode.RGB).to(device).float() / 255.0)
        il, _ = model.transform(imgs)
        batches.append(il.tensors)

    C0 = 672
    state = {"mask": None}

    def apply_mask(m, i, o):
        return o * state["mask"].view(1, -1, 1, 1)

    model.backbone.features[0].register_forward_hook(apply_mask)

    cls_heads = model.head.classification_head.module_list
    reg_heads = model.head.regression_head.module_list

    def forward_all(zeroed):
        m = torch.ones(C0, device=device)
        if zeroed:
            m[list(zeroed)] = 0.0
        state["mask"] = m
        outs = []
        with torch.no_grad():
            for x in batches:
                feats = list(model.backbone(x).values())
                cls = [cls_heads[i](feats[i]) for i in range(len(feats))]
                reg = [reg_heads[i](feats[i]) for i in range(len(feats))]
                outs.append({"cls": cls, "reg": reg})
        return outs

    base = forward_all([])

    ranking = json.loads(SWEEP.read_text())["ranking"]
    top20 = [r["channel"] for r in ranking[:20]]
    low = [r["channel"] for r in ranking[100:]]
    rng = np.random.default_rng(SEED)
    configs = {"redundant": REDUNDANT}
    for ch in REDUNDANT:
        configs[f"member_{ch}"] = [ch]
    configs["top20"] = top20
    for k in range(4):
        configs[f"control_{k}"] = [int(x) for x in rng.choice(low, size=4, replace=False)]

    results = {}
    for name, chans in configs.items():
        new = forward_all(chans)
        per_source = {}
        for i, lname in enumerate(NAMES):
            row = {}
            for kind in ["cls", "reg"]:
                num = 0.0
                den = 0.0
                for b, nw in zip(base, new):
                    a0 = b[kind][i].flatten(1)
                    a1 = nw[kind][i].flatten(1)
                    num += float((a1 - a0).norm(dim=1).sum())
                    den += float(a0.norm(dim=1).sum())
                row[f"{kind}_rel"] = num / (den + 1e-9)
            per_source[lname] = row
        results[name] = {"channels": chans, "heads": per_source}
        print(f"{name:<12} " + "  ".join(
            f"{ln}:cls{per_source[ln]['cls_rel']:.3f}/reg{per_source[ln]['reg_rel']:.3f}"
            for ln in NAMES), flush=True)

    out = {"weights": str(weights), "split": "tune", "images": len(ids), "sources": NAMES,
           "configs": results}
    out_file = OUT / "flow_with_heads_tune.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
