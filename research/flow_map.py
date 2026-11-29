"""Step 1 of the information-flow study: how zeroing channels in features.0 propagates to every
later layer of the detector, on TUNING images. No AP scoring here, only activations.

For each configuration (a set of features.0 channels zeroed together), we record for every
downstream layer (features.1, extra.0 ... extra.3):
  rel_change : mean over images of ||a - a_base|| / ||a_base|| for that layer's whole map
  top        : the 5 downstream channels whose mean |change| is largest, with the change and their
               baseline mean activation (to tell "changed a lot" from "barely active")

Configurations:
  redundant   : the group 255, 229, 43, 173 zeroed together (from the pairwise-interaction test)
  member_*    : each of those four channels alone
  top20       : the 20 top sweep channels together
  control_k   : four random groups of 4 channels from sweep ranks 100+ (the "unrelated" baseline)

The held-out split is never touched.

Usage:
  .venv/bin/python research/flow_map.py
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

    # batches of normalised 320x320 inputs, kept on the device
    batches = []
    with torch.no_grad():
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

    def forward_all(zeroed):
        m = torch.ones(C0, device=device)
        if zeroed:
            m[list(zeroed)] = 0.0
        state["mask"] = m
        outs = []
        with torch.no_grad():
            for x in batches:
                o = model.backbone(x)
                outs.append({s: o[s].detach() for s in SOURCES})
        return outs

    base = forward_all([])

    # configurations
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
        per_layer = {}
        for s, lname in zip(SOURCES, NAMES):
            rel_sum = 0.0
            n = 0
            chan_change = None
            base_mean = None
            for b, nw in zip(base, new):
                a0 = b[s]
                a1 = nw[s]
                flat0 = a0.flatten(1)
                flat1 = a1.flatten(1)
                rel = ((flat1 - flat0).norm(dim=1) / (flat0.norm(dim=1) + 1e-9))
                rel_sum += float(rel.sum())
                n += rel.numel()
                d = (a1 - a0).abs().mean(dim=(0, 2, 3))           # per channel
                bm = a0.abs().mean(dim=(0, 2, 3))
                chan_change = d if chan_change is None else chan_change + d
                base_mean = bm if base_mean is None else base_mean + bm
            chan_change = (chan_change / len(base)).cpu().numpy()
            base_mean = (base_mean / len(base)).cpu().numpy()
            order = np.argsort(-chan_change)[:5]
            per_layer[lname] = {
                "rel_change": rel_sum / n,
                "top": [{"channel": int(c), "mean_abs_change": float(chan_change[c]),
                         "baseline_mean_abs": float(base_mean[c])} for c in order],
            }
        results[name] = {"channels": chans, "layers": per_layer}
        print(f"{name:<12} " + "  ".join(f"{ln}:{per_layer[ln]['rel_change']:.3f}" for ln in NAMES),
              flush=True)

    out = {"weights": str(weights), "split": "tune", "images": len(ids), "redundant": REDUNDANT,
           "layers": NAMES, "configs": results}
    out_file = OUT / "flow_map_tune.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
