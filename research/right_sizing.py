"""Right-sizing curve and depth test, with no training.

For each backbone layer (features.0, features.1, extra.0 ... extra.3):
  curve  : keep the most active 75%, 50% and 25% of its channels (ranked by mean |activation| on
           100 tuning images), zero the rest, and measure tuning AP.
  random : keep a RANDOM 50% of channels (control for the ranking).
  depth  : remove the whole layer (all channels zeroed). This is the direct test of whether a late
           layer is needed at all.

No weights change. These are removals, so they show how much each layer can lose before AP falls,
not whether a smaller trained model would match the original.

Tuning split only. Held-out is never used.

Usage:
  .venv/bin/python research/right_sizing.py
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
from ablate_layers import run_eval, ROOT  # noqa: E402

OUT = Path(__file__).parent / "results"
KEEPS = [0.75, 0.5, 0.25]
RANK_IMAGES = 100
SEED = 5


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    tune = make_split(coco, 500, 1000, 0)["tune"]

    layers = {f"features.{i}": b for i, b in enumerate(model.backbone.features)}
    layers.update({f"extra.{i}": b for i, b in enumerate(model.backbone.extra)})
    names = list(layers)

    # channel importance: mean |activation| per channel of each layer
    sums = {n: None for n in names}
    counts = {"n": 0}
    handles = []

    def make_rank_hook(n):
        def hook(m, i, o):
            v = o.detach().abs().mean(dim=(0, 2, 3))
            sums[n] = v if sums[n] is None else sums[n] + v
        return hook

    for n in names:
        handles.append(layers[n].register_forward_hook(make_rank_hook(n)))
    with torch.no_grad():
        for iid in tune[:RANK_IMAGES]:
            info = coco.loadImgs(iid)[0]
            img = read_image(str(ROOT / "val2017" / info["file_name"]),
                             mode=ImageReadMode.RGB).to(device).float() / 255.0
            model([preprocess(img)])
            counts["n"] += 1
    for h in handles:
        h.remove()
    importance = {n: (sums[n] / counts["n"]).cpu().numpy() for n in names}

    # masks applied to each layer's output
    state = {"layer": None, "mask": None}
    hooks = {}

    def make_mask_hook(n):
        def hook(m, i, o):
            if state["layer"] == n and state["mask"] is not None:
                return o * state["mask"].view(1, -1, 1, 1)
            return None
        return hook

    for n in names:
        hooks[n] = layers[n].register_forward_hook(make_mask_hook(n))

    def ap(layer=None, mask=None):
        state["layer"], state["mask"] = layer, mask
        return run_eval(model, preprocess, coco, tune, device)[0]

    base = ap()
    print(f"baseline tune AP {base:.4f}", flush=True)

    rng = np.random.default_rng(SEED)
    rows = {}
    for n in names:
        C = len(importance[n])
        order = np.argsort(-importance[n])
        entry = {"channels": C, "curve": {}, "random_50": None, "depth_removed": None}
        for keep in KEEPS:
            k = max(1, int(round(keep * C)))
            m = torch.zeros(C, device=device)
            m[torch.tensor(order[:k].copy(), device=device)] = 1.0
            a = ap(n, m)
            entry["curve"][str(keep)] = {"kept": k, "AP": a, "delta": a - base}
            print(f"{n:<11} keep {keep:<5} ({k}/{C})  AP {a:.4f}  delta {a - base:+.4f}", flush=True)
        k = max(1, int(round(0.5 * C)))
        m = torch.zeros(C, device=device)
        m[torch.tensor(rng.choice(C, size=k, replace=False), device=device)] = 1.0
        a = ap(n, m)
        entry["random_50"] = {"kept": k, "AP": a, "delta": a - base}
        print(f"{n:<11} random 50%           AP {a:.4f}  delta {a - base:+.4f}", flush=True)
        a = ap(n, torch.zeros(C, device=device))
        entry["depth_removed"] = {"AP": a, "delta": a - base}
        print(f"{n:<11} layer removed        AP {a:.4f}  delta {a - base:+.4f}", flush=True)
        rows[n] = entry

    for h in hooks.values():
        h.remove()
    out = {"weights": str(weights), "baseline_tune_AP": base, "keeps": KEEPS, "layers": rows}
    out_file = OUT / "right_sizing_tune.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
