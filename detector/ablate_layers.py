"""Ablation: does the detector USE each backbone layer?

Probes (probe_layers.py) show what is readable. This script tests what is used.

For each backbone layer, zero out a random 10% of its channels (on every image)
and measure how much COCO AP drops on the TUNING split. Each layer gets several
random channel draws, so we see both the average effect and the spread.

Ablation is applied through a forward hook. Zeroing channels in `features.0`
also changes what `features.1` receives, so a drop there includes downstream
effects. That is the real effect of removing the channels.

The held-out test split is never used here.

Usage:
  .venv/bin/python detector/ablate_layers.py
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
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).parent))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
FRACTION = 0.10
TRIALS = 3
SEED = 0


def run_eval(model, preprocess, coco, img_ids, device):
    """Return (AP, AP50, APs) on img_ids for the model as it currently is."""
    detections = []
    with torch.no_grad():
        for start in range(0, len(img_ids), 8):
            batch_ids = img_ids[start:start + 8]
            imgs, infos = [], []
            for iid in batch_ids:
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
                    detections.append({"image_id": iid, "category_id": int(l),
                                       "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
    if not detections:
        return 0.0, 0.0, 0.0
    coco_dt = coco.loadRes(detections)
    ev = COCOeval(coco, coco_dt, "bbox")
    ev.params.imgIds = img_ids
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return float(ev.stats[0]), float(ev.stats[1]), float(ev.stats[3])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    img_ids = make_split(coco, 500, 1000, SEED)["tune"]  # tuning split only

    # Hooks are attached per trial and removed afterwards.
    blocks = {f"backbone.features.{i}": b for i, b in enumerate(model.backbone.features)}
    blocks.update({f"backbone.extra.{i}": b for i, b in enumerate(model.backbone.extra)})

    base_ap, base_ap50, base_aps = run_eval(model, preprocess, coco, img_ids, device)
    print(f"baseline (tune): AP={base_ap:.4f} AP50={base_ap50:.4f} APs={base_aps:.4f}", flush=True)

    results = {"baseline": {"AP": base_ap, "AP50": base_ap50, "APs": base_aps}, "layers": {}}
    rng = np.random.default_rng(SEED)

    for name, block in blocks.items():
        # channel count from a probe forward on one image
        with torch.no_grad():
            captured = {}

            def record(m, i, o):
                captured["c"] = o.shape[1]  # return None: do not change the output

            h = block.register_forward_hook(record)
            dummy = torch.zeros(1, 3, 320, 320, device=device)
            model.backbone(dummy)  # the backbone output is not needed, only the hook
            h.remove()
        C = captured["c"]
        k = max(1, int(round(FRACTION * C)))

        trials = []
        for t in range(TRIALS):
            idx = torch.tensor(rng.choice(C, size=k, replace=False), device=device)

            def ablate(m, i, o, idx=idx):
                o = o.clone()
                o[:, idx] = 0.0
                return o

            h = block.register_forward_hook(ablate)
            ap, ap50, aps = run_eval(model, preprocess, coco, img_ids, device)
            h.remove()
            trials.append({"AP": ap, "AP50": ap50, "APs": aps})
            print(f"{name:<22} trial {t+1}/{TRIALS}  zeroed {k}/{C}  "
                  f"AP={ap:.4f} (delta {ap - base_ap:+.4f})", flush=True)

        aps_list = np.array([x["AP"] for x in trials])
        results["layers"][name] = {
            "channels": C,
            "zeroed": k,
            "trials": trials,
            "mean_AP": float(aps_list.mean()),
            "delta_AP_mean": float(aps_list.mean() - base_ap),
            "delta_AP_std": float(aps_list.std()),
        }

    out = {"weights": str(weights), "split": "tune", "n_images": len(img_ids),
           "fraction": FRACTION, "trials": TRIALS, **results}
    (OUT / "ablation_tune.json").write_text(json.dumps(out, indent=2))

    print()
    print(f"{'layer':<22}{'C':>5}{'zeroed':>8}{'mean AP':>10}{'delta':>9}{'std':>8}")
    for name, e in results["layers"].items():
        print(f"{name:<22}{e['channels']:>5}{e['zeroed']:>8}{e['mean_AP']:>10.4f}"
              f"{e['delta_AP_mean']:>+9.4f}{e['delta_AP_std']:>8.4f}")
    print(f"baseline AP={base_ap:.4f}   saved: {OUT / 'ablation_tune.json'}")


if __name__ == "__main__":
    main()
