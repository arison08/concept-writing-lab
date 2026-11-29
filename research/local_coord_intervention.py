"""Local coordinate intervention for features.0 anchors.

For a features.0 anchor (cell r, c; anchor k), the source-0 box head reads a 3x3 block of features.0 around
(r, c) through its depthwise 3x3 convolution. We perturb ONE channel only inside that 3x3 block,
by s * sigma_c (sigma_c = that channel's standard deviation at features.0 over calibration images),
with s = +1 and s = -1. Matched magnitude: every channel gets the same s in units of its own sigma.

Read: the RAW regression outputs (dx, dy, dw, dh) at the same anchor, before the box coder decodes them.
Comparisons: the target channels [255, 229, 43, 173] against 20 random non-target channels.

For each channel and coordinate:
  plus  = Delta(s = +1),  minus = Delta(s = -1)
  odd   = (plus - minus) / 2   (the linear, sign-following part)
  even  = (plus + minus) / 2   (the part that does not depend on the sign)
  consistency: fraction of anchors where sign(plus) equals the sign of the channel's median plus
  reversal: fraction of anchors where plus and minus have opposite signs (the effect flips)
  disappearance: fraction of anchors where max |Delta| over the 4 coordinates is under half the
                 random channels' median
  dominant coordinate: the coordinate with the largest |median odd| for the channel, compared with the
                 random channels' 95th percentile for that coordinate

Only tuning images are used for calibration and anchors (diagnostic, not for choosing edits).

Usage:
  .venv/bin/python research/local_coord_intervention.py --limit 3 --anchors 4 --tag smoke   (smoke test)
"""
import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
import sys

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

TARGET = [255, 229, 43, 173]
COORDS = ["dx", "dy", "dw", "dh"]
GRID = 20
CALIB_IMAGES = 20
N_RANDOM = 20
SEED = 9


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=20, help="tuning images used for intervention")
    p.add_argument("--anchors", type=int, default=8, help="interior anchors per image")
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    tune = make_split(coco, 500, 1000, 0)["tune"]
    A = model.anchor_generator.num_anchors_per_location()[0]
    block = model.backbone.features[0]
    rng = np.random.default_rng(SEED)

    def feat0(iid):
        info = coco.loadImgs(iid)[0]
        img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                         mode=ImageReadMode.RGB).float() / 255.0
        il, _ = model.transform([img])
        with torch.no_grad():
            return block(il.tensors)            # (1, 672, 20, 20), features.0 output

    def raw_reg(f0, anchor_index):
        with torch.no_grad():
            out = model.head.regression_head([f0])  # (1, total anchors, 4), source 0 first
        return out[0, anchor_index].numpy().astype(np.float64)

    # calibration: per-channel sigma at features.0
    calib = []
    for iid in tune[:CALIB_IMAGES]:
        calib.append(feat0(iid)[0].permute(1, 2, 0).reshape(-1, 672).numpy())
    sigma = np.concatenate(calib, 0).std(axis=0)
    sigma = np.maximum(sigma, 1e-6)

    pool = [c for c in range(672) if c not in TARGET]
    random_channels = rng.choice(pool, N_RANDOM, replace=False).tolist()
    channels = TARGET + random_channels

    rows = []
    for iid in tune[:args.limit]:
        f0 = feat0(iid)
        interior = [(r, c) for r in range(1, GRID - 1) for c in range(1, GRID - 1)]
        picks = [interior[i] for i in rng.choice(len(interior), args.anchors, replace=False)]
        for r, c in picks:
            k = int(rng.integers(A))
            a = (r * GRID + c) * A + k         # features.0 anchor index (location-major, anchors inner)
            base = raw_reg(f0, a)
            for ch in channels:
                deltas = {}
                for s in (+1, -1):
                    f_p = f0.clone()
                    f_p[0, ch, r - 1:r + 2, c - 1:c + 2] += s * float(sigma[ch])
                    deltas[s] = (raw_reg(f_p, a) - base).tolist()
                rows.append({"image_id": iid, "anchor_index": a, "cell": [r, c], "anchor_within_cell": k,
                             "channel": ch, "group": "target" if ch in TARGET else "random",
                             "plus": deltas[+1], "minus": deltas[-1]})
        print(f"image {iid}: {len(rows)} rows so far", flush=True)

    summary = summarise(rows, channels)
    out = {"weights": str(weights), "coords": COORDS, "target": TARGET, "random_channels": random_channels,
           "magnitude": "+/-1 sigma of the channel at features.0 (calibration: first "
                        f"{CALIB_IMAGES} tuning images)", "images": tune[:args.limit],
           "anchors_per_image": args.anchors, "summary": summary, "rows": rows}
    json_file = AUDIT / f"local_coord_intervention{tag}.json"
    json_file.write_text(json.dumps(out, indent=2))
    md_file = AUDIT / f"local_coord_intervention{tag}_summary.md"
    md_file.write_text(render(summary))
    print(f"saved: {json_file}\nsaved: {md_file}")


def summarise(rows, channels):
    rnd = [r for r in rows if r["group"] == "random"]
    rand_odd = np.array([(np.array(r["plus"]) - np.array(r["minus"])) / 2 for r in rnd])
    rand_mag = np.array([np.abs(np.array(r["plus"])).max() for r in rnd])
    odd_p95 = np.percentile(np.abs(rand_odd), 95, axis=0) if len(rand_odd) else np.full(4, np.nan)
    mag_half = 0.5 * np.median(rand_mag) if len(rand_mag) else np.nan
    out = {"n_random_rows": len(rnd), "random_odd_p95_per_coord": odd_p95.tolist(),
           "random_median_max_abs": float(np.median(rand_mag)) if len(rand_mag) else None, "channels": {}}
    for ch in channels:
        cr = [r for r in rows if r["channel"] == ch]
        if not cr:
            continue
        plus = np.array([r["plus"] for r in cr])
        minus = np.array([r["minus"] for r in cr])
        odd = (plus - minus) / 2
        med_plus = np.median(plus, axis=0)
        sign_med = np.sign(med_plus)
        consistency = [float(np.mean(np.sign(plus[:, k]) == sign_med[k])) if sign_med[k] != 0 else None
                       for k in range(4)]
        reversal = float(np.mean(np.sign(plus) * np.sign(minus) < 0))
        max_abs = np.abs(np.concatenate([plus, minus], axis=1)).max(axis=1)
        disappear = float(np.mean(max_abs < mag_half)) if not np.isnan(mag_half) else None
        med_odd = np.median(odd, axis=0)
        dominant = int(np.argmax(np.abs(med_odd) / np.maximum(odd_p95, 1e-9)))
        out["channels"][str(ch)] = {
            "group": "target" if ch in TARGET else "random", "n_anchors": len(cr),
            "median_plus": med_plus.tolist(), "median_odd": med_odd.tolist(),
            "consistency_per_coord": consistency, "reversal_fraction": reversal,
            "disappearance_fraction": disappear, "dominant_coord": COORDS[dominant],
        }
    return out


def render(summary):
    lines = ["# Local coordinate intervention: summary (smoke or pilot)", "",
             "Perturbation: +/-1 sigma of one channel inside the 3x3 block of the anchor's cell at features.0.",
             "Read: raw dx, dy, dw, dh at the same anchor. Random channels: 20 non-target channels.", "",
             f"Random rows: {summary['n_random_rows']}. 95th percentile of |odd part| per coordinate: "
             + ", ".join(f"{c}={v:.4f}" for c, v in zip(COORDS, summary["random_odd_p95_per_coord"])), "",
             "| channel | group | dominant coordinate | median odd (dx,dy,dw,dh) | consistency (dx,dy,dw,dh) | reversal | disappearance |",
             "|---|---|---|---|---|---|---|"]
    for ch, s in summary["channels"].items():
        odd = ", ".join(f"{v:+.4f}" for v in s["median_odd"])
        cons = ", ".join("n/a" if v is None else f"{v:.2f}" for v in s["consistency_per_coord"])
        lines.append(f"| {ch} | {s['group']} | {s['dominant_coord']} | {odd} | {cons} | "
                     f"{s['reversal_fraction']:.2f} | {s['disappearance_fraction']:.2f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
