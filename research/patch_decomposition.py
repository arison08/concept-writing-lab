"""Decompose channel 229's pre-activation into a patch-mean term and a patch-deviation term.

Pre-activation at a far-background cell (r, c), channel 229, source-0 regression head:
  pre = sum_ij k_ij * x_ij + b
where x is the 3x3 features.0 patch (zero-padded at the grid edge, as the depthwise conv with padding 1 does),
k_ij = s * w_ij is the BatchNorm-folded kernel and b = beta - s * running_mean, with s = gamma / sqrt(var + eps).

With mu = mean of the 9 patch values and K = sum_ij k_ij:
  term1 = K * mu                           (patch mean times kernel sum)
  term2 = sum_ij k_ij * (x_ij - mu)        (kernel-weighted deviation from the patch mean)
  pre = term1 + term2 + b  (exactly)

Verification: pre recomputed from the folded kernel is compared with the logged pre-ReLU6 for every cell used.
The bias b cancels in active-minus-inactive differences, so the decomposition of each pair's difference is
  (term1_a - term1_b) + (term2_a - term2_b).

Pairs: the discovery split and matching of research/far_background_cues.py, reproduced exactly (same
candidate set, same seed, same tolerances). Validation is NOT read.

Outputs: per-pair decomposition, per-image summary, the verification error, and panels with the 64 px
context crop, the 3x3 activation patch, and the signed contribution map for the active and inactive cells.
Contradicting pairs (term2 or term1 opposing the total difference) are saved as counterexamples.

Usage (run one at a time):
  .venv/bin/python research/patch_decomposition.py --source research/audit/boundary_preference_smoke2.json --tag smoke
  .venv/bin/python research/patch_decomposition.py --source research/audit/boundary_preference_pilot.json --tag pilot
"""
import argparse
import contextlib
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
CROPS = AUDIT / "patch_decomposition_crops"
CHANNEL = 229
CELL = 16
INPUT = 320
N_RANDOM = 4
N_COUNTER = 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    crop_dir = CROPS / (args.tag or "run")
    crop_dir.mkdir(parents=True, exist_ok=True)

    src = json.loads(Path(args.source).read_text())
    recs = [r for r in src["records"] if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]
    img_ids = sorted({r["image_id"] for r in recs})
    shuffled = list(img_ids)
    random.Random(fb.SEED).shuffle(shuffled)
    disc_ids = set(shuffled[:math.ceil(len(shuffled) / 2)])   # same split as far_background_cues.py

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    block = model.backbone.features[0]
    seq = model.head.regression_head.module_list[0]
    dw, bn = seq[0][0], seq[0][1]
    with torch.no_grad():
        s = bn.weight[CHANNEL] / torch.sqrt(bn.running_var[CHANNEL] + bn.eps)
        k = (dw.weight[CHANNEL, 0] * s).numpy().astype(np.float64)          # (3, 3) folded kernel
        b = float((bn.bias[CHANNEL] - s * bn.running_mean[CHANNEL]).item())
    K = float(k.sum())

    by_img = {}
    for r in recs:
        if r["image_id"] in disc_ids:
            by_img.setdefault(r["image_id"], []).append(r)

    pair_rows = []
    verify_errs = []
    crops_store = {}
    for iid in sorted(by_img):
        raw_recs = by_img[iid]
        img = fb.image_tensor(model, coco, iid)
        crops_store[iid] = img
        il, _ = model.transform([img])     # img is already the 320 input in [0, 1]
        with torch.no_grad():
            feat0 = block(il.tensors)[0, CHANNEL]                              # (20, 20)
        padded = F.pad(feat0, (1, 1, 1, 1))                                    # zero padding, as the conv does
        cells = []
        for r in raw_recs:
            rr, cc = r["cell"]
            cy = min(INPUT - 1, int(round(rr * CELL + CELL / 2)))
            cx = min(INPUT - 1, int(round(cc * CELL + CELL / 2)))
            border = float(min(cx, cy, INPUT - 1 - cx, INPUT - 1 - cy))
            patch = padded[rr:rr + 3, cc:cc + 3].numpy().astype(np.float64)
            pre_re = float((k * patch).sum() + b)
            verify_errs.append(abs(pre_re - r["pre"]))
            mu = patch.mean()
            t1 = K * mu
            t2 = float((k * (patch - mu)).sum())
            cells.append({"image_id": iid, "cell": [rr, cc], "d": r["d"], "border": border,
                          "active": r["active"], "pre": r["pre"], "pre_recomputed": pre_re,
                          "patch": patch.tolist(), "mu": float(mu), "term1": float(t1), "term2": float(t2)})
        act = [c for c in cells if c["active"]]
        ina = [c for c in cells if not c["active"]]
        pairs, _ = fb.match_pairs(act, ina)
        for a, bcell in pairs:
            pair_rows.append({"image_id": iid, "active": a, "inactive": bcell,
                              "diff_pre": a["pre"] - bcell["pre"],
                              "diff_term1": a["term1"] - bcell["term1"],
                              "diff_term2": a["term2"] - bcell["term2"]})

    max_err = max(verify_errs) if verify_errs else float("nan")
    n_pairs = len(pair_rows)

    def summarise(rows):
        if not rows:
            return {"pairs": 0}
        d = np.array([r["diff_pre"] for r in rows])
        t1 = np.array([r["diff_term1"] for r in rows])
        t2 = np.array([r["diff_term2"] for r in rows])
        return {"pairs": len(rows), "mean_diff_pre": float(d.mean()), "mean_diff_term1": float(t1.mean()),
                "mean_diff_term2": float(t2.mean()),
                "share_term1": float(t1.mean() / d.mean()) if abs(d.mean()) > 1e-9 else None,
                "share_term2": float(t2.mean() / d.mean()) if abs(d.mean()) > 1e-9 else None,
                "term1_sign_matches_total": float(np.mean(np.sign(t1) == np.sign(d))),
                "term2_sign_matches_total": float(np.mean(np.sign(t2) == np.sign(d)))}

    overall = summarise(pair_rows)
    per_image = {}
    for iid in sorted({r["image_id"] for r in pair_rows}):
        per_image[str(iid)] = summarise([r for r in pair_rows if r["image_id"] == iid])

    rng = random.Random(fb.SEED)
    rand_pairs = rng.sample(pair_rows, min(N_RANDOM, len(pair_rows)))
    counter_all = [r for r in pair_rows if np.sign(r["diff_term2"]) != np.sign(r["diff_pre"])
                   or np.sign(r["diff_term1"]) != np.sign(r["diff_pre"])]
    counter = counter_all[:N_COUNTER]          # only these are saved as panels

    for label, group in [("random", rand_pairs), ("counterexample", counter)]:
        for j, r in enumerate(group):
            panel_img = build_panel(r, crops_store, k, b, K, label)
            panel_img.save(crop_dir / f"{label}_{j}_img{r['image_id']}.png")

    out = {"source": args.source, "channel": CHANNEL, "folded_kernel": k.tolist(), "folded_bias": b,
           "kernel_sum": K, "verification_max_abs_error": max_err, "verified_cells": len(verify_errs),
           "pairs": n_pairs, "overall": overall, "per_image": per_image,
           "contradicting_pairs_total": len(counter_all), "contradicting_panels_saved": len(counter),
           "pair_rows": [{"image_id": r["image_id"], "active_cell": r["active"]["cell"],
                          "inactive_cell": r["inactive"]["cell"], "diff_pre": r["diff_pre"],
                          "diff_term1": r["diff_term1"], "diff_term2": r["diff_term2"]} for r in pair_rows]}
    jf = AUDIT / f"patch_decomposition{tag}.json"
    jf.write_text(json.dumps(out, indent=2))

    md = [f"# Patch decomposition of channel 229, discovery pairs: {args.tag or 'run'}", "",
          f"Verification: recomputed pre-activation vs logged pre, max abs error {max_err:.2e} over {len(verify_errs)} cells.",
          f"Folded kernel sum K = {K:+.4f}; folded bias b = {b:+.4f} (cancels in differences).",
          f"Discovery pairs: {n_pairs}.", "",
          "## Overall (active minus inactive)", "",
          f"- mean difference in pre: {overall.get('mean_diff_pre', float('nan')):+.4f}",
          f"- term1 (patch mean x K): {overall.get('mean_diff_term1', float('nan')):+.4f} "
          f"(share {overall.get('share_term1')}; sign matches total in {overall.get('term1_sign_matches_total')})",
          f"- term2 (kernel-weighted deviation): {overall.get('mean_diff_term2', float('nan')):+.4f} "
          f"(share {overall.get('share_term2')}; sign matches total in {overall.get('term2_sign_matches_total')})",
          "", "## By image", "", "| image | pairs | mean diff pre | mean term1 | mean term2 | term1 sign match | term2 sign match |",
          "|---|---|---|---|---|---|---|"]
    for img, s in per_image.items():
        if s.get("pairs"):
            md.append(f"| {img} | {s['pairs']} | {s['mean_diff_pre']:+.3f} | {s['mean_diff_term1']:+.3f} | "
                      f"{s['mean_diff_term2']:+.3f} | {s['term1_sign_matches_total']:.2f} | {s['term2_sign_matches_total']:.2f} |")
    md += ["", f"Contradicting pairs (term1 or term2 opposes the total difference): {len(counter_all)} of {n_pairs}; "
           f"panels saved for {len(counter)} of them.",
           f"Crops and contribution maps: {crop_dir}."]
    mf = AUDIT / f"patch_decomposition{tag}_summary.md"
    mf.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


def build_panel(r, crops_store, k, b, K, label):
    """Side by side: for each cell, a 64 px context crop, the 3x3 patch values, and the signed contribution map."""
    out = Image.new("RGB", (2 * 300 + 20, 300), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for col, (name, cell) in enumerate([("active", r["active"]), ("inactive", r["inactive"])]):
        iid = cell["image_id"]
        rr, cc = cell["cell"]
        img = crops_store[iid]
        arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        cy, cx = rr * CELL + CELL // 2, cc * CELL + CELL // 2
        y0 = max(0, min(INPUT - 64, cy - 32))
        x0 = max(0, min(INPUT - 64, cx - 32))
        ctx = Image.fromarray(arr[y0:y0 + 64, x0:x0 + 64]).resize((128, 128), Image.NEAREST)
        ox = col * 310
        out.paste(ctx, (ox, 30))
        d.text((ox, 2), f"{name} cell {cell['cell']} pre={cell['pre']:+.3f}", fill=(0, 0, 0))
        d.text((ox, 16), "64 px context (cell centre at the middle)", fill=(0, 0, 0))
        patch = np.array(cell["patch"])
        mu = cell["mu"]
        contrib = k * (patch - mu)
        for i in range(3):
            for j in range(3):
                px = ox + 140 + j * 52
                py = 30 + i * 44
                v = patch[i, j]
                c_val = contrib[i, j]
                shade = int(min(255, abs(c_val) * 400))
                color = (255, 255 - shade, 255 - shade) if c_val > 0 else (255 - shade, 255 - shade, 255)
                d.rectangle([px, py, px + 48, py + 40], fill=color, outline=(0, 0, 0))
                d.text((px + 2, py + 2), f"x{v:+.2f}", fill=(0, 0, 0))
                d.text((px + 2, py + 20), f"c{c_val:+.3f}", fill=(0, 0, 0))
        d.text((ox + 140, 162), f"mu={mu:+.3f} t1={cell['term1']:+.3f} t2={cell['term2']:+.3f}", fill=(0, 0, 0))
    d.text((2, 190), f"{label}: diff pre={r['diff_pre']:+.3f} = term1 {r['diff_term1']:+.3f} + term2 {r['diff_term2']:+.3f}",
           fill=(0, 0, 0))
    d.text((2, 206), "red patch cells raise the activation, blue lower it (contribution = k*(x-mu))", fill=(0, 0, 0))
    return out


if __name__ == "__main__":
    main()
