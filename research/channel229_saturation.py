"""Channel 229 saturation diagnostic, on the same images and anchors as local_coord_intervention.py.

The source-0 regression head is: depthwise 3x3 conv -> BatchNorm -> ReLU6 -> 1x1 conv (24 outputs:
6 anchors x [dx, dy, dw, dh]). For channel 229 at the anchor cell (r, c), we log, for the baseline and
for both +1 sigma and -1 sigma perturbations:
  pre   : BatchNorm(depthwise(x)) at (229, r, c), BEFORE ReLU6
  post  : ReLU6(pre)
  coords: raw dx, dy, dw, dh at the anchor (the head's output), and their change from baseline
Regions for pre: below 0 (fully off), above 6 (saturated), or responsive (0 to 6).

Two patch modes:
  uniform : the perturbation is added to all 9 cells of the 3x3 window (as in local_coord_intervention.py)
  center  : the perturbation is added only to the anchor's cell

Also logged: the sum of the channel's 3x3 depthwise kernel weights (uniform patch gain), the readout
weights from channel 229 to the anchor's four coordinate outputs, and a manual-pipeline check that
recomputes the coordinates from the modules, to confirm the readout ordering.

Flag: rows where post moves by more than 0.01 but the largest coordinate change is under 0.001
("post moved, coordinates did not"). For those anchors the readout weights are reported.

Same images and anchors as local_coord_intervention.py (same seed and sampling order).

Usage:
  .venv/bin/python research/channel229_saturation.py --limit 3 --anchors 4 --tag smoke     (smoke test)
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

CHANNEL = 229
TARGET = [255, 229, 43, 173]
COORDS = ["dx", "dy", "dw", "dh"]
GRID = 20
CALIB_IMAGES = 20
N_RANDOM = 20
SEED = 9


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--anchors", type=int, default=8)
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
    head = model.head.regression_head
    seq = head.module_list[0]
    dw, bn, act = seq[0][0], seq[0][1], seq[0][2]
    pw = seq[1]

    # Same random sequence as local_coord_intervention.py: channels first, then per image: anchor cells,
    # then the anchor-within-cell index for each pick.
    rng = np.random.default_rng(SEED)
    pool = [c for c in range(672) if c not in TARGET]
    rng.choice(pool, N_RANDOM, replace=False)

    def feat0(iid):
        info = coco.loadImgs(iid)[0]
        img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                         mode=ImageReadMode.RGB).float() / 255.0
        il, _ = model.transform([img])
        with torch.no_grad():
            return block(il.tensors)

    calib = [feat0(iid)[0].permute(1, 2, 0).reshape(-1, 672).numpy() for iid in tune[:CALIB_IMAGES]]
    sigma = np.maximum(np.concatenate(calib, 0).std(axis=0), 1e-6)
    sig = float(sigma[CHANNEL])

    kernel = dw.weight.detach()[CHANNEL, 0]                  # (3, 3)
    kernel_sum = float(kernel.sum())
    all_kernel_sums = dw.weight.detach()[:, 0].sum(dim=(1, 2)).numpy()
    readout_all = pw.weight.detach()[:, :, 0, 0]              # (24, 672)

    def pipeline(f):
        """Manual module chain, returns the (pre-ReLU6) BatchNorm values and the 24 outputs."""
        with torch.no_grad():
            z = bn(dw(f))
            post = act(z.clone())   # ReLU6 is in-place: apply it to a copy so z stays the pre-activation
            out = pw(post)
        return z, post, out

    def coords_from_head(f, a):
        with torch.no_grad():
            return head([f])[0, a].numpy().astype(np.float64)

    def region(v):
        # exact 0 and exact 6 are boundary values, reported separately
        if v < 0:
            return "below_0"
        if v > 6:
            return "above_6"
        if v == 0.0 or v == 6.0:
            return "boundary"
        return "responsive"

    rows, anchor_info = [], []
    for iid in tune[:args.limit]:
        f0 = feat0(iid)
        interior = [(r, c) for r in range(1, GRID - 1) for c in range(1, GRID - 1)]
        picks = [interior[i] for i in rng.choice(len(interior), args.anchors, replace=False)]
        for r, c in picks:
            k = int(rng.integers(A))
            a = (r * GRID + c) * A + k
            base_coords = coords_from_head(f0, a)
            z0, post0, out0 = pipeline(f0)
            # manual check: outputs for this anchor's coordinates come from channels k*4 .. k*4+3
            manual0 = out0[0, k * 4:(k + 1) * 4, r, c].numpy().astype(np.float64)
            manual_err = float(np.abs(manual0 - base_coords).max())
            readout = readout_all[k * 4:(k + 1) * 4, CHANNEL].numpy().astype(np.float64).tolist()
            anchor_info.append({"image_id": iid, "anchor_index": a, "cell": [r, c], "anchor_within_cell": k,
                                "readout_weights_channel_229": readout, "manual_check_max_abs_error": manual_err})
            conditions = [("baseline", 0.0, None)]
            for mode in ("uniform", "center"):
                for sgn in (+1, -1):
                    conditions.append((f"{mode}_{'plus' if sgn > 0 else 'minus'}", sgn * sig, mode))
            for name, delta, mode in conditions:
                f = f0.clone()
                if mode is not None:
                    if mode == "uniform":
                        f[0, CHANNEL, r - 1:r + 2, c - 1:c + 2] += delta
                    else:
                        f[0, CHANNEL, r, c] += delta
                z, post, out = pipeline(f)
                pre_v = float(z[0, CHANNEL, r, c])
                post_v = float(post[0, CHANNEL, r, c])
                cd = coords_from_head(f, a) - base_coords
                rows.append({"image_id": iid, "anchor_index": a, "cell": [r, c], "condition": name,
                             "pre_relu6": pre_v, "post_relu6": post_v, "region": region(pre_v),
                             "post_change": post_v - float(post0[0, CHANNEL, r, c]),
                             "coord_delta": cd.tolist()})
        print(f"image {iid}: {len(rows)} rows so far", flush=True)

    summary = summarise(rows, anchor_info, kernel_sum, all_kernel_sums, sig)
    out = {"weights": str(weights), "channel": CHANNEL, "sigma": sig, "coords": COORDS,
           "kernel_sum": kernel_sum, "kernel_weights": kernel.numpy().tolist(),
           "images": tune[:args.limit], "anchors_per_image": args.anchors,
           "summary": summary, "anchors": anchor_info, "rows": rows}
    json_file = AUDIT / f"channel229_saturation{tag}.json"
    json_file.write_text(json.dumps(out, indent=2))
    md_file = AUDIT / f"channel229_saturation{tag}_summary.md"
    md_file.write_text(render(summary))
    print(f"saved: {json_file}\nsaved: {md_file}")


def summarise(rows, anchor_info, kernel_sum, all_kernel_sums, sig):
    conds = ["baseline", "uniform_plus", "uniform_minus", "center_plus", "center_minus"]
    out = {"kernel_sum": kernel_sum, "median_kernel_sum_all_channels": float(np.median(all_kernel_sums)),
           "sigma": sig, "conditions": {}, "max_manual_check_error": max(a["manual_check_max_abs_error"]
                                                                       for a in anchor_info)}
    for cnd in conds:
        rr = [r for r in rows if r["condition"] == cnd]
        if not rr:
            continue
        regions = [r["region"] for r in rr]
        cd = np.abs(np.array([r["coord_delta"] for r in rr]))
        out["conditions"][cnd] = {
            "rows": len(rr),
            "fraction_below_0": regions.count("below_0") / len(rr),
            "fraction_above_6": regions.count("above_6") / len(rr),
            "fraction_responsive": regions.count("responsive") / len(rr),
            "fraction_boundary": regions.count("boundary") / len(rr),
            "mean_abs_post_change": float(np.mean([abs(r["post_change"]) for r in rr])),
            "mean_abs_coord_change": cd.mean(axis=0).tolist(),
        }
    # zero crossings: baseline pre-activation off (<= 0) and perturbed pre-activation on (> 0)
    base_pre = {(r["image_id"], r["anchor_index"]): r["pre_relu6"] for r in rows if r["condition"] == "baseline"}
    out["zero_crossings"] = {}
    for cnd in ["uniform_plus", "uniform_minus", "center_plus", "center_minus"]:
        rr = [r for r in rows if r["condition"] == cnd]
        if not rr:
            continue
        off_to_on = sum(1 for r in rr if base_pre[(r["image_id"], r["anchor_index"])] <= 0 and r["pre_relu6"] > 0)
        on_to_off = sum(1 for r in rr if base_pre[(r["image_id"], r["anchor_index"])] > 0 and r["pre_relu6"] <= 0)
        base_off = sum(1 for r in rr if base_pre[(r["image_id"], r["anchor_index"])] <= 0)
        out["zero_crossings"][cnd] = {"rows": len(rr), "baseline_off_rows": base_off,
                                      "off_to_on": off_to_on, "on_to_off": on_to_off,
                                      "off_to_on_fraction_of_off": off_to_on / base_off if base_off else None}
    # post moved but coordinates barely changed
    flagged = []
    for r in rows:
        if r["condition"] == "baseline":
            continue
        cmax = float(np.abs(r["coord_delta"]).max())
        if abs(r["post_change"]) > 0.01 and cmax < 0.001:
            flagged.append({"image_id": r["image_id"], "anchor_index": r["anchor_index"],
                            "condition": r["condition"], "post_change": r["post_change"],
                            "max_coord_change": cmax})
    out["post_moved_coords_did_not"] = {"count": len(flagged), "examples": flagged[:10]}
    if flagged:
        idx = {a["anchor_index"] for a in flagged}
        out["readout_weights_for_flagged_anchors"] = [a for a in anchor_info if a["anchor_index"] in idx][:10]
    return out


def render(s):
    lines = ["# Channel 229 saturation diagnostic: summary", "",
             f"Sigma of channel 229 at features.0: {s['sigma']:.4f}.",
             f"3x3 depthwise kernel sum for channel 229: {s['kernel_sum']:+.4f} "
             f"(median over all 672 channels: {s['median_kernel_sum_all_channels']:+.4f}).",
             f"Manual pipeline check, max error vs head output: {s['max_manual_check_error']:.2e}.", "",
             "| condition | rows | below 0 | above 6 | responsive | mean |post change| | mean |coord change| dx,dy,dw,dh |",
             "|---|---|---|---|---|---|---|"]
    for cnd, v in s["conditions"].items():
        cc = ", ".join(f"{x:.4f}" for x in v["mean_abs_coord_change"])
        lines.append(f"| {cnd} | {v['rows']} | {v['fraction_below_0']:.2f} | {v['fraction_above_6']:.2f} | "
                     f"{v['fraction_responsive']:.2f} | {v['mean_abs_post_change']:.4f} | {cc} |")
    lines += ["", "Zero crossings (baseline pre-activation <= 0 vs perturbed > 0):"]
    for cnd, z in s["zero_crossings"].items():
        frac = "n/a" if z["off_to_on_fraction_of_off"] is None else f"{z['off_to_on_fraction_of_off']:.2f}"
        lines.append(f"- {cnd}: baseline off {z['baseline_off_rows']} of {z['rows']} rows; "
                     f"crossed on {z['off_to_on']} (fraction of off {frac}); crossed off {z['on_to_off']}")
    f = s["post_moved_coords_did_not"]
    lines += ["", f"Post moved (>0.01) but coordinates barely changed (<0.001): {f['count']} rows."]
    for ex in f["examples"][:5]:
        lines.append(f"- image {ex['image_id']}, anchor {ex['anchor_index']}, {ex['condition']}: "
                     f"post change {ex['post_change']:+.4f}, max coordinate change {ex['max_coord_change']:.5f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
