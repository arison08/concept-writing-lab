"""Frozen-shortlist validation: do channels 229, 173 and 43 predict the joint 53+72 swap's type-5 dw and dh change?

FROZEN BEFORE VALIDATION (not chosen from validation results):
  SHORTLIST = [229, 173, 43]
  NEAR_ZERO = 0.05 raw regression units. A value with |x| < NEAR_ZERO counts as zero for sign agreement.

Images: the reserved far-background validation images saved by research/far_background_cues.py
(research/audit/far_background_cues_pilot.json, validation_images). The script checks that they match the
recomputed split and that they are disjoint from the discovery images.

Pairs: far-background matched pairs (fb.match_pairs), as in the discovery diagnostics.
Swap: the joint 53+72 window swap, both donor directions (into_inactive, into_active), same padding rules.

For the type-5 anchor at the recipient cell and offsets dw (j = 2) and dh (j = 3):
  measured      = out_swap - out_base (full head output)
  contribution_c = (post_swap_c - post_base_c) * W_out[k*4 + j, c]
  full check    = sum over all 672 channels of contribution_c, compared with measured
Predictions:
  zero          : 0
  229 alone     : contribution_229
  shortlist     : sum of contribution over {229, 173, 43}
Metrics per prediction:
  absolute error |prediction - measured|
  sign agreement under the near-zero rule (category = 0 if |x| < NEAR_ZERO, else sign(x); agree if categories match)
  omitted contribution = measured - prediction (signed)
Uncertainty: per-image means, 2000 image-cluster bootstrap resamples. Also the paired difference
(shortlist error minus 229-alone error) with its interval.

Usage (run one at a time):
  .venv/bin/python research/shortlist_validation.py --source research/audit/boundary_preference_pilot.json --tag validation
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
from pycocotools.coco import COCO
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
SHORTLIST = [229, 173, 43]          # frozen before validation
NEAR_ZERO = 0.05                    # frozen before validation
SWAP = [53, 72]
ANCHOR_TYPE = 5
CELL = 16
INPUT = 320
N_BOOT = 2000


def category(x):
    if abs(x) < NEAR_ZERO:
        return 0
    return 1 if x > 0 else -1


def image_weighted_median(rows, field):
    counts = {}
    for row in rows:
        iid = row["image_id"]
        counts[iid] = counts.get(iid, 0) + 1
    values = sorted(rows, key=lambda row: row[field])
    weights = [1 / counts[row["image_id"]] for row in values]
    index = np.searchsorted(np.cumsum(weights), len(counts) / 2)
    return float(values[index][field])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--tag", default="validation")
    p.add_argument("--discovery", action="store_true", help="Replay discovery and fit prediction constants.")
    p.add_argument("--smoke", action="store_true", help="Check reconstruction on one discovery image.")
    args = p.parse_args()
    if args.smoke and not args.discovery:
        p.error("--smoke requires --discovery")
    if args.discovery and args.tag in ("", "validation"):
        p.error("--discovery requires a distinct --tag")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    jf = AUDIT / f"shortlist_validation{tag}.json"
    mf = AUDIT / f"shortlist_validation{tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit("Output tag already exists. Choose a fresh --tag.")

    src = json.loads(Path(args.source).read_text())
    recs = [r for r in src["records"] if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]
    img_ids = sorted({r["image_id"] for r in recs})
    shuffled = list(img_ids)
    random.Random(fb.SEED).shuffle(shuffled)
    n_disc = math.ceil(len(shuffled) / 2)
    recomputed_val = set(shuffled[n_disc:])
    recomputed_disc = set(shuffled[:n_disc])
    saved = json.loads((AUDIT / "far_background_cues_pilot.json").read_text())
    val_ids = set(saved["validation_images"])
    if val_ids != recomputed_val:
        raise SystemExit("validation split mismatch: saved list differs from recomputed split; stopping")
    if val_ids & recomputed_disc:
        raise SystemExit("validation and discovery images overlap; stopping")
    split = "discovery" if args.discovery else "validation"
    selected_ids = set(saved[f"{split}_images"])
    expected_ids = recomputed_disc if args.discovery else recomputed_val
    if selected_ids != expected_ids:
        raise SystemExit(f"{split} image list differs from the recomputed split")
    print(f"{split} images: {len(selected_ids)} (matches saved split)", flush=True)

    by_img = {}
    for r in recs:
        if r["image_id"] in selected_ids:
            by_img.setdefault(r["image_id"], []).append(r)

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    block = model.backbone.features[0]
    proj, bn1 = block[-1][0], block[-1][1]
    head_seq = model.head.regression_head.module_list[0]
    dw_h, bn_h = head_seq[0][0], head_seq[0][1]
    pw_h = head_seq[1]
    s1 = bn1.weight / torch.sqrt(bn1.running_var + bn1.eps)
    Wf = proj.weight[:, :, 0, 0] * s1[:, None]
    bf = bn1.bias - s1 * bn1.running_mean
    s_h = bn_h.weight / torch.sqrt(bn_h.running_var + bn_h.eps)
    dw_w = dw_h.weight[:, 0]
    dw_b = bn_h.bias - s_h * bn_h.running_mean
    W_out = pw_h.weight[:, :, 0, 0]
    b_out = pw_h.bias

    def forward(x):
        z = torch.einsum("oi,ihw->ohw", Wf, x) + bf[:, None, None]
        feat0 = F.hardswish(z)
        d = F.conv2d(feat0[None], dw_w[:, None], padding=1, groups=672)[0]
        h = d * s_h[:, None, None] + dw_b[:, None, None]
        post = F.relu6(h)
        out = torch.einsum("oc,chw->ohw", W_out, post) + b_out[:, None, None]
        return post, out

    store = {}
    for iid in sorted(by_img):
        img = fb.image_tensor(model, coco, iid)
        il, _ = model.transform([img])
        x = block[:-1](il.tensors)[0]
        post, out = forward(x)
        store[iid] = {"x_pad": F.pad(x, (1, 1, 1, 1)), "post": post, "out": out}
        if args.smoke:
            break

    pairs = []
    for iid in store:
        cells = []
        for r in by_img[iid]:
            rr, cc = r["cell"]
            cx, cy = cc * CELL + CELL // 2, rr * CELL + CELL // 2
            border = float(min(cx, cy, INPUT - 1 - cx, INPUT - 1 - cy))
            cells.append({"image_id": iid, "cell": [rr, cc], "d": r["d"], "border": border,
                          "active": r["active"], "pre": r["pre"]})
        act = [c for c in cells if c["active"]]
        ina = [c for c in cells if not c["active"]]
        matched, _ = fb.match_pairs(act, ina)
        for a, b in matched:
            pairs.append({"image_id": iid, "active": tuple(a["cell"]), "inactive": tuple(b["cell"])})

    def swap_window(x_pad, dst, src_cell):
        xp = x_pad.clone()
        rr, cc = dst
        sr, sc = src_cell
        for j in SWAP:
            xp[j, rr:rr + 3, cc:cc + 3] = x_pad[j, sr:sr + 3, sc:sc + 3]
        return xp[:, 1:-1, 1:-1]

    full_check = []
    rows = []
    for pr in pairs:
        st = store[pr["image_id"]]
        for dname, (rec, don) in {"into_inactive": (pr["inactive"], pr["active"]),
                                  "into_active": (pr["active"], pr["inactive"])}.items():
            post_s, out_s = forward(swap_window(st["x_pad"], rec, don))
            rr, cc = rec
            for off, j in [("dw", 2), ("dh", 3)]:
                oi = ANCHOR_TYPE * 4 + j
                contrib = ((post_s[:, rr, cc] - st["post"][:, rr, cc]) * W_out[oi]).double().numpy()
                measured = float(out_s[oi, rr, cc] - st["out"][oi, rr, cc])
                full_check.append(abs(float(contrib.sum()) - measured))
                preds = {"zero": 0.0, "229_alone": float(contrib[229]),
                         "shortlist_229_173_43": float(sum(contrib[c] for c in SHORTLIST))}
                row = {"image_id": pr["image_id"], "direction": dname, "offset": off, "measured": measured,
                       "omitted_shortlist": measured - preds["shortlist_229_173_43"],
                       "remainder_outside_shortlist": float(contrib.sum() - sum(contrib[c] for c in SHORTLIST))}
                for name, val in preds.items():
                    row[f"pred_{name}"] = val
                    row[f"abs_err_{name}"] = abs(val - measured)
                    row[f"sign_agree_{name}"] = bool(category(val) == category(measured))
                    row[f"omitted_{name}"] = measured - val
                rows.append(row)

    max_full = max(full_check) if full_check else float("nan")
    if args.discovery and (not math.isfinite(max_full) or max_full > 1e-4):
        raise SystemExit(f"Discovery reconstruction failed: {max_full:.2e}")
    if args.smoke:
        print(f"Discovery smoke passed on image {iid}: {len(pairs)} pairs, max error {max_full:.2e}")
        return

    def boot_mean(vals_by_img):
        ids = list(vals_by_img)
        if not ids:
            return None
        vals = np.array([np.mean(vals_by_img[i]) for i in ids])
        rng = np.random.default_rng(3)
        boots = [vals[rng.choice(len(ids), len(ids), replace=True)].mean() for _ in range(N_BOOT)]
        return {"mean": float(vals.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "images": len(ids), "pairs": int(sum(len(vals_by_img[i]) for i in ids))}

    summary = {}
    constants = {}
    for dname in ["into_inactive", "into_active"]:
        for off in ["dw", "dh"]:
            rs = [r for r in rows if r["direction"] == dname and r["offset"] == off]
            cell = {}
            for name in ["zero", "229_alone", "shortlist_229_173_43"]:
                by = {}
                for r in rs:
                    by.setdefault(r["image_id"], []).append(r[f"abs_err_{name}"])
                err = boot_mean(by)
                by = {}
                for r in rs:
                    by.setdefault(r["image_id"], []).append(float(r[f"sign_agree_{name}"]))
                agree = boot_mean(by)
                by = {}
                for r in rs:
                    by.setdefault(r["image_id"], []).append(r[f"omitted_{name}"])
                om = boot_mean(by)
                cell[name] = {"abs_error": err, "sign_agreement": agree, "omitted_mean": om}
            by = {}
            for r in rs:
                by.setdefault(r["image_id"], []).append(r["abs_err_shortlist_229_173_43"] - r["abs_err_229_alone"])
            cell["paired_shortlist_minus_229_error"] = boot_mean(by)
            summary[f"{dname}:{off}"] = cell
            if args.discovery:
                constants[f"{dname}:{off}"] = {
                    "direction_only": image_weighted_median(rs, "measured"),
                    "shortlist_residual": image_weighted_median(rs, "omitted_shortlist"),
                }

    out = {"source": args.source, "frozen": {"shortlist": SHORTLIST, "near_zero": NEAR_ZERO, "swap": SWAP,
                                             "anchor_type": ANCHOR_TYPE},
           f"{split}_images": sorted(selected_ids), f"{split}_pairs": len(pairs),
           "full_channel_check_max_abs_error": max_full, "summary": summary, "rows": rows}
    if args.discovery:
        out["prediction_constants"] = constants
    with jf.open("x") as output:
        json.dump(out, output, indent=2)

    md = [f"# Frozen-shortlist validation: {args.tag}", "",
          f"Shortlist (frozen before validation): {SHORTLIST}. Near-zero rule: |x| < {NEAR_ZERO} counts as zero.",
          f"{split.capitalize()}: {len(selected_ids)} far-background images, {len(pairs)} matched pairs.",
          f"Full 672-channel reconstruction: max abs error {max_full:.2e}.", ""]
    if args.discovery:
        md += ["| Condition | Direction-only baseline | Shortlist residual correction |",
               "|---|---:|---:|"]
        for condition, fitted in constants.items():
            md.append(f"| {condition} | {fitted['direction_only']:+.4f} | {fitted['shortlist_residual']:+.4f} |")
        md.append("")
    for key, cell in summary.items():
        dname, off = key.split(":")
        md += [f"## {dname}, {off}", "", "| prediction | abs error | sign agreement | omitted (measured - prediction) |", "|---|---|---|---|"]
        for name in ["zero", "229_alone", "shortlist_229_173_43"]:
            c = cell[name]
            f_ = lambda x: "n/a" if x is None else f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
            e = c["abs_error"]
            ag = c["sign_agreement"]
            e_txt = "n/a" if e is None else "%.3f" % e["mean"]
            a_txt = "n/a" if ag is None else "%.2f" % ag["mean"]
            md.append("| " + name + " | " + e_txt + " | " + a_txt + " | " + f_(c["omitted_mean"]) + " |")
        pd_ = cell["paired_shortlist_minus_229_error"]
        if pd_:
            md.append(f"- paired error difference (shortlist minus 229 alone): {pd_['mean']:+.3f} "
                      f"[{pd_['ci95'][0]:+.3f}, {pd_['ci95'][1]:+.3f}] over {pd_['images']} images")
        md.append("")
    md += ["Image-level intervals: 2000 cluster bootstrap resamples over images. A prediction that fails here is reported as failing."]
    with mf.open("x") as output:
        output.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


if __name__ == "__main__":
    main()
