"""Which regression channels carry the type-5 dw and dh change under the joint 53+72 swap?

Discovery only (validation untouched). Same pairs, same padded swap of the 3x3 windows of inputs 53 and 72,
and the same two donor directions as research/upstream_swap.py.

For each pair and each direction, at the recipient cell and anchor type 5:
  contribution_c = (post_swap_c - post_base_c) * W_out[k*4 + j, c]      for regression channels c = 0..671
  j = 2 (dw) or 3 (dh), k = 5.
  post = ReLU6 of the regression head's BatchNorm output (the head gate of each channel).
Check: sum over c of contribution_c equals the measured offset change pw(post_swap) - pw(post_base) to numerical
precision (the output bias cancels).

Reported:
  - channel 229 contribution, remainder (sum of all other channels), total
  - the 229 part's sign and image-averaged size
  - channels other than 229 ranked by signed, image-averaged contribution (per direction, per dw/dh)
  - channels that oppose 229 (opposite sign, same direction), the top 1, 3 and 5 and their share of the remainder
  - agreement across the two directions: overlap of the top opposing channels and the correlation of
    image-averaged contribution vectors (opposing gates should give negative correlation if the same channels respond)
  - failure cases: images where the top opposing channel does not oppose 229, and images where the
    remainder reverses 229's effect

Image-level 95% intervals: 2000 image-cluster bootstrap resamples.

Usage (run one at a time):
  .venv/bin/python research/upstream_swap_contributors.py --source research/audit/boundary_preference_smoke2.json --tag smoke
  .venv/bin/python research/upstream_swap_contributors.py --source research/audit/boundary_preference_pilot.json --tag pilot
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
CH = 229
SWAP = [53, 72]
ANCHOR_TYPE = 5
CELL = 16
INPUT = 320
TOP_N = 5
N_BOOT = 2000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)   # inference only; avoids autograd tensors in numpy conversions
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    src = json.loads(Path(args.source).read_text())
    recs = [r for r in src["records"] if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]
    img_ids = sorted({r["image_id"] for r in recs})
    shuffled = list(img_ids)
    random.Random(fb.SEED).shuffle(shuffled)
    disc_ids = set(shuffled[:math.ceil(len(shuffled) / 2)])
    by_img = {}
    for r in recs:
        if r["image_id"] in disc_ids:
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
    with torch.no_grad():
        s1 = bn1.weight / torch.sqrt(bn1.running_var + bn1.eps)
        Wf = proj.weight[:, :, 0, 0] * s1[:, None]
        bf = bn1.bias - s1 * bn1.running_mean
        s_h = bn_h.weight / torch.sqrt(bn_h.running_var + bn_h.eps)
        dw_w = dw_h.weight[:, 0]
        dw_b = bn_h.bias - s_h * bn_h.running_mean
        W_out = pw_h.weight[:, :, 0, 0]                       # (24, 672)
        b_out = pw_h.bias

    def forward(x):
        z = torch.einsum("oi,ihw->ohw", Wf, x) + bf[:, None, None]
        feat0 = F.hardswish(z)
        d = F.conv2d(feat0[None], dw_w[:, None], padding=1, groups=672)[0]
        h = d * s_h[:, None, None] + dw_b[:, None, None]
        post = F.relu6(h)
        out = torch.einsum("oc,chw->ohw", W_out, post) + b_out[:, None, None]
        return h, post, out

    # per-image state
    store = {}
    for iid in sorted(by_img):
        img = fb.image_tensor(model, coco, iid)
        il, _ = model.transform([img])
        with torch.no_grad():
            x = block[:-1](il.tensors)[0]
            h, post, out = forward(x)
        store[iid] = {"x_pad": F.pad(x, (1, 1, 1, 1)), "post": post, "out": out}

    # matched discovery pairs (same rule as the other diagnostics)
    pairs = []
    for iid in sorted(by_img):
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

    def swap_window(x_pad, dst, src):
        xp = x_pad.clone()
        rr, cc = dst
        sr, sc = src
        for j in SWAP:
            xp[j, rr:rr + 3, cc:cc + 3] = x_pad[j, sr:sr + 3, sc:sc + 3]
        return xp[:, 1:-1, 1:-1]

    # per-pair contributions
    verify = []
    rows = []            # per pair, per direction, per offset: scalar summaries
    chan_sum = {}        # (direction, offset) -> {image: sum over pairs of contribution vector}
    chan_n = {}
    for pr in pairs:
        iid = pr["image_id"]
        st = store[iid]
        for dname, (rec, don) in {"into_inactive": (pr["inactive"], pr["active"]),
                                  "into_active": (pr["active"], pr["inactive"])}.items():
            xs = swap_window(st["x_pad"], rec, don)
            _, post_s, out_s = forward(xs)
            rr, cc = rec
            for off, j in [("dw", 2), ("dh", 3)]:
                oi = ANCHOR_TYPE * 4 + j
                dpost = (post_s[:, rr, cc] - st["post"][:, rr, cc]).double()
                contrib = (dpost * W_out[oi].double()).numpy()            # (672,)
                measured = float(out_s[oi, rr, cc] - st["out"][oi, rr, cc])
                verify.append(abs(float(contrib.sum()) - measured))
                key = (dname, off)
                acc = chan_sum.setdefault(key, {}).setdefault(iid, np.zeros(672))
                acc += contrib
                chan_n.setdefault(key, {}).setdefault(iid, 0)
                chan_n[key][iid] += 1
                rows.append({"image_id": iid, "direction": dname, "offset": off,
                             "ch229": float(contrib[CH]), "total": float(contrib.sum()),
                             "remainder": float(contrib.sum() - contrib[CH])})

    max_verify = max(verify) if verify else float("nan")

    def image_mean_vector(key):
        d = chan_sum[key]
        return {i: v / chan_n[key][i] for i, v in d.items()}

    def interval(vals_by_img):
        ids = list(vals_by_img)
        vals = np.array([vals_by_img[i] for i in ids])
        rng = np.random.default_rng(1)
        boots = [vals[rng.choice(len(ids), len(ids), replace=True)].mean(axis=0) for _ in range(N_BOOT)]
        boots = np.array(boots)
        return vals.mean(axis=0), np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)

    summary = {}
    for dname in ["into_inactive", "into_active"]:
        for off in ["dw", "dh"]:
            key = (dname, off)
            means = image_mean_vector(key)
            per_img_229 = {i: float(v[CH]) for i, v in means.items()}
            per_img_rem = {i: float(v.sum() - v[CH]) for i, v in means.items()}
            per_img_tot = {i: float(v.sum()) for i, v in means.items()}
            ids = list(per_img_229)
            v229 = np.array([per_img_229[i] for i in ids])
            rng = np.random.default_rng(2)
            boots229 = [v229[rng.choice(len(ids), len(ids), replace=True)].mean() for _ in range(N_BOOT)]
            vrem = np.array([per_img_rem[i] for i in ids])
            bootsr = [vrem[rng.choice(len(ids), len(ids), replace=True)].mean() for _ in range(N_BOOT)]
            vtot = np.array([per_img_tot[i] for i in ids])
            bootst = [vtot[rng.choice(len(ids), len(ids), replace=True)].mean() for _ in range(N_BOOT)]
            avg = np.array([means[i] for i in ids]).mean(axis=0)          # image-averaged channel vector
            oppose_sign = -np.sign(avg[CH]) if avg[CH] != 0 else 0.0
            others = [c for c in range(672) if c != CH]
            ranked = sorted(others, key=lambda c: -avg[c] * np.sign(avg[CH]) if avg[CH] != 0 else -avg[c])
            opposing = [c for c in others if np.sign(avg[c]) == oppose_sign and avg[c] != 0]
            top_opp = sorted(opposing, key=lambda c: -abs(avg[c]))
            share = {}
            for k in (1, 3, 5):
                s_ = sum(avg[c] for c in top_opp[:k])
                remainder_mean = float(avg.sum() - avg[CH])          # denominator: the remainder, not the total
                share[str(k)] = float(s_ / remainder_mean) if remainder_mean != 0 else None
            rev_fail = [i for i in ids if np.sign(per_img_rem[i]) != np.sign(per_img_229[i])
                        and per_img_229[i] != 0]
            top1_fail = []
            for i in ids:
                v = means[i]
                o_s = -np.sign(v[CH]) if v[CH] != 0 else 0
                cands = sorted([c for c in others if np.sign(v[c]) == o_s and v[c] != 0], key=lambda c: -abs(v[c]))
                if not cands:
                    top1_fail.append(i)
            summary[f"{dname}:{off}"] = {
                "ch229": {"mean": float(v229.mean()), "ci95": [float(np.percentile(boots229, 2.5)), float(np.percentile(boots229, 97.5))]},
                "remainder": {"mean": float(vrem.mean()), "ci95": [float(np.percentile(bootsr, 2.5)), float(np.percentile(bootsr, 97.5))]},
                "total": {"mean": float(vtot.mean()), "ci95": [float(np.percentile(bootst, 2.5)), float(np.percentile(bootst, 97.5))]},
                "remainder_reverses_229_images": len(rev_fail), "images": len(ids),
                "top_opposing_channels": [{"channel": int(c), "image_mean_contrib": float(avg[c])} for c in top_opp[:TOP_N]],
                "top_ranked_signed_channels": [{"channel": int(c), "image_mean_contrib": float(avg[c])} for c in ranked[:TOP_N]],
                "share_of_total_top_k_opposing": share,
                "images_where_no_channel_opposes_229": len(top1_fail),
                "image_mean_vector": avg.tolist(),
            }

    # agreement across directions for each offset
    agreement = {}
    for off in ["dw", "dh"]:
        a = np.array(summary[f"into_inactive:{off}"]["image_mean_vector"])
        b = np.array(summary[f"into_active:{off}"]["image_mean_vector"])
        others = [c for c in range(672) if c != CH]
        corr = float(np.corrcoef(a[others], b[others])[0, 1])
        oa = {d["channel"] for d in summary[f"into_inactive:{off}"]["top_opposing_channels"]}
        ob = {d["channel"] for d in summary[f"into_active:{off}"]["top_opposing_channels"]}
        agreement[off] = {"corr_other_channels_across_directions": corr,
                          "top5_opposing_overlap": sorted(oa & ob), "top5_overlap_count": len(oa & ob)}

    for k in list(summary):
        summary[k].pop("image_mean_vector")

    out = {"source": args.source, "scope": "discovery pairs only; validation untouched", "pairs": len(pairs),
           "images": len(by_img), "verification_max_abs_error": max_verify, "summary": summary,
           "agreement_across_directions": agreement, "rows": rows}
    jf = AUDIT / f"upstream_swap_contributors{tag}.json"
    jf.write_text(json.dumps(out, indent=2))

    md = [f"# Regression-channel contributions to the type-5 offsets under the joint 53+72 swap: {args.tag or 'run'}", "",
          f"Discovery pairs: {len(pairs)} from {len(by_img)} images. Validation untouched.",
          f"Verification: sum of 672 contributions vs measured offset change, max abs error {max_verify:.2e}.", ""]
    for key, s_ in summary.items():
        dname, off = key.split(":")
        md += [f"## {dname}, {off}", "",
               f"- channel 229: {s_['ch229']['mean']:+.4f} [{s_['ch229']['ci95'][0]:+.4f}, {s_['ch229']['ci95'][1]:+.4f}]",
               f"- remainder (all other channels): {s_['remainder']['mean']:+.4f} [{s_['remainder']['ci95'][0]:+.4f}, {s_['remainder']['ci95'][1]:+.4f}]",
               f"- total: {s_['total']['mean']:+.4f} [{s_['total']['ci95'][0]:+.4f}, {s_['total']['ci95'][1]:+.4f}]",
               f"- images where the remainder reverses 229: {s_['remainder_reverses_229_images']} of {s_['images']}",
               f"- top opposing channels (image-averaged): " + ", ".join(f"{d['channel']} ({d['image_mean_contrib']:+.4f})" for d in s_["top_opposing_channels"]),
               f"- top ranked by signed effect in 229's direction: " + ", ".join(f"{d['channel']} ({d['image_mean_contrib']:+.4f})" for d in s_["top_ranked_signed_channels"]),
               f"- share of remainder from the top 1, 3, 5 opposing channels: {s_['share_of_total_top_k_opposing']}",
               f"- images where no channel opposes 229: {s_['images_where_no_channel_opposes_229']}", ""]
    md += ["## Agreement across directions", ""]
    for off, a in agreement.items():
        md.append(f"- {off}: correlation of the other channels' image-averaged contributions between directions "
                  f"{a['corr_other_channels_across_directions']:+.3f}; channels in both top-5 opposing lists: "
                  f"{a['top5_overlap_count']} {a['top5_opposing_overlap']}")
    md += ["", "A negative correlation means the same channels move the offsets in opposite directions when the gate reverses."]
    mf = AUDIT / f"upstream_swap_contributors{tag}_summary.md"
    mf.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


if __name__ == "__main__":
    main()
