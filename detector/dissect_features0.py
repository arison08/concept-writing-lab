"""Network dissection of backbone.features.0 (672 channels) on the TUNING split.

For each channel, find which COCO object category its strongest activations overlap most.

Method (after Bau et al., Network Dissection):
  1. Upsample each channel's 20x20 map to the 320x320 network input.
  2. Threshold at the channel's 99.5th percentile (estimated from a random pixel sample).
  3. Compare the binary map with each category's COCO object mask.
     Score = IoU, accumulated over all tuning images.
  4. Labels: best category if its IoU exceeds a null threshold (see 5).

Null baseline (step 5):
  Recompute every overlap with the masks SHUFFLED across images (each image gets another
  image's masks). Real labels must beat the null. The threshold is the 95th percentile of all
  null IoUs over every (channel, category) pair. We also report the old fixed cut-off 0.04.

Specificity check (--causal N --controls M):
  Zero one channel at a time and measure per-category AP for all 80 categories.
  For a labelled channel, ask:
    - own_delta: how much its own labelled category lost
    - share: own_delta as a fraction of the total category damage (positive drops)
    - rank: 1 means its own category lost the most AP
  Test channels are the N highest-overlap labelled channels. Controls are M random labelled
  channels. If the labels mean something, the tested channels should show a larger share and a
  better rank than the controls.

Only tuning images are used. The held-out split is never touched.

Usage:
  .venv/bin/python detector/dissect_features0.py --causal 20 --controls 20
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
QUANTILE = 0.995
SAMPLES_PER_IMAGE = 200
IOU_CUT = 0.04
INPUT = 320
SEED = 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--causal", type=int, default=0, help="number of top labelled channels to test")
    p.add_argument("--controls", type=int, default=0, help="number of random labelled control channels")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    tune_ids = make_split(coco, 500, 1000, 0)["tune"]
    n = len(tune_ids)

    cats = coco.loadCats(coco.getCatIds())
    cat_ids = [c["id"] for c in cats]
    cat_names = [c["name"] for c in cats]
    cat_index = {cid: k for k, cid in enumerate(cat_ids)}
    K = len(cat_ids)

    block = model.backbone.features[0]
    C = 672
    gen = torch.Generator().manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    def load(iid):
        info = coco.loadImgs(iid)[0]
        img = read_image(str(ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
        return img.to(device).float() / 255.0, info

    def batch_feats(ids):
        imgs = [load(i)[0] for i in ids]
        il, _ = model.transform(imgs)  # resize to 320x320, normalise
        with torch.no_grad():
            feats = block(il.tensors)
        return feats, il.image_sizes

    def upsampled(feat_i, h, w):
        up = F.interpolate(feat_i[None], size=(INPUT, INPUT), mode="bilinear", align_corners=False)[0]
        return up[:, :h, :w]

    def category_masks(iid, h, w):
        M = torch.zeros(K, h, w)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
            m = torch.from_numpy(coco.annToMask(ann)).float()[None, None]
            m = F.interpolate(m, size=(h, w), mode="nearest")[0, 0]
            k = cat_index[ann["category_id"]]
            M[k] = torch.maximum(M[k], m)
        return M.reshape(K, -1).to(device)

    # ---- pass 1: per-channel threshold ---------------------------------------
    samples = torch.empty(C, n * SAMPLES_PER_IMAGE, dtype=torch.float16)
    p_ = 0
    for start in range(0, n, 8):
        feats, sizes = batch_feats(tune_ids[start:start + 8])
        for i, (h, w) in enumerate(sizes):
            region = upsampled(feats[i], h, w).reshape(C, -1)
            idx = torch.randint(0, region.shape[1], (SAMPLES_PER_IMAGE,), generator=gen)
            samples[:, p_:p_ + SAMPLES_PER_IMAGE] = region[:, idx.to(device)].half().cpu()
            p_ += SAMPLES_PER_IMAGE
    T = torch.tensor([torch.quantile(samples[c].float(), QUANTILE).item() for c in range(C)],
                     device=device)
    print(f"thresholds: min {T.min():.3f}  median {T.median():.3f}  max {T.max():.3f}", flush=True)

    # ---- pass 2: real and shuffled-null overlaps --------------------------------
    perm = rng.permutation(n)
    for g in range(n):  # null masks must not be the image's own masks
        if perm[g] == g:
            j = (g + 1) % n
            perm[g], perm[j] = perm[j], perm[g]
    I_real = torch.zeros(C, K, dtype=torch.float64, device=device)
    U_real = torch.zeros(C, K, dtype=torch.float64, device=device)
    I_null = torch.zeros(C, K, dtype=torch.float64, device=device)
    U_null = torch.zeros(C, K, dtype=torch.float64, device=device)
    for start in range(0, n, 8):
        ids = tune_ids[start:start + 8]
        feats, sizes = batch_feats(ids)
        for i, (g_idx, (h, w)) in enumerate(zip(range(start, start + len(ids)), sizes)):
            region = upsampled(feats[i], h, w).reshape(C, -1)
            B = (region > T[:, None]).float()
            M_real = category_masks(tune_ids[g_idx], h, w).float()
            M_null = category_masks(tune_ids[perm[g_idx]], h, w).float()
            inter_r = B @ M_real.T
            inter_n = B @ M_null.T
            I_real += inter_r.double()
            U_real += (B.sum(1)[:, None] + M_real.sum(1)[None, :] - inter_r).double()
            I_null += inter_n.double()
            U_null += (B.sum(1)[:, None] + M_null.sum(1)[None, :] - inter_n).double()
    iou = (I_real / U_real.clamp(min=1)).cpu().numpy()        # (C, K)
    iou_null = (I_null / U_null.clamp(min=1)).cpu().numpy()   # (C, K)

    null_threshold = float(np.percentile(iou_null, 95))
    best = iou.argmax(1)
    best_iou = iou[np.arange(C), best]
    second = np.argsort(-iou, axis=1)[:, 1]
    second_iou = iou[np.arange(C), second]
    null_best = iou_null.max(1)

    per_channel = []
    for c in range(C):
        significant = bool(best_iou[c] > null_threshold)
        labelled_fixed = bool(best_iou[c] >= IOU_CUT)
        per_channel.append({
            "channel": c,
            "label": cat_names[best[c]] if significant else None,
            "iou": float(best_iou[c]),
            "second_label": cat_names[second[c]],
            "second_iou": float(second_iou[c]),
            "null_best_iou": float(null_best[c]),
            "labelled_at_fixed_cut": labelled_fixed,
            "threshold": float(T[c]),
        })

    n_sig = sum(1 for r in per_channel if r["label"])
    n_fixed = sum(1 for r in per_channel if r["labelled_at_fixed_cut"])
    n_null_fixed = int((iou_null.max(1) >= IOU_CUT).sum())
    print(f"\nnull threshold (95th pct of shuffled IoUs): {null_threshold:.4f}")
    print(f"null: channels whose best shuffled IoU >= {IOU_CUT}: {n_null_fixed} / {C}")
    print(f"real: channels labelled at fixed cut {IOU_CUT}: {n_fixed} / {C}")
    print(f"real: channels labelled above the null threshold: {n_sig} / {C}")
    counts = {}
    for r in per_channel:
        if r["label"]:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
    print("most common significant labels:", sorted(counts.items(), key=lambda kv: -kv[1])[:10])

    print("\ntop 20 channels by overlap:")
    for r in sorted(per_channel, key=lambda r: -r["iou"])[:20]:
        flag = "" if r["label"] else "  (below null)"
        print(f"  ch {r['channel']:>3}  {r['label'] or '-':<14} IoU {r['iou']:.3f}"
              f"  null {r['null_best_iou']:.3f}{flag}")

    result = {"weights": str(weights), "split": "tune", "images": n, "quantile": QUANTILE,
              "null_threshold_95pct": null_threshold, "fixed_cut": IOU_CUT,
              "labelled_significant": n_sig, "labelled_fixed_cut": n_fixed,
              "null_fixed_cut_count": n_null_fixed, "label_counts": counts,
              "channels": per_channel, "iou_matrix": iou.tolist()}

    # ---- specificity check ----------------------------------------------------
    if args.causal > 0 or args.controls > 0:
        labelled = [r for r in per_channel if r["label"]]
        by_iou = sorted(labelled, key=lambda r: -r["iou"])
        tested = by_iou[:args.causal]
        pool = by_iou[args.causal:]
        if args.controls and pool:
            ctrl_idx = rng.choice(len(pool), size=min(args.controls, len(pool)), replace=False)
            controls = [pool[i] for i in ctrl_idx]
        else:
            controls = []

        state = {"mask": None}

        def apply_mask(m, i, o):
            return o * state["mask"].view(1, -1, 1, 1)

        handle = block.register_forward_hook(apply_mask)

        def eval_all(zeroed):
            m = torch.ones(C, device=device)
            if zeroed is not None:
                m[zeroed] = 0.0
            state["mask"] = m
            dets = []
            with torch.no_grad():
                for start in range(0, n, 8):
                    ids = tune_ids[start:start + 8]
                    imgs = [load(i)[0] for i in ids]
                    outs = model(imgs)
                    for iid, o in zip(ids, outs):
                        for b, s, l in zip(o["boxes"].tolist(), o["scores"].tolist(),
                                           o["labels"].tolist()):
                            x1, y1, x2, y2 = b
                            dets.append({"image_id": iid, "category_id": int(l),
                                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
            coco_dt = coco.loadRes(dets)
            ev = COCOeval(coco, coco_dt, "bbox")
            ev.params.imgIds = tune_ids
            with contextlib.redirect_stdout(io.StringIO()):
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            prec = ev.eval["precision"][:, :, :, 0, 2]   # IoU x recall x category, area all, maxDets 100
            per_cat = np.full(K, np.nan)
            for k in range(K):
                v = prec[:, :, k]
                v = v[v > -1]
                if v.size:
                    per_cat[k] = v.mean()
            return per_cat, float(ev.stats[0])

        base_cat, base_overall = eval_all(None)
        print(f"\nspecificity check: baseline overall AP {base_overall:.4f}", flush=True)

        def test(role, r):
            k = cat_names.index(r["label"])
            vec, overall = eval_all([r["channel"]])
            d = vec - base_cat
            valid = ~np.isnan(d)
            own = float(d[k]) if valid[k] else float("nan")
            drops = np.clip(-d[valid], 0, None)
            share = float(-own / drops.sum()) if drops.sum() > 0 and not np.isnan(own) else float("nan")
            rank = int(1 + np.sum(d[valid] < own)) if not np.isnan(own) else None
            row = {"role": role, "channel": r["channel"], "label": r["label"], "iou": r["iou"],
                   "own_delta": own, "share": share, "rank": rank,
                   "overall_delta": overall - base_overall}
            print(f"  [{role:<7}] ch {r['channel']:>3}  {r['label']:<14} IoU {r['iou']:.3f}  "
                  f"own {own:+.4f}  share {share:.2f}  rank {rank}  overall {overall - base_overall:+.4f}",
                  flush=True)
            return row

        rows = [test("tested", r) for r in tested] + [test("control", r) for r in controls]
        summary = {}
        for role in ["tested", "control"]:
            rs = [x for x in rows if x["role"] == role and x["share"] == x["share"]]
            if rs:
                summary[role] = {"n": len(rs),
                                 "median_share": float(np.median([x["share"] for x in rs])),
                                 "median_rank": float(np.median([x["rank"] for x in rs])),
                                 "rank1_count": sum(1 for x in rs if x["rank"] == 1)}
        print("\nsummary (share: fraction of total category damage on its own label; rank 1 = biggest drop):")
        for role, s in summary.items():
            print(f"  {role:<8} n={s['n']}  median share {s['median_share']:.2f}  "
                  f"median rank {s['median_rank']:.1f}  rank-1 count {s['rank1_count']}")
        result["specificity"] = {"baseline_overall_AP": base_overall, "rows": rows, "summary": summary}
        handle.remove()

    out_file = OUT / "dissection_features0_tune.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"\nsaved: {out_file}")


if __name__ == "__main__":
    main()
