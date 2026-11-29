"""Network dissection of one backbone layer of the pretrained SSDLite (no training).

Labels each channel of a chosen layer with the COCO category its strongest activations overlap
most, and checks the labels with two tests.

Layers (names match the backbone modules):
  features.0 (672 ch, 20x20)   features.1 (480 ch, 10x10)
  extra.0 (512 ch, 5x5)        extra.1 (256 ch, 3x3)   extra.2 (256 ch, 2x2)   extra.3 (128 ch, 1x1)

Datasets:
  tune   : the 500 TUNING images from val2017 (held-out test images are never used)
  train  : the train2017 subset from comparison/prepare_train_subset.py (5,000 images), used only
           for diagnosis; never for choosing edits

Method (after Bau et al., Network Dissection):
  1. Upsample each channel's map to the 320x320 network input.
  2. Threshold at the channel's 99.5th percentile (from a random pixel sample).
  3. IoU between the thresholded map and each category mask, summed over all images.

Null tests:
  shuffle : each image's activation map is compared with another image's masks.
  shift   : each image's activation map is rolled by a random offset (same pattern, misaligned
            with its objects). This is the stronger null: it keeps large-object bias in the chance level.
  A label is significant if its best IoU exceeds the 95th percentile of the shift-null IoUs.

Specificity check (--causal N --controls M, or --channels a,b,c):
  Zero one channel at a time, measure per-category AP for all 80 categories.
  own_delta: AP change for the channel's own labelled category.
  share    : own_delta as a fraction of total category damage (positive drops only).
  rank     : 1 means its own category lost the most AP.
  Tested channels are the N highest-overlap labelled channels (or --channels). Controls are M random
  labelled channels. Labels mean something only if tested channels beat controls.

Usage:
  .venv/bin/python detector/dissect.py --layer features.0 --data tune --causal 20 --controls 20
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
LAYERS = ["features.0", "features.1", "extra.0", "extra.1", "extra.2", "extra.3"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", default="features.0", choices=LAYERS)
    p.add_argument("--data", default="tune", choices=["tune", "train"])
    p.add_argument("--causal", type=int, default=0, help="test the top N labelled channels")
    p.add_argument("--controls", type=int, default=0, help="random labelled control channels")
    p.add_argument("--channels", default="", help="comma list of channels to test instead of top N")
    p.add_argument("--tag", default="", help="suffix for the output file name")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()

    if args.data == "tune":
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
        ids = make_split(coco, 500, 1000, 0)["tune"]
        img_dir = ROOT / "val2017"
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            coco = COCO(str(ROOT / "annotations/train_subset.json"))
        ids = sorted(coco.getImgIds())
        img_dir = ROOT / "train_subset"
    n = len(ids)

    cats = coco.loadCats(coco.getCatIds())
    cat_ids = [c["id"] for c in cats]
    cat_names = [c["name"] for c in cats]
    cat_index = {cid: k for k, cid in enumerate(cat_ids)}
    K = len(cat_ids)

    if args.layer.startswith("features."):
        block = model.backbone.features[int(args.layer.split(".")[1])]
    else:
        block = model.backbone.extra[int(args.layer.split(".")[1])]
    src = LAYERS.index(args.layer)  # index into the backbone's list of source maps

    gen = torch.Generator().manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    def load(iid):
        info = coco.loadImgs(iid)[0]
        img = read_image(str(img_dir / info["file_name"]), mode=ImageReadMode.RGB)
        return img.to(device).float() / 255.0, info

    def batch_feats(batch_ids):
        imgs = [load(i)[0] for i in batch_ids]
        il, _ = model.transform(imgs)  # resize to 320x320, normalise
        with torch.no_grad():
            sources = list(model.backbone(il.tensors).values())  # OrderedDict keyed "0".."5" -> list
        return sources[src], il.image_sizes

    def upsampled(feat_i):
        return F.interpolate(feat_i[None], size=(INPUT, INPUT), mode="bilinear",
                             align_corners=False)[0]

    def category_masks(iid):
        M = torch.zeros(K, INPUT, INPUT)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
            m = torch.from_numpy(coco.annToMask(ann)).float()[None, None]
            m = F.interpolate(m, size=(INPUT, INPUT), mode="nearest")[0, 0]
            k = cat_index[ann["category_id"]]
            M[k] = torch.maximum(M[k], m)
        return M.reshape(K, -1).to(device)

    # channel count from one probe image
    probe, _ = batch_feats(ids[:1])
    C = probe.shape[1]
    print(f"layer {args.layer}: {C} channels, map {tuple(probe.shape[2:])}, dataset {args.data} "
          f"({n} images)", flush=True)

    # ---- pass 1: per-channel threshold ----------------------------------------
    samples = torch.empty(C, n * SAMPLES_PER_IMAGE, dtype=torch.float16)
    p_ = 0
    for start in range(0, n, 8):
        feats, _ = batch_feats(ids[start:start + 8])
        for i in range(feats.shape[0]):
            region = upsampled(feats[i]).reshape(C, -1)
            idx = torch.randint(0, region.shape[1], (SAMPLES_PER_IMAGE,), generator=gen)
            samples[:, p_:p_ + SAMPLES_PER_IMAGE] = region[:, idx.to(device)].half().cpu()
            p_ += SAMPLES_PER_IMAGE
    T = torch.tensor([torch.quantile(samples[c].float(), QUANTILE).item() for c in range(C)],
                     device=device)
    print(f"thresholds: min {T.min():.3f}  median {T.median():.3f}  max {T.max():.3f}", flush=True)

    # ---- pass 2: real, shuffled and shifted overlaps ----------------------------
    perm = rng.permutation(n)
    for g in range(n):
        if perm[g] == g:
            j = (g + 1) % n
            perm[g], perm[j] = perm[j], perm[g]

    def acc_zero():
        return torch.zeros(C, K, dtype=torch.float64, device=device)

    I_r, U_r = acc_zero(), acc_zero()
    I_s, U_s = acc_zero(), acc_zero()
    I_h, U_h = acc_zero(), acc_zero()
    for start in range(0, n, 8):
        batch = list(range(start, min(start + 8, n)))
        feats, _ = batch_feats([ids[g] for g in batch])
        for i, g in enumerate(batch):
            region = upsampled(feats[i])                       # (C, 320, 320)
            Bmap = (region > T[:, None, None]).float()
            B = Bmap.reshape(C, -1)
            M_real = category_masks(ids[g]).float()
            M_shuf = category_masks(ids[perm[g]]).float()
            dy, dx = (int(v) for v in rng.integers(-INPUT // 2, INPUT // 2, size=2))
            B_shift = torch.roll(Bmap, shifts=(dy, dx), dims=(1, 2)).reshape(C, -1)
            for M, I_, U_, Bx in [(M_real, I_r, U_r, B), (M_shuf, I_s, U_s, B),
                                  (M_real, I_h, U_h, B_shift)]:
                inter = Bx @ M.T
                I_ += inter.double()
                U_ += (Bx.sum(1)[:, None] + M.sum(1)[None, :] - inter).double()
    iou = (I_r / U_r.clamp(min=1)).cpu().numpy()
    iou_shuf = (I_s / U_s.clamp(min=1)).cpu().numpy()
    iou_shift = (I_h / U_h.clamp(min=1)).cpu().numpy()

    shift_threshold = float(np.percentile(iou_shift, 95))
    shuf_threshold = float(np.percentile(iou_shuf, 95))
    best = iou.argmax(1)
    best_iou = iou[np.arange(C), best]
    second = np.argsort(-iou, axis=1)[:, 1]
    second_iou = iou[np.arange(C), second]

    per_channel = []
    for c in range(C):
        significant = bool(best_iou[c] > shift_threshold)
        per_channel.append({
            "channel": c,
            "label": cat_names[best[c]] if significant else None,
            "iou": float(best_iou[c]),
            "second_label": cat_names[second[c]],
            "second_iou": float(second_iou[c]),
            "shift_null_best_iou": float(iou_shift[c].max()),
            "shuffle_null_best_iou": float(iou_shuf[c].max()),
            "above_fixed_cut": bool(best_iou[c] >= IOU_CUT),
            "threshold": float(T[c]),
        })

    n_sig = sum(1 for r in per_channel if r["label"])
    n_fixed = sum(1 for r in per_channel if r["above_fixed_cut"])
    n_shift_fixed = int((iou_shift.max(1) >= IOU_CUT).sum())
    n_shuf_fixed = int((iou_shuf.max(1) >= IOU_CUT).sum())
    print(f"\nshift null 95th pct: {shift_threshold:.4f}   shuffle null 95th pct: {shuf_threshold:.4f}")
    print(f"null channels with best IoU >= {IOU_CUT}:  shift {n_shift_fixed}/{C}   shuffle {n_shuf_fixed}/{C}")
    print(f"real channels with best IoU >= {IOU_CUT}:  {n_fixed}/{C}")
    print(f"real channels above the shift null:     {n_sig}/{C}")
    counts = {}
    for r in per_channel:
        if r["label"]:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
    print("most common significant labels:", sorted(counts.items(), key=lambda kv: -kv[1])[:10])

    print("\ntop 20 channels by overlap:")
    for r in sorted(per_channel, key=lambda r: -r["iou"])[:20]:
        flag = "" if r["label"] else "  (not above shift null)"
        print(f"  ch {r['channel']:>3}  {best_label(r):<14} IoU {r['iou']:.3f}"
              f"  shift-null {r['shift_null_best_iou']:.3f}{flag}")

    result = {"layer": args.layer, "data": args.data, "weights": str(weights), "images": n,
              "channels": C, "quantile": QUANTILE, "shift_null_95pct": shift_threshold,
              "shuffle_null_95pct": shuf_threshold, "fixed_cut": IOU_CUT,
              "significant_labels": n_sig, "fixed_cut_labels": n_fixed,
              "null_fixed_cut_shift": n_shift_fixed, "null_fixed_cut_shuffle": n_shuf_fixed,
              "label_counts": counts, "channels_info": per_channel, "iou_matrix": iou.tolist()}

    # ---- specificity check ------------------------------------------------------
    if args.causal > 0 or args.controls > 0 or args.channels:
        labelled = [r for r in per_channel if r["label"]]
        by_iou = sorted(labelled, key=lambda r: -r["iou"])
        if args.channels:
            wanted = [int(x) for x in args.channels.split(",") if x.strip()]
            tested = [per_channel[c] for c in wanted]
            pool = [r for r in by_iou if r["channel"] not in set(wanted)]
        else:
            tested = by_iou[:args.causal]
            pool = by_iou[args.causal:]
        controls = []
        if args.controls and pool:
            ctrl_idx = rng.choice(len(pool), size=min(args.controls, len(pool)), replace=False)
            controls = [pool[i] for i in ctrl_idx]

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
                    batch = ids[start:start + 8]
                    imgs = [load(i)[0] for i in batch]
                    outs = model(imgs)
                    for iid, o in zip(batch, outs):
                        for b, s, l in zip(o["boxes"].tolist(), o["scores"].tolist(),
                                           o["labels"].tolist()):
                            x1, y1, x2, y2 = b
                            dets.append({"image_id": iid, "category_id": int(l),
                                         "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
            coco_dt = coco.loadRes(dets)
            ev = COCOeval(coco, coco_dt, "bbox")
            ev.params.imgIds = ids
            with contextlib.redirect_stdout(io.StringIO()):
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            prec = ev.eval["precision"][:, :, :, 0, 2]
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
            vec, overall = eval_all([r["channel"]])
            d = vec - base_cat
            valid = ~np.isnan(d)
            if r["label"] is None:  # unlabelled on this dataset: no own category to test
                k = None
                own = float("nan")
            else:
                k = cat_names.index(r["label"])
                own = float(d[k]) if valid[k] else float("nan")
            drops = np.clip(-d[valid], 0, None)
            share = float(-own / drops.sum()) if drops.sum() > 0 and not np.isnan(own) else float("nan")
            rank = int(1 + np.sum(d[valid] < own)) if not np.isnan(own) else None
            row = {"role": role, "channel": r["channel"], "label": r["label"], "iou": r["iou"],
                   "own_delta": own, "share": share, "rank": rank,
                   "overall_delta": overall - base_overall}
            print(f"  [{role:<7}] ch {r['channel']:>3}  {(r['label'] or '-'):<14} IoU {r['iou']:.3f}  "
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

    tag = f"_{args.tag}" if args.tag else ""
    out_file = OUT / f"dissect_{args.layer.replace('.', '')}_{args.data}{tag}.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"\nsaved: {out_file}")


def best_label(r):
    return r["label"] or "-"


if __name__ == "__main__":
    main()
