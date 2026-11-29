"""Fixed-anchor occlusion pilot: does the features.0 target group [255, 229, 43, 173] carry evidence
about an object's vertical boundaries?

Images: COCO val2017, sorted IDs then random.Random(0).shuffle, slice ids[2600:2700] (up to 100 images).
  Disjoint from tuning ids[0:500], test ids[500:1500], reserve ids[1500:2500] and the anchor-tracing
  set ids[2500:2600] (research/anchor_language.py).

Eligible objects (chosen on the INTACT image and ground truth, once, before any occlusion):
  non-crowd, box width and height >= 40 px (original image), mask area >= 800 px,
  and an anchor (of the fixed anchor grid) with IoU >= 0.3 to the box in 320x320 input space.
  The best-matching anchor index is fixed for every variant of that object.

Occlusions (equal area A = W * t, t = round(0.2 * H), per object, fill value 0.5 gray):
  top      : rectangle along the top edge        (W x t)
  bottom   : rectangle along the bottom edge     (W x t)
  side     : rectangle along the left edge       (ts x H), ts = round(A / H)
  interior : centred rectangle                   (W/2 x hi), hi = round(A / (W/2)); skipped if hi > H
  Recorded per variant: actual rectangle area, object-mask overlap fraction, object pixels removed.

Patches (features.0 output, all spatial positions for the chosen channels):
  target : channels [255, 229, 43, 173] copied from the intact image's features.0
  random : 6 fixed random 4-channel groups (excluding the target channels), copied the same way
  self   : the occluded image's own features.0 (identity; recorded as zero change)

Measured for the fixed anchor, before score filtering and NMS: decoded height, width, centre,
IoU with the ground-truth box (320 px space), and the correct-class logit (cls_logits[anchor, category_id]).

Primary analysis: restoration of intact height after occlusion,
  restore = (h_patched - h_occluded) / (h_intact - h_occluded)   (only when |h_intact - h_occluded| >= 1 px)
  contrasts: target vs random groups (per object, then averaged), and top/bottom vs side/interior.
  Cluster bootstrap over images (objects from one image resampled together), 2000 resamples.
Signed changes are reported, including cases where the occlusion made the box larger.

Usage:
  .venv/bin/python research/anchor_occlusion_pilot.py --limit 3 --tag smoke     (smoke test)
  .venv/bin/python research/anchor_occlusion_pilot.py                            (full pilot, 100 images)
"""
import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.ops import box_iou

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
TARGET = [255, 229, 43, 173]
INPUT = 320
FILL = 0.5
VARIANTS = ["top", "bottom", "side", "interior"]
SEED = 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    ids = sorted(coco.getImgIds())
    random.Random(SEED).shuffle(ids)
    ids = ids[2600:2700][:args.limit]

    pool = [c for c in range(672) if c not in TARGET]
    rng = np.random.default_rng(71)
    random_groups = {f"random_{i}": rng.choice(pool, 4, replace=False).tolist() for i in range(6)}
    block = model.backbone.features[0]
    state = {"patch": None}

    def patch_hook(_m, _i, out):
        if state["patch"] is None:
            return None
        chans, ref = state["patch"]
        edited = out.clone()
        edited[:, chans] = ref[:, chans]
        return edited

    block.register_forward_hook(patch_hook)

    def forward(img_chw):
        il, _ = model.transform([img_chw])
        feats = list(model.backbone(il.tensors).values())
        anchors = model.anchor_generator(il, feats)[0]
        head = model.head(feats)
        return feats[0], head, anchors

    def decode(head, anchors, a):
        box = model.box_coder.decode_single(head["bbox_regression"][0, a:a + 1], anchors[a:a + 1])[0]
        return box

    def summarise_box(box, gt, logit):
        x1, y1, x2, y2 = [float(v) for v in box]
        h, w = y2 - y1, x2 - x1
        return {"h": h, "w": w, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
                "iou": float(box_iou(box[None], gt[None])[0, 0]), "logit": float(logit)}

    selection = {"images": len(ids), "candidate_objects": 0, "excluded_crowd_or_small": 0,
                 "excluded_no_mask": 0, "excluded_no_anchor": 0, "excluded_interior_too_tall": 0,
                 "eligible_objects": 0}
    records = []
    with torch.inference_mode():
        for image_id in ids:
            info = coco.loadImgs(image_id)[0]
            W0, H0 = info["width"], info["height"]
            img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                             mode=ImageReadMode.RGB).float() / 255.0
            anns = coco.loadAnns(coco.getAnnIds(imgIds=image_id))
            intact_feat, intact_head, anchors = None, None, None
            for ann in anns:
                selection["candidate_objects"] += 1
                x, y, w, h = ann["bbox"]
                if ann["iscrowd"] or min(w, h) < 40 or ann["area"] < 800:
                    selection["excluded_crowd_or_small"] += 1
                    continue
                mask = coco.annToMask(ann).astype(np.uint8)
                if mask.sum() < 800:
                    selection["excluded_no_mask"] += 1
                    continue
                if intact_head is None:
                    state["patch"] = None
                    intact_feat, intact_head, anchors = forward(img)
                sx, sy = INPUT / W0, INPUT / H0
                gt = torch.tensor([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
                ious = box_iou(gt[None], anchors)[0]
                a_idx = int(ious.argmax())
                if float(ious[a_idx]) < 0.3:
                    selection["excluded_no_anchor"] += 1
                    continue
                selection["eligible_objects"] += 1
                cat = int(ann["category_id"])

                x1, y1 = int(round(x)), int(round(y))
                x2, y2 = int(round(x + w)), int(round(y + h))
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W0, x2), min(H0, y2)
                Wb, Hb = x2 - x1, y2 - y1
                t = max(2, int(round(0.2 * Hb)))
                A = Wb * t
                rects = {
                    "top": (x1, y1, x2, y1 + t),
                    "bottom": (x1, y2 - t, x2, y2),
                    "side": (x1, y1, x1 + max(2, int(round(A / Hb))), y2),
                }
                wi = max(2, Wb // 2)
                hi = max(2, int(round(A / wi)))
                if hi > Hb:
                    selection["excluded_interior_too_tall"] += 1
                    rects_v = {k: v for k, v in rects.items()}
                else:
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    rects["interior"] = (cx - wi // 2, cy - hi // 2, cx - wi // 2 + wi, cy - hi // 2 + hi)
                    rects_v = rects
                intact_logit = float(intact_head["cls_logits"][0, a_idx, cat])
                intact_box = decode(intact_head, anchors, a_idx)
                intact = summarise_box(intact_box, gt, intact_logit)
                record = {"image_id": image_id, "ann_id": int(ann["id"]), "category_id": cat,
                          "anchor_index": a_idx, "gt_box_orig": [x, y, w, h],
                          "object_mask_area": int(mask.sum()), "intact": intact, "variants": {}}

                for v, (rx1, ry1, rx2, ry2) in rects_v.items():
                    rx1, ry1 = max(0, rx1), max(0, ry1)
                    rx2, ry2 = min(W0, rx2), min(H0, ry2)
                    rect_area = max(0, rx2 - rx1) * max(0, ry2 - ry1)
                    removed = int(mask[ry1:ry2, rx1:rx2].sum()) if rect_area else 0
                    occ = img.clone()
                    occ[:, ry1:ry2, rx1:rx2] = FILL
                    occ_feat, occ_head, _ = forward(occ)
                    occ_box = decode(occ_head, anchors, a_idx)
                    vrec = {"rect": [rx1, ry1, rx2, ry2], "rect_area": rect_area,
                            "mask_overlap_fraction": removed / max(1, rect_area),
                            "object_pixels_removed": removed,
                            "occluded": summarise_box(occ_box, gt, occ_head["cls_logits"][0, a_idx, cat]),
                            "target": None, "random": {}}
                    state["patch"] = (TARGET, intact_feat)
                    t_feat, t_head, _ = forward(occ)
                    vrec["target"] = summarise_box(decode(t_head, anchors, a_idx), gt,
                                                   t_head["cls_logits"][0, a_idx, cat])
                    for gname, chans in random_groups.items():
                        state["patch"] = (chans, intact_feat)
                        _, r_head, _ = forward(occ)
                        vrec["random"][gname] = summarise_box(decode(r_head, anchors, a_idx), gt,
                                                              r_head["cls_logits"][0, a_idx, cat])
                    state["patch"] = None
                    record["variants"][v] = vrec
                records.append(record)
            print(f"image {image_id}: {len(records)} objects so far", flush=True)

    summary = summarise(records)
    out = {"weights": str(weights), "images": ids, "target_channels": TARGET,
           "random_groups": random_groups, "selection": selection, "summary": summary,
           "records": records}
    json_file = AUDIT / f"anchor_occlusion_pilot{tag}.json"
    json_file.write_text(json.dumps(out, indent=2))
    md_file = AUDIT / f"anchor_occlusion_pilot{tag}_summary.md"
    md_file.write_text(render(selection, summary, records))
    print(json.dumps(selection, indent=2))
    print(f"saved: {json_file}\nsaved: {md_file}")


def contrast_rows(records):
    """One row per (object, variant): values needed for the primary analysis."""
    rows = []
    for rec in records:
        ih = rec["intact"]["h"]
        for v, vr in rec["variants"].items():
            oh = vr["occluded"]["h"]
            d = ih - oh
            ok = abs(d) >= 1.0
            th = vr["target"]["h"]
            rand_h = [vr["random"][g]["h"] for g in vr["random"]]
            row = {"image_id": rec["image_id"], "variant": v,
                   "delta_target": th - oh, "delta_random_mean": float(np.mean(rand_h)) - oh,
                   "restore_target": (th - oh) / d if ok else np.nan,
                   "restore_random_mean": (float(np.mean(rand_h)) - oh) / d if ok else np.nan,
                   "intact_minus_occluded": d,
                   "larger_after_occlusion": oh > ih}
            row["contrast_delta"] = row["delta_target"] - row["delta_random_mean"]
            row["contrast_restore"] = row["restore_target"] - row["restore_random_mean"]
            rows.append(row)
    return rows


def boot_ci(rows, key, groups_fn, reps=2000, seed=1):
    """Cluster bootstrap over images: resample image IDs, pool their objects, average."""
    by_img = {}
    for r in rows:
        if groups_fn(r) and not np.isnan(r[key]):
            by_img.setdefault(r["image_id"], []).append(r[key])
    if not by_img:
        return None
    ids = list(by_img)
    vals = [v for i in ids for v in by_img[i]]
    point = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(reps):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        pooled = [v for k in pick for v in by_img[ids[k]]]
        stats.append(np.mean(pooled))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": point, "ci95": [float(lo), float(hi)], "n_objects": len(vals), "n_images": len(ids)}


def boot_diff(rows, key, fn_a, fn_b, reps=2000, seed=2):
    """Cluster bootstrap over images for mean(group A) - mean(group B)."""
    a, b = {}, {}
    for r in rows:
        if np.isnan(r[key]):
            continue
        if fn_a(r):
            a.setdefault(r["image_id"], []).append(r[key])
        elif fn_b(r):
            b.setdefault(r["image_id"], []).append(r[key])
    imgs = sorted(set(a) | set(b))
    if not a or not b:
        return None
    def stat(sel):
        va = [v for i in sel for v in a.get(i, [])]
        vb = [v for i in sel for v in b.get(i, [])]
        return np.mean(va) - np.mean(vb) if va and vb else np.nan
    point = float(stat(imgs))
    rng = np.random.default_rng(seed)
    stats = [stat([imgs[k] for k in rng.choice(len(imgs), size=len(imgs), replace=True)]) for _ in range(reps)]
    stats = [x for x in stats if not np.isnan(x)]
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": point, "ci95": [float(lo), float(hi)], "n_images": len(imgs)}


def summarise(records):
    rows = contrast_rows(records)
    out = {"objects": len(records), "images": len({r["image_id"] for r in records})}
    for v in VARIANTS:
        out[v] = {
            "delta_target": boot_ci(rows, "delta_target", lambda r, v=v: r["variant"] == v),
            "delta_random_mean": boot_ci(rows, "delta_random_mean", lambda r, v=v: r["variant"] == v),
            "contrast_delta": boot_ci(rows, "contrast_delta", lambda r, v=v: r["variant"] == v),
            "restore_target": boot_ci(rows, "restore_target", lambda r, v=v: r["variant"] == v),
            "contrast_restore": boot_ci(rows, "contrast_restore", lambda r, v=v: r["variant"] == v),
            "fraction_larger_after_occlusion": float(np.mean([r["larger_after_occlusion"] for r in rows
                                                              if r["variant"] == v])) if rows else None,
        }
    out["primary_top_bottom_vs_side_interior_restore"] = boot_ci(
        rows, "restore_target", lambda r: r["variant"] in ("top", "bottom"))
    out["control_side_interior_restore"] = boot_ci(
        rows, "restore_target", lambda r: r["variant"] in ("side", "interior"))
    out["primary_contrast_top_bottom_minus_side_interior"] = boot_diff(
        rows, "restore_target",
        lambda r: r["variant"] in ("top", "bottom"), lambda r: r["variant"] in ("side", "interior"))
    counterexamples = [{"image_id": r["image_id"], "variant": r["variant"],
                        "restore_target": r["restore_target"], "delta_target": r["delta_target"],
                        "intact_minus_occluded": r["intact_minus_occluded"]}
                       for r in rows if r["variant"] in ("top", "bottom")
                       and not np.isnan(r["restore_target"]) and r["restore_target"] < 0]
    out["top_bottom_counterexamples_restore_below_zero"] = len(counterexamples)
    out["examples_restore_below_zero"] = counterexamples[:5]
    return out


def render(selection, summary, records):
    lines = ["# Anchor occlusion pilot: summary", "",
             f"Images: {selection['images']} (val2017, ids[2600:2700]).",
             f"Candidate objects: {selection['candidate_objects']}; eligible: {selection['eligible_objects']}.",
             f"Excluded: crowd or small {selection['excluded_crowd_or_small']}, no mask {selection['excluded_no_mask']}, "
             f"no anchor IoU>=0.3 {selection['excluded_no_anchor']}, interior too tall {selection['excluded_interior_too_tall']}.",
             "", "Signed height change from the occluded image (320 px space), mean with 95% cluster-bootstrap CI.", "",
             "| variant | n objects | target change | random-group change | target minus random | restore target | restore target minus random | fraction larger after occlusion |",
             "|---|---|---|---|---|---|---|---|"]
    for v in VARIANTS:
        s = summary[v]
        def f(x):
            return "n/a" if x is None else f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
        lines.append(f"| {v} | {s['delta_target']['n_objects'] if s['delta_target'] else 0} | {f(s['delta_target'])} | "
                     f"{f(s['delta_random_mean'])} | {f(s['contrast_delta'])} | {f(s['restore_target'])} | "
                     f"{f(s['contrast_restore'])} | {s['fraction_larger_after_occlusion']} |")
    p = summary["primary_top_bottom_vs_side_interior_restore"]
    c = summary["control_side_interior_restore"]
    d = summary["primary_contrast_top_bottom_minus_side_interior"]
    fmt = lambda x: "n/a" if x is None else f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
    lines += ["", "Primary: restoration of intact height by the target patch.",
              f"  top/bottom pooled: {fmt(p)}",
              f"  side/interior pooled: {fmt(c)}",
              f"  difference (top/bottom minus side/interior): {fmt(d)}",
              f"Counterexamples: {summary['top_bottom_counterexamples_restore_below_zero']} top/bottom cases where the target patch moved height away from intact.",
              "", "Scope: the target patch copies the four channels at every spatial position of features.0 (full map).",
              "Random groups: 6 fixed random 4-channel groups (seed 71). Self-patch: identity (zero change by construction)."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
