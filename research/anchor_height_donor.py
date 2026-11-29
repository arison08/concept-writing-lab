"""Height-donor follow-up: does the features.0 target group carry the object's height?

Images: COCO val2017, sorted IDs then random.Random(0).shuffle, slice ids[2700:2800] (up to 100).
  Fresh: disjoint from tuning [0:500], test [500:1500], reserve [1500:2500], anchor-tracing
  [2500:2600] and the occlusion pilot [2600:2700].

Object selection and anchor: same rule as anchor_occlusion_pilot.py (non-crowd, box >= 40 px,
mask >= 800 px, anchor IoU >= 0.3 in 320 space, chosen on the original image). The anchor index is
fixed for every render of that object.

Renders of the SAME object, around the same centre (cx, cy), same width:
  taller  T : box height x 1.30
  shorter S : box height x 0.75
  Background: one shared background for both renders (the union of the original box and both
  render boxes is filled with the fill value), so only the object's height differs.
  Object pixels: the mask is resized with the crop, so the object's shape is stretched vertically.

Patch directions (features.0 output, all spatial positions):
  A: recipient S, donor T   -> if height follows the donor, height goes UP
  B: recipient T, donor S   -> if height follows the donor, height goes DOWN
  Patched groups per direction: target [255, 229, 43, 173]; 6 fixed random 4-channel groups;
  sham (donor = recipient, identity, zero change expected).

Recorded: decoded height and width, centre, correct-class logit, and patch magnitudes
  (mean |donor - recipient| at features.0 over the group's channels and positions).

Predictions:
  follows the donor: target patch moves height toward the donor in BOTH directions.
  general box-size effect: the target patch makes boxes larger in both directions, regardless of donor.

Usage:
  .venv/bin/python research/anchor_height_donor.py --limit 3 --tag smoke      (smoke test)
  .venv/bin/python research/anchor_height_donor.py                             (pilot, 100 images)
"""
import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
TALL, SHORT = 1.30, 0.75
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
    ids = ids[2700:2800][:args.limit]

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
        return model.box_coder.decode_single(head["bbox_regression"][0, a:a + 1], anchors[a:a + 1])[0]

    def measure(head, anchors, a, cat):
        box = decode(head, anchors, a)
        x1, y1, x2, y2 = [float(v) for v in box]
        return {"h": y2 - y1, "w": x2 - x1, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
                "logit": float(head["cls_logits"][0, a, cat])}

    def group_magnitude(donor_feat, recip_feat, chans):
        return float((donor_feat[:, chans] - recip_feat[:, chans]).abs().mean())

    selection = {"images": len(ids), "candidate_objects": 0, "eligible": 0, "excluded_small_or_crowd": 0,
                 "excluded_no_mask": 0, "excluded_no_anchor": 0, "excluded_render_out_of_bounds": 0}
    records = []
    with torch.inference_mode():
        for image_id in ids:
            info = coco.loadImgs(image_id)[0]
            W0, H0 = info["width"], info["height"]
            img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                             mode=ImageReadMode.RGB).float() / 255.0
            intact_feat = None
            for ann in coco.loadAnns(coco.getAnnIds(imgIds=image_id)):
                selection["candidate_objects"] += 1
                x, y, w, h = ann["bbox"]
                if ann["iscrowd"] or min(w, h) < 40 or ann["area"] < 800:
                    selection["excluded_small_or_crowd"] += 1
                    continue
                mask = coco.annToMask(ann).astype(np.float32)
                if mask.sum() < 800:
                    selection["excluded_no_mask"] += 1
                    continue
                x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
                x2, y2 = min(W0, int(round(x + w))), min(H0, int(round(y + h)))
                Wb, Hb = x2 - x1, y2 - y1
                cy = (y1 + y2) / 2
                boxes = {}
                for name, f in [("T", TALL), ("S", SHORT)]:
                    Hn = max(8, int(round(Hb * f)))
                    ny1 = int(round(cy - Hn / 2))
                    ny2 = ny1 + Hn
                    if ny1 < 0 or ny2 > H0:
                        boxes = None
                        break
                    boxes[name] = (ny1, ny2)
                if boxes is None:
                    selection["excluded_render_out_of_bounds"] += 1
                    continue
                U1 = min(y1, boxes["T"][0], boxes["S"][0])
                U2 = max(y2, boxes["T"][1], boxes["S"][1])
                bg = img.clone()
                bg[:, U1:U2, x1:x2] = FILL
                crop = img[:, y1:y2, x1:x2]
                mcrop = torch.from_numpy(mask[y1:y2, x1:x2])[None, None]

                def render_crop(name):
                    ny1, ny2 = boxes[name]
                    Hn = ny2 - ny1
                    c_n = F.interpolate(crop[None], size=(Hn, Wb), mode="bilinear", align_corners=False)[0]
                    m_n = F.interpolate(mcrop, size=(Hn, Wb), mode="nearest")[0, 0]
                    out = bg.clone()
                    region = out[:, ny1:ny2, x1:x2]
                    out[:, ny1:ny2, x1:x2] = c_n * m_n + region * (1 - m_n)
                    return out

                T_img, S_img = render_crop("T"), render_crop("S")
                # anchor: chosen on the ORIGINAL image, fixed for all renders
                orig_feat, orig_head, anchors = forward(img)
                sx, sy = INPUT / W0, INPUT / H0
                gt = torch.tensor([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
                ious = box_iou(gt[None], anchors)[0]
                a_idx = int(ious.argmax())
                if float(ious[a_idx]) < 0.3:
                    selection["excluded_no_anchor"] += 1
                    continue
                selection["eligible"] += 1
                cat = int(ann["category_id"])

                feat_T, head_T, _ = forward(T_img)
                feat_S, head_S, _ = forward(S_img)
                mT, mS = measure(head_T, anchors, a_idx, cat), measure(head_S, anchors, a_idx, cat)
                rec = {"image_id": image_id, "ann_id": int(ann["id"]), "category_id": cat,
                       "anchor_index": a_idx, "orig_box": [x, y, w, h],
                       "rendered_T": mT, "rendered_S": mS, "directions": {}}

                for dname, recip, donor, feat_r, feat_d, m_r, m_d in [
                    ("A_recipient_S_donor_T", S_img, T_img, feat_S, feat_T, mS, mT),
                    ("B_recipient_T_donor_S", T_img, S_img, feat_T, feat_S, mT, mS),
                ]:
                    entry = {"recipient": m_r, "donor": m_d, "groups": {}}
                    groups = {"target": TARGET, **random_groups}
                    for gname, chans in groups.items():
                        state["patch"] = (chans, feat_d)
                        _, head_p, _ = forward(recip)
                        state["patch"] = None
                        mp = measure(head_p, anchors, a_idx, cat)
                        mp["magnitude"] = group_magnitude(feat_d, feat_r, chans)
                        entry["groups"][gname] = mp
                    state["patch"] = (TARGET, feat_r)          # sham: donor = recipient (identity)
                    _, head_p, _ = forward(recip)
                    state["patch"] = None
                    entry["groups"]["sham"] = measure(head_p, anchors, a_idx, cat)
                    rec["directions"][dname] = entry
                records.append(rec)
            print(f"image {image_id}: {len(records)} objects so far", flush=True)

    summary = summarise(records)
    out = {"weights": str(weights), "images": ids, "target_channels": TARGET,
           "random_groups": random_groups, "tall_factor": TALL, "short_factor": SHORT,
           "selection": selection, "summary": summary, "records": records}
    json_file = AUDIT / f"anchor_height_donor{tag}.json"
    json_file.write_text(json.dumps(out, indent=2))
    md_file = AUDIT / f"anchor_height_donor{tag}_summary.md"
    md_file.write_text(render(selection, summary))
    print(json.dumps(selection, indent=2))
    print(f"saved: {json_file}\nsaved: {md_file}")


def boot(values_by_img, reps=2000, seed=1):
    ids = list(values_by_img)
    if not ids:
        return None
    vals = [v for i in ids for v in values_by_img[i]]
    point = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(reps):
        pick = rng.choice(len(ids), size=len(ids), replace=True)
        stats.append(np.mean([v for k in pick for v in values_by_img[ids[k]]]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"mean": point, "ci95": [float(lo), float(hi)], "n_objects": len(vals), "n_images": len(ids)}


def summarise(records):
    out = {"objects": len(records), "images": len({r["image_id"] for r in records})}
    for dname in ["A_recipient_S_donor_T", "B_recipient_T_donor_S"]:
        per = {"target_delta_h": {}, "target_follow_index": {}, "random_mean_delta_h": {}, "sham_delta_h": {},
               "target_magnitude": {}, "random_magnitude": {}, "target_delta_w": {}}
        for r in records:
            d = r["directions"][dname]
            rec_h = d["recipient"]["h"]
            don_h = d["donor"]["h"]
            t = d["groups"]["target"]
            rand = [d["groups"][g] for g in d["groups"] if g.startswith("random_")]
            sham = d["groups"]["sham"]
            gap = don_h - rec_h
            per["target_delta_h"].setdefault(r["image_id"], []).append(t["h"] - rec_h)
            if abs(gap) >= 2.0:
                per["target_follow_index"].setdefault(r["image_id"], []).append((t["h"] - rec_h) / gap)
            per["random_mean_delta_h"].setdefault(r["image_id"], []).append(
                float(np.mean([g["h"] - rec_h for g in rand])))
            per["sham_delta_h"].setdefault(r["image_id"], []).append(sham["h"] - rec_h)
            per["target_magnitude"].setdefault(r["image_id"], []).append(t["magnitude"])
            per["random_magnitude"].setdefault(r["image_id"], []).append(
                float(np.mean([g["magnitude"] for g in rand])))
            per["target_delta_w"].setdefault(r["image_id"], []).append(t["w"] - d["recipient"]["w"])
        out[dname] = {k: boot(v) for k, v in per.items()}
        out[dname]["fraction_target_up"] = float(np.mean(
            [x > 0 for r in records for x in [r["directions"][dname]["groups"]["target"]["h"]
                                              - r["directions"][dname]["recipient"]["h"]]])) if records else None
    return out


def render(selection, summary):
    fmt = lambda x: "n/a" if x is None else f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] (n={x['n_objects']})"
    lines = ["# Height-donor follow-up: summary", "",
             f"Images: {selection['images']} (val2017, ids[2700:2800]).",
             f"Candidate objects: {selection['candidate_objects']}; eligible: {selection['eligible']}.",
             f"Excluded: small or crowd {selection['excluded_small_or_crowd']}, no mask {selection['excluded_no_mask']}, "
             f"no anchor IoU>=0.3 {selection['excluded_no_anchor']}, render out of bounds {selection['excluded_render_out_of_bounds']}.",
             "", "Heights in 320 px space, change from the recipient's unpatched height, mean with 95% cluster-bootstrap CI.", ""]
    for dname, label in [("A_recipient_S_donor_T", "A: recipient shorter, donor taller (height should go UP)"),
                         ("B_recipient_T_donor_S", "B: recipient taller, donor shorter (height should go DOWN)")]:
        s = summary[dname]
        lines += [f"## {label}", "",
                  f"- target patch, change in height: {fmt(s['target_delta_h'])}",
                  f"- target patch, follow index (change / donor gap): {fmt(s['target_follow_index'])}",
                  f"- random 4-channel groups, change in height: {fmt(s['random_mean_delta_h'])}",
                  f"- sham (identity), change in height: {fmt(s['sham_delta_h'])}",
                  f"- target patch, change in width: {fmt(s['target_delta_w'])}",
                  f"- patch magnitude, target: {fmt(s['target_magnitude'])}; random: {fmt(s['random_magnitude'])}",
                  f"- fraction of objects where target patch increased height: {s['fraction_target_up']}",
                  ""]
    lines += ["Follow index near +1 in direction A and near +1 in direction B means height follows the donor.",
              "Target increases in both directions point to a general box-size effect.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
