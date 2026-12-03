"""Frozen FCOS image-augmentation pilot on COCO person instances.

Question: when pretrained Torchvision FCOS gives a correctly localized person a score just below the operating
threshold, does one mild full-image brightness, contrast or scale change push it over, and at what cost in false
positives and lost confident matches?

Each arm runs the whole original image through frozen weights with one fixed change. Brightness and contrast act on
the [0, 1] RGB image before the model transform. Scale multiplies the transform's resize target (800 / 1333 px), so the
detector sees the image at a different resolution; boxes are mapped back to original coordinates by the model's own
postprocess. Nothing is cropped around ground truth.

The cohort is defined from the original image alone: a non-crowd person annotation matched one-to-one (greedy by score,
IoU >= 0.5) to a person detection with score in [band_lo, threshold). Every arm uses the same diagnostic score floor
(the model's score_thresh). In each arm the same greedy matcher runs over the full image and the cohort is followed by
annotation ID. Objects without an original match are saved for the later miss audit with pre-filter candidate scores
(every location, before score floor, top-k and NMS) kept separate from postprocessed detections.

Stages, in order:
  smoke     CPU-friendly checks plus two tuning images
  register  exposure audit and registration of evaluation IDs (default first 300 eligible in [500:1500])
  discover  arm grid on eligible tuning images in [0:500]
  summarize re-score a discovery run at another band or threshold (tuning images only)
  lock      freeze arm, cohort rule, threshold, primary endpoint, false-positive budget and decision rule
  evaluate  measure the registered images with baseline and the locked arm, then score once

[4000:5000] and every other reserve outside the two slices above are never read.
"""
import argparse
import csv
import datetime
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import FCOS_ResNet50_FPN_Weights, fcos_resnet50_fpn
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import box_iou, clip_boxes_to_image

import input72_newimage_test as audit_tools
from phase_engine.store import digest_of_shards

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parent.parent
OUT = REPO / "research/audit/fcos_aug"
COCO_ROOT = Path.home() / "data/coco"
WEIGHTS = FCOS_ResNet50_FPN_Weights.COCO_V1
CHECKPOINT = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS.url).name

PERSON = 1                       # COCO category id; FCOS predicts the 91-slot COCO label space
IOU = 0.5
TUNING = (0, 500)                # detector tuning slice: smoke and discovery
EVAL_CANDIDATE = (500, 1500)     # original held-out detector test, AP-only slice exposure; scanned per image
SEALED = (4000, 5000)
BASE_MIN, BASE_MAX = 800, 1333
DEFAULT_GRID = [f"{k}:{v}" for k in ("brightness", "contrast", "scale") for v in ("0.8", "0.9", "1.1", "1.2")]
SMOKE_ARMS = ["brightness:1.2", "contrast:0.8", "scale:1.2"]
IDENTITY_ARMS = ["brightness:1.0", "contrast:1.0", "scale:1.0"]
CHECK_TOL = 1e-5
ROUNDTRIP_TOL = 1e-3


# ------------------------------------------------------------------------------------------------ io helpers
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{rel(path)} exists; use a fresh --tag")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def write_gz(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as fh:
        fh.write(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())
    tmp.replace(path)


def read_gz(path):
    with gzip.open(path, "rt") as fh:
        return json.loads(fh.read())


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------------ data
def coco_and_order():
    coco = audit_tools.load_coco()
    ids, pos, checks = audit_tools.slice_map(coco)
    if not (checks["confirmation_slice_sha_matches"] and checks["sealed_slice_sha_matches"]):
        raise SystemExit(f"Slice order does not reproduce the recorded hashes: {checks}")
    return coco, ids, pos, checks


def person_anns(coco, iid):
    anns = coco.loadAnns(coco.getAnnIds(imgIds=[iid], catIds=[PERSON]))
    return [{"ann": a["id"], "bbox": [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                                      a["bbox"][1] + a["bbox"][3]],
             "area": a["area"], "crowd": int(a["iscrowd"])} for a in anns]


def eligible(coco, iid):
    return (any(not a["crowd"] for a in person_anns(coco, iid))
            and (COCO_ROOT / "val2017" / coco.imgs[iid]["file_name"]).exists())


def tuning_ids(coco, ids, pos, explicit, limit):
    a, b = TUNING
    if explicit:
        bad = [i for i in explicit if i not in pos or not a <= pos[i] < b]
        if bad:
            raise SystemExit(f"IDs outside the tuning slice [{a}:{b}]: {bad}")
        not_ok = [i for i in explicit if not eligible(coco, i)]
        if not_ok:
            raise SystemExit(f"IDs without a non-crowd person annotation or local file: {not_ok}")
        chosen = list(explicit)
    else:
        chosen = [i for i in ids[a:b] if eligible(coco, i)]
    return chosen[:limit] if limit else chosen


def load_image(coco, iid, device):
    path = COCO_ROOT / "val2017" / coco.imgs[iid]["file_name"]
    img = TF.pil_to_tensor(Image.open(path).convert("RGB")).float().div(255.0)
    return img.to(device), sha(path)


# ------------------------------------------------------------------------------------------------ model and arms
def parse_arm(arm):
    if arm == "baseline":
        return "baseline", 1.0
    kind, value = arm.split(":")
    if kind not in ("brightness", "contrast", "scale"):
        raise SystemExit(f"Unknown arm {arm}")
    return kind, float(value)


def load_model(device, floor):
    if not CHECKPOINT.exists():
        print(f"Downloading {WEIGHTS.url}")
    model = fcos_resnet50_fpn(weights=WEIGHTS, score_thresh=floor).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return model


def model_settings(model, device, floor):
    t = model.transform
    return {"model": "torchvision fcos_resnet50_fpn", "weights": str(WEIGHTS), "weights_url": WEIGHTS.url,
            "weights_sha256": sha(CHECKPOINT), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "device": str(device), "cuda_device": torch.cuda.get_device_name(0) if str(device).startswith("cuda")
            else None, "score_floor": floor, "nms_thresh": model.nms_thresh,
            "topk_candidates": model.topk_candidates, "detections_per_img": model.detections_per_img,
            "transform": {"min_size": BASE_MIN, "max_size": BASE_MAX, "mean": list(t.image_mean),
                          "std": list(t.image_std), "size_divisible": t.size_divisible},
            "person_label": PERSON, "match_iou": IOU,
            "arm_definitions": {
                "brightness": "torchvision adjust_brightness on the [0,1] RGB image: clamp(v * x, 0, 1)",
                "contrast": "torchvision adjust_contrast: clamp(v * x + (1 - v) * mean(grayscale(x)), 0, 1)",
                "scale": "transform resize target multiplied by v (min side 800 v, max side 1333 v); boxes mapped "
                         "back by the model's postprocess"}}


def photometric(img, kind, value):
    if kind == "brightness":
        raw = img * value
        return TF.adjust_brightness(img, value), float(((raw < 0) | (raw > 1)).float().mean())
    if kind == "contrast":
        mean = TF.rgb_to_grayscale(img).mean()
        raw = value * img + (1 - value) * mean
        return TF.adjust_contrast(img, value), float(((raw < 0) | (raw > 1)).float().mean())
    return img, 0.0


@torch.no_grad()
def run_arm(model, img, arm):
    """Explicit FCOS forward. Returns postprocessed detections (original coordinates), pre-filter person candidates at
    every location (original coordinates), and arm metadata."""
    kind, value = parse_arm(arm)
    x, clip = photometric(img, kind, value)
    t = model.transform
    scale = value if kind == "scale" else 1.0
    t.min_size, t.max_size = (BASE_MIN * scale,), BASE_MAX * scale
    try:
        orig = [tuple(x.shape[-2:])]
        images, _ = t([x])
        feats = list(model.backbone(images.tensors).values())
        head = model.head(feats)
        anchors = model.anchor_generator(images, feats)
        nper = [f.size(2) * f.size(3) for f in feats]
        split = {k: list(v.split(nper, dim=1)) for k, v in head.items()}
        dets = model.postprocess_detections(split, [list(a.split(nper)) for a in anchors], images.image_sizes)
        dets = t.postprocess(dets, images.image_sizes, orig)[0]
    finally:
        t.min_size, t.max_size = (BASE_MIN,), BASE_MAX
    score = torch.sqrt(torch.sigmoid(head["cls_logits"][0][:, PERSON]) * torch.sigmoid(head["bbox_ctrness"][0][:, 0]))
    boxes = model.box_coder.decode(head["bbox_regression"][0], anchors[0])
    boxes = resize_boxes(clip_boxes_to_image(boxes, images.image_sizes[0]), images.image_sizes[0], orig[0])
    level = torch.repeat_interleave(torch.arange(len(nper), device=score.device), torch.tensor(nper, device=score.device))
    meta = {"input_hw": list(images.image_sizes[0]), "clip_fraction": clip, "n_dets_all_classes": len(dets["scores"]),
            "cap_hit": len(dets["scores"]) >= model.detections_per_img}
    return dets, {"boxes": boxes, "scores": score, "level": level}, meta


# ------------------------------------------------------------------------------------------------ matching
def greedy_match(det_boxes, det_scores, gt_boxes, iou_thr=IOU):
    """COCO-style one-to-one matching: detections in descending score order (stable) each take the unmatched
    annotation with the highest IoU, if it reaches iou_thr. Returns det -> gt index and gt -> det index (-1 = none)."""
    nd, ng = len(det_scores), len(gt_boxes)
    det_to_gt, gt_to_det = [-1] * nd, [-1] * ng
    if nd == 0 or ng == 0:
        return det_to_gt, gt_to_det, np.zeros((nd, ng))
    iou = box_iou(torch.as_tensor(det_boxes, dtype=torch.float64), torch.as_tensor(gt_boxes, dtype=torch.float64)).numpy()
    for d in np.argsort(-np.asarray(det_scores), kind="stable"):
        best, best_iou = -1, iou_thr
        for g in range(ng):
            if gt_to_det[g] < 0 and iou[d, g] >= best_iou and (best < 0 or iou[d, g] > iou[d, best]):
                best, best_iou = g, iou[d, g]
        if best >= 0:
            det_to_gt[d], gt_to_det[best] = best, int(d)
    return det_to_gt, gt_to_det, iou


def crowd_ignored(det_boxes, crowd_boxes):
    """COCO crowd rule: an unmatched detection covering a crowd region (intersection / detection area >= 0.5) is
    neither a true nor a false positive."""
    if len(det_boxes) == 0 or len(crowd_boxes) == 0:
        return [False] * len(det_boxes)
    d = np.asarray(det_boxes, dtype=np.float64)[:, None, :]
    c = np.asarray(crowd_boxes, dtype=np.float64)[None, :, :]
    iw = np.clip(np.minimum(d[..., 2], c[..., 2]) - np.maximum(d[..., 0], c[..., 0]), 0, None)
    ih = np.clip(np.minimum(d[..., 3], c[..., 3]) - np.maximum(d[..., 1], c[..., 1]), 0, None)
    area = np.clip((d[..., 2] - d[..., 0]) * (d[..., 3] - d[..., 1]), 1e-12, None)
    return list(((iw * ih / area) >= IOU).any(axis=1))


def arm_record(dets, pre, meta, anns):
    keep = dets["labels"] == PERSON
    boxes, scores = dets["boxes"][keep].double().cpu().numpy(), dets["scores"][keep].double().cpu().numpy()
    gt = [a for a in anns if not a["crowd"]]
    crowd = [a["bbox"] for a in anns if a["crowd"]]
    det_to_gt, gt_to_det, iou = greedy_match(boxes, scores, [a["bbox"] for a in gt])
    ignored = crowd_ignored(boxes, crowd)
    match, prefilter = {}, {}
    if gt:
        pre_iou = box_iou(pre["boxes"].double(), torch.tensor([a["bbox"] for a in gt], dtype=torch.float64,
                                                                device=pre["boxes"].device))
        ps = pre["scores"].double()
    for g, a in enumerate(gt):
        d = gt_to_det[g]
        overlapping = [int(k) for k in np.where(iou[:, g] >= IOU)[0]] if len(scores) else []
        match[str(a["ann"])] = {
            "det": d, "score": float(scores[d]) if d >= 0 else None, "iou": float(iou[d, g]) if d >= 0 else None,
            "claimed_overlaps": [k for k in overlapping if det_to_gt[k] not in (-1, g)]}
        col = pre_iou[:, g]
        ok = col >= IOU
        best_iou_idx = int(torch.argmax(col))
        rec = {"max_iou": float(col[best_iou_idx]), "score_at_max_iou": float(ps[best_iou_idx]),
               "level_at_max_iou": int(pre["level"][best_iou_idx]), "n_locations_iou_ge": int(ok.sum())}
        if ok.any():
            masked = torch.where(ok, ps, torch.full_like(ps, -1.0))
            k = int(torch.argmax(masked))
            rec.update(best_score_iou_ge=float(ps[k]), iou_at_best_score=float(col[k]), level_at_best_score=int(pre["level"][k]))
        else:
            rec.update(best_score_iou_ge=None, iou_at_best_score=None, level_at_best_score=None)
        prefilter[str(a["ann"])] = rec
    return {"dets": [[round(float(v), 4) for v in b] + [float(s)] for b, s in zip(boxes, scores)],
            "det_matched": [int(m >= 0) for m in det_to_gt], "det_crowd_ignored": [int(v) for v in ignored],
            "match": match, "prefilter": prefilter, **meta}


def measure_image(model, coco, iid, arms, device):
    img, img_sha = load_image(coco, iid, device)
    anns = person_anns(coco, iid)
    rec = {"image_id": iid, "file_sha256": img_sha, "height": int(img.shape[1]), "width": int(img.shape[2]),
           "annotations": anns, "arms": {}}
    for arm in ["baseline"] + arms:
        dets, pre, meta = run_arm(model, img, arm)
        rec["arms"][arm] = arm_record(dets, pre, meta, anns)
    return rec


# ------------------------------------------------------------------------------------------------ checks
def det_diff(a, b):
    if len(a["scores"]) != len(b["scores"]):
        return {"same_count": False, "box": float("inf"), "score": float("inf"), "labels_equal": False}
    if len(a["scores"]) == 0:
        return {"same_count": True, "box": 0.0, "score": 0.0, "labels_equal": True}
    return {"same_count": True, "box": float((a["boxes"] - b["boxes"]).abs().max()),
            "score": float((a["scores"] - b["scores"]).abs().max()),
            "labels_equal": bool(torch.equal(a["labels"], b["labels"]))}


def diff_ok(d, tol=CHECK_TOL):
    return d["same_count"] and d["labels_equal"] and d["box"] <= tol and d["score"] <= tol


def matching_check():
    """Two nearby people (annotation IoU 0.43). d0 has the top score and IoU >= 0.5 with both people; it must take A,
    its higher-IoU person. d1 fits A best but A is taken and its IoU with B is 0.48, so it stays unmatched. d2 takes
    B. The annotation-ID assignment must not depend on input order."""
    gt = {"A": [0, 0, 10, 20], "B": [4, 0, 14, 20]}
    dets = {"d0": ([1.5, 0, 11.5, 20], 0.95), "d1": ([0.5, 0, 10.5, 20], 0.9), "d2": ([4.5, 0, 14.5, 20], 0.8)}
    expected = {"A": "d0", "B": "d2"}
    results = []
    for gorder in (["A", "B"], ["B", "A"]):
        for dorder in (["d0", "d1", "d2"], ["d2", "d1", "d0"], ["d1", "d2", "d0"]):
            _, g2d, _ = greedy_match([dets[d][0] for d in dorder], [dets[d][1] for d in dorder],
                                     [gt[g] for g in gorder])
            got = {g: (dorder[g2d[k]] if g2d[k] >= 0 else None) for k, g in enumerate(gorder)}
            results.append(got == expected)
    nearby_iou = float(box_iou(torch.tensor([gt["A"]], dtype=torch.float64), torch.tensor([gt["B"]], dtype=torch.float64)))
    return {"pass": all(results), "orders_tested": len(results), "annotation_iou": nearby_iou, "expected": expected}


def real_nearby_check(model, coco, image_ids, device):
    """On real tuning images: find annotated people whose boxes overlap, and verify the annotation-ID assignment does
    not depend on detection or annotation order."""
    for iid in image_ids:
        gt = [a for a in person_anns(coco, iid) if not a["crowd"]]
        if len(gt) < 2:
            continue
        gb = torch.tensor([a["bbox"] for a in gt], dtype=torch.float64)
        iou = box_iou(gb, gb).fill_diagonal_(0)
        if float(iou.max()) <= 0.1:
            continue
        img, _ = load_image(coco, iid, device)
        dets, _, _ = run_arm(model, img, "baseline")
        keep = dets["labels"] == PERSON
        b, s = dets["boxes"][keep].double().cpu().numpy(), dets["scores"][keep].double().cpu().numpy()
        _, g2d, _ = greedy_match(b, s, [a["bbox"] for a in gt])
        ref = {gt[k]["ann"]: (tuple(b[d]) if d >= 0 else None) for k, d in enumerate(g2d)}
        rng = np.random.default_rng(0)
        stable = True
        for _ in range(5):
            dp, gp = rng.permutation(len(s)), rng.permutation(len(gt))
            _, g2d2, _ = greedy_match(b[dp], s[dp], [gt[k]["bbox"] for k in gp])
            got = {gt[gp[k]]["ann"]: (tuple(b[dp][d]) if d >= 0 else None) for k, d in enumerate(g2d2)}
            stable &= got == ref
        i, j = divmod(int(torch.argmax(iou)), len(gt))
        return {"image_id": iid, "annotation_pair": [gt[i]["ann"], gt[j]["ann"]], "pair_iou": float(iou[i, j]),
                "pair_matched": [ref[gt[i]["ann"]] is not None, ref[gt[j]["ann"]] is not None],
                "distinct_detections": ref[gt[i]["ann"]] != ref[gt[j]["ann"]] or ref[gt[i]["ann"]] is None,
                "order_stable": bool(stable), "pass": bool(stable)}
    return {"pass": None, "note": "no image with overlapping annotated people among those checked"}


def run_checks(model, coco, iid, device, scales, nearby_ids):
    img, _ = load_image(coco, iid, device)
    out = {"image_id": iid}
    ref = model([img])[0]
    base, pre, meta = run_arm(model, img, "baseline")
    out["explicit_vs_model_forward"] = det_diff(ref, base)
    again, _, _ = run_arm(model, img, "baseline")
    out["baseline_repeat"] = det_diff(base, again)
    out["identity_arms"] = {arm: det_diff(base, run_arm(model, img, arm)[0]) for arm in IDENTITY_ARMS}

    def subset(dets, pre):
        """Every postprocessed person detection must equal some pre-filter candidate (box and score)."""
        keep = dets["labels"] == PERSON
        if not keep.any():
            return 0.0
        db, ds = dets["boxes"][keep], dets["scores"][keep]
        box_err = torch.cdist(db.double(), pre["boxes"].double(), p=float("inf"))
        score_err = (ds[:, None].double() - pre["scores"][None, :].double()).abs()
        return float((box_err + score_err).min(dim=1).values.max())

    out["postprocessed_in_prefilter"] = {"baseline": subset(base, pre)}
    h, w = img.shape[-2:]
    gt = [a["bbox"] for a in person_anns(coco, iid)]
    gtb = torch.tensor(gt, dtype=torch.float32, device=device)
    rt = {}
    for s in scales:
        d, p, m = run_arm(model, img, f"scale:{s}")
        factor = min(BASE_MIN * s / min(h, w), BASE_MAX * s / max(h, w))
        expected = [int(np.floor(h * factor)), int(np.floor(w * factor))]
        there = resize_boxes(gtb, (h, w), tuple(m["input_hw"]))
        back = resize_boxes(there, tuple(m["input_hw"]), (h, w))
        dets_there = resize_boxes(base["boxes"], (h, w), tuple(m["input_hw"]))
        dets_back = resize_boxes(dets_there, tuple(m["input_hw"]), (h, w))
        rt[str(s)] = {"input_hw": m["input_hw"], "expected_hw": expected,
                      "input_size_ok": all(abs(a - b) <= 1 for a, b in zip(m["input_hw"], expected)),
                      "gt_roundtrip_max_px": float((back - gtb).abs().max()) if gt else 0.0,
                      "det_roundtrip_max_px": float((dets_back - base["boxes"]).abs().max()) if len(base["boxes"]) else 0.0,
                      "postprocessed_in_prefilter": subset(d, p)}
    out["scale_roundtrip"] = rt
    out["matching_synthetic"] = matching_check()
    out["matching_real_nearby"] = real_nearby_check(model, coco, nearby_ids, device)
    fails = []
    if not diff_ok(out["explicit_vs_model_forward"]):
        fails.append("explicit forward differs from model()")
    if not diff_ok(out["baseline_repeat"], 0.0):
        fails.append("baseline is not deterministic")
    fails += [f"identity {a} differs" for a, d in out["identity_arms"].items() if not diff_ok(d)]
    if out["postprocessed_in_prefilter"]["baseline"] > CHECK_TOL:
        fails.append("postprocessed detections are not pre-filter candidates")
    for s, r in rt.items():
        if not r["input_size_ok"] or r["gt_roundtrip_max_px"] > ROUNDTRIP_TOL or r["det_roundtrip_max_px"] > ROUNDTRIP_TOL:
            fails.append(f"scale {s} round trip")
        if r["postprocessed_in_prefilter"] > CHECK_TOL:
            fails.append(f"scale {s} postprocessed detections are not pre-filter candidates")
    if not out["matching_synthetic"]["pass"]:
        fails.append("synthetic matching check")
    if out["matching_real_nearby"]["pass"] is False:
        fails.append("real nearby matching check")
    out["failures"], out["pass"] = fails, not fails
    return out


# ------------------------------------------------------------------------------------------------ measurement run
def run_dir_for(stage, tag):
    return OUT / f"{stage}__{tag}"


def measure(run_dir, manifest, model, coco, device):
    run_dir.mkdir(parents=True, exist_ok=True)
    mpath = run_dir / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        fixed = ("image_ids", "arms", "settings", "script_sha256", "stage")
        if any(old.get(k) != manifest.get(k) for k in fixed):
            raise SystemExit(f"{rel(mpath)} differs from this invocation; use a fresh --tag")
        print(f"Resuming {rel(run_dir)}")
    else:
        write_new(mpath, manifest)
    shards = run_dir / "shards"
    shards.mkdir(exist_ok=True)
    t0, done = time.time(), 0
    for k, iid in enumerate(manifest["image_ids"]):
        path = shards / f"image_{iid}.json.gz"
        if path.exists():
            continue
        write_gz(path, measure_image(model, coco, iid, manifest["arms"], device))
        done += 1
        rate = (time.time() - t0) / done
        print(f"[{k + 1}/{len(manifest['image_ids'])}] image {iid}  {rate:.2f} s/image", flush=True)
    return [read_gz(shards / f"image_{iid}.json.gz") for iid in manifest["image_ids"]]


def base_manifest(stage, args, model, device, ids, arms, extra=None):
    return {"stage": stage, "tag": args.tag, "created": now(), "script": rel(SCRIPT), "script_sha256": sha(SCRIPT),
            "settings": model_settings(model, device, args.floor), "arms": arms, "image_ids": ids,
            "n_images": len(ids), "command": " ".join(sys.argv), **(extra or {})}


# ------------------------------------------------------------------------------------------------ scoring
def image_tallies(rec, arm, band_lo, thr):
    """Per-image sums for one arm against baseline."""
    b, a = rec["arms"]["baseline"], rec["arms"][arm]
    t = dict(cohort=0, recovered=0, lost=0, retained=0, d_score=0.0, d_iou=0.0, fp_base=0, fp_arm=0,
             op_base=0, op_arm=0, op_lost=0, op_gained=0, below_band=0, unmatched=0)

    def fp(r):
        return sum(1 for d, m, ig in zip(r["dets"], r["det_matched"], r["det_crowd_ignored"])
                   if d[4] >= thr and not m and not ig)

    t["fp_base"], t["fp_arm"] = fp(b), fp(a)
    rows = []
    for ann in b["match"]:
        mb, ma = b["match"][ann], a["match"][ann]
        sb, sa = mb["score"], ma["score"]
        ob, oa = sb is not None and sb >= thr, sa is not None and sa >= thr
        t["op_base"] += ob
        t["op_arm"] += oa
        t["op_lost"] += ob and not oa
        t["op_gained"] += oa and not ob
        if sb is None:
            t["unmatched"] += 1
            continue
        if sb < band_lo:
            t["below_band"] += 1
            continue
        if sb >= thr:
            continue
        t["cohort"] += 1
        status = "recovered" if oa else ("retained_below" if sa is not None else "lost")
        if sa is None:
            t["lost"] += 1
        else:
            t["retained"] += 1
            t["d_score"] += sa - sb
            t["d_iou"] += ma["iou"] - mb["iou"]
        t["recovered"] += oa
        rows.append({"image_id": rec["image_id"], "ann_id": int(ann), "arm": arm, "base_score": sb, "base_iou": mb["iou"],
                     "arm_score": sa, "arm_iou": ma["iou"], "status": status})
    return t, rows


def metrics(T, n_img):
    s = {k: T[k].sum() for k in T}
    div = lambda x, y: float(x / y) if y else float("nan")
    return {"recovered_fraction": div(s["recovered"], s["cohort"]),
            "lost_match_rate": div(s["lost"], s["cohort"]),
            "retained_mean_delta_score": div(s["d_score"], s["retained"]),
            "retained_mean_delta_iou": div(s["d_iou"], s["retained"]),
            "delta_fp_per_image": div(s["fp_arm"] - s["fp_base"], n_img),
            "op_lost_per_image": div(s["op_lost"], n_img),
            "op_gained_per_image": div(s["op_gained"], n_img),
            "net_op_tp_per_image": div(s["op_gained"] - s["op_lost"], n_img)}


def score_arm(records, arm, band_lo, thr, n_boot, level, seed):
    tallies, rows = zip(*(image_tallies(r, arm, band_lo, thr) for r in records))
    T = {k: np.array([t[k] for t in tallies], dtype=float) for k in tallies[0]}
    n = len(records)
    point = metrics(T, n)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = metrics({k: v[idx] for k, v in T.items()}, n)
        for k in m:
            boots[k].append(m[k])
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    ci = {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] for k, v in boots.items()}
    counts = {k: int(T[k].sum()) for k in ("cohort", "recovered", "lost", "retained", "fp_base", "fp_arm", "op_base",
                                            "op_arm", "op_lost", "op_gained", "below_band", "unmatched")}
    counts["images_with_cohort"] = int((T["cohort"] > 0).sum())
    clip = [r["arms"][arm]["clip_fraction"] for r in records]
    caps = sum(r["arms"][arm]["cap_hit"] or r["arms"]["baseline"]["cap_hit"] for r in records)
    return {"arm": arm, "point": point, "ci": ci, "counts": counts, "mean_clip_fraction": float(np.mean(clip)),
            "images_hitting_detection_cap": int(caps)}, [row for image_rows in rows for row in image_rows]


def miss_census(records, floor):
    """Baseline annotations with no original match, split by where the candidate disappears."""
    out, rows = {"no_localized_candidate": 0, "candidate_removed_in_postprocess": 0, "claimed_by_other_annotation": 0}, []
    for r in records:
        b = r["arms"]["baseline"]
        area = {str(a["ann"]): a["area"] for a in r["annotations"]}
        for ann, m in b["match"].items():
            if m["score"] is not None:
                continue
            p = b["prefilter"][ann]
            if m["claimed_overlaps"]:
                kind = "claimed_by_other_annotation"
            elif p["best_score_iou_ge"] is not None and p["best_score_iou_ge"] > floor:
                kind = "candidate_removed_in_postprocess"
            else:
                kind = "no_localized_candidate"
            out[kind] += 1
            rows.append({"image_id": r["image_id"], "ann_id": int(ann), "area": area[ann], "kind": kind, **p})
    return out, rows


def write_rows(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize_records(records, arms, band_lo, thr, floor, n_boot, level, seed):
    results, all_rows = [], []
    for arm in arms:
        res, rows = score_arm(records, arm, band_lo, thr, n_boot, level, seed)
        results.append(res)
        all_rows += rows
    census, miss_rows = miss_census(records, floor)
    return results, all_rows, census, miss_rows


def fmt(res, key, pct=False):
    p, (lo, hi) = res["point"][key], res["ci"][key]
    if pct:
        return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def table(results):
    lines = ["| Arm | Cohort | Recovered ≥ threshold | Lost match | Δ score (retained) | Δ FP / image | "
             "Lost ≥ threshold / image | Net TP ≥ threshold / image | Clip |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        lines.append(f"| `{r['arm']}` | {r['counts']['cohort']} | {fmt(r, 'recovered_fraction', True)} | "
                     f"{fmt(r, 'lost_match_rate', True)} | {fmt(r, 'retained_mean_delta_score')} | "
                     f"{fmt(r, 'delta_fp_per_image')} | {fmt(r, 'op_lost_per_image')} | "
                     f"{fmt(r, 'net_op_tp_per_image')} | {100 * r['mean_clip_fraction']:.2f}% |")
    return lines


# ------------------------------------------------------------------------------------------------ commands
def device_of(args):
    if args.device:
        return torch.device(args.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cmd_smoke(args):
    device = device_of(args)
    coco, ids, pos, shuffle = coco_and_order()
    chosen = tuning_ids(coco, ids, pos, args.ids, args.limit or 2)
    model = load_model(device, args.floor)
    run_dir = run_dir_for("smoke", args.tag)
    checks = run_checks(model, coco, chosen[0], device, [1.2, 0.8], tuning_ids(coco, ids, pos, None, 40))
    print(json.dumps({k: checks[k] for k in ("failures", "pass")}, indent=1))
    if not checks["pass"]:
        raise SystemExit("Checks failed; nothing measured")
    manifest = base_manifest("smoke", args, model, device, chosen, args.arms or SMOKE_ARMS,
                             {"slice": list(TUNING), "shuffle_checks": shuffle, "checks": checks,
                              "band_lo": args.band_lo, "threshold": args.threshold})
    records = measure(run_dir, manifest, model, coco, device)
    finish_tuning_run(run_dir, records, manifest, args)


def cmd_discover(args):
    device = device_of(args)
    coco, ids, pos, shuffle = coco_and_order()
    chosen = tuning_ids(coco, ids, pos, args.ids, args.limit)
    model = load_model(device, args.floor)
    run_dir = run_dir_for("discovery", args.tag)
    checks = run_checks(model, coco, chosen[0], device, [float(parse_arm(a)[1]) for a in (args.arms or DEFAULT_GRID)
                                                        if parse_arm(a)[0] == "scale"] or [1.2], chosen[:40])
    if not checks["pass"]:
        raise SystemExit(f"Checks failed: {checks['failures']}")
    manifest = base_manifest("discovery", args, model, device, chosen, args.arms or DEFAULT_GRID,
                             {"slice": list(TUNING), "shuffle_checks": shuffle, "checks": checks,
                              "selection": "all tuning-slice images with a non-crowd person annotation and a local file"
                                           if not args.ids else "explicit IDs, verified in the tuning slice"})
    records = measure(run_dir, manifest, model, coco, device)
    finish_tuning_run(run_dir, records, manifest, args)


def finish_tuning_run(run_dir, records, manifest, args, suffix=""):
    results, rows, census, miss_rows = summarize_records(records, manifest["arms"], args.band_lo, args.threshold,
                                                         args.floor, args.n_boot, 0.95, 0)
    name = f"summary{suffix}"
    summary = {"run": rel(run_dir), "stage": manifest["stage"], "band_lo": args.band_lo, "threshold": args.threshold,
               "floor": args.floor, "n_images": len(records), "bootstrap": {"n": args.n_boot, "level": 0.95, "seed": 0,
                                                                            "unit": "image"},
               "results": results, "baseline_miss_census": census,
               "baseline_operating_matches": results[0]["counts"]["op_base"] if results else None}
    (run_dir / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    write_rows(run_dir / f"cohort_rows{suffix}.csv", rows)
    write_rows(run_dir / f"miss_rows{suffix}.csv", miss_rows)
    lines = [f"# FCOS augmentation {manifest['stage']} ({rel(run_dir)})", "",
             f"{len(records)} tuning images. Cohort: original-image person match with score in "
             f"[{args.band_lo}, {args.threshold}). Floor {args.floor}. 95% paired image-bootstrap intervals "
             f"({args.n_boot} resamples). Discovery numbers choose the arm; they are not evidence for it.", ""]
    lines += table(results)
    lines += ["", f"Baseline misses (no original match at the floor): {census}.", ""]
    (run_dir / f"{name}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_summarize(args):
    run_dir = Path(args.run)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    if manifest["stage"] not in ("smoke", "discovery"):
        raise SystemExit("summarize only re-scores tuning runs")
    if args.floor != manifest["settings"]["score_floor"]:
        raise SystemExit(f"--floor must equal the run's floor {manifest['settings']['score_floor']}")
    if args.band_lo < args.floor:
        raise SystemExit("--band-lo must be at least the floor")
    records = [read_gz(run_dir / "shards" / f"image_{i}.json.gz") for i in manifest["image_ids"]]
    finish_tuning_run(run_dir, records, manifest, args, suffix=f"__b{args.band_lo}_t{args.threshold}")


def cmd_lock(args):
    out = OUT / f"lock__{args.tag}.json"
    disc = Path(args.discovery)
    man = json.loads((disc / "manifest.json").read_text())
    if man["stage"] != "discovery":
        raise SystemExit("lock needs a discovery run")
    missing = [i for i in man["image_ids"] if not (disc / "shards" / f"image_{i}.json.gz").exists()]
    if missing:
        raise SystemExit(f"Discovery run incomplete: {len(missing)} images missing")
    if args.arm not in man["arms"]:
        raise SystemExit(f"{args.arm} was not a discovery arm: {man['arms']}")
    if not man["settings"]["score_floor"] <= args.band_lo < args.threshold:
        raise SystemExit("Need floor <= band_lo < threshold")
    records = [read_gz(disc / "shards" / f"image_{i}.json.gz") for i in man["image_ids"]]
    disc_res, _ = score_arm(records, args.arm, args.band_lo, args.threshold, args.n_boot, args.level, 0)
    rule = (f"Evaluate baseline and {args.arm} on the registered images. Cohort: non-crowd person annotations whose "
            f"original-image greedy one-to-one match (IoU >= {IOU}) has score in [{args.band_lo}, {args.threshold}). "
            f"Primary endpoint: fraction of the entire baseline cohort whose same-annotation match in the arm scores "
            f">= {args.threshold}. The effect replicates only if, with {int(args.level * 100)}% paired image-bootstrap "
            f"intervals ({args.n_boot} resamples, seed {args.seed}): (1) the primary lower bound exceeds "
            f"{args.min_recovery}; (2) the upper bound of the change in false positives per image at >= "
            f"{args.threshold} is at most {args.fp_budget}; (3) the upper bound of baseline operating-threshold "
            f"matches lost per image is at most {args.lost_budget}. With fewer than {args.min_cohort} cohort "
            f"objects the test is underpowered and gives no verdict. Lost-match rate, retained score change and net "
            f"operating true positives per image are reported, not tested.")
    lock = {"created": now(), "tag": args.tag, "arm": args.arm, "band_lo": args.band_lo, "threshold": args.threshold,
            "floor": man["settings"]["score_floor"], "match_iou": IOU, "primary_endpoint": "recovered_fraction",
            "min_recovery": args.min_recovery, "fp_budget_per_image": args.fp_budget,
            "lost_budget_per_image": args.lost_budget, "min_cohort": args.min_cohort, "bootstrap": {"n": args.n_boot, "level": args.level,
                                                                     "seed": args.seed, "unit": "image"},
            "decision_rule": rule, "settings": man["settings"],
            "discovery": {"run": rel(disc), "manifest_sha256": sha(disc / "manifest.json"),
                          "shards_sha256": digest_of_shards(disc),
                          "n_images": len(records), "image_ids_sha256": audit_tools.ids_sha(man["image_ids"]),
                          "arms_compared": man["arms"], "locked_arm_estimate": disc_res,
                          "selection_note": args.note},
            "script_sha256": sha(SCRIPT), "weights_sha256": sha(CHECKPOINT)}
    write_new(out, lock)
    print(rule)
    print(f"Discovery estimate for {args.arm}: {fmt(disc_res, 'recovered_fraction', True)} recovered, "
          f"Δ FP/image {fmt(disc_res, 'delta_fp_per_image')}, lost/image {fmt(disc_res, 'op_lost_per_image')}")
    print(f"Saved {rel(out)}")


def own_tuning_hits(per_file, pool):
    """Hits inside this study's smoke and discovery shards come from coincidental integers (annotation IDs, sizes).
    Their image_id fields are read structurally; a file is dropped from the hit list only if its image is a tuning
    image outside the pool."""
    dropped, real = {}, {}
    for f, h in per_file.items():
        p = REPO / f
        if p.is_relative_to(OUT) and p.parent.name == "shards" and p.parent.parent.name.split("__")[0] in ("smoke", "discovery"):
            iid = read_gz(p)["image_id"]
            if iid not in pool:
                dropped[f] = h
                continue
        if p.is_relative_to(OUT) and p.parent.name.split("__")[0] in ("smoke", "discovery") and p.suffix in (".json", ".csv", ".md"):
            # run-level summaries list tuning IDs only; verify against the run manifest
            man = json.loads((p.parent / "manifest.json").read_text())
            if not set(man["image_ids"]) & pool:
                dropped[f] = h
                continue
        if p.is_relative_to(OUT) and p.name.startswith("lock__") and "image_ids" not in json.loads(p.read_text()):
            dropped[f] = h          # a lock stores discovery estimates and an ID hash, never image IDs
            continue
        real[f] = h
    return real, dropped


def scan_pool(pool, valid, skip):
    import phase_fresh_transfer as pft
    per_file, _, coverage = pft.exposure_scan(valid, pool, skip)
    per_file, dropped = own_tuning_hits(per_file, pool)
    hits = {}
    for f, h in per_file.items():
        for found in h.values():
            for iid in found:
                hits.setdefault(iid, set()).add(f)
    coverage["own_tuning_files_dropped"] = len(dropped)
    return per_file, hits, coverage, pft


def cmd_register(args):
    out = OUT / f"registration__{args.tag}.json"
    md = out.with_suffix(".md")
    if out.exists() or md.exists():
        raise SystemExit(f"{rel(out)} exists; use a fresh --tag")
    coco, ids, pos, shuffle = coco_and_order()
    a, b = EVAL_CANDIDATE
    if args.slice:
        a, b = args.slice
    if max(a, SEALED[0]) < min(b, SEALED[1]) or max(a, TUNING[0]) < min(b, TUNING[1]):
        raise SystemExit("Candidate slice overlaps the sealed or tuning slice")
    pool_order = ids[a:b]
    pool, valid = set(pool_order), set(ids)
    per_file, hits, coverage, pft = scan_pool(pool, valid, [out, md])
    explicit = pft.known_exclusions(pos)
    chosen, rejected, no_person = [], [], 0
    for iid in pool_order:
        if not eligible(coco, iid):
            no_person += 1
            continue
        reasons = sorted(k for k, s in explicit.items() if iid in s) + (["record_hit"] if iid in hits else [])
        if reasons:
            rejected.append({"image_id": iid, "position": pos[iid], "reasons": reasons, "files": sorted(hits.get(iid, ()))[:5]})
            continue
        chosen.append(iid)
        if len(chosen) == args.n:
            break
    if len(chosen) < args.n:
        raise SystemExit(f"Only {len(chosen)} eligible images in [{a}:{b}]")
    rec = {"created": now(), "tag": args.tag, "candidate_slice": [a, b], "shuffle_checks": shuffle,
           "selection_rule": f"first {args.n} IDs of [{a}:{b}] in the project's shuffle order with a non-crowd person "
                             "annotation, a local file, no explicit exclusion and no strict, broad, file-name or npz "
                             "record hit",
           "image_ids": chosen, "image_ids_sha256": audit_tools.ids_sha(chosen), "positions": [pos[i] for i in chosen],
           "scanned_positions": [a, pos[chosen[-1]]], "skipped_without_person": no_person,
           "rejected": rejected, "explicit_exclusion_sizes": {k: len(v) for k, v in explicit.items()},
           "scan": coverage, "files_with_pool_hits": len(per_file), "images_opened": 0,
           "exposure": {
               "slice_level": audit_tools.SLICE_ROLES.get((500, 1500), "") + ". Those runs saved only aggregate AP.",
               "model": "No FCOS run has used these images, by the scan. FCOS COCO_V1 was trained on train2017; "
                        "val2017 is its standard evaluation set, so its reported box AP already reflects them.",
               "pending_heldout_scoring": "SSDLite box-edit and small-object protocols name [500:1500] as their "
                                          "held-out set. This study fits nothing to these images; it records frozen "
                                          "FCOS scores under one locked augmentation.",
               "annotations": "Registration read person annotations to decide eligibility; no image or model output "
                              "was read."},
           "sealed": "[4000:5000] is hashed in memory to verify the order and never read."}
    write_new(out, rec)
    reasons = {}
    for r in rejected:
        for k in r["reasons"]:
            reasons[k] = reasons.get(k, 0) + 1
    md.write_text("\n".join([
        f"# FCOS augmentation evaluation registration ({args.tag})", "",
        f"- Candidate slice [{a}:{b}], scanned in shuffle order through position {rec['scanned_positions'][1]}. "
        f"Slice order reproduces the recorded hashes.",
        f"- Skipped without a non-crowd person: {no_person}. Rejected for prior exposure: {len(rejected)} ({reasons}).",
        f"- Scan: {coverage['text_files_scanned']} text files; {len(per_file)} files mention candidate IDs; "
        f"{coverage['own_tuning_files_dropped']} coincidental hits in this study's tuning shards dropped after "
        f"structural check.",
        f"- Registered: {len(chosen)} IDs, SHA-256 {rec['image_ids_sha256']}.", "",
        "## Exposure", ""] + [f"- **{k.replace('_', ' ')}**: {v}" for k, v in rec["exposure"].items()]
        + ["", "## Image IDs", "", ", ".join(map(str, chosen)), ""]))
    print(f"Registered {len(chosen)} images; rejected {len(rejected)} ({reasons}); saved {rel(out)}")


def cmd_evaluate(args):
    lock_path, reg_path = Path(args.lock), Path(args.registration)
    lock, reg = json.loads(lock_path.read_text()), json.loads(reg_path.read_text())
    run_dir = run_dir_for("evaluation", args.tag)
    if (run_dir / "score.json").exists():
        raise SystemExit(f"{rel(run_dir)} is already scored")
    problems = []
    if lock["script_sha256"] != sha(SCRIPT):
        problems.append("script changed since lock")
    if lock["weights_sha256"] != sha(CHECKPOINT):
        problems.append("weights changed since lock")
    disc = REPO / lock["discovery"]["run"]
    if sha(disc / "manifest.json") != lock["discovery"]["manifest_sha256"]:
        problems.append("discovery manifest changed")
    if digest_of_shards(disc) != lock["discovery"].get("shards_sha256"):
        problems.append("discovery shard digest missing or changed")
    disc_ids = set(json.loads((disc / "manifest.json").read_text())["image_ids"])
    if disc_ids & set(reg["image_ids"]):
        problems.append("registered images overlap discovery")
    if audit_tools.ids_sha(reg["image_ids"]) != reg["image_ids_sha256"]:
        problems.append("registration IDs do not match their hash")
    if problems:
        raise SystemExit("Refusing: " + "; ".join(problems))
    device = device_of(args)
    if str(device) != lock["settings"]["device"] and not args.allow_device_change:
        raise SystemExit(f"Lock used {lock['settings']['device']}; pass --allow-device-change to run on {device}")
    coco, ids, pos, _ = coco_and_order()
    pool = set(reg["image_ids"])
    if not (run_dir / "manifest.json").exists():
        print("Rescanning records for the registered IDs ...")
        _, hits, _, _ = scan_pool(pool, set(ids), [reg_path, reg_path.with_suffix(".md"), run_dir])
        new = {i: sorted(f) for i, f in hits.items()}
        if new:
            raise SystemExit(f"New record hits for registered IDs since registration: {dict(list(new.items())[:5])}")
    args.floor = lock["floor"]
    model = load_model(device, args.floor)
    if model_settings(model, device, args.floor)["weights_sha256"] != lock["settings"]["weights_sha256"]:
        raise SystemExit("weights differ")
    checks = run_checks(model, coco, reg["image_ids"][0], device,
                        [parse_arm(lock["arm"])[1]] if parse_arm(lock["arm"])[0] == "scale" else [1.2], [])
    if not checks["pass"]:
        raise SystemExit(f"Checks failed: {checks['failures']}")
    manifest = base_manifest("evaluation", args, model, device, reg["image_ids"], [lock["arm"]],
                             {"lock": rel(lock_path), "lock_sha256": sha(lock_path), "registration": rel(reg_path),
                              "registration_sha256": sha(reg_path)})
    records = measure(run_dir, manifest, model, coco, device)
    bs = lock["bootstrap"]
    res, rows = score_arm(records, lock["arm"], lock["band_lo"], lock["threshold"], bs["n"], bs["level"], bs["seed"])
    census, miss_rows = miss_census(records, lock["floor"])
    c1 = res["ci"]["recovered_fraction"][0] > lock["min_recovery"]
    c2 = res["ci"]["delta_fp_per_image"][1] <= lock["fp_budget_per_image"]
    c3 = res["ci"]["op_lost_per_image"][1] <= lock["lost_budget_per_image"]
    verdict = "replicates within budget" if c1 and c2 and c3 else "does not replicate within budget"
    if res["counts"]["cohort"] < lock["min_cohort"]:
        verdict = f"underpowered: cohort {res['counts']['cohort']} < {lock['min_cohort']}; no verdict"
    score = {"created": now(), "lock": rel(lock_path), "registration": rel(reg_path), "device": str(device),
             "checks_at_launch": checks, "result": res, "criteria": {"recovery_lower_bound_above_min": c1,
                                                                     "fp_upper_bound_within_budget": c2,
                                                                     "lost_upper_bound_within_budget": c3},
             "verdict": verdict, "baseline_miss_census": census, "decision_rule": lock["decision_rule"]}
    write_new(run_dir / "score.json", score)
    write_rows(run_dir / "cohort_rows.csv", rows)
    write_rows(run_dir / "miss_rows.csv", miss_rows)
    lines = [f"# FCOS augmentation evaluation ({args.tag})", "", f"**Verdict: {verdict}.**", "",
             lock["decision_rule"], ""] + table([res]) + [
        "", f"- Criteria: recovery {c1}, false-positive budget {c2}, lost-match budget {c3}.",
        f"- {len(records)} registered images; cohort in {res['counts']['images_with_cohort']} images.",
        f"- Baseline misses: {census}.", ""]
    (run_dir / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, measure=True):
        p.add_argument("--tag", required=True)
        if measure:
            p.add_argument("--device")
            p.add_argument("--floor", type=float, default=0.05, help="diagnostic score floor in every arm")

    def scoring(p):
        p.add_argument("--band-lo", type=float, default=0.3)
        p.add_argument("--threshold", type=float, default=0.5, help="operating threshold")
        p.add_argument("--n-boot", type=int, default=2000)

    p = sub.add_parser("smoke")
    common(p)
    scoring(p)
    p.add_argument("--ids", type=int, nargs="*")
    p.add_argument("--limit", type=int)
    p.add_argument("--arms", nargs="*")
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("discover")
    common(p)
    scoring(p)
    p.add_argument("--ids", type=int, nargs="*")
    p.add_argument("--limit", type=int)
    p.add_argument("--arms", nargs="*", help=f"default {' '.join(DEFAULT_GRID)}")
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("summarize")
    p.add_argument("--run", required=True)
    p.add_argument("--floor", type=float, default=0.05)
    scoring(p)
    p.set_defaults(fn=cmd_summarize)

    p = sub.add_parser("lock")
    common(p, measure=False)
    p.add_argument("--discovery", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--band-lo", type=float, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--min-recovery", type=float, required=True, help="primary lower bound must exceed this")
    p.add_argument("--fp-budget", type=float, required=True, help="max upper bound of Δ FP per image")
    p.add_argument("--lost-budget", type=float, required=True, help="max upper bound of lost operating matches/image")
    p.add_argument("--min-cohort", type=int, default=40, help="fewer cohort objects gives no verdict")
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--note", default="", help="why this arm and strength were chosen")
    p.set_defaults(fn=cmd_lock)

    p = sub.add_parser("register")
    common(p, measure=False)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--slice", type=int, nargs=2)
    p.set_defaults(fn=cmd_register)

    p = sub.add_parser("evaluate")
    p.add_argument("--tag", required=True)
    p.add_argument("--device")
    p.add_argument("--lock", required=True)
    p.add_argument("--registration", required=True)
    p.add_argument("--allow-device-change", action="store_true")
    p.set_defaults(fn=cmd_evaluate)

    args = ap.parse_args()
    if getattr(args, "band_lo", None) is not None and getattr(args, "floor", None) is not None \
            and args.band_lo < args.floor:
        raise SystemExit("--band-lo must be at least --floor")
    args.fn(args)


if __name__ == "__main__":
    main()
