"""ROME feasibility census: small COCO objects with a usable decoded box but weak class evidence.

Question: does frozen SSDLite have enough small-object misses where some pre-NMS anchor already decodes a usable
box, but that anchor gives weak evidence for the correct class? Which (class, feature level, anchor type) group is
worth targeting with a later rank-one edit of one classifier weight row (notes/research_track.md section 7)?

Data. Only the 500-image COCO val2017 tuning split, ids[0:500] after sorted IDs + random.Random(0).shuffle, built with
detector/baseline_eval.make_split and verified (independent rebuild, size, uniqueness, the person-image count recorded
in detector/results/baseline_tune.json, SHA-256). The 500 IDs are split BY IMAGE into fit (250) and check (250) with
random.Random(SPLIT_SEED). Both lists are saved to research/audit/rome_feasibility_split.json; a later run verifies
against that file instead of rewriting it. Held-out [500:1500] and reserve [1500:2500] images are never loaded.

Model. Frozen torchvision SSDLite320_MobileNet_V3_Large_Weights.COCO_V1 with weights.transforms() and the model's own
GeneralizedRCNNTransform. The pipeline is run explicitly (transform -> backbone -> head -> anchors) so raw logits,
regression and anchors are available, and the postprocessor is re-implemented line by line with anchor provenance.
Every image is also passed through model([image]) and the two outputs must agree.

Objects. Small = COCO annotation `area` <= 32**2 (COCOeval's small range is [0, 32**2] inclusive). Crowd annotations
and boxes with zero width or height are excluded from the targets (their counts are recorded). Each eligible object
is counted once.

Anchor selection (geometry only). Decode all 3,234 pre-NMS anchors with the model's box coder and clip to the image,
exactly as postprocess_detections does. The selected anchor is argmax IoU(decoded box, ground truth) in the 320 x 320
model frame; ties go to the lowest index and the number of tied anchors is recorded. The class score is never used.
Usable box: selected decoded IoU >= USABLE_IOU (0.50).

Indexing. Flat anchor index i in level l: i = offset_l + (y * W_l + x) * A + a, with anchor type a in 0..5
(0 square s_k, 1 square sqrt(s_k s_k+1), 2 wide 2:1, 3 tall 1:2, 4 wide 3:1, 5 tall 1:3). The logit for class k at
that anchor is row a*K + k (K = 91) of the level's final 1x1 classification conv. On every image this is verified
independently of torchvision's view/permute: the cached input of each 1x1 conv is multiplied by the weight rows for
each anchor type and compared with the head's cls_logits (and the same for the 4 regression rows). Anchor boxes are
rebuilt from (level, y, x, a) and compared with the anchor generator.

Class evidence at the selected anchor. Correct-class logit, background logit (column 0), best competing foreground
logit over the 80 valid COCO categories, rank of the correct class among the 80 valid categories and among all 91
columns, and softmax probability over all 91 columns (the score postprocess_detections thresholds).
Weak-evidence rule, using the detector's own score_thresh (0.001, kept when score > thresh):
  below_threshold : p_correct <= score_thresh. The postprocessor never forms a correct-class candidate here.
  outranked       : p_correct >  score_thresh, but a competing valid foreground class has a higher logit.
                    (torchvision scores classes independently, so a candidate is still formed; the weakness is
                    relative to the competitor and matters at any operating threshold above p_correct.)
  strong          : p_correct >  score_thresh and the correct class is the top foreground class.
weak = below_threshold or outranked.

Final hit/miss. Normal postprocessing (score_thresh, per-class top-k 300, per-class NMS 0.55, 300 detections/image),
boxes in the original image frame. One-to-one greedy matching in COCO order: detections by descending score, each
takes the unmatched non-crowd ground truth of its own class (any size) with the highest IoU >= MATCH_IOU (0.50).
A detection matches at most one object and an object at most one detection. Final miss = small object left unmatched.
Objects that had a correct-class final detection with IoU >= 0.5 that greedy matching gave to another object are
flagged `lost_one_to_one_assignment`.

Groups (mutually exclusive):
  1_no_usable_box          selected decoded IoU < 0.50 (hit/miss recorded)
  2_usable_weak_miss       usable box, weak evidence at the selected anchor, final miss          <- edit targets
  3_usable_weak_rescued    usable box, weak evidence, but a correct detection survives and matches
                           (3_other_anchor: from a different anchor; 3_same_anchor: the outranked anchor itself)
  4_usable_strong_miss     usable box, selected anchor clears threshold as top foreground class, final miss
  5_usable_strong_hit      usable box, strong evidence, final hit

Postprocess trace for the selected anchor's correct-class candidate (all objects, read for misses): below threshold,
dropped by per-class top-k, suppressed by NMS (suppressor = highest-scoring kept same-class box with IoU > nms_thresh
and score >= the candidate; its own fate and its matched object are recorded), dropped by the 300-detection cap,
or survived but matched to another object. Cases the saved tensors cannot attribute are `unresolved`.

Usage:
  .venv/bin/python research/rome_feasibility.py --smoke --tag smoke
  .venv/bin/python research/rome_feasibility.py --tag tune_v1
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection import _utils as det_utils
from torchvision.ops import box_iou, boxes as box_ops

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "detector"))
from baseline_eval import make_split  # noqa: E402

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).resolve().parent / "audit"
SPLIT_FILE = AUDIT / "rome_feasibility_split.json"
BASELINE_TUNE = REPO / "detector/results/baseline_tune.json"

SMALL_AREA_MAX = 32 ** 2
USABLE_IOU = 0.50
MATCH_IOU = 0.50
SPLIT_SEED = 20261130
N_FIT = 250
TYPE_NAMES = ["square_s", "square_s_prime", "wide_2to1", "tall_1to2", "wide_3to1", "tall_1to3"]
# Pre-declared reporting flags for the group-2 table (descriptive, not a decision rule).
SPARSE_MIN_OBJECTS = 10
SPARSE_MIN_IMAGES = 5
CONCENTRATED_TOP_IMAGE_SHARE = 0.5

TOL_READOUT = 1e-4
TOL_ANCHOR_PX = 1e-3
TOL_BOX_PX = 1e-3
TOL_SCORE = 1e-6
TOL_IOU_FRAME = 1e-4


# ----------------------------------------------------------------------------------------------- split
def tuning_ids(coco):
    tune = make_split(coco, 500, 1000, 0)["tune"]
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    checks = {
        "matches_independent_rebuild": tune == ids[:500],
        "size_500": len(tune) == 500,
        "unique": len(set(tune)) == len(tune),
        "disjoint_from_heldout_500_1500": not set(tune) & set(ids[500:1500]),
        "disjoint_from_reserve_1500_2500": not set(tune) & set(ids[1500:2500]),
    }
    person = sum(any(a["category_id"] == 1 for a in coco.imgToAnns[i]) for i in tune)
    checks["person_images"] = person
    if BASELINE_TUNE.exists():
        ref = json.loads(BASELINE_TUNE.read_text())
        checks["baseline_tune_n_images_matches"] = ref.get("n_images") == len(tune)
        checks["baseline_tune_person_images_matches"] = ref.get("person_images") == person
    ok = all(v for k, v in checks.items() if k != "person_images")
    checks["sha256"] = hashlib.sha256(",".join(map(str, tune)).encode()).hexdigest()
    if not ok:
        raise SystemExit(f"Tuning split verification failed: {checks}")
    return tune, checks


def fit_check_split(tune, tune_sha):
    order = sorted(tune)
    random.Random(SPLIT_SEED).shuffle(order)
    fit, check = order[:N_FIT], order[N_FIT:]
    record = {
        "source": "COCO val2017 tuning split ids[0:500] (sorted IDs, random.Random(0).shuffle), "
                  "detector/baseline_eval.make_split(coco, 500, 1000, 0)['tune']",
        "tuning_sha256": tune_sha,
        "rule": f"sorted(tuning IDs), random.Random({SPLIT_SEED}).shuffle, fit = first {N_FIT}, check = rest",
        "seed": SPLIT_SEED,
        "fit": fit,
        "check": check,
    }
    if SPLIT_FILE.exists():
        saved = json.loads(SPLIT_FILE.read_text())
        if saved["fit"] != fit or saved["check"] != check or saved["tuning_sha256"] != tune_sha:
            raise SystemExit(f"{SPLIT_FILE} disagrees with the recomputed split; refusing to continue.")
        status = "verified_existing_file"
    else:
        SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_FILE.write_text(json.dumps(record, indent=1) + "\n")
        status = "written"
    assert not set(fit) & set(check) and len(fit) + len(check) == 500
    return fit, check, status


# ----------------------------------------------------------------------------------------------- geometry
def anchor_layout(model, feats, image_size):
    """Flat-index metadata and independently rebuilt anchors (xyxy, model frame)."""
    gen = model.anchor_generator
    A_list = gen.num_anchors_per_location()
    level, ys, xs, types, expected = [], [], [], [], []
    levels = []
    offset = 0
    ih, iw = image_size
    for k, f in enumerate(feats):
        fh, fw = f.shape[-2:]
        A = A_list[k]
        if gen.steps is not None:
            xf, yf = iw / gen.steps[k], ih / gen.steps[k]
        else:
            yf, xf = fh, fw
        wh = gen._wh_pairs[k].clamp(min=0, max=1) if gen.clip else gen._wh_pairs[k]
        assert len(wh) == A == len(TYPE_NAMES)
        for y in range(fh):
            for x in range(fw):
                cx, cy = (x + 0.5) / xf, (y + 0.5) / yf
                for a in range(A):
                    w, h = float(wh[a, 0]), float(wh[a, 1])
                    expected.append([(cx - w / 2) * iw, (cy - h / 2) * ih, (cx + w / 2) * iw, (cy + h / 2) * ih])
                    level.append(k), ys.append(y), xs.append(x), types.append(a)
        wh_px = (wh * torch.tensor([iw, ih])).tolist()
        # type naming sanity: 0/1 square, even ratio types wide, odd tall
        assert abs(wh_px[0][0] - wh_px[0][1]) < 1e-3 and abs(wh_px[1][0] - wh_px[1][1]) < 1e-3
        assert wh_px[2][0] > wh_px[2][1] and wh_px[3][0] < wh_px[3][1]
        assert wh_px[4][0] > wh_px[4][1] and wh_px[5][0] < wh_px[5][1]
        levels.append({
            "level": k, "grid": [int(fh), int(fw)], "stride_px": iw / fw, "anchors_per_cell": A,
            "flat_offset": offset, "flat_count": int(fh * fw * A),
            "cls_conv_in_channels": int(model.head.classification_head.module_list[k][1].in_channels),
            "anchor_wh_px": {TYPE_NAMES[a]: [round(v, 2) for v in wh_px[a]] for a in range(A)},
        })
        offset += fh * fw * A
    return {
        "level": torch.tensor(level), "y": torch.tensor(ys), "x": torch.tensor(xs), "type": torch.tensor(types),
        "expected": torch.tensor(expected, dtype=torch.float32), "levels": levels,
    }


def readout_errors(model, captured, head_out, layout):
    """Recompute logits and offsets from cached 1x1-conv inputs with row = a*K + k. Max abs error."""
    errs = {}
    for name, key, mods in (
        ("cls", "cls_logits", model.head.classification_head.module_list),
        ("reg", "bbox_regression", model.head.regression_head.module_list),
    ):
        target = head_out[key][0]
        K = target.shape[-1]
        worst = 0.0
        for lv in layout["levels"]:
            k = lv["level"]
            conv = mods[k][1]
            inp = captured[name][k][0]
            C, H, W = inp.shape
            feat = inp.reshape(C, H * W).T
            Wt = conv.weight[:, :, 0, 0]
            A = lv["anchors_per_cell"]
            assert Wt.shape[0] == A * K
            for a in range(A):
                rows = slice(a * K, (a + 1) * K)
                pred = feat @ Wt[rows].T + conv.bias[rows]
                idx = lv["flat_offset"] + torch.arange(H * W) * A + a
                worst = max(worst, float((pred - target[idx]).abs().max()))
        errs[name] = worst
    return errs


# ----------------------------------------------------------------------------------------------- postprocess
def traced_postprocess(model, logits, boxes_clipped):
    """Mirror of SSD.postprocess_detections for one image, keeping the source anchor of every candidate."""
    scores = torch.softmax(logits, dim=-1)
    num_classes = scores.shape[-1]
    c_boxes, c_scores, c_labels, c_anchor = [], [], [], []
    above_thresh = {}
    for label in range(1, num_classes):
        score = scores[:, label]
        keep_idxs = score > model.score_thresh
        anchor_idx = torch.where(keep_idxs)[0]
        score = score[keep_idxs]
        box = boxes_clipped[keep_idxs]
        num_topk = det_utils._topk_min(score, model.topk_candidates, 0)
        score, idxs = score.topk(num_topk)
        above_thresh[label] = int(keep_idxs.sum())
        c_boxes.append(box[idxs])
        c_scores.append(score)
        c_labels.append(torch.full_like(score, fill_value=label, dtype=torch.int64))
        c_anchor.append(anchor_idx[idxs])
    c_boxes, c_scores = torch.cat(c_boxes), torch.cat(c_scores)
    c_labels, c_anchor = torch.cat(c_labels), torch.cat(c_anchor)
    keep_all = box_ops.batched_nms(c_boxes, c_scores, c_labels, model.nms_thresh)
    keep = keep_all[: model.detections_per_img]
    return {
        "scores_all": scores, "boxes": c_boxes, "scores": c_scores, "labels": c_labels, "anchor": c_anchor,
        "keep_all": keep_all, "keep": keep, "above_thresh": above_thresh,
    }


def greedy_match(det_boxes, det_scores, det_labels, gt_boxes, gt_labels):
    """COCO-order one-to-one matching. Returns det->gt and gt->det dicts (indices)."""
    order = sorted(range(len(det_scores)), key=lambda d: -float(det_scores[d]))
    gt_of_det, det_of_gt = {}, {}
    if len(gt_boxes) and len(det_boxes):
        ious = box_iou(det_boxes, gt_boxes)
    for d in order:
        best, best_iou = None, MATCH_IOU
        for g in range(len(gt_boxes)):
            if g in det_of_gt or int(gt_labels[g]) != int(det_labels[d]):
                continue
            v = float(ious[d, g])
            if v >= best_iou and (best is None or v > float(ious[d, best])):
                best, best_iou = g, v
        if best is not None:
            gt_of_det[d], det_of_gt[best] = best, d
    assert len(set(gt_of_det.values())) == len(gt_of_det) and len(set(det_of_gt.values())) == len(det_of_gt)
    return gt_of_det, det_of_gt


def matching_unit_test():
    gts = torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 11.]])
    one_det = greedy_match(torch.tensor([[0., 0., 10., 10.5]]), torch.tensor([0.9]), torch.tensor([3]),
                           gts, torch.tensor([3, 3]))
    two_det = greedy_match(torch.tensor([[0., 0., 10., 10.], [0., 0., 10., 10.2]]), torch.tensor([0.9, 0.8]),
                           torch.tensor([3, 3]), gts[:1], torch.tensor([3]))
    wrong_cls = greedy_match(torch.tensor([[0., 0., 10., 10.]]), torch.tensor([0.9]), torch.tensor([4]),
                             gts[:1], torch.tensor([3]))
    return {
        "one_detection_two_objects_matches_one": len(one_det[0]) == 1,
        "two_detections_one_object_matches_one": len(two_det[0]) == 1 and two_det[1].get(0) == 0,
        "wrong_class_matches_none": len(wrong_cls[0]) == 0,
    }


# ----------------------------------------------------------------------------------------------- per image
def process_image(model, preprocess, coco, image_id, split, layout_cache, names, valid_ids):
    info = coco.imgs[image_id]
    img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
    x = preprocess(img)
    h0, w0 = x.shape[-2:]
    assert (h0, w0) == (info["height"], info["width"])

    captured = {"cls": {}, "reg": {}}
    hooks = []
    for name, mods in (("cls", model.head.classification_head.module_list),
                       ("reg", model.head.regression_head.module_list)):
        for k, m in enumerate(mods):
            hooks.append(m[1].register_forward_pre_hook(
                lambda _m, args, name=name, k=k: captured[name].__setitem__(k, args[0].detach().clone())))
    try:
        images, _ = model.transform([x])
        feats = list(model.backbone(images.tensors).values())
        head_out = model.head(feats)
    finally:
        for h in hooks:
            h.remove()
    anchors = model.anchor_generator(images, feats)[0]
    ih, iw = images.image_sizes[0]
    if "layout" not in layout_cache:
        layout_cache["layout"] = anchor_layout(model, feats, (ih, iw))
    layout = layout_cache["layout"]
    logits = head_out["cls_logits"][0]
    reg = head_out["bbox_regression"][0]
    K = logits.shape[-1]

    checks = {"anchor_geometry_max_abs_px": float((anchors - layout["expected"]).abs().max())}
    checks.update({f"readout_{k}_max_abs": v for k, v in readout_errors(model, captured, head_out, layout).items()})

    decoded = model.box_coder.decode_single(reg, anchors)
    decoded_c = box_ops.clip_boxes_to_image(decoded, (ih, iw))
    checks["decoded_clipped_in_frame"] = bool((decoded_c[:, [0, 2]] >= 0).all() and (decoded_c[:, [0, 2]] <= iw).all()
                                              and (decoded_c[:, [1, 3]] >= 0).all()
                                              and (decoded_c[:, [1, 3]] <= ih).all())

    pp = traced_postprocess(model, logits, decoded_c)
    final_320 = pp["boxes"][pp["keep"]]
    final = model.transform.postprocess(
        [{"boxes": final_320.clone(), "scores": pp["scores"][pp["keep"]], "labels": pp["labels"][pp["keep"]]}],
        images.image_sizes, [(h0, w0)])[0]
    ref = model([x])[0]
    same_n = len(ref["boxes"]) == len(final["boxes"])
    checks["postprocess_same_count"] = same_n
    if same_n:
        checks["postprocess_labels_equal"] = bool(torch.equal(ref["labels"], final["labels"]))
        checks["postprocess_box_max_abs_px"] = float((ref["boxes"] - final["boxes"]).abs().max()) if len(ref["boxes"]) else 0.0
        checks["postprocess_score_max_abs"] = float((ref["scores"] - final["scores"]).abs().max()) if len(ref["boxes"]) else 0.0
    # final-detection scores must equal the softmax of the raw logits at their source anchor
    src = pp["anchor"][pp["keep"]]
    if len(src):
        checks["final_score_vs_anchor_softmax_max_abs"] = float(
            (pp["scores_all"][src, pp["labels"][pp["keep"]]] - final["scores"]).abs().max())

    # ground truth
    anns = coco.imgToAnns[image_id]
    match_anns = [a for a in anns if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    excluded = {
        "small_crowd": sum(1 for a in anns if a["iscrowd"] and a["area"] <= SMALL_AREA_MAX),
        "small_degenerate": sum(1 for a in anns if not a["iscrowd"] and a["area"] <= SMALL_AREA_MAX
                                and (a["bbox"][2] <= 0 or a["bbox"][3] <= 0)),
    }

    def xyxy(a):
        bx, by, bw, bh = a["bbox"]
        return [bx, by, bx + bw, by + bh]

    gt_orig = torch.tensor([xyxy(a) for a in match_anns], dtype=torch.float32).reshape(-1, 4)
    gt_lab = torch.tensor([a["category_id"] for a in match_anns], dtype=torch.int64)
    gt_of_det, det_of_gt = greedy_match(final["boxes"], final["scores"], final["labels"], gt_orig, gt_lab)
    det_gt_iou = box_iou(final["boxes"], gt_orig) if len(gt_orig) and len(final["boxes"]) else None
    checks["one_to_one"] = len(set(gt_of_det.values())) == len(gt_of_det)

    scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
    eligible = [g for g, a in enumerate(match_anns) if a["area"] <= SMALL_AREA_MAX]
    image_rec = {
        "image_id": image_id, "split": split, "file_name": info["file_name"], "size": [int(w0), int(h0)],
        "n_small_eligible": len(eligible), "n_gt_matchable": len(match_anns), "excluded": excluded,
        "n_final_detections": int(len(final["boxes"])), "n_after_nms": int(len(pp["keep_all"])),
        "detection_cap_binding": bool(len(pp["keep_all"]) > model.detections_per_img),
        "n_candidates_before_nms": int(len(pp["scores"])), "checks": checks,
    }
    if not eligible:
        return image_rec, []

    gt320 = gt_orig[eligible] * scale
    ious = box_iou(gt320, decoded_c)
    best_iou, best = ious.max(dim=1)
    ious_raw = box_iou(gt320, decoded)
    prior_iou = box_iou(gt320, anchors)

    cand_pos = {(int(a), int(l)): j for j, (a, l) in enumerate(zip(pp["anchor"].tolist(), pp["labels"].tolist()))}
    keep_rank = {int(j): r for r, j in enumerate(pp["keep_all"].tolist())}
    valid = torch.tensor(valid_ids)
    softmax = pp["scores_all"]
    frame_diffs = []
    objects = []
    sel_counter = Counter(int(b) for b in best)

    for e, g in enumerate(eligible):
        ann = match_anns[g]
        c = ann["category_id"]
        i = int(best[e])
        lv, a = int(layout["level"][i]), int(layout["type"][i])
        lg = logits[i]
        comp_mask = valid != c
        comp_ids = valid[comp_mask]
        comp_logits = lg[comp_ids]
        cj = int(comp_logits.argmax())
        comp_id = int(comp_ids[cj])
        correct = float(lg[c])
        p = float(softmax[i, c])
        rank_fg = 1 + int((lg[valid] > lg[c]).sum())
        rank_all = 1 + int((lg > lg[c]).sum())
        if p <= model.score_thresh:
            tier = "below_threshold"
        elif rank_fg > 1:
            tier = "outranked"
        else:
            tier = "strong"
        weak = tier != "strong"
        usable = float(best_iou[e]) >= USABLE_IOU

        # final outcome
        d = det_of_gt.get(g)
        hit = d is not None
        match = None
        if hit:
            pos = int(pp["keep"][d])
            m_anchor = int(pp["anchor"][pos])
            match = {
                "det_index": d, "score": float(final["scores"][d]), "label": int(final["labels"][d]),
                "iou": float(det_gt_iou[d, g]), "anchor_index": m_anchor,
                "level": int(layout["level"][m_anchor]), "anchor_type": TYPE_NAMES[int(layout["type"][m_anchor])],
                "same_anchor_as_selected": m_anchor == i,
            }
        lost_assignment = False
        if not hit and det_gt_iou is not None:
            for dd in range(len(final["boxes"])):
                if int(final["labels"][dd]) == c and float(det_gt_iou[dd, g]) >= MATCH_IOU:
                    lost_assignment = True

        # trace the selected anchor's correct-class candidate
        trace = {"stage": None}
        if p <= model.score_thresh:
            trace["stage"] = "below_score_threshold"
        elif (i, c) not in cand_pos:
            trace["stage"] = "dropped_by_per_class_topk"
            trace["class_candidates_above_threshold"] = pp["above_thresh"][c]
        else:
            j = cand_pos[(i, c)]
            if j not in keep_rank:
                trace["stage"] = "nms_suppressed"
                kc = pp["keep_all"][pp["labels"][pp["keep_all"]] == c]
                if len(kc):
                    ov = box_iou(pp["boxes"][j:j + 1], pp["boxes"][kc])[0]
                    ok = (ov > model.nms_thresh) & (pp["scores"][kc] >= pp["scores"][j])
                else:
                    ok = torch.zeros(0, dtype=torch.bool)
                if not ok.any():
                    trace["stage"] = "unresolved_nms_no_suppressor_found"
                else:
                    cands = kc[ok]
                    s = pp["scores"][cands]
                    top = int(cands[int(s.argmax())])
                    r = keep_rank[top]
                    sup = {
                        "anchor_index": int(pp["anchor"][top]), "score": float(pp["scores"][top]),
                        "iou_with_candidate": float(box_iou(pp["boxes"][j:j + 1], pp["boxes"][top:top + 1])),
                        "iou_with_object_320": float(box_iou(gt320[e:e + 1], pp["boxes"][top:top + 1])),
                        "score_tie": bool(int((s == s.max()).sum()) > 1 or float(s.max()) == float(pp["scores"][j])),
                        "in_final_output": r < model.detections_per_img,
                    }
                    if sup["in_final_output"]:
                        og = gt_of_det.get(r)
                        sup["matched_object"] = None if og is None else {
                            "ann_id": match_anns[og]["id"], "area": match_anns[og]["area"],
                            "small": match_anns[og]["area"] <= SMALL_AREA_MAX}
                        trace["detail"] = ("suppressor_matched_other_object" if og is not None
                                           else "suppressor_unmatched")
                    else:
                        trace["detail"] = "suppressor_dropped_by_cap"
                    if sup["score_tie"]:
                        trace["detail"] = "unresolved_score_tie"
                    trace["suppressor"] = sup
            else:
                r = keep_rank[j]
                trace["nms_rank"] = r
                if r >= model.detections_per_img:
                    trace["stage"] = "dropped_by_detection_cap"
                    trace["cap_last_score"] = float(pp["scores"][pp["keep"][-1]])
                else:
                    trace["stage"] = "in_final_output"
                    trace["final_det_index"] = r
                    fb = final["boxes"][r:r + 1]
                    frame_diffs.append(abs(float(box_iou(fb, gt_orig[g:g + 1])) - float(best_iou[e])))
                    og = gt_of_det.get(r)
                    if og == g:
                        trace["detail"] = "matched_this_object"
                    elif og is not None:
                        trace["detail"] = "assigned_to_other_object"
                        trace["assigned_ann_id"] = match_anns[og]["id"]
                    else:
                        trace["detail"] = "unresolved_survived_unmatched"
            trace["candidate_score"] = float(pp["scores"][j]) if (i, c) in cand_pos else None

        if not usable:
            group = "1_no_usable_box"
        elif weak and not hit:
            group = "2_usable_weak_miss"
        elif weak and hit:
            group = "3_usable_weak_rescued"
        elif not hit:
            group = "4_usable_strong_miss"
        else:
            group = "5_usable_strong_hit"
        subgroup = None
        if group == "3_usable_weak_rescued":
            subgroup = "3_same_anchor" if match["same_anchor_as_selected"] else "3_other_anchor"

        db = decoded_c[i].tolist()
        objects.append({
            "image_id": image_id, "split": split, "ann_id": ann["id"], "category_id": c, "category": names[c],
            "area": ann["area"], "bbox_xywh_orig": ann["bbox"], "box_xyxy_320": [round(v, 3) for v in gt320[e].tolist()],
            "group": group, "subgroup": subgroup, "tier": tier, "weak": weak, "usable": usable, "final_hit": hit,
            "lost_one_to_one_assignment": lost_assignment,
            "anchor": {
                "index": i, "level": lv, "cell_yx": [int(layout["y"][i]), int(layout["x"][i])],
                "type": a, "type_name": TYPE_NAMES[a], "cls_weight_row": a * K + c,
                "default_box_xyxy_320": [round(v, 3) for v in anchors[i].tolist()],
                "decoded_box_xyxy_320": [round(v, 3) for v in db],
                "decoded_iou": float(best_iou[e]), "decoded_iou_unclipped": float(ious_raw[e, i]),
                "prior_iou": float(prior_iou[e, i]),
                "second_best_decoded_iou": float(ious[e].topk(2).values[1]),
                "n_tied_best": int((ious[e] >= best_iou[e] - 1e-6).sum()),
                "selected_by_n_objects_in_image": sel_counter[i],
            },
            "logits": {
                "correct": correct, "background": float(lg[0]), "best_competitor": float(comp_logits[cj]),
                "best_competitor_id": comp_id, "best_competitor_name": names[comp_id],
                "margin_vs_competitor": correct - float(comp_logits[cj]), "margin_vs_background": correct - float(lg[0]),
                "rank_among_80_foreground": rank_fg, "rank_among_91_columns": rank_all,
                "p_correct": p, "p_background": float(softmax[i, 0]), "p_competitor": float(softmax[i, comp_id]),
            },
            "final_match": match,
            "trace": trace,
        })
    checks["iou_320_vs_orig_frame_max_abs"] = max(frame_diffs) if frame_diffs else 0.0
    return image_rec, objects


# ----------------------------------------------------------------------------------------------- reporting
def med(v):
    return float(np.median(v)) if len(v) else None


def cell_key(o):
    return (o["category"], o["anchor"]["level"], o["anchor"]["type_name"])


def stats(rows):
    imgs = Counter(o["image_id"] for o in rows)
    return {
        "objects": len(rows), "images": len(imgs),
        "max_objects_one_image": max(imgs.values()) if imgs else 0,
        "top_image_share": (max(imgs.values()) / len(rows)) if rows else None,
        "below_threshold": sum(o["tier"] == "below_threshold" for o in rows),
        "outranked": sum(o["tier"] == "outranked" for o in rows),
        "median_decoded_iou": med([o["anchor"]["decoded_iou"] for o in rows]),
        "median_p_correct": med([o["logits"]["p_correct"] for o in rows]),
        "median_correct_logit": med([o["logits"]["correct"] for o in rows]),
    }


def summarize(objects, images, model):
    groups = ["1_no_usable_box", "2_usable_weak_miss", "3_usable_weak_rescued", "4_usable_strong_miss",
              "5_usable_strong_hit"]
    out = {"group_counts": {}, "group_tiers": {}}
    for sp in ("fit", "check"):
        rows = [o for o in objects if o["split"] == sp]
        out["group_counts"][sp] = {g: sum(o["group"] == g for o in rows) for g in groups}
        out["group_counts"][sp]["total_small_eligible"] = len(rows)
        out["group_counts"][sp]["images_with_small"] = len({o["image_id"] for o in rows})
        out["group_counts"][sp]["3_other_anchor"] = sum(o["subgroup"] == "3_other_anchor" for o in rows)
        out["group_counts"][sp]["3_same_anchor"] = sum(o["subgroup"] == "3_same_anchor" for o in rows)
        out["group_counts"][sp]["1_no_usable_box_final_miss"] = sum(
            o["group"] == "1_no_usable_box" and not o["final_hit"] for o in rows)
        out["group_counts"][sp]["misses_lost_one_to_one_assignment"] = sum(
            o["lost_one_to_one_assignment"] for o in rows)
        out["group_tiers"][sp] = {g: dict(Counter(o["tier"] for o in rows if o["group"] == g)) for g in groups}

    g2 = [o for o in objects if o["group"] == "2_usable_weak_miss"]
    cells = defaultdict(lambda: {"fit": [], "check": []})
    for o in g2:
        cells[cell_key(o)][o["split"]].append(o)
    table = []
    for key, sp in cells.items():
        f, c = stats(sp["fit"]), stats(sp["check"])
        flags = []
        if f["objects"] < SPARSE_MIN_OBJECTS or f["images"] < SPARSE_MIN_IMAGES:
            flags.append("sparse_on_fit")
        if f["objects"] and f["top_image_share"] > CONCENTRATED_TOP_IMAGE_SHARE:
            flags.append("concentrated_on_fit")
        if c["objects"] < SPARSE_MIN_OBJECTS or c["images"] < SPARSE_MIN_IMAGES:
            flags.append("sparse_on_check")
        table.append({"category": key[0], "level": key[1], "anchor_type": key[2], "fit": f, "check": c,
                      "flags": flags})
    table.sort(key=lambda r: (-r["fit"]["objects"], -r["fit"]["images"], r["category"], r["level"], r["anchor_type"]))
    for rank, r in enumerate(table, 1):
        r["fit_rank"] = rank if r["fit"]["objects"] else None
    out["group2_table"] = table

    def marginal(keyf):
        d = defaultdict(lambda: {"fit": [], "check": []})
        for o in g2:
            d[keyf(o)][o["split"]].append(o)
        rows = [{"key": list(k) if isinstance(k, tuple) else k, "fit": stats(v["fit"]), "check": stats(v["check"])}
                for k, v in d.items()]
        rows.sort(key=lambda r: (-r["fit"]["objects"], -r["fit"]["images"]))
        return rows

    out["group2_by_class"] = marginal(lambda o: o["category"])
    out["group2_by_level_type"] = marginal(lambda o: (o["anchor"]["level"], o["anchor"]["type_name"]))

    fit_ranked = [r for r in table if r["fit"]["objects"]]
    check_total = sum(o["split"] == "check" for o in g2)
    out["check_support_of_fit_top"] = {
        f"top{k}": {
            "cells": [[r["category"], r["level"], r["anchor_type"]] for r in fit_ranked[:k]],
            "check_objects": sum(r["check"]["objects"] for r in fit_ranked[:k]),
            "check_group2_total": check_total,
        } for k in (1, 3, 5)
    }

    def trace_counts(rows):
        return dict(Counter(f'{o["trace"]["stage"]}' + (f'/{o["trace"]["detail"]}' if o["trace"].get("detail") else "")
                            for o in rows))

    out["trace"] = {
        sp: {
            "4_usable_strong_miss": trace_counts([o for o in objects if o["split"] == sp
                                                  and o["group"] == "4_usable_strong_miss"]),
            "2_outranked_miss": trace_counts([o for o in objects if o["split"] == sp
                                              and o["group"] == "2_usable_weak_miss" and o["tier"] == "outranked"]),
        } for sp in ("fit", "check")
    }
    out["images"] = {
        sp: {
            "n": sum(r["split"] == sp for r in images),
            "detection_cap_binding": sum(r["split"] == sp and r["detection_cap_binding"] for r in images),
            "excluded_small_crowd": sum(r["excluded"]["small_crowd"] for r in images if r["split"] == sp),
            "excluded_small_degenerate": sum(r["excluded"]["small_degenerate"] for r in images if r["split"] == sp),
        } for sp in ("fit", "check")
    }
    out["shared_selected_anchor_objects"] = sum(o["anchor"]["selected_by_n_objects_in_image"] > 1 for o in objects)
    return out


def example_records(objects, table, n=6):
    picks = []
    g2 = [o for o in objects if o["group"] == "2_usable_weak_miss"]
    top = [(r["category"], r["level"], r["anchor_type"]) for r in table if r["fit"]["objects"]][:2]
    for key in top:
        picks += [o for o in g2 if cell_key(o) == key and o["split"] == "fit"][:2]
    picks += [o for o in g2 if o["tier"] == "outranked" and o not in picks][:1]
    picks += [o for o in g2 if o not in picks][: max(0, n - len(picks))]
    picks += [o for o in objects if o["group"] == "4_usable_strong_miss"][:2]
    picks += [o for o in objects if o["subgroup"] == "3_other_anchor"][:1]
    picks += [o for o in objects if o["subgroup"] == "3_same_anchor"][:1]
    return picks


def fmt(v, nd=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}g}" if abs(v) < 1e-2 else f"{v:.{nd}f}"
    return str(v)


def write_markdown(path, meta, summary, objects, checks_ok, check_report):
    L = [f"# ROME feasibility census ({meta['tag']})", ""]
    L.append(f"Split: {meta['split_desc']}. Fit {meta['n_images']['fit']} images, check {meta['n_images']['check']} "
             f"images processed. Held-out and reserve slices not loaded.")
    L.append(f"Model: {meta['weights']}, score_thresh {meta['postprocess']['score_thresh']}, per-class top-k "
             f"{meta['postprocess']['topk_candidates']}, NMS {meta['postprocess']['nms_thresh']}, "
             f"{meta['postprocess']['detections_per_img']} detections/image.")
    L.append(f"Small: area <= {SMALL_AREA_MAX}, non-crowd. Usable box: selected decoded IoU >= {USABLE_IOU}. "
             f"Final hit: one-to-one greedy match at IoU >= {MATCH_IOU}.")
    L.append("Weak = below_threshold (p_correct <= score_thresh) or outranked (p_correct > score_thresh but a "
             "competing foreground class has a higher logit).")
    L.append("")
    L.append(f"## Checks: {'PASSED' if checks_ok else 'FAILED'}")
    L.append("")
    for k, v in check_report.items():
        L.append(f"- {k}: {v}")
    L.append("")
    L.append("## Groups of small objects")
    L.append("")
    gc = summary["group_counts"]
    keys = list(gc["fit"].keys())
    L.append("| Group | fit | check |")
    L.append("|---|---:|---:|")
    for k in keys:
        L.append(f"| {k} | {gc['fit'][k]} | {gc['check'][k]} |")
    L.append("")
    L.append("Tier breakdown per group (fit / check): ")
    for g in summary["group_tiers"]["fit"]:
        L.append(f"- {g}: fit {summary['group_tiers']['fit'][g]}, check {summary['group_tiers']['check'][g]}")
    L.append("")
    im = summary["images"]
    L.append(f"Images where the 300-detection cap was binding: fit {im['fit']['detection_cap_binding']}/"
             f"{im['fit']['n']}, check {im['check']['detection_cap_binding']}/{im['check']['n']}. "
             f"Excluded small crowd annotations: fit {im['fit']['excluded_small_crowd']}, check "
             f"{im['check']['excluded_small_crowd']}. Small objects sharing a selected anchor with another small "
             f"object: {summary['shared_selected_anchor_objects']}.")
    L.append("")
    L.append("## Group 2 by class x level x anchor type (ranked on fit only)")
    L.append("")
    L.append("Columns per split: objects / images / max per image / below-thr / outranked / median IoU / median "
             "p_correct. Flags use pre-declared descriptive thresholds "
             f"(sparse: < {SPARSE_MIN_OBJECTS} objects or < {SPARSE_MIN_IMAGES} images; concentrated: one image "
             f"> {CONCENTRATED_TOP_IMAGE_SHARE:.0%} of fit objects).")
    L.append("")
    L.append("| rank | class | level | type | fit obj | fit img | fit max/img | fit <thr | fit outr | fit med IoU "
             "| fit med p | check obj | check img | check max/img | check med IoU | check med p | flags |")
    L.append("|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in summary["group2_table"][:30]:
        f, c = r["fit"], r["check"]
        L.append(f"| {fmt(r['fit_rank'])} | {r['category']} | {r['level']} | {r['anchor_type']} | {f['objects']} | "
                 f"{f['images']} | {f['max_objects_one_image']} | {f['below_threshold']} | {f['outranked']} | "
                 f"{fmt(f['median_decoded_iou'])} | {fmt(f['median_p_correct'])} | {c['objects']} | {c['images']} | "
                 f"{c['max_objects_one_image']} | {fmt(c['median_decoded_iou'])} | {fmt(c['median_p_correct'])} | "
                 f"{', '.join(r['flags'])} |")
    if len(summary["group2_table"]) > 30:
        L.append(f"\n{len(summary['group2_table']) - 30} more cells in the JSON.")
    L.append("")
    for title, key in (("Group 2 by class (marginal)", "group2_by_class"),
                       ("Group 2 by level x anchor type (marginal)", "group2_by_level_type")):
        L.append(f"### {title}")
        L.append("")
        L.append("| key | fit obj | fit img | fit max/img | check obj | check img |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for r in summary[key][:15]:
            L.append(f"| {r['key']} | {r['fit']['objects']} | {r['fit']['images']} | "
                     f"{r['fit']['max_objects_one_image']} | {r['check']['objects']} | {r['check']['images']} |")
        L.append("")
    L.append("### Check support for fit-ranked cells")
    L.append("")
    for k, v in summary["check_support_of_fit_top"].items():
        L.append(f"- {k} {v['cells']}: {v['check_objects']} of {v['check_group2_total']} check group-2 objects")
    L.append("")
    L.append("## Postprocess trace of the selected anchor's correct-class candidate")
    L.append("")
    for sp in ("fit", "check"):
        for g, d in summary["trace"][sp].items():
            L.append(f"- {sp} {g}: {d}")
    L.append("")
    L.append("## Example records")
    L.append("")
    for o in example_records(objects, summary["group2_table"]):
        an, lg, tr = o["anchor"], o["logits"], o["trace"]
        L.append(f"- **{o['group']}** {o['split']} image {o['image_id']} ann {o['ann_id']} {o['category']} "
                 f"area {o['area']:.0f}; anchor {an['index']} level {an['level']} cell {an['cell_yx']} "
                 f"{an['type_name']} (row {an['cls_weight_row']}); decoded IoU {an['decoded_iou']:.3f} (prior "
                 f"{an['prior_iou']:.3f}); logits correct {lg['correct']:.2f}, bg {lg['background']:.2f}, "
                 f"competitor {lg['best_competitor_name']} {lg['best_competitor']:.2f}; rank {lg['rank_among_80_foreground']}"
                 f"/80; p {lg['p_correct']:.2e}; tier {o['tier']}; trace {tr['stage']}"
                 f"{'/' + tr['detail'] if tr.get('detail') else ''}"
                 + (f"; matched det anchor {o['final_match']['anchor_index']} L{o['final_match']['level']} "
                    f"{o['final_match']['anchor_type']} score {o['final_match']['score']:.3f} IoU "
                    f"{o['final_match']['iou']:.3f}" if o["final_match"] else ""))
    L.append("")
    path.write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--smoke", action="store_true", help="3 images: first 2 fit + first 1 check with a small object")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    out_json = AUDIT / f"rome_feasibility_{args.tag}.json"
    out_md = AUDIT / f"rome_feasibility_{args.tag}_summary.md"
    if (out_json.exists() or out_md.exists()) and not args.overwrite:
        raise SystemExit(f"{out_json.name} or its summary exists; choose a new --tag to preserve earlier results.")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    preprocess = weights.transforms()
    names = weights.meta["categories"]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    valid_ids = sorted(coco.cats)
    assert len(valid_ids) == 80 and all(names[c] == coco.cats[c]["name"] for c in valid_ids)

    tune, tune_checks = tuning_ids(coco)
    fit, check, split_status = fit_check_split(tune, tune_checks["sha256"])

    def has_small(iid):
        return any(not a["iscrowd"] and a["area"] <= SMALL_AREA_MAX and a["bbox"][2] > 0 and a["bbox"][3] > 0
                   for a in coco.imgToAnns[iid])

    if args.smoke:
        todo = [(i, "fit") for i in fit if has_small(i)][:2] + [(i, "check") for i in check if has_small(i)][:1]
    else:
        todo = [(i, "fit") for i in fit] + [(i, "check") for i in check]
    allowed = set(tune)
    assert all(i in allowed for i, _ in todo)

    unit = matching_unit_test()
    images, objects, layout_cache = [], [], {}
    t0 = time.time()
    with torch.inference_mode():
        for n, (iid, sp) in enumerate(todo, 1):
            rec, objs = process_image(model, preprocess, coco, iid, sp, layout_cache, names, valid_ids)
            images.append(rec)
            objects.extend(objs)
            if n % 25 == 0 or n == len(todo) or args.smoke:
                print(f"[{n}/{len(todo)}] image {iid} ({sp}) small={rec['n_small_eligible']} "
                      f"final={rec['n_final_detections']} cap_binding={rec['detection_cap_binding']} "
                      f"{time.time() - t0:.0f}s", flush=True)

    # aggregate checks
    def worst(key):
        vals = [r["checks"][key] for r in images if key in r["checks"]]
        return max(vals) if vals else 0.0

    check_report = {
        "tuning_split": {k: v for k, v in tune_checks.items()},
        "fit_check_split_file": f"{SPLIT_FILE.relative_to(REPO)} ({split_status})",
        "matching_unit_test": unit,
        "anchor_geometry_max_abs_px": worst("anchor_geometry_max_abs_px"),
        "readout_cls_max_abs (row a*K+k vs head cls_logits)": worst("readout_cls_max_abs"),
        "readout_reg_max_abs (row a*4+j vs head bbox_regression)": worst("readout_reg_max_abs"),
        "decoded_clipped_in_frame_all": all(r["checks"]["decoded_clipped_in_frame"] for r in images),
        "postprocess_same_count_all": all(r["checks"]["postprocess_same_count"] for r in images),
        "postprocess_labels_equal_all": all(r["checks"].get("postprocess_labels_equal", False) for r in images),
        "postprocess_box_max_abs_px": worst("postprocess_box_max_abs_px"),
        "postprocess_score_max_abs": worst("postprocess_score_max_abs"),
        "final_score_vs_anchor_softmax_max_abs": worst("final_score_vs_anchor_softmax_max_abs"),
        "one_to_one_all": all(r["checks"]["one_to_one"] for r in images),
        "iou_320_vs_orig_frame_max_abs": worst("iou_320_vs_orig_frame_max_abs"),
        "objects_with_tied_best_anchor": sum(o["anchor"]["n_tied_best"] > 1 for o in objects),
    }
    checks_ok = (
        all(unit.values())
        and check_report["anchor_geometry_max_abs_px"] <= TOL_ANCHOR_PX
        and check_report["readout_cls_max_abs (row a*K+k vs head cls_logits)"] <= TOL_READOUT
        and check_report["readout_reg_max_abs (row a*4+j vs head bbox_regression)"] <= TOL_READOUT
        and check_report["decoded_clipped_in_frame_all"]
        and check_report["postprocess_same_count_all"]
        and check_report["postprocess_labels_equal_all"]
        and check_report["postprocess_box_max_abs_px"] <= TOL_BOX_PX
        and check_report["postprocess_score_max_abs"] <= TOL_SCORE
        and check_report["final_score_vs_anchor_softmax_max_abs"] <= TOL_SCORE
        and check_report["one_to_one_all"]
        and check_report["iou_320_vs_orig_frame_max_abs"] <= TOL_IOU_FRAME
    )
    check_report["tolerances"] = {"readout": TOL_READOUT, "anchor_px": TOL_ANCHOR_PX, "box_px": TOL_BOX_PX,
                                  "score": TOL_SCORE, "iou_frame": TOL_IOU_FRAME}

    summary = summarize(objects, images, model)
    meta = {
        "tag": args.tag, "smoke": args.smoke, "script": "research/rome_feasibility.py",
        "weights": str(weights), "torch": torch.__version__, "torchvision": torchvision.__version__,
        "split_desc": "COCO val2017 tuning ids[0:500], fit/check by image "
                      f"(random.Random({SPLIT_SEED}), saved in {SPLIT_FILE.relative_to(REPO)})",
        "n_images": {"fit": sum(s == "fit" for _, s in todo), "check": sum(s == "check" for _, s in todo)},
        "image_ids_processed": {"fit": [i for i, s in todo if s == "fit"], "check": [i for i, s in todo if s == "check"]},
        "postprocess": {"score_thresh": model.score_thresh, "topk_candidates": model.topk_candidates,
                        "nms_thresh": model.nms_thresh, "detections_per_img": model.detections_per_img},
        "definitions": {
            "small": f"COCO annotation area <= {SMALL_AREA_MAX}, iscrowd == 0, bbox w and h > 0",
            "selected_anchor": "argmax IoU(clipped decoded pre-NMS box, GT) over all anchors in the 320x320 frame; "
                               "first index on ties; class scores unused",
            "usable_box": f"selected decoded IoU >= {USABLE_IOU}",
            "weak": "below_threshold: p_correct <= score_thresh; outranked: p_correct > score_thresh and a valid "
                    "competing foreground class has a higher logit",
            "final_hit": f"greedy one-to-one COCO-order matching of final detections to non-crowd GT of the same "
                         f"class (all sizes), IoU >= {MATCH_IOU}",
            "flat_index": "i = offset_l + (y*W_l + x)*A + a; class logit = row a*91 + k of the level's final 1x1 conv",
            "anchor_types": TYPE_NAMES,
        },
        "levels": layout_cache["layout"]["levels"] if layout_cache else [],
        "fit_ids": fit, "check_ids": check,
    }
    AUDIT.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"meta": meta, "checks_passed": checks_ok, "checks": check_report,
                                    "summary": summary, "images": images, "objects": objects}, indent=1) + "\n")
    write_markdown(out_md, meta, summary, objects, checks_ok, check_report)
    print(json.dumps(check_report, indent=1, default=str))
    print(json.dumps(summary["group_counts"], indent=1))
    print(f"wrote {out_json.relative_to(REPO)} and {out_md.relative_to(REPO)}; checks {'PASSED' if checks_ok else 'FAILED'}")
    if args.smoke:
        for o in objects:
            an, lg = o["anchor"], o["logits"]
            print(f"  {o['image_id']} ann {o['ann_id']} {o['category']:<14} {o['group']:<22} L{an['level']} "
                  f"{an['type_name']:<14} IoU {an['decoded_iou']:.3f} p {lg['p_correct']:.2e} rank "
                  f"{lg['rank_among_80_foreground']} tier {o['tier']} trace {o['trace']['stage']} hit {o['final_hit']}")
    if not checks_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
