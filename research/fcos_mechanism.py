"""FCOS mechanism tests: why does the 1.20x inference resize recover low-confidence people that a lower original-size
threshold does not?

Frozen pretrained Torchvision FCOS (COCO_V1) runs each image at the original resize (800/1333) and at 1.20x. For every
person in the original low-confidence cohort (original-image match with score in [0.30, 0.50) and IoU >= 0.50) and every
baseline miss (separate diagnostic group), the runner records the relevant candidates at both sizes, aligns candidates
across sizes in original-image coordinates, and replays postprocessing after swapping a candidate's person logit,
centerness logit or decoded box between the two runs.

Replay engine
  `replay()` re-executes torchvision.models.detection.FCOS.postprocess_detections op for op on the raw head outputs
  (score = sqrt(sigmoid(class logit) * sigmoid(centerness logit)); strict score floor; per-level top-k over the flattened
  location x class scores; box decode and clip; class-wise batched NMS; first 100 kept; resize to original coordinates).
  Without overrides its output must equal the native postprocess bit for bit (torch.equal on boxes, scores, labels,
  ordering) and model() within 1e-5. Each candidate's fate is read from the replay: below_floor, topk_removed,
  nms_suppressed (with the suppressor when it is identifiable), cap_removed or final.

Swap scope (faithful to FCOS's output layout)
  cls       the person logit at one location: changes only that (location, person) candidate
  ctr       the centerness logit at one location: shared by all 91 class slots there, so every class's score moves
  box       the decoded box at one location (pre-clip, moved through original-image coordinates): shared by all classes
  full      all 91 class logits + centerness + box (the whole location)
  Other-class candidates compete with persons in per-level top-k and in the 100-detection cap, so each swap records how
  many above-floor non-person candidates at that location it touched.

Stages
  smoke     synthetic tests + a tiny CPU trace and score on tuning images (distinct smoke tag)
  trace     per-image trace, correspondence and swaps (resumable by image; tuning IDs only)
  score     records-only scoring, report and per-image/per-object CSVs
  lock      freeze hypotheses, correspondence rule, interventions, denominators and metrics from a complete tuning score
  evaluate  retrospective follow-up on the 300 previously scored FCOS evaluation images (refuses without a valid lock)

Reserved COCO slices are respected: trace accepts only the tuning slice [0:500]; evaluate opens only the IDs registered
in research/audit/fcos_aug/registration__v1.json. [4000:5000] is never read.
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.fcos import FCOS
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import box_iou, boxes as box_ops

import fcos_aug_pilot as pilot
import fcos_threshold_match as tmatch
import input72_newimage_test as audit_tools
from phase_engine.store import digest_of_shards

SCRIPT = Path(__file__).resolve()
REPO = pilot.REPO
OUT = REPO / "research/audit/fcos_mechanism"
PERSON = pilot.PERSON
SIZES = {"orig": 1.0, "resize": 1.2}
ARM = {"orig": "baseline", "resize": "scale:1.2"}          # names in pilot-format records
BAND = (0.30, 0.50)
OP = 0.50                                                  # operating threshold for both sizes
FLOOR = 0.05
SELECT = REPO / "research/audit/fcos_threshold_match/select__v1.json"
TUNING_REGISTRY = pilot.OUT / "discovery__v1/manifest.json"   # the registered 277 tuning IDs
SAVED_TUNING = pilot.OUT / "discovery__resize_grid_v1"        # same postprocess, same pilot hash as the threshold study
SAVED_EVAL = pilot.OUT / "evaluation__v1"
REGISTRATION = pilot.OUT / "registration__v1.json"
REUSED = [Path(pilot.__file__).resolve(), Path(tmatch.__file__).resolve()]

CORRESPONDENCE = {
    "primary": {"rule": "center", "margin": 0.10, "box_tie": 0.01, "min_pair_box_iou": 0.30,
                "max_center_distance": 0.75,
                "text": "Anchor on the resized winner: the 1.20x detection matched to the person; if none, the "
                        "highest-score 1.20x person candidate with IoU >= 0.5 to the person; if none, the original "
                        "anchor with the roles reversed. Counterpart: among the 2x2 cells at the SAME pyramid level "
                        "around the anchor's center mapped to original-image coordinates (distance in counterpart-grid "
                        "cells), the nearest. Cells within 0.10 cell of the nearest are center-tied (a 1.20x resize "
                        "puts every third row or column exactly between two original cells). A tie goes to the "
                        "original winner if it is among the tied cells, otherwise to the highest decoded-box IoU with "
                        "the anchor's box. ambiguous: tie unresolved (box IoUs within 0.01); no_comparable_location: "
                        "chosen center farther than 0.75 cell; no_comparable_box: chosen counterpart's box IoU with "
                        "the anchor's box < 0.30 (the location predicts a different box: a newly viable candidate). "
                        "Annotations enter through the anchor and the center-tie preference only."},
    "sensitivity": {"rule": "box", "neighborhood": 1, "min_pair_box_iou": 0.50, "tie": 0.01,
                    "text": "Same anchor. Counterpart: among the 3x3 same-level cells around the rounded center "
                            "position, the one whose decoded box (original coordinates) has the highest IoU with the "
                            "anchor's box; ties by distance, row, column. No annotation input. no_comparable_box if "
                            "that IoU < 0.50; ambiguous if another cell is within 0.01 IoU."}}
REGION_IOU = 0.5          # region swaps: recipient person candidates above floor with box IoU >= this vs aligned box
INTERVENTIONS = [("noop", ()), ("cls", ("cls",)), ("ctr", ("ctr",)), ("box", ("box",)), ("cls+ctr", ("cls", "ctr")),
                 ("cls+box", ("cls", "box")), ("ctr+box", ("ctr", "box")), ("cls+ctr+box", ("cls", "ctr", "box")),
                 ("full", ("all_cls", "ctr", "box"))]
REGION = [("region_cls", ("cls",)), ("region_ctr", ("ctr",)), ("region_box", ("box",)),
          ("region_cls+ctr", ("cls", "ctr")), ("region_full", ("all_cls", "ctr", "box"))]
SINGLES = ["cls", "ctr", "box"]
COMBOS = ["cls+ctr", "cls+box", "ctr+box", "cls+ctr+box"]
ORACLES = ["oracle_remove_suppressor", "oracle_full_remove_suppressor"]
ALL_IV = [n for n, _ in INTERVENTIONS] + [n for n, _ in REGION] + ORACLES
NMS_IOU_TOL = 1e-3        # an IoU this close to the NMS threshold makes suppressor identity unreliable
ROUNDTRIP_TOL = 1e-3      # px
CHECK_TOL = 1e-5          # explicit forward vs model()
TOP_IOU_CANDIDATES = 5
EXPLANATIONS = ["classification", "centerness", "geometry_or_new_candidate", "survival_change", "joint_or_unresolved"]
DECISION_RULE = (
    "Applied to each resize-recovered person (1.20x match to the same annotation at score >= 0.50) under the primary "
    "correspondence. A factor set X is sufficient if its forward swap (resized values into the original run) rescues "
    "the person (matched at >= 0.50) at the aligned candidate or across its region; necessary if its reverse swap "
    "(original values back into the 1.20x run) undoes the recovery at the aligned candidate or across its region; "
    "decisive if both. (1) Correspondence ambiguous, no_comparable_location or without an anchor -> "
    "joint_or_unresolved (unresolved correspondence). (2) no_comparable_box -> geometry_or_new_candidate (newly viable "
    "candidate). (2b) Defensible, but the original run had no person candidate with IoU >= 0.5 to the person -> "
    "geometry_or_new_candidate (no original localized candidate), annotated with decisive factors. (3) Defensible, but the resized winner's counterpart is a different location (same_level_shift) or "
    "level (cross_level) from the original winner -> survival_change, annotated with the decisive single factors at the "
    "new winner. (4) Same location: exactly one decisive single factor -> classification (cls), centerness (ctr) or "
    "geometry_or_new_candidate (box); several -> joint_or_unresolved (redundant singles); none, but a pair or triple "
    "is decisive -> joint_or_unresolved (combination); only the full location -> joint_or_unresolved (other-class "
    "logits); the full location is not sufficient -> survival_change (original competitors block); not necessary -> "
    "joint_or_unresolved (redundant resized candidates); otherwise joint_or_unresolved (asymmetric). Region swaps change "
    "every above-floor person candidate whose box overlaps the aligned box at IoU >= 0.5, each from its own "
    "counterpart. Interventions are tallied on defensible pairs; other statuses keep their own denominators.")


# ------------------------------------------------------------------------------------------------ run container
class Run:
    """Raw FCOS head outputs for one image at one resize, split per level, plus the postprocess settings."""

    def __init__(self, name, cls, ctr, reg, anc, shapes, padded_hw, input_hw, orig_hw, box_coder, floor, topk,
                 nms_thresh, cap):
        self.name, self.cls, self.ctr, self.reg, self.anc = name, cls, ctr, reg, anc
        self.shapes, self.padded_hw, self.input_hw, self.orig_hw = shapes, padded_hw, input_hw, orig_hw
        self.box_coder, self.floor, self.topk, self.nms_thresh, self.cap = box_coder, floor, topk, nms_thresh, cap
        self.L, self.K = len(cls), cls[0].shape[-1]
        self.stride = [(padded_hw[0] // h, padded_hw[1] // w) for h, w in shapes]   # as AnchorGenerator computes it
        self.decoded = [box_coder.decode(r, a) for r, a in zip(reg, anc)]          # pre-clip, input coordinates
        self.offsets = np.cumsum([0] + [h * w for h, w in shapes])
        self._base = {}
        self.native = self.model_ref = None

    def ratio(self):
        """original / input, per axis (float64)."""
        return self.orig_hw[0] / self.input_hw[0], self.orig_hw[1] / self.input_hw[1]

    def cell(self, l, loc):
        return divmod(int(loc), self.shapes[l][1])

    def center_orig(self, l, loc):
        gy, gx = self.cell(l, loc)
        ry, rx = self.ratio()
        return gx * self.stride[l][1] * rx, gy * self.stride[l][0] * ry

    def spacing_orig(self, l):
        ry, rx = self.ratio()
        return self.stride[l][1] * rx, self.stride[l][0] * ry

    def to_orig(self, boxes):
        return resize_boxes(boxes, self.input_hw, self.orig_hw)

    def from_orig(self, boxes):
        return resize_boxes(boxes, self.orig_hw, self.input_hw)

    def all_person(self):
        """Every location's person score and clipped box in original coordinates (diagnostic, all levels)."""
        boxes = torch.cat([box_ops.clip_boxes_to_image(d, self.input_hw) for d in self.decoded])
        scores = torch.cat([torch.sqrt(torch.sigmoid(c) * torch.sigmoid(t)).flatten().view(-1, self.K)[:, PERSON]
                            for c, t in zip(self.cls, self.ctr)])
        level = torch.cat([torch.full((h * w,), l, dtype=torch.long, device=boxes.device)
                           for l, (h, w) in enumerate(self.shapes)])
        return self.to_orig(boxes), scores, level

    def global_to_key(self, g):
        l = int(np.searchsorted(self.offsets, g, side="right") - 1)
        return l, int(g - self.offsets[l])

    def base_level(self, l):
        """Cached unmodified per-level computation (identical ops to the native postprocess)."""
        if l not in self._base:
            self._base[l] = level_pass(self, l, self.cls[l], self.ctr[l], {})
        return self._base[l]


def level_pass(run, l, cls, ctr, box_ov):
    K = cls.shape[-1]
    scores_full = torch.sqrt(torch.sigmoid(cls) * torch.sigmoid(ctr)).flatten()
    keep = scores_full > run.floor
    scores = scores_full[keep]
    idx = torch.where(keep)[0]
    num_topk = det_utils._topk_min(idx, run.topk, 0)
    scores, order = scores.topk(num_topk)
    idx = idx[order]
    aidx = torch.div(idx, K, rounding_mode="floor")
    labels = idx % K
    boxes = run.box_coder.decode(run.reg[l][aidx], run.anc[l][aidx])
    for loc, b in box_ov.items():
        rows = aidx == loc
        if rows.any():
            boxes[rows] = b.to(boxes)
    boxes = box_ops.clip_boxes_to_image(boxes, run.input_hw)
    n_above = int(keep.sum())
    return {"scores_full": scores_full, "scores": scores, "idx": idx, "labels": labels, "boxes": boxes,
            "n_above": n_above, "kept_scores_all": scores_full[keep]}


class Trace:
    """Result of one replay with per-candidate stage lookup."""

    def __init__(self, run, cls_eff, ctr_eff, box_ov, levels):
        self.run, self.cls_eff, self.ctr_eff, self.box_ov, self.levels = run, cls_eff, ctr_eff, box_ov, levels
        dev = levels[0]["scores"].device
        self.S = torch.cat([v["scores"] for v in levels])
        self.B = torch.cat([v["boxes"] for v in levels])
        self.Lab = torch.cat([v["labels"] for v in levels])
        self.Lev = torch.cat([torch.full((len(v["scores"]),), l, dtype=torch.long, device=dev) for l, v in enumerate(levels)])
        self.Idx = torch.cat([v["idx"] for v in levels])
        self.keep = box_ops.batched_nms(self.B, self.S, self.Lab, run.nms_thresh)
        self.final = self.keep[: run.cap]
        self.out_boxes = run.to_orig(self.B[self.final])
        self.out_scores = self.S[self.final]
        self.out_labels = self.Lab[self.final]
        self.nms_rank = torch.full((len(self.S),), -1, dtype=torch.long, device=dev)
        self.nms_rank[self.keep] = torch.arange(len(self.keep), device=dev)
        self.level_start = np.cumsum([0] + [len(v["scores"]) for v in levels])

    def outputs(self):
        return {"boxes": self.out_boxes, "scores": self.out_scores, "labels": self.out_labels}

    def position(self, l, flat):
        v = self.levels[l]["idx"]
        hit = torch.nonzero(v == flat)
        return int(self.level_start[l] + hit[0, 0]) if len(hit) else None

    def score(self, l, loc, c=PERSON):
        return float(self.levels[l]["scores_full"][loc * self.run.K + c])

    def box_input(self, l, loc):
        b = self.box_ov.get((l, loc), self.run.decoded[l][loc])
        return box_ops.clip_boxes_to_image(b.view(1, 4).to(self.run.decoded[l]), self.run.input_hw)

    def box_orig(self, l, loc):
        return self.run.to_orig(self.box_input(l, loc))[0]

    def level_stats(self):
        out = []
        for l, v in enumerate(self.levels):
            n_top = len(v["scores"])
            binding = v["n_above"] > n_top
            boundary = float(v["scores"][-1]) if binding and n_top else None
            ties = int((v["kept_scores_all"] == v["scores"][-1]).sum()) if binding and n_top else 0
            out.append({"shape": list(self.run.shapes[l]), "stride": list(self.run.stride[l]),
                        "n_above_floor": v["n_above"], "n_topk": n_top, "topk_binding": binding,
                        "topk_boundary_score": boundary,
                        "topk_boundary_tied_candidates": ties})
        cap = self.run.cap
        n = len(self.keep)
        return {"levels": out, "n_after_topk": len(self.S), "n_after_nms": n, "n_final": len(self.final),
                "cap_hit": n >= cap, "cap_boundary_score": float(self.S[self.keep[cap - 1]]) if n >= cap else None,
                "first_capped_score": float(self.S[self.keep[cap]]) if n > cap else None,
                "cap_boundary_tie": bool(n > cap and self.S[self.keep[cap - 1]] == self.S[self.keep[cap]])}

    def suppressor(self, pos):
        c = self.Lab[pos]
        kept = self.keep[self.Lab[self.keep] == c]
        kept = kept[kept != pos]
        if not len(kept):
            return {"found": False}
        iou = box_iou(self.B[kept].double(), self.B[pos:pos + 1].double())[:, 0]
        ahead = self.S[kept] >= self.S[pos]
        cand = torch.nonzero((iou > self.run.nms_thresh) & ahead)[:, 0]
        near = bool(((iou - self.run.nms_thresh).abs() <= NMS_IOU_TOL)[ahead].any())
        if not len(cand):
            return {"found": False, "near_threshold_iou": near}
        k = int(cand[0])
        sup = int(kept[k])
        tie = bool((self.S[kept[cand]] == self.S[sup]).sum() > 1) or bool(self.S[sup] == self.S[pos])
        l, flat = int(self.Lev[sup]), int(self.Idx[sup])
        return {"found": True, "level": l, "loc": flat // self.run.K, "class": flat % self.run.K,
                "score": float(self.S[sup]), "iou": float(iou[k]), "nms_rank": int(self.nms_rank[sup]),
                "reliable": not tie and not near, "score_tie": tie, "near_threshold_iou": near}

    def stage(self, l, loc, c=PERSON):
        flat = loc * self.run.K + c
        v = self.levels[l]
        s = v["scores_full"][flat]
        rec = {"score": float(s)}
        if not bool(s > self.run.floor):
            return {**rec, "stage": "below_floor"}
        rec["level_rank"] = int((v["kept_scores_all"] > s).sum())
        pos = self.position(l, flat)
        if pos is None:
            return {**rec, "stage": "topk_removed"}
        r = int(self.nms_rank[pos])
        if r < 0:
            return {**rec, "stage": "nms_suppressed", "suppressor": self.suppressor(pos)}
        if r >= self.run.cap:
            return {**rec, "stage": "cap_removed", "nms_rank": r}
        return {**rec, "stage": "final", "nms_rank": r}


def replay(run, ov=None, remove=()):
    """ov: {(level, loc): {"cls": person logit, "ctr": centerness logit, "all_cls": [K] logits, "box": [4] pre-clip box
    in this run's input coordinates}}. remove: {(level, loc, class)} candidates whose class logit becomes -inf (oracle)."""
    ov = ov or {}
    levels, cls_eff, ctr_eff, box_ov = [], [], [], {}
    for l in range(run.L):
        touched = {loc: o for (ll, loc), o in ov.items() if ll == l}
        rem = [(loc, c) for (ll, loc, c) in remove if ll == l]
        if not touched and not rem:
            levels.append(run.base_level(l))
            cls_eff.append(run.cls[l])
            ctr_eff.append(run.ctr[l])
            continue
        cls, ctr, bo = run.cls[l].clone(), run.ctr[l].clone(), {}
        for loc, o in touched.items():
            if "all_cls" in o:
                cls[loc] = o["all_cls"].to(cls)
            if "cls" in o:
                cls[loc, PERSON] = o["cls"]
            if "ctr" in o:
                ctr[loc, 0] = o["ctr"]
            if "box" in o:
                bo[loc] = o["box"]
                box_ov[(l, loc)] = o["box"]
        for loc, c in rem:
            cls[loc, c] = float("-inf")
        levels.append(level_pass(run, l, cls, ctr, bo))
        cls_eff.append(cls)
        ctr_eff.append(ctr)
    return Trace(run, cls_eff, ctr_eff, box_ov, levels)


def native_postprocess(run):
    """torchvision's own FCOS.postprocess_detections on this run's raw outputs, then the transform's box resize."""
    stub = SimpleNamespace(score_thresh=run.floor, topk_candidates=run.topk, nms_thresh=run.nms_thresh,
                           detections_per_img=run.cap, box_coder=run.box_coder)
    head = {"cls_logits": [c[None] for c in run.cls], "bbox_regression": [r[None] for r in run.reg],
            "bbox_ctrness": [t[None] for t in run.ctr]}
    d = FCOS.postprocess_detections(stub, head, [list(run.anc)], [run.input_hw])[0]
    d["boxes"] = run.to_orig(d["boxes"])
    return d


def exact_equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in ("boxes", "scores", "labels"))


# ------------------------------------------------------------------------------------------------ model forward
@torch.no_grad()
def forward(model, img, name, scale, with_model_ref=True):
    t = model.transform
    t.min_size, t.max_size = (pilot.BASE_MIN * scale,), pilot.BASE_MAX * scale
    try:
        orig = tuple(img.shape[-2:])
        images, _ = t([img])
        feats = list(model.backbone(images.tensors).values())
        head = model.head(feats)
        anchors = model.anchor_generator(images, feats)
        nper = [f.size(2) * f.size(3) for f in feats]
        split = {k: [x[0] for x in v.split(nper, dim=1)] for k, v in head.items()}
        anc = list(anchors[0].split(nper))
        run = Run(name, split["cls_logits"], split["bbox_ctrness"], split["bbox_regression"], anc,
                  [tuple(f.shape[-2:]) for f in feats], tuple(images.tensors.shape[-2:]), tuple(images.image_sizes[0]),
                  orig, model.box_coder, model.score_thresh, model.topk_candidates, model.nms_thresh,
                  model.detections_per_img)
        native = model.postprocess_detections({k: [x[None] for x in v] for k, v in split.items()}, [anc],
                                              images.image_sizes)
        run.native = t.postprocess(native, images.image_sizes, [orig])[0]
        if with_model_ref:
            run.model_ref = model([img])[0]
    finally:
        t.min_size, t.max_size = (pilot.BASE_MIN,), pilot.BASE_MAX
    centers = torch.cat([(a[:, :2] + a[:, 2:]) / 2 for a in anc])
    expect = torch.cat([torch.tensor([[gx * run.stride[l][1], gy * run.stride[l][0]] for gy in range(h) for gx in range(w)],
                                     dtype=centers.dtype, device=centers.device) for l, (h, w) in enumerate(run.shapes)])
    run.anchor_center_check = float((centers - expect).abs().max())
    return run


# ------------------------------------------------------------------------------------------------ matching
def match(trace, anns):
    """The pilot's greedy one-to-one matcher and crowd rule on a replay's final person detections."""
    person = trace.out_labels == PERSON
    boxes = trace.out_boxes[person].double().cpu().numpy()
    scores = trace.out_scores[person].double().cpu().numpy()
    fin = trace.final[person]
    keys = [(int(l), int(i) // trace.run.K) for l, i in zip(trace.Lev[fin].tolist(), trace.Idx[fin].tolist())]
    gt = [a for a in anns if not a["crowd"]]
    crowd = [a["bbox"] for a in anns if a["crowd"]]
    d2g, g2d, iou = pilot.greedy_match(boxes, scores, [a["bbox"] for a in gt])
    ign = pilot.crowd_ignored(boxes, crowd)
    return {"boxes": boxes, "scores": scores, "keys": keys, "d2g": d2g, "g2d": g2d, "ignored": ign,
            "gt_ids": [a["ann"] for a in gt], "gt_boxes": [a["bbox"] for a in gt]}


def counts(m, thr):
    tp = sum(1 for s, d in zip(m["scores"], m["d2g"]) if s >= thr and d >= 0)
    fp = sum(1 for s, d, ig in zip(m["scores"], m["d2g"], m["ignored"]) if s >= thr and d < 0 and not ig)
    return tp, fp


def target(m, gi):
    d = m["g2d"][gi]
    if d < 0:
        return {"matched": False, "score": None, "iou": None, "key": None, "success": False}
    return {"matched": True, "score": float(m["scores"][d]), "key": list(m["keys"][d]),
            "iou": iou1(m["boxes"][d], m["gt_boxes"][gi]),
            "success": bool(m["scores"][d] >= OP)}


def iou1(a, b):
    return float(box_iou(torch.as_tensor(a, dtype=torch.float64).view(1, 4).cpu(),
                         torch.as_tensor(b, dtype=torch.float64).view(1, 4).cpu())[0, 0])


# ------------------------------------------------------------------------------------------------ candidates
def cid(run_name, key):
    """Stable within-run candidate ID: run, pyramid level and flattened location (row-major) in that level's grid."""
    return f"{run_name}/L{key[0]}/loc{key[1]}"


def candidate_record(trace, m, key, gbox):
    run = trace.run
    l, loc = key
    gy, gx = run.cell(l, loc)
    st = trace.stage(l, loc)
    box = trace.box_orig(l, loc)
    rec = {"id": cid(run.name, key), "run": run.name, "level": l, "loc": loc, "gy": gy, "gx": gx,
           "center_orig": [round(v, 3) for v in run.center_orig(l, loc)],
           "person_logit": float(trace.cls_eff[l][loc, PERSON]), "ctr_logit": float(trace.ctr_eff[l][loc, 0]),
           "score": st["score"], "box_orig": [round(float(v), 4) for v in box], "iou_target": iou1(box, gbox),
           "stage": st["stage"]}
    for k in ("level_rank", "nms_rank"):
        if k in st:
            rec[k] = st[k]
    if st["stage"] == "final":
        d = m["keys"].index((l, loc))
        rec["final_person_index"] = d
        rec["assigned_ann"] = m["gt_ids"][m["d2g"][d]] if m["d2g"][d] >= 0 else None
        rec["crowd_ignored"] = bool(m["ignored"][d]) if m["d2g"][d] < 0 else False
    if st["stage"] == "nms_suppressed":
        s = st["suppressor"]
        if s.get("found"):
            skey = (s["level"], s["loc"])
            sbox = trace.box_orig(*skey)
            s = {**s, "id": cid(run.name, skey), "iou_target": iou1(sbox, gbox), "box_orig": [round(float(v), 4) for v in sbox]}
            if 0 <= s["nms_rank"] < run.cap and s["class"] == PERSON and skey in m["keys"]:
                d = m["keys"].index(skey)
                s["assigned_ann"] = m["gt_ids"][m["d2g"][d]] if m["d2g"][d] >= 0 else None
                s["suppressor_stage"] = "final"
            else:
                s["suppressor_stage"] = "cap_removed" if s["nms_rank"] >= run.cap else "final"
        rec["suppressor"] = s
    return rec


# ------------------------------------------------------------------------------------------------ correspondence
def counterpart(src, src_key, src_box, dst, dst_trace, rule, prefer=None):
    """Counterpart of src's candidate src_key in run dst under a prespecified rule (see CORRESPONDENCE). prefer: the
    original winner's key; under the center rule it wins a center tie (the only place annotations enter)."""
    p = CORRESPONDENCE[rule]
    l, loc = src_key
    px, py = src.center_orig(l, loc)
    H, W = dst.shapes[l]
    sx, sy = dst.spacing_orig(l)
    fx, fy = px / sx, py / sy

    def dist(y, x):
        return math.hypot(fx - x, fy - y)

    def box_iou_of(y, x):
        return iou1(src_box, dst_trace.box_orig(l, y * W + x))

    if p["rule"] == "center":
        ys = sorted({min(max(int(math.floor(fy)) + d, 0), H - 1) for d in (0, 1)})
        xs = sorted({min(max(int(math.floor(fx)) + d, 0), W - 1) for d in (0, 1)})
        cells = sorted(((dist(y, x), y, x) for y in ys for x in xs))
        d1 = cells[0][0]
        tied = [c for c in cells if c[0] - d1 < p["margin"]]
        ious = {(c[1], c[2]): box_iou_of(c[1], c[2]) for c in tied}
        how = "nearest"
        if len(tied) == 1:
            y, x = tied[0][1], tied[0][2]
        elif prefer is not None and prefer[0] == l and divmod(prefer[1], W) in ious:
            y, x = divmod(prefer[1], W)
            how = "center_tie_original_winner"
        else:
            ranked = sorted(tied, key=lambda c: (-ious[(c[1], c[2])], c[0], c[1], c[2]))
            y, x = ranked[0][1], ranked[0][2]
            how = "center_tie_box"
        pair_iou = box_iou_of(y, x)
        box_gap = None
        if how == "center_tie_box":
            vals = sorted(ious.values(), reverse=True)
            box_gap = vals[0] - vals[1]
        if dist(y, x) > p["max_center_distance"]:
            status = "no_comparable_location"
        elif how == "center_tie_box" and box_gap < p["box_tie"]:
            status = "ambiguous"
        elif pair_iou < p["min_pair_box_iou"]:
            status = "no_comparable_box"
        else:
            status = "defensible"
        return {"rule": rule, "status": status, "key": [l, y * W + x], "distance": round(dist(y, x), 4),
                "nearest_distance": round(d1, 4), "chosen_by": how, "n_center_tied": len(tied),
                "tied_box_ious": {f"{yy},{xx}": round(v, 4) for (yy, xx), v in ious.items()},
                "box_tie_gap": box_gap, "pair_box_iou": pair_iou,
                "cells": [{"gy": c[1], "gx": c[2], "distance": round(c[0], 4)} for c in cells]}
    ny, nx = min(max(int(round(fy)), 0), H - 1), min(max(int(round(fx)), 0), W - 1)
    n = p["neighborhood"]
    cells = []
    for y in range(max(ny - n, 0), min(ny + n, H - 1) + 1):
        for x in range(max(nx - n, 0), min(nx + n, W - 1) + 1):
            cells.append((-box_iou_of(y, x), dist(y, x), y, x))
    cells.sort()
    best = cells[0]
    second = cells[1] if len(cells) > 1 else None
    status = ("no_comparable_box" if -best[0] < p["min_pair_box_iou"]
              else "ambiguous" if second is not None and (-best[0]) - (-second[0]) < p["tie"] else "defensible")
    return {"rule": rule, "status": status, "key": [l, best[2] * W + best[3]], "distance": round(best[1], 4),
            "chosen_by": "box", "pair_box_iou": -best[0], "second_box_iou": -second[0] if second else None}


def relation(run, pair_orig_key, orig_anchor):
    if orig_anchor is None:
        return "no_original_anchor", None
    if tuple(pair_orig_key) == tuple(orig_anchor):
        return "same_location", 0
    if pair_orig_key[0] != orig_anchor[0]:
        return "cross_level", None
    (y0, x0), (y1, x1) = run.cell(*pair_orig_key), run.cell(*orig_anchor)
    return "same_level_shift", max(abs(y0 - y1), abs(x0 - x1))


def build_pair(runs, traces, a_o, a_r, rule):
    if a_r is not None:
        src_box = traces["resize"].box_orig(*a_r)
        c = counterpart(runs["resize"], a_r, src_box, runs["orig"], traces["orig"], rule, prefer=a_o)
        pair = {"orig": c["key"], "resize": list(a_r)}
        c["anchor_side"] = "resize"
        c["relation"], c["shift_cells"] = relation(runs["orig"], pair["orig"], a_o)
    elif a_o is not None:
        src_box = traces["orig"].box_orig(*a_o)
        c = counterpart(runs["orig"], a_o, src_box, runs["resize"], traces["resize"], rule)
        pair = {"orig": list(a_o), "resize": c["key"]}
        c["anchor_side"] = "orig"
        c["relation"], c["shift_cells"] = "no_resized_anchor", None
    else:
        return {"rule": rule, "status": "no_anchor", "anchor_side": None, "relation": "no_anchor", "pair": None}
    c["pair"] = pair
    c["pair_ids"] = {"orig": cid("orig", pair["orig"]), "resize": cid("resize", pair["resize"])}
    c["annotation_influence"] = ("anchor selection; center ties resolved toward the original winner"
                                 if c.get("chosen_by") == "center_tie_original_winner" else "anchor selection only")
    return c


# ------------------------------------------------------------------------------------------------ interventions
def donor_values(donor, dkey, recipient):
    l, loc = dkey
    pre = donor.decoded[l][loc].view(1, 4)
    orig = donor.to_orig(pre)
    there = recipient.from_orig(orig)[0]
    donor_clipped_orig = donor.to_orig(box_ops.clip_boxes_to_image(pre, donor.input_hw))[0]
    back = recipient.to_orig(box_ops.clip_boxes_to_image(there.view(1, 4), recipient.input_hw))[0]
    return {"cls": float(donor.cls[l][loc, PERSON]), "ctr": float(donor.ctr[l][loc, 0]),
            "all_cls": donor.cls[l][loc].clone(), "box": there,
            "donor_box_orig": donor_clipped_orig, "roundtrip_px": float((back - donor_clipped_orig).abs().max())}


def region_members(trace, key):
    """Recipient person candidates (any level) above the floor whose decoded box has IoU >= REGION_IOU with the
    aligned candidate's box, plus the aligned candidate. Annotation-free."""
    run = trace.run
    box = trace.box_orig(*key).view(1, 4).double()
    members = {tuple(key)}
    for l in range(run.L):
        s = trace.levels[l]["scores_full"].view(-1, run.K)[:, PERSON]
        locs = torch.nonzero(s > run.floor)[:, 0]
        if not len(locs):
            continue
        b = run.to_orig(box_ops.clip_boxes_to_image(run.decoded[l][locs], run.input_hw))
        iou = box_iou(b.double(), box)[:, 0]
        members.update((l, int(x)) for x in locs[iou >= REGION_IOU].tolist())
    return sorted(members)


def region_donors(recip, recip_trace, donor, donor_trace, members, rkey, dkey):
    """Each region member takes values from its own primary-rule counterpart (no tie preference); the aligned member
    keeps the pair's donor."""
    out, status = {}, {}
    for m in members:
        if m == rkey:
            out[m] = dkey
            continue
        c = counterpart(recip, m, recip_trace.box_orig(*m), donor, donor_trace, "primary")
        out[m] = tuple(c["key"])
        status[c["status"]] = status.get(c["status"], 0) + 1
    return out, status


def other_class_touched(base, tr, key, factors):
    """Non-person candidates at the swapped location whose score or box moved and that are above floor before or after."""
    if not ({"ctr", "box", "all_cls"} & set(factors)):
        return 0
    l, loc = key
    K = base.run.K
    n = 0
    for c in range(K):
        if c == PERSON:
            continue
        s0, s1 = base.levels[l]["scores_full"][loc * K + c], tr.levels[l]["scores_full"][loc * K + c]
        moved = bool(s0 != s1) or "box" in factors
        if moved and (bool(s0 > base.run.floor) or bool(s1 > base.run.floor)):
            n += 1
    return n


def raw_boxes_unchanged(base, tr):
    """Score-only swaps: every candidate that reaches the final output in both replays keeps its exact box."""
    kb = {(int(l), int(i)): b for l, i, b in zip(base.Lev[base.final].tolist(), base.Idx[base.final].tolist(), base.out_boxes)}
    for l, i, b in zip(tr.Lev[tr.final].tolist(), tr.Idx[tr.final].tolist(), tr.out_boxes):
        if (int(l), int(i)) in kb and not torch.equal(kb[(int(l), int(i))], b):
            return False
    return all(torch.equal(tr.box_input(l, loc), base.box_input(l, loc)) for l, loc in tr.box_ov) if tr.box_ov else True


def summarize_iv(tr, m, base, base_m, rkey, gi, gbox, factors, vals, anns_gt_ids, base_tp_fp):
    l, loc = rkey
    st0, st1 = base.stage(l, loc), tr.stage(l, loc)
    b0, b1 = base.box_orig(l, loc), tr.box_orig(l, loc)
    t = target(m, gi)
    tp, fp = counts(m, OP)
    rec = {"aligned_score_before": st0["score"], "aligned_score_after": st1["score"],
           "aligned_iou_before": iou1(b0, gbox), "aligned_iou_after": iou1(b1, gbox),
           "aligned_stage_before": st0["stage"], "aligned_stage_after": st1["stage"],
           "target": t, "success": t["success"], "winner_is_aligned": t["key"] == list(rkey) if t["matched"] else None,
           "delta_tp050": tp - base_tp_fp[0], "delta_fp050": fp - base_tp_fp[1],
           "other_class_candidates_touched": other_class_touched(base, tr, rkey, factors)}
    if st1["stage"] == "nms_suppressed":
        s = st1["suppressor"]
        rec["suppressor_after"] = ({"id": cid(tr.run.name, (s["level"], s["loc"])), "score": s["score"],
                                    "reliable": s["reliable"]} if s.get("found") else {"found": False})
    if st1["stage"] == "final":
        d = m["keys"].index((l, loc))
        rec["aligned_assigned_ann_after"] = m["gt_ids"][m["d2g"][d]] if m["d2g"][d] >= 0 else None
    if "box" in factors:
        rec["box_roundtrip_px"] = vals["roundtrip_px"]
        rec["box_transfer_error_px"] = float((b1 - vals["donor_box_orig"]).abs().max())
    if factors and not ({"box"} & set(factors)):
        rec["raw_boxes_unchanged"] = raw_boxes_unchanged(base, tr)
    return rec, st1


def swap_suite(runs, traces, matches, tpfp, pair, gi, gbox, anns, checks):
    out = {}
    for direction, rname, dname in (("forward", "orig", "resize"), ("reverse", "resize", "orig")):
        recip, donor = runs[rname], runs[dname]
        rkey, dkey = tuple(pair[rname]), tuple(pair[dname])
        base, base_m = traces[rname], matches[rname]
        vals = donor_values(donor, dkey, recip)
        res, stages = {}, {}
        for name, factors in INTERVENTIONS:
            ov = {rkey: {f: vals[f] for f in factors}} if factors else {}
            tr = replay(recip, ov)
            if name == "noop":
                same = exact_equal(tr.outputs(), base.outputs())
                checks["noop_exact"] += int(same)
                checks["noop_total"] += 1
            m = match(tr, anns)
            res[name], stages[name] = summarize_iv(tr, m, base, base_m, rkey, gi, gbox, factors, vals, None, tpfp[rname])
            if name == "full":
                full_tr = tr
            if "raw_boxes_unchanged" in res[name]:
                checks["score_only_boxes_unchanged"] += int(res[name]["raw_boxes_unchanged"])
                checks["score_only_total"] += 1
            if "box_roundtrip_px" in res[name]:
                checks["max_box_roundtrip_px"] = max(checks["max_box_roundtrip_px"], res[name]["box_roundtrip_px"])
        members = region_members(base, rkey)
        donors, mstatus = region_donors(recip, base, donor, traces[dname], members, rkey, dkey)
        dvals = {m: (vals if m == rkey else donor_values(donor, dk, recip)) for m, dk in donors.items()}
        for name, factors in REGION:
            ov = {m: {f: v[f] for f in factors} for m, v in dvals.items()}
            tr = replay(recip, ov)
            m = match(tr, anns)
            r, _ = summarize_iv(tr, m, base, base_m, rkey, gi, gbox, factors, vals, None, tpfp[rname])
            r.update({"region_size": len(members), "region_member_mapping": mstatus,
                      "region_levels": sorted({mm[0] for mm in members})})
            if "raw_boxes_unchanged" in r:
                checks["score_only_boxes_unchanged"] += int(r["raw_boxes_unchanged"])
                checks["score_only_total"] += 1
            res[name] = r
        for oname, ctx_name in (("oracle_remove_suppressor", "noop"), ("oracle_full_remove_suppressor", "full")):
            st = stages[ctx_name]
            s = st.get("suppressor", {})
            if st["stage"] != "nms_suppressed" or not s.get("found"):
                res[oname] = {"applicable": False, "reason": st["stage"]}
                continue
            factors = dict(INTERVENTIONS)[ctx_name]
            ov = {rkey: {f: vals[f] for f in factors}} if factors else {}
            tr = replay(recip, ov, remove={(s["level"], s["loc"], s["class"])})
            m = match(tr, anns)
            r, _ = summarize_iv(tr, m, base, base_m, rkey, gi, gbox, factors, vals, None, tpfp[rname])
            res[oname] = {"applicable": True, "removed": cid(rname, (s["level"], s["loc"])),
                          "removed_reliable": s["reliable"], "label": "oracle: candidate removal", **r}
        out[direction] = res
    return out


# ------------------------------------------------------------------------------------------------ per image
def pilot_record(run, anns):
    """Pilot-format arm record (same matcher, crowd rule and pre-filter fields as the saved runs)."""
    boxes, scores, level = run.all_person()
    meta = {"input_hw": list(run.input_hw), "clip_fraction": 0.0, "n_dets_all_classes": len(run.native["scores"]),
            "cap_hit": len(run.native["scores"]) >= run.cap}
    return pilot.arm_record(run.native, {"boxes": boxes, "scores": scores, "level": level}, meta, anns)


def det_diff(a, b):
    d = pilot.det_diff(a, b)
    d["exact"] = d["same_count"] and bool(len(a["scores"]) == 0 or exact_equal(a, b))
    return d


def aligned_diff(o, s, box_tol=1.0):
    """Order-free comparison: pair each detection with its nearest counterpart (box L-inf + score), one to one, in
    descending score order. A different device can reorder near-tied scores, which index-wise diffs report as huge."""
    if not len(o) or not len(s):
        return {"aligned_pairs": 0, "aligned_unpaired": len(o) + len(s), "aligned_max_box_diff": None,
                "aligned_max_score_diff": None}
    cost = np.abs(o[:, None, :4] - s[None, :, :4]).max(-1) + np.abs(o[:, None, 4] - s[None, :, 4])
    used, box_d, score_d, unpaired = set(), [], [], 0
    for i in np.argsort(-o[:, 4], kind="stable"):
        order = [j for j in np.argsort(cost[i], kind="stable") if j not in used]
        j = order[0] if order else None
        if j is None or np.abs(o[i, :4] - s[j, :4]).max() > box_tol:
            unpaired += 1
            continue
        used.add(j)
        box_d.append(np.abs(o[i, :4] - s[j, :4]).max())
        score_d.append(abs(o[i, 4] - s[j, 4]))
    return {"aligned_pairs": len(box_d), "aligned_unpaired": unpaired + len(s) - len(used),
            "aligned_max_box_diff": float(max(box_d)) if box_d else None,
            "aligned_max_score_diff": float(max(score_d)) if score_d else None}


def saved_compare(ours, saved_rec, arm):
    if saved_rec is None:
        return {"available": False}
    sa = saved_rec["arms"][arm]
    o = np.array(ours["dets"], dtype=float).reshape(-1, 5)
    s = np.array(sa["dets"], dtype=float).reshape(-1, 5)
    same_n = len(o) == len(s)
    rec = {"available": True, "n_ours": len(o), "n_saved": len(s), "same_count": same_n,
           "dets_identical": ours["dets"] == sa["dets"],
           "max_box_diff": float(np.abs(o[:, :4] - s[:, :4]).max()) if same_n and len(o) else (0.0 if same_n else None),
           "max_score_diff": float(np.abs(o[:, 4] - s[:, 4]).max()) if same_n and len(o) else (0.0 if same_n else None),
           **aligned_diff(o, s),
           "det_matched_equal": ours["det_matched"] == sa["det_matched"],
           "match_equal": {k: v["det"] for k, v in ours["match"].items()} == {k: v["det"] for k, v in sa["match"].items()}}
    fake = {"image_id": 0, "annotations": saved_rec["annotations"], "arms": {arm: ours}}
    so, sto, _, _ = tmatch.statuses(fake, arm)
    ss, sts, _, _ = tmatch.statuses(saved_rec, arm)
    rec["tp_fp050_ours"] = list(tmatch.counts_at(so, sto, OP))
    rec["tp_fp050_saved"] = list(tmatch.counts_at(ss, sts, OP))
    rec["tp_fp050_equal"] = rec["tp_fp050_ours"] == rec["tp_fp050_saved"]
    return rec


def best_candidates(run, gboxes):
    """Per target: best-score candidate with IoU >= 0.5 (any stage), max-IoU candidate, top scores with IoU >= 0.5."""
    boxes, scores, _ = run.all_person()
    iou = box_iou(boxes.double(), torch.tensor(gboxes, dtype=torch.float64, device=boxes.device))
    out = []
    for g in range(len(gboxes)):
        col = iou[:, g]
        ok = col >= pilot.IOU
        masked = torch.where(ok, scores.double(), torch.full_like(scores.double(), -1.0))
        k = int(ok.sum())
        top = torch.topk(masked, min(TOP_IOU_CANDIDATES, k)).indices.tolist() if k else []
        out.append({"best_score_iou50": run.global_to_key(int(torch.argmax(masked))) if k else None,
                    "max_iou": run.global_to_key(int(torch.argmax(col))),
                    "top_iou50": [run.global_to_key(i) for i in top], "n_locations_iou50": k})
    return out


def measure_image(model, coco, iid, device, thr, saved_dir):
    t0 = time.time()
    img, img_sha = pilot.load_image(coco, iid, device)
    anns = pilot.person_anns(coco, iid)
    gt = [a for a in anns if not a["crowd"]]
    gt_boxes = [a["bbox"] for a in gt]
    runs = {k: forward(model, img, k, s) for k, s in SIZES.items()}
    traces = {k: replay(r) for k, r in runs.items()}
    matches = {k: match(traces[k], anns) for k in runs}
    tpfp = {k: counts(matches[k], OP) for k in runs}
    saved_path = saved_dir / "shards" / f"image_{iid}.json.gz" if saved_dir else None
    saved = pilot.read_gz(saved_path) if saved_path and saved_path.exists() else None
    prec = {"image_id": iid, "annotations": anns, "arms": {}}
    checks = {}
    for k, r in runs.items():
        prec["arms"][ARM[k]] = pilot_record(r, anns)
        native_vs_replay = exact_equal(traces[k].outputs(), r.native)
        if not native_vs_replay:
            raise SystemExit(f"image {iid} {k}: replay differs from torchvision's postprocess")
        checks[k] = {"replay_equals_native_postprocess": native_vs_replay,
                     "explicit_vs_model": det_diff(r.model_ref, r.native),
                     "anchor_center_max_err": r.anchor_center_check,
                     "saved": saved_compare(prec["arms"][ARM[k]], saved, ARM[k])}
        fin_ok = all(torch.equal(traces[k].box_orig(*key), torch.as_tensor(b, dtype=torch.float32, device=device))
                     for key, b in zip(matches[k]["keys"], traces[k].out_boxes[traces[k].out_labels == PERSON]))
        checks[k]["candidate_box_equals_output"] = fin_ok
    _, cohort_rows = pilot.image_tallies(prec, ARM["resize"], BAND[0], BAND[1])
    _, miss_rows = pilot.miss_census([prec], FLOOR)
    gi_of = {a["ann"]: i for i, a in enumerate(gt)}
    best = {k: best_candidates(runs[k], gt_boxes) if gt else [] for k in runs}
    iv_checks = {"noop_exact": 0, "noop_total": 0, "score_only_boxes_unchanged": 0, "score_only_total": 0,
                 "max_box_roundtrip_px": 0.0}
    objects = []
    targets = [("low_conf", r["ann_id"], None) for r in cohort_rows] + [("miss", r["ann_id"], r["kind"]) for r in miss_rows]
    for group, ann, kind in targets:
        gi = gi_of[ann]
        gbox = gt_boxes[gi]
        tg = {k: target(matches[k], gi) for k in runs}
        anchor = {}
        for k in runs:
            anchor[k] = tuple(tg[k]["key"]) if tg[k]["matched"] else best[k][gi]["best_score_iou50"]
        a_o, a_r = anchor["orig"], anchor["resize"]
        roles = {k: {"winner": tg[k]["key"], "anchor": list(anchor[k]) if anchor[k] else None,
                     "best_score_iou50": best[k][gi]["best_score_iou50"], "max_iou": best[k][gi]["max_iou"],
                     "top_iou50": best[k][gi]["top_iou50"], "n_locations_iou50": best[k][gi]["n_locations_iou50"]}
                 for k in runs}
        corr = {rule: build_pair(runs, traces, a_o, a_r, rule) for rule in CORRESPONDENCE}
        fate = None
        if a_o is not None:
            fate = counterpart(runs["orig"], a_o, traces["orig"].box_orig(*a_o), runs["resize"], traces["resize"], "primary")
        keys = {k: set() for k in runs}
        for k in runs:
            for role, v in roles[k].items():
                if role == "top_iou50":
                    keys[k].update(tuple(x) for x in v)
                elif role not in ("n_locations_iou50",) and v is not None:
                    keys[k].add(tuple(v))
        for c in corr.values():
            if c.get("pair"):
                for k in runs:
                    keys[k].add(tuple(c["pair"][k]))
        if fate:
            keys["resize"].add(tuple(fate["key"]))
        cands = {}
        for k in runs:
            for key in sorted(keys[k]):
                rec = candidate_record(traces[k], matches[k], key, gbox)
                cands[rec["id"]] = rec
        ivs = {}
        for rule, c in corr.items():
            if not c.get("pair"):
                ivs[rule] = None
                continue
            if rule != "primary" and corr["primary"].get("pair") == c["pair"]:
                ivs[rule] = {"same_as_primary": True}
                continue
            ivs[rule] = swap_suite(runs, traces, matches, tpfp, c["pair"], gi, gbox, anns, iv_checks)
        sb, sr = tg["orig"]["score"], tg["resize"]["score"]
        thr_rec = sb is not None and sb >= thr
        res_rec = tg["resize"]["success"]
        outcome = ("both" if thr_rec and res_rec else "resize_only" if res_rec else "threshold_only" if thr_rec
                   else "neither")
        objects.append({
            "ann_id": ann, "group": group, "miss_kind": kind, "bbox": gbox,
            "area": next(a["area"] for a in gt if a["ann"] == ann),
            "orig": tg["orig"], "resize": tg["resize"], "threshold_recovered": thr_rec, "resize_recovered": res_rec,
            "outcome": outcome, "roles": roles, "candidates": cands, "correspondence": corr,
            "fate_of_original_anchor": ({**fate, "candidate": cid("resize", fate["key"])} if fate else None),
            "interventions": ivs})
    per_det = {k: {"scores": [float(s) for s in matches[k]["scores"]],
                   "status": [1 if d >= 0 else (-1 if ig else 0) for d, ig in zip(matches[k]["d2g"], matches[k]["ignored"])]}
               for k in runs}
    ann_scores = {str(a["ann"]): {k: (float(matches[k]["scores"][matches[k]["g2d"][i]]) if matches[k]["g2d"][i] >= 0
                                      else None) for k in runs} for i, a in enumerate(gt)}
    return {"image_id": iid, "file_sha256": img_sha, "height": int(img.shape[1]), "width": int(img.shape[2]),
            "annotations": anns, "runs": {k: {"input_hw": list(r.input_hw), "padded_hw": list(r.padded_hw),
                                              **traces[k].level_stats()} for k, r in runs.items()},
            "checks": checks, "intervention_checks": iv_checks, "per_det": per_det, "ann_scores": ann_scores,
            "objects": objects, "seconds": round(time.time() - t0, 2)}


# ------------------------------------------------------------------------------------------------ run management
def settings(model, device, thr, select_sha):
    s = pilot.model_settings(model, device, FLOOR)
    s.update({"sizes": SIZES, "band": list(BAND), "operating_threshold": OP, "original_size_threshold": thr,
              "select": tmatch.pilot.rel(SELECT), "select_sha256": select_sha, "correspondence": CORRESPONDENCE,
              "interventions": ALL_IV, "nms_iou_tolerance": NMS_IOU_TOL,
              "roundtrip_tol_px": ROUNDTRIP_TOL, "swap_scope": {
                  "cls": "person logit at one location; only that (location, person) candidate changes",
                  "ctr": "centerness logit at one location; all 91 class candidates there change score",
                  "box": "pre-clip decoded box at one location, mapped donor input -> original -> recipient input; "
                         "all class candidates there change box",
                  "full": "all 91 class logits + centerness + box at one location",
                  "oracle_remove_suppressor": "remove (class logit -inf) the NMS suppressor of the aligned candidate "
                                              "in the recipient's no-op replay",
                  "oracle_full_remove_suppressor": "full swap plus removal of the aligned candidate's suppressor in "
                                                   "that replay"}})
    return s


def code_hashes():
    return {pilot.rel(SCRIPT): pilot.sha(SCRIPT), **{pilot.rel(p): pilot.sha(p) for p in REUSED}}


def frozen_threshold():
    sel = json.loads(SELECT.read_text())
    return float(sel["frozen_threshold"]), pilot.sha(SELECT)


def run_trace(run_dir, stage, ids, args, device, saved_dir, extra=None):
    thr, select_sha = frozen_threshold()
    model = pilot.load_model(device, FLOOR)
    coco, _, _, shuffle = pilot.coco_and_order()
    manifest = {"stage": stage, "tag": args.tag, "created": pilot.now(), "script": pilot.rel(SCRIPT),
                "code_sha256": code_hashes(), "settings": settings(model, device, thr, select_sha),
                "image_ids": ids, "image_ids_sha256": audit_tools.ids_sha(ids), "n_images": len(ids),
                "saved_reference": pilot.rel(saved_dir) if saved_dir else None, "shuffle_checks": shuffle,
                "command": " ".join(sys.argv), **(extra or {})}
    run_dir.mkdir(parents=True, exist_ok=True)
    mpath = run_dir / "manifest.json"
    if mpath.exists():
        old = json.loads(mpath.read_text())
        for k in ("image_ids", "code_sha256", "settings", "stage"):
            if old.get(k) != manifest.get(k):
                raise SystemExit(f"{pilot.rel(mpath)}: {k} differs from this invocation; use a fresh --tag")
        print(f"Resuming {pilot.rel(run_dir)}")
    else:
        syn = synthetic_tests()
        if not syn["pass"]:
            raise SystemExit(f"Synthetic tests failed: {syn['failures']}")
        manifest["synthetic_tests"] = syn
        pilot.write_new(mpath, manifest)
    shards = run_dir / "shards"
    shards.mkdir(exist_ok=True)
    t0, done = time.time(), 0
    for k, iid in enumerate(ids):
        path = shards / f"image_{iid}.json.gz"
        if path.exists():
            continue
        pilot.write_gz(path, measure_image(model, coco, iid, device, thr, saved_dir))
        done += 1
        sizes = [p.stat().st_size for p in shards.glob("*.json.gz")]
        rate = (time.time() - t0) / done
        print(f"[{k + 1}/{len(ids)}] image {iid}  {rate:.2f} s/image  shard {path.stat().st_size / 1024:.1f} KiB  "
              f"projected {np.mean(sizes) * len(ids) / 2**20:.1f} MiB, {rate * (len(ids) - k - 1) / 60:.1f} min left",
              flush=True)
    return manifest


def load_run(run_dir):
    man = json.loads((Path(run_dir) / "manifest.json").read_text())
    missing = [i for i in man["image_ids"] if not (Path(run_dir) / "shards" / f"image_{i}.json.gz").exists()]
    recs = [pilot.read_gz(Path(run_dir) / "shards" / f"image_{i}.json.gz") for i in man["image_ids"]
            if i not in missing]
    return man, recs, missing


# ------------------------------------------------------------------------------------------------ scoring
def sufficient(ivs, x):
    """Forward: the resized value of factor set x, at the aligned candidate or across its region, rescues."""
    f = ivs["forward"]
    return bool(f[x].get("success")) or bool(f.get(f"region_{x}", {}).get("success"))


def necessary(ivs, x):
    """Reverse: putting the original value of x back, at the aligned candidate or across its region, undoes."""
    r = ivs["reverse"]
    return (not r[x].get("success")) or (f"region_{x}" in r and not r[f"region_{x}"].get("success"))


def decisive(ivs, x):
    return sufficient(ivs, x) and necessary(ivs, x)


def pair_ivs(obj, rule):
    ivs = obj["interventions"][rule]
    return obj["interventions"]["primary"] if ivs and ivs.get("same_as_primary") else ivs


def explain(obj, rule="primary"):
    if not obj["resize_recovered"]:
        return None, None
    c = obj["correspondence"][rule]
    if c["status"] in ("ambiguous", "no_comparable_location", "no_anchor"):
        return "joint_or_unresolved", f"unresolved_correspondence:{c['status']}"
    if c["status"] == "no_comparable_box":
        return "geometry_or_new_candidate", "newly_viable_candidate"
    ivs = pair_ivs(obj, rule)
    singles = [n for n in SINGLES if decisive(ivs, n)]
    if c["relation"] == "no_original_anchor":
        return "geometry_or_new_candidate", f"no_original_localized_candidate|decisive:{'+'.join(singles) or 'none'}"
    if c["relation"] in ("same_level_shift", "cross_level"):
        shift = f"{c['relation']}:{c.get('shift_cells')}" if c["relation"] == "same_level_shift" else c["relation"]
        return "survival_change", f"{shift}|decisive:{'+'.join(singles) or 'none'}"
    label = {"cls": "classification", "ctr": "centerness", "box": "geometry_or_new_candidate"}
    if len(singles) == 1:
        return label[singles[0]], f"single:{singles[0]}"
    if len(singles) > 1:
        return "joint_or_unresolved", "redundant_singles:" + "+".join(singles)
    combos = [n for n in COMBOS if decisive(ivs, n)]
    if combos:
        return "joint_or_unresolved", f"combination:{combos[0]}"
    if decisive(ivs, "full"):
        return "joint_or_unresolved", "full_location_only"
    if not sufficient(ivs, "full"):
        return "survival_change", "context:original_competitors_block"
    if not necessary(ivs, "full"):
        return "joint_or_unresolved", "redundant_resized_candidates"
    return "joint_or_unresolved", "asymmetric"


def corr_class(c):
    if c["status"] != "defensible":
        return c["status"]
    return {"same_location": "defensible_same_location", "same_level_shift": "same_level_location_change",
            "cross_level": "cross_level_change", "no_original_anchor": "defensible_no_original_candidate",
            "no_resized_anchor": "defensible_no_resized_candidate"}[c["relation"]]


DEFENSIBLE_CLASSES = ["defensible_same_location", "same_level_location_change", "cross_level_change",
                      "defensible_no_original_candidate", "defensible_no_resized_candidate"]
COVERAGE_CLASSES = DEFENSIBLE_CLASSES + ["ambiguous", "no_comparable_box", "no_comparable_location", "no_anchor"]


def object_rows(records):
    rows = []
    for rec in records:
        for o in rec["objects"]:
            p, s = o["correspondence"]["primary"], o["correspondence"]["sensitivity"]
            ex, sub = explain(o, "primary")
            exs, subs = explain(o, "sensitivity")
            c = o["candidates"]
            pid = p.get("pair_ids") or {}
            row = {"image_id": rec["image_id"], "ann_id": o["ann_id"], "group": o["group"], "miss_kind": o["miss_kind"],
                   "area": o["area"], "outcome": o["outcome"], "orig_score": o["orig"]["score"],
                   "orig_iou": o["orig"]["iou"], "resize_score": o["resize"]["score"], "resize_iou": o["resize"]["iou"],
                   "orig_winner_level": o["orig"]["key"][0] if o["orig"]["matched"] else None,
                   "resize_winner_level": o["resize"]["key"][0] if o["resize"]["matched"] else None,
                   "primary_status": p["status"], "primary_relation": p["relation"], "primary_class": corr_class(p),
                   "anchor_side": p.get("anchor_side"), "shift_cells": p.get("shift_cells"),
                   "chosen_by": p.get("chosen_by"), "n_center_tied": p.get("n_center_tied"),
                   "box_tie_gap": p.get("box_tie_gap"), "pair_box_iou": p.get("pair_box_iou"),
                   "sensitivity_class": corr_class(s), "sensitivity_same_pair": s.get("pair") == p.get("pair"),
                   "explanation": ex, "explanation_detail": sub, "explanation_sensitivity": exs,
                   "explanation_sensitivity_detail": subs}
            if pid:
                co, cr = c[pid["orig"]], c[pid["resize"]]
                row.update({"pair_orig_score": co["score"], "pair_resize_score": cr["score"],
                            "d_person_logit": cr["person_logit"] - co["person_logit"],
                            "d_ctr_logit": cr["ctr_logit"] - co["ctr_logit"],
                            "pair_orig_iou": co["iou_target"], "pair_resize_iou": cr["iou_target"],
                            "pair_orig_stage": co["stage"], "pair_resize_stage": cr["stage"]})
            ivs = o["interventions"]["primary"]
            if ivs:
                for name in ALL_IV:
                    f, r = ivs["forward"][name], ivs["reverse"][name]
                    row[f"fwd_{name}"] = f.get("success") if f.get("applicable", True) else None
                    row[f"rev_{name}"] = r.get("success") if r.get("applicable", True) else None
                    if r.get("applicable", True) and r.get("success"):
                        row[f"rev_{name}_other_winner"] = r["winner_is_aligned"] is False
                for x in SINGLES + COMBOS + ["full"]:
                    row[f"sufficient_{x}"], row[f"necessary_{x}"] = sufficient(ivs, x), necessary(ivs, x)
                    row[f"decisive_{x}"] = decisive(ivs, x)
                row["region_size"] = ivs["forward"]["region_cls"]["region_size"]
            rows.append(row)
    return rows


class Counts(dict):
    """Per-image count arrays; a counter that never occurred is all zeros."""

    def __init__(self, data, n):
        super().__init__(data)
        self.n = n

    def __missing__(self, key):
        return np.zeros(self.n)


def boot_ci(per_image, estimators, n_boot, seed, level=0.95):
    n = len(per_image)
    A = Counts({k: np.array([r.get(k, 0) for r in per_image], dtype=float) for k in set().union(*per_image)
                if k != "image_id"}, n)
    point = {k: f(A, n) for k, f in estimators.items()}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in estimators}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        B = Counts({k: v[idx] for k, v in A.items()}, n)
        for k, f in estimators.items():
            draws[k].append(f(B, n))
    lo, hi = (1 - level) / 2 * 100, (1 + level) / 2 * 100
    return {k: {"point": float(point[k]),
                "ci": [float(np.nanpercentile(draws[k], lo)), float(np.nanpercentile(draws[k], hi))]
                if not all(np.isnan(draws[k])) else [float("nan")] * 2} for k in estimators}


def ratio(num, den):
    return lambda A, n: A[num].sum() / A[den].sum() if A[den].sum() else float("nan")


def per_image_rows(records, rows, thr):
    by_img = {}
    for r in rows:
        by_img.setdefault(r["image_id"], []).append(r)
    out = []
    for rec in records:
        iid = rec["image_id"]
        d = {"image_id": iid}
        for k, arm, t in (("baseline", "orig", OP), ("resize", "resize", OP), ("threshold", "orig", thr)):
            s = np.array(rec["per_det"][arm]["scores"], dtype=float)
            st = np.array(rec["per_det"][arm]["status"], dtype=int)
            keep = s >= t
            d[f"tp_{k}"] = int(((st == 1) & keep).sum())
            d[f"fp_{k}"] = int(((st == 0) & keep).sum())
        for k, arm, t in (("resize", "resize", OP), ("threshold", "orig", thr)):
            lost = gained = 0
            for ann, sc in rec["ann_scores"].items():
                b = sc["orig"] is not None and sc["orig"] >= OP
                a = sc[arm] is not None and sc[arm] >= t
                lost += b and not a
                gained += a and not b
            d[f"lost_{k}"], d[f"gained_{k}"] = lost, gained
        for r in by_img.get(iid, []):
            g = r["group"]
            d[f"{g}_n"] = d.get(f"{g}_n", 0) + 1
            d[f"{g}_{r['outcome']}"] = d.get(f"{g}_{r['outcome']}", 0) + 1
            rec_ok = r["outcome"] in ("resize_only", "both")
            if rec_ok:
                d[f"{g}_resize_recovered"] = d.get(f"{g}_resize_recovered", 0) + 1
                d[f"{g}_ex_{r['explanation']}"] = d.get(f"{g}_ex_{r['explanation']}", 0) + 1
                d[f"{g}_exs_{r['explanation_sensitivity']}"] = d.get(f"{g}_exs_{r['explanation_sensitivity']}", 0) + 1
            d[f"{g}_cc_{r['primary_class']}"] = d.get(f"{g}_cc_{r['primary_class']}", 0) + 1
            if r["primary_class"] in DEFENSIBLE_CLASSES and rec_ok:
                d[f"{g}_def_rec"] = d.get(f"{g}_def_rec", 0) + 1
                for name in SINGLES + COMBOS + ["full", "noop"] + [n for n, _ in REGION]:
                    d[f"{g}_fwd_{name}"] = d.get(f"{g}_fwd_{name}", 0) + int(bool(r.get(f"fwd_{name}")))
                    d[f"{g}_undo_{name}"] = d.get(f"{g}_undo_{name}", 0) + int(r.get(f"rev_{name}") is False)
                for x in SINGLES + COMBOS + ["full"]:
                    d[f"{g}_dec_{x}"] = d.get(f"{g}_dec_{x}", 0) + int(bool(r.get(f"decisive_{x}")))
        out.append(d)
    return out


def intervention_table(records, group, cls_filter, outcome_filter):
    """Per intervention over defensible pairs: rescue/undo counts, aligned score/IoU change, stage after, winner change."""
    tab = {}
    for rec in records:
        for o in rec["objects"]:
            if o["group"] != group or o["outcome"] not in outcome_filter:
                continue
            p = o["correspondence"]["primary"]
            if corr_class(p) not in cls_filter or not o["interventions"]["primary"]:
                continue
            ivs = o["interventions"]["primary"]
            for name in ALL_IV:
                for direction in ("forward", "reverse"):
                    r = ivs[direction][name]
                    t = tab.setdefault((name, direction), {"n": 0, "applicable": 0, "success": 0, "d_score": [],
                                                           "d_iou": [], "stage_after": {}, "winner_changed": 0,
                                                           "other_class_touched": 0})
                    t["n"] += 1
                    if not r.get("applicable", True):
                        continue
                    t["applicable"] += 1
                    t["success"] += int(r["success"])
                    t["d_score"].append(r["aligned_score_after"] - r["aligned_score_before"])
                    t["d_iou"].append(r["aligned_iou_after"] - r["aligned_iou_before"])
                    t["stage_after"][r["aligned_stage_after"]] = t["stage_after"].get(r["aligned_stage_after"], 0) + 1
                    t["winner_changed"] += int(bool(r["success"]) and r["winner_is_aligned"] is False)
                    t.setdefault("region_size", []).append(r.get("region_size"))
                    t["other_class_touched"] += int(r["other_class_candidates_touched"] > 0)
    out = []
    for (name, direction), t in tab.items():
        out.append({"intervention": name, "direction": direction, "n": t["n"], "applicable": t["applicable"],
                    "success": t["success"], "rescue_or_kept": t["success"] if direction == "forward" else None,
                    "undo": (t["applicable"] - t["success"]) if direction == "reverse" else None,
                    "mean_d_aligned_score": float(np.mean(t["d_score"])) if t["d_score"] else None,
                    "mean_d_aligned_iou": float(np.mean(t["d_iou"])) if t["d_iou"] else None,
                    "aligned_stage_after": t["stage_after"], "success_with_different_winner": t["winner_changed"],
                    "swaps_touching_other_classes": t["other_class_touched"]})
    return out


def score_records(man, records, n_boot, seed, label):
    thr = man["settings"]["original_size_threshold"]
    rows = object_rows(records)
    pim = per_image_rows(records, rows, thr)
    n = len(records)
    est = {f"d_{m}_{a}_minus_{b}": (lambda A, n, m=m, a=a, b=b: (A[f"{m}_{a}"].sum() - A[f"{m}_{b}"].sum()) / n)
           for m in ("tp", "fp") for a, b in (("resize", "baseline"), ("threshold", "baseline"), ("resize", "threshold"))}
    est.update({f"lost_{a}_per_image": (lambda A, n, a=a: A[f"lost_{a}"].sum() / n) for a in ("resize", "threshold")})
    for g in ("low_conf", "miss"):
        est[f"{g}_resize_recovered_fraction"] = ratio(f"{g}_resize_recovered", f"{g}_n")
        for ex in EXPLANATIONS:
            est[f"{g}_explanation_{ex}"] = ratio(f"{g}_ex_{ex}", f"{g}_resize_recovered")
            est[f"{g}_explanation_sensitivity_{ex}"] = ratio(f"{g}_exs_{ex}", f"{g}_resize_recovered")
        for name in SINGLES + COMBOS + ["full"] + [n for n, _ in REGION]:
            est[f"{g}_forward_rescue_{name}"] = ratio(f"{g}_fwd_{name}", f"{g}_def_rec")
            est[f"{g}_reverse_undo_{name}"] = ratio(f"{g}_undo_{name}", f"{g}_def_rec")
        for x in SINGLES + COMBOS + ["full"]:
            est[f"{g}_decisive_{x}"] = ratio(f"{g}_dec_{x}", f"{g}_def_rec")
    for o in ("resize_only", "threshold_only", "both", "neither"):
        est[f"low_conf_{o}_fraction"] = ratio(f"low_conf_{o}", "low_conf_n")
    est["low_conf_resize_minus_threshold_recovered"] = (
        lambda A, n: (A["low_conf_resize_only"].sum() - A["low_conf_threshold_only"].sum()) / A["low_conf_n"].sum()
        if A["low_conf_n"].sum() else float("nan"))
    ci = boot_ci(pim, est, n_boot, seed)
    tot = {k: int(sum(r.get(k, 0) for r in pim)) for k in sorted(set().union(*pim)) if k != "image_id"}
    cov = {}
    for r in rows:
        key = f"{r['group']}|{r['outcome']}"
        c = cov.setdefault(key, {})
        c[r["primary_class"]] = c.get(r["primary_class"], 0) + 1
    sens = {"pairs_identical": sum(1 for r in rows if r["sensitivity_same_pair"]), "n": len(rows),
            "explanation_agreement_recovered": sum(1 for r in rows if r["explanation"] is not None
                                                   and r["explanation"] == r["explanation_sensitivity"]),
            "n_recovered": sum(1 for r in rows if r["explanation"] is not None)}
    sens_cov = {}
    for r in rows:
        sens_cov.setdefault(r["group"], {}).setdefault(r["sensitivity_class"], 0)
        sens_cov[r["group"]][r["sensitivity_class"]] += 1
    iv = {}
    for g in ("low_conf", "miss"):
        for cls_name in DEFENSIBLE_CLASSES:
            for oc_name, oc in (("resize_recovered", ("resize_only", "both")), ("not_recovered", ("threshold_only", "neither"))):
                tab = intervention_table(records, g, [cls_name], oc)
                if tab:
                    iv[f"{g}|{cls_name}|{oc_name}"] = tab
    expl = {}
    for r in rows:
        if r["explanation"] is None:
            continue
        e = expl.setdefault(r["group"], {}).setdefault(r["outcome"], {})
        e[r["explanation_detail"]] = e.get(r["explanation_detail"], 0) + 1
    checks = check_summary(records)
    stage_census = stage_summary(records)
    return {"label": label, "n_images": n, "original_size_threshold": thr, "totals": tot, "estimates": ci,
            "coverage_primary": cov, "coverage_sensitivity": sens_cov, "sensitivity": sens,
            "interventions": iv, "explanation_details": expl, "checks": checks, "stage_census": stage_census,
            "decision_rule": DECISION_RULE, "correspondence": CORRESPONDENCE,
            "bootstrap": {"n": n_boot, "level": 0.95, "seed": seed, "unit": "image"}}, rows, pim


def stage_summary(records):
    """Where the original and resized anchors of each object sit in postprocessing (descriptive)."""
    out = {}
    for rec in records:
        for o in rec["objects"]:
            for k in ("orig", "resize"):
                a = o["roles"][k]["anchor"]
                st = o["candidates"][cid(k, a)]["stage"] if a else "no_localized_candidate"
                d = out.setdefault(f"{o['group']}|{o['outcome']}|{k}", {})
                d[st] = d.get(st, 0) + 1
    return out


def check_summary(records):
    c = {"images": len(records), "replay_equals_native": 0, "explicit_vs_model_exact": 0, "explicit_vs_model_max": 0.0,
         "saved_available": 0, "saved_dets_identical": 0, "saved_tp_fp_equal": 0, "saved_match_equal": 0,
         "saved_max_box_diff": 0.0, "saved_max_score_diff": 0.0, "saved_unpaired_dets": 0,
         "saved_aligned_checks": 0, "candidate_box_equals_output": 0,
         "noop_exact": 0, "noop_total": 0, "score_only_boxes_unchanged": 0, "score_only_total": 0,
         "max_box_roundtrip_px": 0.0, "tp050_ours": {}, "fp050_ours": {}, "tp050_saved": {}, "fp050_saved": {},
         "suppressor_found": 0, "suppressor_reliable": 0, "suppressed_candidates": 0, "topk_tied_boundaries": 0,
         "cap_boundary_ties": 0}
    for rec in records:
        for k in ("orig", "resize"):
            ch = rec["checks"][k]
            c["replay_equals_native"] += ch["replay_equals_native_postprocess"]
            c["explicit_vs_model_exact"] += ch["explicit_vs_model"]["exact"]
            c["explicit_vs_model_max"] = max(c["explicit_vs_model_max"], ch["explicit_vs_model"]["box"],
                                             ch["explicit_vs_model"]["score"])
            c["candidate_box_equals_output"] += ch["candidate_box_equals_output"]
            s = ch["saved"]
            if s.get("available"):
                c["saved_available"] += 1
                c["saved_dets_identical"] += s["dets_identical"]
                c["saved_tp_fp_equal"] += s["tp_fp050_equal"]
                c["saved_match_equal"] += s["match_equal"]
                if "aligned_unpaired" in s:
                    c["saved_aligned_checks"] += 1
                    c["saved_unpaired_dets"] += s["aligned_unpaired"]
                    if s["aligned_max_box_diff"] is not None:
                        c["saved_max_box_diff"] = max(c["saved_max_box_diff"], s["aligned_max_box_diff"])
                        c["saved_max_score_diff"] = max(c["saved_max_score_diff"], s["aligned_max_score_diff"])
                for key, idx in (("tp050", 0), ("fp050", 1)):
                    c[f"{key}_ours"][k] = c[f"{key}_ours"].get(k, 0) + s["tp_fp050_ours"][idx]
                    c[f"{key}_saved"][k] = c[f"{key}_saved"].get(k, 0) + s["tp_fp050_saved"][idx]
            r = rec["runs"][k]
            c["topk_tied_boundaries"] += sum(1 for lv in r["levels"] if lv["topk_boundary_tied_candidates"] > 1)
            c["cap_boundary_ties"] += int(r["cap_boundary_tie"])
        ic = rec["intervention_checks"]
        for key in ("noop_exact", "noop_total", "score_only_boxes_unchanged", "score_only_total"):
            c[key] += ic[key]
        c["max_box_roundtrip_px"] = max(c["max_box_roundtrip_px"], ic["max_box_roundtrip_px"])
        for o in rec["objects"]:
            for cand in o["candidates"].values():
                if cand["stage"] == "nms_suppressed":
                    c["suppressed_candidates"] += 1
                    c["suppressor_found"] += cand["suppressor"].get("found", False)
                    c["suppressor_reliable"] += cand["suppressor"].get("reliable", False)
    c["all_pass"] = (c["replay_equals_native"] == 2 * len(records) and c["noop_exact"] == c["noop_total"]
                     and c["score_only_boxes_unchanged"] == c["score_only_total"]
                     and c["max_box_roundtrip_px"] <= ROUNDTRIP_TOL
                     and c["candidate_box_equals_output"] == 2 * len(records))
    return c


def examples(records, k=2):
    out = {}
    for rec in records:
        for o in rec["objects"]:
            ex, sub = explain(o)
            if ex is None or len(out.setdefault(ex, [])) >= k:
                continue
            p = o["correspondence"]["primary"]
            item = {"image_id": rec["image_id"], "ann_id": o["ann_id"], "group": o["group"], "outcome": o["outcome"],
                    "detail": sub, "orig_score": o["orig"]["score"], "resize_score": o["resize"]["score"],
                    "correspondence": {k2: p.get(k2) for k2 in ("status", "relation", "pair_ids", "pair_box_iou", "margin")}}
            if p.get("pair_ids"):
                for side in ("orig", "resize"):
                    c = o["candidates"][p["pair_ids"][side]]
                    item[side] = {k2: c[k2] for k2 in ("id", "level", "gy", "gx", "person_logit", "ctr_logit", "score",
                                                       "iou_target", "stage")}
                ivs = o["interventions"]["primary"]
                item["swaps"] = {n: [ivs["forward"][n].get("success"), ivs["reverse"][n].get("success")]
                                 for n in SINGLES + COMBOS + ["full"] + [r for r, _ in REGION]}
            out[ex].append(item)
    return out


def report(score, ex, run_dir):
    e, t, ck = score["estimates"], score["totals"], score["checks"]

    def f(k, pct=True):
        if k not in e:
            return "n/a"
        p, (lo, hi) = e[k]["point"], e[k]["ci"]
        if isinstance(p, float) and math.isnan(p):
            return "n/a"
        return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    L = [f"# FCOS resize mechanism ({pilot.rel(run_dir)})", "", f"**{score['label']}.** {score['n_images']} images. "
         f"Original-size threshold {score['original_size_threshold']:.6f} (frozen in select__v1). Intervals: 95% paired "
         f"image bootstrap ({score['bootstrap']['n']} resamples). Cohort comparisons are descriptive; swap results are "
         "interventions on the replayed postprocess with everything else held at the recipient run.", "",
         "## Checks", "",
         f"- Replay equals torchvision postprocess (bitwise): {ck['replay_equals_native']}/{2 * ck['images']} runs. "
         f"Explicit forward vs model(): {ck['explicit_vs_model_exact']} exact, max diff {ck['explicit_vs_model_max']:.2e}.",
         f"- No-op swap replays exact: {ck['noop_exact']}/{ck['noop_total']}. Score-only swaps left boxes unchanged: "
         f"{ck['score_only_boxes_unchanged']}/{ck['score_only_total']}. Max box round trip {ck['max_box_roundtrip_px']:.2e} px.",
         f"- Saved-run replay ({ck['saved_available']} runs with a saved record): dets identical "
         f"{ck['saved_dets_identical']}, 0.50 TP/FP equal {ck['saved_tp_fp_equal']}, assignments equal "
         f"{ck['saved_match_equal']}. Order-free pairing checks recorded for {ck['saved_aligned_checks']} runs"
         + (f", max box diff {ck['saved_max_box_diff']:.2e} px, max score diff {ck['saved_max_score_diff']:.2e}, "
            f"unpaired detections {ck['saved_unpaired_dets']}" if ck["saved_aligned_checks"] else "")
         + f". 0.50 TP ours {ck['tp050_ours']} vs saved {ck['tp050_saved']}; FP ours "
         f"{ck['fp050_ours']} vs saved {ck['fp050_saved']}.",
         f"- NMS-suppressed recorded candidates: {ck['suppressed_candidates']}; suppressor found "
         f"{ck['suppressor_found']}, reliable {ck['suppressor_reliable']}. Top-k boundaries with tied scores: "
         f"{ck['topk_tied_boundaries']}; cap-boundary ties: {ck['cap_boundary_ties']}.", "",
         "## Who is recovered (descriptive)", "",
         f"Low-confidence cohort: {t.get('low_conf_n', 0)} people. Resize only {t.get('low_conf_resize_only', 0)}, "
         f"threshold only {t.get('low_conf_threshold_only', 0)}, both {t.get('low_conf_both', 0)}, neither "
         f"{t.get('low_conf_neither', 0)}. Resize minus threshold recovered: "
         f"{f('low_conf_resize_minus_threshold_recovered')}. Baseline misses (diagnostic): {t.get('miss_n', 0)}, "
         f"resize-recovered {t.get('miss_resize_recovered', 0)}.", "",
         "| All images, per image | Resize − baseline | Threshold − baseline | Resize − threshold |", "|---|---:|---:|---:|",
         f"| Correct detections ≥ op. point | {f('d_tp_resize_minus_baseline', False)} | "
         f"{f('d_tp_threshold_minus_baseline', False)} | {f('d_tp_resize_minus_threshold', False)} |",
         f"| False positives | {f('d_fp_resize_minus_baseline', False)} | {f('d_fp_threshold_minus_baseline', False)} | "
         f"{f('d_fp_resize_minus_threshold', False)} |",
         f"| Lost confident matches | {f('lost_resize_per_image', False)} | {f('lost_threshold_per_image', False)} | |", "",
         f"Totals: TP baseline {t.get('tp_baseline')}, resize {t.get('tp_resize')}, threshold {t.get('tp_threshold')}; "
         f"FP {t.get('fp_baseline')}, {t.get('fp_resize')}, {t.get('fp_threshold')}; lost {t.get('lost_resize')} "
         f"(resize), {t.get('lost_threshold')} (threshold).", "",
         "## Correspondence coverage (primary rule)", "",
         "Defensible classes (left of `ambiguous`) enter the intervention tables; every class keeps its count here.", "",
         "| Group / outcome | Total | " + " | ".join(COVERAGE_CLASSES) + " |",
         "|---|---:|" + "---:|" * len(COVERAGE_CLASSES)]
    for key in sorted(score["coverage_primary"]):
        c = score["coverage_primary"][key]
        unknown = set(c) - set(COVERAGE_CLASSES)
        if unknown:
            raise SystemExit(f"coverage classes missing from the report: {unknown}")
        L.append(f"| {key} | {sum(c.values())} | " + " | ".join(str(c.get(k, 0)) for k in COVERAGE_CLASSES) + " |")
    s = score["sensitivity"]
    L += ["", f"Sensitivity (box rule): same pair as primary for {s['pairs_identical']}/{s['n']} objects; explanation "
          f"agrees for {s['explanation_agreement_recovered']}/{s['n_recovered']} resize-recovered objects. "
          f"Coverage: {score['coverage_sensitivity']}.", "", "## Interventions on defensible pairs", "",
          "Forward: resized values transplanted into the original run (success = the person is matched at ≥ 0.50). "
          "Reverse: original values put back into the 1.20x run (undo = no longer matched at ≥ 0.50).", ""]
    for key, tab in sorted(score["interventions"].items()):
        recovered = key.endswith("|resize_recovered")
        fcol = "Forward rescue" if recovered else "Forward matched ≥ 0.50"
        rcol = "Reverse undo" if recovered else "Reverse matched ≥ 0.50"
        L += [f"**{key}** (n = {tab[0]['n']})", "", f"| Swap | {fcol} | {rcol} | Δ aligned score (fwd / rev) | "
              "Δ aligned IoU (fwd / rev) | Rescued by another candidate (fwd) | Kept by another candidate (rev) | "
              "Touches other classes (fwd) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        byname = {}
        for r in tab:
            byname.setdefault(r["intervention"], {})[r["direction"]] = r
        for name in ALL_IV:
            if name not in byname:
                continue
            fw, rv = byname[name]["forward"], byname[name]["reverse"]
            if not fw["applicable"] and not rv["applicable"]:
                L.append(f"| {name} | not applicable | | | | | | |")
                continue

            def num(x):
                return "–" if x is None else f"{x:+.3f}"
            rcell = rv["undo"] if recovered else rv["success"]
            L.append(f"| {name} | {fw['success']}/{fw['applicable']} | {rcell}/{rv['applicable']} | "
                     f"{num(fw['mean_d_aligned_score'])} / {num(rv['mean_d_aligned_score'])} | "
                     f"{num(fw['mean_d_aligned_iou'])} / {num(rv['mean_d_aligned_iou'])} | "
                     f"{fw['success_with_different_winner']} | {rv['success_with_different_winner']} | "
                     f"{fw['swaps_touching_other_classes']} |")
        L.append("")
    L += [f"Defensible resize-recovered low-confidence people (any location relation): {t.get('low_conf_def_rec', 0)}. "
          "Fractions with 95% intervals; decisive = sufficient forward and necessary reverse, at the candidate or "
          "region (non-exclusive across factors):", "",
          "| Factor set | Forward rescue (candidate) | Reverse undo (candidate) | Forward rescue (region) | "
          "Reverse undo (region) | Decisive |", "|---|---:|---:|---:|---:|---:|"]
    for name in SINGLES + COMBOS + ["full"]:
        reg = f"region_{name}" if f"region_{name}" in dict(REGION) else None
        L.append(f"| {name} | {f(f'low_conf_forward_rescue_{name}')} | {f(f'low_conf_reverse_undo_{name}')} | "
                 f"{f(f'low_conf_forward_rescue_{reg}') if reg else '–'} | "
                 f"{f(f'low_conf_reverse_undo_{reg}') if reg else '–'} | {f(f'low_conf_decisive_{name}')} |")
    L += ["", "## Mechanism (decision rule applied to resize-recovered people)", "", score["decision_rule"], ""]
    for g in ("low_conf", "miss"):
        L.append(f"- **{g}** (resize-recovered {t.get(f'{g}_resize_recovered', 0)}): " + "; ".join(
            f"{ex} {t.get(f'{g}_ex_{ex}', 0)} ({f(f'{g}_explanation_{ex}')})" for ex in EXPLANATIONS))
    L += [f"- Details: {json.dumps(score['explanation_details'])}", "", "## Examples", ""]
    for exn, items in ex.items():
        for it in items:
            L.append(f"- **{exn}** — image {it['image_id']}, ann {it['ann_id']} ({it['group']}, {it['outcome']}, "
                     f"{it['detail']}): score {it['orig_score']} → {it['resize_score']}; correspondence "
                     f"{it['correspondence']['status']}/{it['correspondence']['relation']}" +
                     (f"; orig {it['orig']['id']} logit {it['orig']['person_logit']:.2f} ctr {it['orig']['ctr_logit']:.2f}"
                      f" ({it['orig']['stage']}), resize {it['resize']['id']} logit {it['resize']['person_logit']:.2f} "
                      f"ctr {it['resize']['ctr_logit']:.2f} ({it['resize']['stage']}); swaps [fwd success, rev success] "
                      f"{it['swaps']}" if "orig" in it else ""))
    L += ["", "## Stage census of anchors (descriptive)", "", f"{json.dumps(score['stage_census'])}", ""]
    return L


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def finish_score(run_dir, man, records, n_boot, seed, label, suffix=""):
    score, rows, pim = score_records(man, records, n_boot, seed, label)
    score.update({"run": pilot.rel(run_dir), "manifest_sha256": pilot.sha(run_dir / "manifest.json"),
                  "shards_sha256": digest_of_shards(run_dir), "code_sha256": code_hashes(), "created": pilot.now()})
    ex = examples(records)
    score["examples"] = ex
    write_csv(run_dir / f"objects{suffix}.csv", rows)
    write_csv(run_dir / f"per_image{suffix}.csv", pim)
    pilot.write_new(run_dir / f"score{suffix}.json", score)
    lines = report(score, ex, run_dir)
    (run_dir / f"report{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    return score


# ------------------------------------------------------------------------------------------------ synthetic tests
def synthetic_run(name, scale, orig_hw=(100, 200), K=3, floor=0.05, topk=1000, cap=100, nms=0.6):
    f = 2.0 * scale
    input_hw = (int(orig_hw[0] * f), int(orig_hw[1] * f))
    pad = tuple(int(math.ceil(s / 16) * 16) for s in input_hw)
    shapes = [(pad[0] // 8, pad[1] // 8), (pad[0] // 16, pad[1] // 16)]
    cls, ctr, reg, anc = [], [], [], []
    for (h, w), s in zip(shapes, (8, 16)):
        n = h * w
        cls.append(torch.full((n, K), -10.0))
        ctr.append(torch.full((n, 1), -10.0))
        reg.append(torch.full((n, 4), 0.5))
        sy, sx = pad[0] // h, pad[1] // w
        cy, cx = torch.meshgrid(torch.arange(h) * sy, torch.arange(w) * sx, indexing="ij")
        c = torch.stack([cx.flatten(), cy.flatten(), cx.flatten(), cy.flatten()], 1).float()
        anc.append(c + torch.tensor([-s / 2, -s / 2, s / 2, s / 2]))
    return Run(name, cls, ctr, reg, anc, shapes, pad, input_hw, orig_hw, det_utils.BoxLinearCoder(True), floor, topk,
               nms, cap)


def plant(run, l, gy, gx, person_logit, ctr_logit, box_orig, other=None):
    """Place a candidate at cell (gy, gx): logits and a regression that decodes to box_orig (original coordinates)."""
    W = run.shapes[l][1]
    loc = gy * W + gx
    run.cls[l][loc, PERSON] = person_logit
    if other is not None:
        run.cls[l][loc, 2] = other
    run.ctr[l][loc, 0] = ctr_logit
    b = run.from_orig(torch.tensor([box_orig], dtype=torch.float32))[0]
    a = run.anc[l][loc]
    cx, cy, s = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2, a[2] - a[0]
    run.reg[l][loc] = torch.tensor([(cx - b[0]) / s, (cy - b[1]) / s, (b[2] - cx) / s, (b[3] - cy) / s])
    run.decoded[l] = run.box_coder.decode(run.reg[l], run.anc[l])
    run._base.clear()
    return (l, loc)


def logit(p):
    return math.log(p / (1 - p))


def synthetic_tests():
    fails, out = [], {}
    sig = lambda x: 1 / (1 + math.exp(-x))
    # ---- 1. score-factor swaps and faithful class handling
    O, R = synthetic_run("orig", 1.0), synthetic_run("resize", 1.2)
    person = [40, 20, 60, 70]
    ko = plant(O, 0, 5, 10, logit(0.3), logit(0.6), person, other=logit(0.5))
    kr = plant(R, 0, 6, 12, logit(0.7), logit(0.8), [39, 19, 61, 71])
    trO, trR = replay(O), replay(R)
    noop_ok = exact_equal(trO.outputs(), native_postprocess(O)) and exact_equal(trR.outputs(), native_postprocess(R))
    v = donor_values(R, kr, O)
    t_cls = replay(O, {ko: {"cls": v["cls"]}})
    t_ctr = replay(O, {ko: {"ctr": v["ctr"]}})
    exp_cls = math.sqrt(0.7 * 0.6)
    exp_ctr = math.sqrt(0.3 * 0.8)
    other0, other_ctr = trO.score(*ko, 2), t_ctr.score(*ko, 2)
    out["score_factor_swaps"] = {
        "noop_equals_native": noop_ok,
        "cls_swap_score": t_cls.score(*ko), "expected_cls": exp_cls,
        "ctr_swap_score": t_ctr.score(*ko), "expected_ctr": exp_ctr,
        "cls_swap_other_class_unchanged": t_cls.score(*ko, 2) == other0,
        "ctr_swap_other_class_moves": abs(other_ctr - math.sqrt(0.5 * 0.8)) < 1e-6,
        "other_class_touched_count": {"cls": other_class_touched(trO, t_cls, ko, ("cls",)),
                                      "ctr": other_class_touched(trO, t_ctr, ko, ("ctr",))},
        "score_only_boxes_unchanged": raw_boxes_unchanged(trO, t_cls) and raw_boxes_unchanged(trO, t_ctr)
        and torch.equal(t_cls.box_orig(*ko), trO.box_orig(*ko))}
    s1 = out["score_factor_swaps"]
    if not (noop_ok and abs(s1["cls_swap_score"] - exp_cls) < 1e-6 and abs(s1["ctr_swap_score"] - exp_ctr) < 1e-6
            and s1["cls_swap_other_class_unchanged"] and s1["ctr_swap_other_class_moves"]
            and s1["other_class_touched_count"] == {"cls": 0, "ctr": 1} and s1["score_only_boxes_unchanged"]):
        fails.append("score-factor swaps")
    # ---- 2. box-coordinate transfer through original coordinates (odd size: non-exact resize ratios)
    O, R = synthetic_run("orig", 1.0, orig_hw=(97, 203)), synthetic_run("resize", 1.2, orig_hw=(97, 203))
    ko = plant(O, 0, 5, 10, logit(0.3), logit(0.6), [40.3, 20.7, 60.1, 70.9])
    kr = plant(R, 0, 6, 12, logit(0.7), logit(0.8), [39.2, 19.4, 61.6, 71.3])
    trO = replay(O)
    v = donor_values(R, kr, O)
    t_box = replay(O, {ko: {"box": v["box"]}})
    err = float((t_box.box_orig(*ko) - v["donor_box_orig"]).abs().max())
    m_box = {"input_hw": [list(O.input_hw), list(R.input_hw)], "final_box_err_px": err, "roundtrip_px": v["roundtrip_px"],
             "score_unchanged": t_box.score(*ko) == trO.score(*ko)}
    vr = donor_values(O, ko, R)
    t_back = replay(R, {kr: {"box": vr["box"]}})
    m_box["reverse_err_px"] = float((t_back.box_orig(*kr) - vr["donor_box_orig"]).abs().max())
    # clipped edge case: a donor box beyond the image
    ke = plant(R, 0, 2, 1, logit(0.7), logit(0.8), [-5, -3, 30, 40])
    ve = donor_values(R, ke, O)
    m_box["clipped_roundtrip_px"] = ve["roundtrip_px"]
    m_box["clipped_box_orig"] = [round(float(x), 4) for x in ve["donor_box_orig"]]
    m_box["changed_box_in_recipient"] = not torch.equal(t_box.box_orig(*ko), trO.box_orig(*ko))
    # stress: random boxes and image sizes through 1.20x input -> original -> original input -> original
    g = torch.Generator().manual_seed(0)
    worst, nonzero = 0.0, 0
    for _ in range(200):
        h, w = (int(x) for x in torch.randint(200, 640, (2,), generator=g))
        ino = tuple(int(s * min(800 / min(h, w), 1333 / max(h, w))) for s in (h, w))
        inr = tuple(int(s * min(960 / min(h, w), 1599.6 / max(h, w))) for s in (h, w))
        b = torch.rand(20, 4, generator=g) * torch.tensor([inr[1], inr[0], inr[1], inr[0]])
        b = torch.cat([b[:, :2].minimum(b[:, 2:]), b[:, :2].maximum(b[:, 2:])], 1)
        o = resize_boxes(b, inr, (h, w))
        e = float((resize_boxes(resize_boxes(o, (h, w), ino), ino, (h, w)) - o).abs().max())
        worst, nonzero = max(worst, e), nonzero + (e > 0)
    m_box["stress_max_roundtrip_px"], m_box["stress_nonzero_cases"] = worst, nonzero
    if worst > ROUNDTRIP_TOL:
        fails.append("box round-trip stress")
    out["box_transfer"] = m_box
    if (max(err, m_box["reverse_err_px"], v["roundtrip_px"], ve["roundtrip_px"]) > ROUNDTRIP_TOL
            or not m_box["score_unchanged"] or not m_box["changed_box_in_recipient"]
            or min(ve["donor_box_orig"][:2]) < 0):
        fails.append("box transfer")
    # ---- 3. correspondence
    O, R = synthetic_run("orig", 1.0), synthetic_run("resize", 1.2)
    # resized L0 cell (gy=6, gx=12): input center (96, 48) -> original (40, 20) -> original input (80, 40) = cell (5, 10)
    kr = plant(R, 0, 6, 12, logit(0.7), logit(0.8), [30, 5, 50, 35])
    ko = plant(O, 0, 5, 10, logit(0.4), logit(0.6), [31, 6, 51, 36])
    trO, trR = replay(O), replay(R)
    c_exact = build_pair({"orig": O, "resize": R}, {"orig": trO, "resize": trR}, ko, kr, "primary")
    # resized cell gx=15: original x = 120/2.4 = 50 -> original input 100 -> 12.5 cells: equidistant
    kr2 = plant(R, 0, 6, 15, logit(0.7), logit(0.8), [40, 5, 60, 35])
    trR = replay(R)
    c_tie = build_pair({"orig": O, "resize": R}, {"orig": trO, "resize": trR}, ko, kr2, "primary")
    # the same tie resolved toward the original winner (annotation-defined), then by box IoU
    O4 = synthetic_run("orig", 1.0)
    kw = plant(O4, 0, 5, 13, logit(0.4), logit(0.6), [41, 6, 61, 36])
    plant(O4, 0, 5, 12, logit(0.3), logit(0.6), [40, 5, 60, 35])
    c_win = build_pair({"orig": O4, "resize": R}, {"orig": replay(O4), "resize": trR}, kw, kr2, "primary")
    c_boxtie = build_pair({"orig": O4, "resize": R}, {"orig": replay(O4), "resize": trR}, None, kr2, "primary")
    # cross-level: resized winner at L1 cell (4, 6): input (96, 64) -> original (40, 26.7) -> original input (80, 53.3)
    # -> original L1 (stride 16) cell coordinates (x 5.0, y 3.33): nearest (3, 5), margin 0.33
    kr3 = plant(R, 1, 4, 6, logit(0.7), logit(0.8), [30, 5, 50, 35])
    plant(O, 1, 3, 5, logit(0.4), logit(0.6), [31, 6, 51, 36])
    trR, trO = replay(R), replay(O)
    c_cross = build_pair({"orig": O, "resize": R}, {"orig": trO, "resize": trR}, ko, kr3, "primary")
    # no comparable box: original counterpart predicts a far box
    O2 = synthetic_run("orig", 1.0)
    plant(O2, 0, 5, 10, logit(0.4), logit(0.6), [150, 60, 190, 95])
    c_nobox = build_pair({"orig": O2, "resize": R}, {"orig": replay(O2), "resize": replay(R)}, None, kr, "primary")
    # box rule picks the neighbour whose box matches better
    O3 = synthetic_run("orig", 1.0)
    plant(O3, 0, 5, 10, logit(0.4), logit(0.6), [10, 5, 25, 35])
    plant(O3, 0, 5, 11, logit(0.4), logit(0.6), [30, 5, 50, 35])
    c_box = build_pair({"orig": O3, "resize": R}, {"orig": replay(O3), "resize": replay(R)}, None, kr, "sensitivity")
    W0 = O.shapes[0][1]
    out["correspondence"] = {
        "exact": {k: c_exact[k] for k in ("status", "relation", "key", "distance", "n_center_tied")},
        "equidistant": {k: c_tie[k] for k in ("status", "key", "distance", "n_center_tied", "box_tie_gap")},
        "tie_to_original_winner": {k: c_win[k] for k in ("status", "relation", "key", "chosen_by", "annotation_influence")},
        "tie_by_box": {k: c_boxtie[k] for k in ("status", "key", "chosen_by", "box_tie_gap")},
        "cross_level": {k: c_cross[k] for k in ("status", "relation", "key", "distance")},
        "no_comparable_box": {k: c_nobox[k] for k in ("status", "pair_box_iou")},
        "box_rule": {k: c_box[k] for k in ("status", "key", "pair_box_iou")}}
    if not (c_exact["status"] == "defensible" and c_exact["relation"] == "same_location" and c_exact["distance"] < 1e-6
            and c_tie["status"] == "ambiguous" and c_tie["n_center_tied"] == 2
            and c_win["chosen_by"] == "center_tie_original_winner" and c_win["relation"] == "same_location"
            and c_win["status"] == "defensible" and c_boxtie["chosen_by"] == "center_tie_box"
            and c_boxtie["key"] == [0, 5 * W0 + 12] and c_boxtie["status"] == "defensible"
            and c_cross["relation"] == "cross_level" and c_cross["status"] == "defensible"
            and c_cross["key"] == [1, 3 * O.shapes[1][1] + 5]
            and c_nobox["status"] == "no_comparable_box" and c_box["key"] == [0, 5 * W0 + 11]
            and c_box["status"] == "defensible"):
        fails.append("correspondence")
    # ---- 4. suppression with two nearby people, rematching after a swap
    O = synthetic_run("orig", 1.0)
    A, B = [20, 20, 60, 100], [28, 20, 68, 100]          # annotation IoU 0.667 > NMS 0.6
    anns = [{"ann": 1, "bbox": A, "area": 3200, "crowd": 0}, {"ann": 2, "bbox": B, "area": 3200, "crowd": 0}]
    kA = plant(O, 0, 7, 5, logit(0.8), logit(0.8), A)
    kB = plant(O, 0, 7, 6, logit(0.45), logit(0.45), B)
    tr = replay(O)
    m = match(tr, anns)
    stB = tr.stage(*kB)
    raised = replay(O, {kB: {"cls": logit(0.95), "ctr": logit(0.95)}})
    m2 = match(raised, anns)
    stA2 = raised.stage(*kA)
    removed = replay(O, remove={(kA[0], kA[1], PERSON)})
    m3 = match(removed, anns)
    out["suppression"] = {
        "B_stage": stB["stage"], "B_suppressor": stB.get("suppressor"), "A_target": target(m, 0), "B_target": target(m, 1),
        "after_swap_A_stage": stA2["stage"], "after_swap_A_suppressor_loc": stA2.get("suppressor", {}).get("loc"),
        "after_swap_targets": [target(m2, 0), target(m2, 1)], "oracle_remove_A_B_target": target(m3, 1)}
    s4 = out["suppression"]
    if not (stB["stage"] == "nms_suppressed" and stB["suppressor"]["loc"] == kA[1] and stB["suppressor"]["reliable"]
            and s4["A_target"]["success"] and not s4["B_target"]["matched"]
            and stA2["stage"] == "nms_suppressed" and s4["after_swap_A_suppressor_loc"] == kB[1]
            and not s4["after_swap_targets"][0]["matched"] and s4["after_swap_targets"][1]["success"]
            and s4["oracle_remove_A_B_target"]["matched"] and not s4["oracle_remove_A_B_target"]["success"]):
        fails.append("suppression with two nearby people")
    # ---- 5. top-k and cap stages reproduce the native postprocess
    O = synthetic_run("orig", 1.0, topk=2, cap=2)
    ks = [plant(O, 0, 3, 3 + 2 * i, logit(0.9 - 0.1 * i), logit(0.9), [10 + 25 * i, 10, 30 + 25 * i, 50]) for i in range(3)]
    k1 = plant(O, 1, 4, 4, logit(0.75), logit(0.9), [150, 10, 180, 60])
    tr = replay(O)
    stages = [tr.stage(*k)["stage"] for k in ks] + [tr.stage(*k1)["stage"]]
    nat_ok = exact_equal(tr.outputs(), native_postprocess(O))
    out["stages"] = {"stages": stages, "native_equal": nat_ok}
    if not (nat_ok and stages == ["final", "final", "topk_removed", "cap_removed"]):
        fails.append("top-k and cap stages")
    # ---- 6. decision rule, one hand-built record per branch
    def obj(status="defensible", rel="same_location", fwd=(), rev_keep=(), all_keep=False, shift=None):
        names = [n for n, _ in INTERVENTIONS] + [n for n, _ in REGION]
        ivs = {"forward": {n: {"success": n in fwd} for n in names},
               "reverse": {n: {"success": all_keep or n in rev_keep or n == "noop"} for n in names}}
        return {"resize_recovered": True, "interventions": {"primary": ivs},
                "correspondence": {"primary": {"status": status, "relation": rel, "shift_cells": shift}}}
    cases = {
        "classification": (obj(fwd=("cls", "cls+ctr", "full")), "classification"),
        "centerness_region": (obj(fwd=("region_ctr",), rev_keep=tuple(n for n, _ in INTERVENTIONS if n != "ctr")
                                  + tuple(n for n, _ in REGION)), "centerness"),
        "redundant_singles": (obj(fwd=("cls", "ctr")), "joint_or_unresolved"),
        "combination": (obj(fwd=("cls+ctr", "full")), "joint_or_unresolved"),
        "context": (obj(), "survival_change"),
        "redundant_resized": (obj(fwd=("full",), all_keep=True), "joint_or_unresolved"),
        "shift": (obj(rel="same_level_shift", shift=1, fwd=("cls",)), "survival_change"),
        "no_original_candidate": (obj(rel="no_original_anchor", fwd=("box",)), "geometry_or_new_candidate"),
        "newly_viable": (obj(status="no_comparable_box"), "geometry_or_new_candidate"),
        "ambiguous": (obj(status="ambiguous"), "joint_or_unresolved")}
    got = {k: explain(o) for k, (o, _) in cases.items()}
    out["decision_rule"] = {k: list(v) for k, v in got.items()}
    if any(got[k][0] != want for k, (_, want) in cases.items()) or got["shift"][1] != "same_level_shift:1|decisive:cls" \
            or got["context"][1] != "context:original_competitors_block" \
            or got["redundant_resized"][1] != "redundant_resized_candidates":
        fails.append("decision rule")
    # ---- 7. pilot matcher check is reused unchanged
    out["pilot_matching_check"] = pilot.matching_check()
    if not out["pilot_matching_check"]["pass"]:
        fails.append("pilot matching check")
    out["failures"], out["pass"] = fails, not fails
    return out


# ------------------------------------------------------------------------------------------------ commands
def device_of(args):
    return torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))


def tuning_registry():
    return json.loads(TUNING_REGISTRY.read_text())["image_ids"]


def check_tuning(ids):
    coco, all_ids, pos, _ = pilot.coco_and_order()
    pilot.tuning_ids(coco, all_ids, pos, ids, None)          # raises on IDs outside [0:500] or ineligible
    reg = set(tuning_registry())
    outside = [i for i in ids if i not in reg]
    if outside:
        raise SystemExit(f"IDs outside the registered 277 tuning IDs: {outside}")
    return ids


def smoke_ids(n):
    """First tuning images (registry order) with a resize-recovered cohort person, a non-recovered one and a miss
    whose candidate was removed in postprocessing, from the saved tuning rows."""
    order = tuning_registry()
    rank = {i: k for k, i in enumerate(order)}
    rows = list(csv.DictReader(open(SAVED_TUNING / "cohort_rows.csv")))
    rows = [r for r in rows if r["arm"] == ARM["resize"]]
    miss = list(csv.DictReader(open(SAVED_TUNING / "miss_rows.csv")))
    picks = []
    for pool in ([int(r["image_id"]) for r in rows if r["status"] == "recovered"],
                 [int(r["image_id"]) for r in rows if r["status"] != "recovered"],
                 [int(r["image_id"]) for r in miss if r["kind"] == "candidate_removed_in_postprocess"]):
        for i in sorted(set(pool), key=rank.get):
            if i not in picks:
                picks.append(i)
                break
    return picks[:n]


def cmd_test(args):
    res = synthetic_tests()
    print(json.dumps(res, indent=1, default=str))
    if not res["pass"]:
        raise SystemExit("Synthetic tests failed")


def cmd_smoke(args):
    device = torch.device(args.device or "cpu")
    syn = synthetic_tests()
    print(json.dumps({"synthetic": syn["failures"], "pass": syn["pass"]}))
    if not syn["pass"]:
        raise SystemExit("Synthetic tests failed")
    ids = check_tuning(args.ids or smoke_ids(args.limit))
    run_dir = Path(args.out) if args.out else OUT / f"smoke__{args.tag}"
    man = run_trace(run_dir, "smoke", ids, args, device, SAVED_TUNING)
    man, records, missing = load_run(run_dir)
    score = finish_score(run_dir, man, records, args.n_boot, 0, "Smoke on tuning images (not a result)")
    if not score["checks"]["all_pass"]:
        raise SystemExit(f"Smoke checks failed: {score['checks']}")
    sizes = sum(p.stat().st_size for p in (run_dir / "shards").glob("*.json.gz"))
    print(f"Smoke passed. Shards {sizes / 1024:.0f} KiB for {len(ids)} images "
          f"(~{sizes / len(ids) * 277 / 2**20:.1f} MiB projected for 277).")


def cmd_trace(args):
    device = device_of(args)
    ids = check_tuning(args.ids or tuning_registry())
    if args.limit:
        ids = ids[: args.limit]
    run_dir = OUT / f"trace__{args.tag}"
    run_trace(run_dir, "trace", ids, args, device, SAVED_TUNING,
              {"selection": "registered 277 tuning IDs (fcos_aug/discovery__v1)" if not args.ids else "explicit tuning IDs"})
    print(f"Trace complete: {pilot.rel(run_dir)}")


def cmd_score(args):
    run_dir = Path(args.run)
    man, records, missing = load_run(run_dir)
    if man["stage"] not in ("trace", "smoke"):
        raise SystemExit("score reads a trace or smoke run; evaluation is scored by `evaluate`")
    if missing and not args.allow_partial:
        raise SystemExit(f"{len(missing)} images not traced yet; finish the trace or pass --allow-partial")
    if man["code_sha256"] != code_hashes() and not args.allow_code_change:
        raise SystemExit("Code changed since the trace; rerun under a fresh tag or pass --allow-code-change")
    label = ("Discovery on tuning images" if not missing else f"PARTIAL discovery ({len(records)}/{len(man['image_ids'])})")
    finish_score(run_dir, man, records, args.n_boot, args.seed, label, suffix=args.suffix or "")


def cmd_lock(args):
    out = OUT / f"lock__{args.tag}.json"
    run_dir = Path(args.run)
    man, records, missing = load_run(run_dir)
    if man["stage"] != "trace" or missing:
        raise SystemExit("lock needs a complete tuning trace")
    if not (run_dir / "score.json").exists():
        raise SystemExit("score the tuning trace first")
    if man["code_sha256"] != code_hashes():
        raise SystemExit("code changed since the tuning trace")
    score = json.loads((run_dir / "score.json").read_text())
    if not score["checks"]["all_pass"]:
        raise SystemExit("tuning checks did not pass")
    lock = {"created": pilot.now(), "tag": args.tag, "note": args.note,
            "hypotheses": {ex: h for ex, h in zip(EXPLANATIONS, [
                "stronger person-logit evidence for the same candidate (cls swap decisive both ways)",
                "higher centerness for the same candidate (ctr swap decisive both ways)",
                "better box for the same candidate, or a location whose box is newly viable",
                "a different candidate survives ranking or suppression (location/level change or blocking competitors)",
                "only combinations are decisive, results are asymmetric, or correspondence is unresolved"])},
            "decision_rule": DECISION_RULE, "correspondence": CORRESPONDENCE,
            "interventions": ALL_IV,
            "denominators": {"cohort": f"non-crowd person, original greedy match at IoU >= 0.5 with score in {list(BAND)}",
                             "misses": "non-crowd person without an original match at the 0.05 floor (diagnostic)",
                             "explanations": "resize-recovered people (1.20x match >= 0.50), every correspondence status",
                             "interventions": "defensible pairs, by correspondence class and recovery outcome"},
            "metrics": ["low-confidence outcome counts (resize only / threshold only / both / neither)",
                        "explanation fractions with 95% paired image-bootstrap intervals",
                        "forward-rescue and reverse-undo fractions per swap",
                        "per-image TP, FP and lost confident matches for resize at 0.50 and the frozen threshold"],
            "operating_threshold": OP, "band": list(BAND), "original_size_threshold": man["settings"]["original_size_threshold"],
            "select_sha256": man["settings"]["select_sha256"], "bootstrap": {"n": args.n_boot, "level": 0.95, "seed": args.seed},
            "code_sha256": code_hashes(), "weights_sha256": man["settings"]["weights_sha256"],
            "tuning": {"run": pilot.rel(run_dir), "manifest_sha256": pilot.sha(run_dir / "manifest.json"),
                       "shards_sha256": digest_of_shards(run_dir), "score_sha256": pilot.sha(run_dir / "score.json"),
                       "image_ids_sha256": man["image_ids_sha256"]},
            "evaluation_cohort": {"registration": pilot.rel(REGISTRATION), "registration_sha256": pilot.sha(REGISTRATION),
                                  "label": "retrospective follow-up: these 300 images were scored for the locked 1.20x "
                                           "test and the threshold comparison", "opened_for_this_study": False}}
    pilot.write_new(out, lock)
    print(f"Saved {pilot.rel(out)}")


def cmd_evaluate(args):
    lock_path = Path(args.lock)
    lock = json.loads(lock_path.read_text())
    run_dir = OUT / f"evaluation__{args.tag}"
    if (run_dir / "score.json").exists():
        raise SystemExit(f"{pilot.rel(run_dir)} is already scored")
    problems = []
    if lock["code_sha256"] != code_hashes():
        problems.append("code changed since lock")
    if pilot.sha(SELECT) != lock["select_sha256"]:
        problems.append("threshold selection changed")
    if pilot.sha(REGISTRATION) != lock["evaluation_cohort"]["registration_sha256"]:
        problems.append("registration changed")
    tun = REPO / lock["tuning"]["run"]
    if digest_of_shards(tun) != lock["tuning"]["shards_sha256"] or pilot.sha(tun / "score.json") != lock["tuning"]["score_sha256"]:
        problems.append("tuning records changed")
    if problems:
        raise SystemExit("Refusing: " + "; ".join(problems))
    reg = json.loads(REGISTRATION.read_text())
    ids = reg["image_ids"]
    if audit_tools.ids_sha(ids) != reg["image_ids_sha256"]:
        raise SystemExit("registration IDs do not match their hash")
    if set(ids) & set(tuning_registry()):
        raise SystemExit("registered images overlap tuning")
    coco, all_ids, pos, _ = pilot.coco_and_order()
    a, b = pilot.EVAL_CANDIDATE
    if any(not a <= pos[i] < b for i in ids):
        raise SystemExit("registered IDs outside [500:1500]")
    if args.dry_run:
        print(f"Dry run: lock valid; would trace {len(ids)} registered images into {pilot.rel(run_dir)} "
              f"(IDs SHA-256 {reg['image_ids_sha256'][:12]}). No evaluation image or record was opened.")
        return
    device = device_of(args)
    run_trace(run_dir, "evaluation", ids, args, device, SAVED_EVAL,
              {"lock": pilot.rel(lock_path), "lock_sha256": pilot.sha(lock_path)})
    man, records, missing = load_run(run_dir)
    if missing:
        raise SystemExit(f"{len(missing)} images missing")
    bs = lock["bootstrap"]
    finish_score(run_dir, man, records, bs["n"], bs["seed"],
                 "Retrospective follow-up on 300 previously scored FCOS evaluation images (locked rule)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("test", help="synthetic tests only")
    p.set_defaults(fn=cmd_test)
    p = sub.add_parser("smoke")
    p.add_argument("--tag", required=True)
    p.add_argument("--device")
    p.add_argument("--ids", type=int, nargs="*")
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--out", help="output directory (e.g. a scratch path); default research/audit/fcos_mechanism/smoke__TAG")
    p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("trace")
    p.add_argument("--tag", required=True)
    p.add_argument("--device")
    p.add_argument("--ids", type=int, nargs="*")
    p.add_argument("--limit", type=int)
    p.set_defaults(fn=cmd_trace)
    p = sub.add_parser("score")
    p.add_argument("--run", required=True)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--suffix")
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--allow-code-change", action="store_true")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("lock")
    p.add_argument("--tag", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_lock)
    p = sub.add_parser("evaluate")
    p.add_argument("--tag", required=True)
    p.add_argument("--lock", required=True)
    p.add_argument("--device")
    p.add_argument("--dry-run", action="store_true", help="validate the lock and registration, then stop")
    p.set_defaults(fn=cmd_evaluate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
