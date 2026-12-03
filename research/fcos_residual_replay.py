"""Retrospective expanded-support replay of the 22 FCOS resize-only residual-miss person-offset cases.

Retrospective analysis of previously scored images. The cases come from two completed locked runs, read without
change: the C5-route gap trace (`fcos_fpn_route_gap_eval/trace__v1`) and the native scale × translation sweep
(`fcos_scale_shift_eval/evaluation__v1`). A case is a resize-only person at one offset of (−8,0), (0,0), (+8,0) where

  1. the native 1.00x recipient missed (no match at score >= 0.50, IoU >= 0.50),
  2. exact donor person logits on the selected P3/P4 cells still missed (route-gap arm `whole_native`, which
     reproduces the donor logits exactly), and
  3. the native 1.20x fixed-canvas zoom at the same offset succeeded.

Coverage groups follow the residual miss audit: the donor's winning cell is outside the replay support (on P3/P4 or
on P5+), or inside it, with every localized replayed cell scoring below 0.50 using donor logits and recipient
centerness. Handoff counts are 22 = 5 + 5 + 12 and are verified before any image is opened.

Arms (the 1.00x and 1.20x renders share the identical canvas, input size, padded grid and anchors):

  recipient       native 1.00x outputs (no change)
  orig_logit      donor person logits on the original P3/P4 support (reproduces the route-gap result)
  exp_logit       donor person logits on the expanded support
  exp_logit_ctr   + donor centerness on the expanded support
  exp_logit_box   + donor box regression (decoded geometry) on the expanded support
  exp_all         all three on the expanded support

Expanded support = Chebyshev radius-1 (3x3) dilation, on each cell's own level, of the original support plus the
donor's native winning cell, clipped to the grid and to anchors inside the unpadded input. Non-person logits are
never changed. Centerness and box geometry are per-location quantities in FCOS, shared by every class at that
location; changing them also changes non-person scores and boxes there (counted, never used for matching).

Box convention. The head predicts (l, t, r, b) distances from the anchor center, normalized by the anchor size
(torchvision BoxLinearCoder, normalize_by_size=True). Decoding gives pre-clip (x1, y1, x2, y2) in resized-input
pixels; postprocessing clips to the input size and rescales to original-image pixels. Both renders warp the original
image onto the same canvas, so the donor's decoded box at a location is already in the recipient's input frame.
Transplanted boxes are checked to decode identically on the recipient's anchors, to be finite with positive area
before and after clipping, and their IoU is computed against the recipient's (1.00x, shifted) target box. The donor
frame is zoomed 1.2x about the target center, so a donor box describes the zoomed person.

Readout per case and arm. `candidates` = every expanded-support cell (the same keys in every arm, flagged `touched`
where the arm changed them); `survivors` = every final person detection, the full set entering person matching. Each
record has its key, person logit, centerness logit, joint score sqrt(sigmoid(cls) * sigmoid(ctr)), recipient-frame
IoU with the target, first stage that removes it (below_floor, topk_removed, nms_suppressed, cap_removed, or final),
assignment, and the 0.50 score and 0.50 IoU criteria. The case verdict is, in order: success; `localization` (no
person cell anywhere with IoU >= 0.50); `operating_threshold` (localized cells exist, none with score >= 0.50);
otherwise the stage that stopped the best qualifying candidate (topk, nms, cap) or `assignment` (it survived but was
not matched to the target). The best localized candidate's stage (including below_floor) is recorded separately.

Stages:  test   records-only case reconstruction, count verification and CPU fixtures (no image opened)
         trace  per-image shards (resumable); `--ids` restricts to a smoke subset
         score  per-case and per-arm tables, report, candidate CSV
"""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import torch
import torchvision
from torchvision.ops import box_iou
from torchvision.ops import boxes as box_ops

import fcos_aug_pilot as pilot
import fcos_fixed_canvas_zoom as fcz
import fcos_fpn_direction as fpn
import fcos_fpn_route_gap as rg
import fcos_fpn_route_gap_eval as rge
import fcos_mechanism as mech
import fcos_scale_shift_eval as sse
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_residual_replay"
ROUTE = rge.OUT / "trace__v1"
NATIVE = sse.OUT / "evaluation__v1"
LABEL = "Retrospective analysis of previously scored images"
UNIT = "person-offset cases"
PERSON = pilot.PERSON
OP, IOU = mech.OP, pilot.IOU
RADIUS = 1                                        # Chebyshev dilation on each level (3x3)
GROUPS = ("outside_p3p4", "outside_p5plus", "inside_all_below")
COVERAGE = {"outside_p3p4": "outside", "outside_p5plus": "outside", "inside_all_below": "inside"}
EXPECTED = {"recipient_rows": 111, "recipient_miss": 90, "still_miss_exact_logit": 69, "native_120_success": 22,
            "outside_p3p4": 5, "outside_p5plus": 5, "inside_all_below": 12, "inside_other": 0}
ARMS = OrderedDict((("recipient", (None, ())),
                    ("orig_logit", ("original", ("cls",))),
                    ("exp_logit", ("expanded", ("cls",))),
                    ("exp_logit_ctr", ("expanded", ("cls", "ctr"))),
                    ("exp_logit_box", ("expanded", ("cls", "box"))),
                    ("exp_all", ("expanded", ("cls", "ctr", "box")))))
EXPANDED = tuple(a for a, (s, _) in ARMS.items() if s == "expanded")
STAGE_VERDICT = {"topk_removed": "topk", "nms_suppressed": "nms", "cap_removed": "cap", "final": "assignment"}
VERDICTS = ("success", "localization", "operating_threshold", "topk", "nms", "cap", "assignment")
BOX_CONVENTION = ("FCOS regression = (l, t, r, b) distances from the anchor center, normalized by anchor size "
                  "(BoxLinearCoder, normalize_by_size=True); decoded pre-clip (x1, y1, x2, y2) in resized-input px; "
                  "clipped to the input size, then rescaled to original-image px. Recipient and donor share the "
                  "canvas, input size, padded grid and anchors, so a donor box is transplanted unchanged.")
BOX_TOL = 1e-4                                    # px; single-row versus batched decode on the recipient anchors


# ------------------------------------------------------------------------------------------------ cases
def joint(logit, ctr):
    return math.sqrt(1 / (1 + math.exp(-logit)) / (1 + math.exp(-ctr)))


def reconstruct(route_dir=ROUTE, native_dir=NATIVE):
    """Rebuild the residual-miss cases from saved records only. Returns (cases, counts)."""
    counts = Counter({k: 0 for k in EXPECTED})
    cases = []
    ids = json.loads((route_dir / "manifest.json").read_text())["image_ids"]
    for iid in ids:
        rec = pilot.read_gz(route_dir / "shards" / f"image_{iid}.json.gz")
        rows = [r for r in rec["rows"] if r["outcome"] == "resize_only" and r["side"] == "small"]
        if not rows:
            continue
        persons = {p["ann_id"]: p for p in pilot.read_gz(native_dir / "shards" / f"image_{iid}.json.gz")["persons"]}
        for row in rows:
            counts["recipient_rows"] += 1
            if row["before"]:
                continue
            counts["recipient_miss"] += 1
            if row["after"]["whole_native"]:
                continue
            counts["still_miss_exact_logit"] += 1
            p = persons[row["ann_id"]]
            t = ssg.SHIFTS.index((row["dx"], row["dy"]))
            small, large = p["arms"][t], p["arms"][len(ssg.SHIFTS) + t]
            if small["arm"] != [1.0, row["dx"], row["dy"]] or large["arm"] != [ssg.SCALES[1], row["dx"], row["dy"]]:
                raise RuntimeError("Native arm order differs from the scale × translation layout")
            if small["target"]["success"] != row["before"]:
                raise RuntimeError(f"Route-gap and native records disagree for {iid}/{row['ann_id']}")
            if not large["target"]["success"]:
                continue
            counts["native_120_success"] += 1
            win = large["winner"]
            wkey = [win["level"], win["loc"]]
            info = {(m["level"], m["loc"]): m for m in small["mapped"]}
            localized = [joint(d, info[tuple(k)]["ctr"]) for k, d in zip(row["keys"], row["donor"], strict=True)
                         if info[tuple(k)]["iou"] >= IOU]
            if wkey not in row["keys"]:
                group = "outside_p3p4" if win["level"] in rg.LEVELS else "outside_p5plus"
            else:
                group = "inside_all_below" if all(s < OP for s in localized) else "inside_other"
            counts[group] += 1
            cases.append({"image_id": iid, "ann_id": row["ann_id"], "dx": row["dx"], "dy": row["dy"],
                          "group": group, "coverage": COVERAGE.get(group, "inside"),
                          "center": p["center"], "bbox": p["bbox"], "keys": row["keys"],
                          "donor_logits": row["donor"], "recipient_logits": row["recipient"],
                          "after_whole_native": row["after"]["whole_native"],
                          "saved_recipient": small["target"], "saved_donor": large["target"],
                          "saved_winner": win, "saved_recipient_mapped": small["mapped"],
                          "audit_localized_joint_max": max(localized) if localized else None,
                          "audit_localized_cells": len(localized)})
    return cases, dict(counts)


def case_id(c):
    return f"{c['image_id']}/{c['ann_id']}/{c['dx']:+d},{c['dy']:+d}"


def verify_counts(counts):
    if counts != EXPECTED:
        raise SystemExit(f"Handoff counts not reproduced: {counts} != {EXPECTED}")


# ------------------------------------------------------------------------------------------------ support
def in_image(run, l, gy, gx):
    h, w = run.shapes[l]
    sy, sx = run.stride[l]
    return 0 <= gy < h and 0 <= gx < w and gy * sy < run.input_hw[0] and gx * sx < run.input_hw[1]


def expand(run, seeds, radius=RADIUS):
    """Deterministic dilation on each seed's own level: sorted (level, loc) keys."""
    out = set()
    for l, loc in seeds:
        gy, gx = run.cell(l, loc)
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                if in_image(run, l, gy + i, gx + j):
                    out.add((l, (gy + i) * run.shapes[l][1] + gx + j))
    return sorted(out)


def provenance(key, original, winner):
    if key == winner:
        return "winner+original" if key in original else "winner"
    return "original" if key in original else "neighborhood"


def overrides(donor, keys, factors):
    ov = {}
    for l, loc in keys:
        o = {}
        if "cls" in factors:
            o["cls"] = donor.cls[l][loc, PERSON]
        if "ctr" in factors:
            o["ctr"] = donor.ctr[l][loc, 0]
        if "box" in factors:
            o["box"] = donor.decoded[l][loc]
        ov[(l, loc)] = o
    return ov


def box_checks(recv, donor, keys):
    """Transplanted geometry in the recipient frame: same anchors, same decode, finite, positive area."""
    out = {"boxes": 0, "decode_max_px": 0.0, "invalid_preclip": 0, "invalid_clipped": 0, "clipped": 0}
    for l, loc in keys:
        if not torch.equal(recv.anc[l][loc], donor.anc[l][loc]):
            raise RuntimeError("Anchor differs between recipient and donor")
        b = donor.decoded[l][loc]
        again = recv.box_coder.decode(donor.reg[l][loc:loc + 1], recv.anc[l][loc:loc + 1])[0]
        out["decode_max_px"] = max(out["decode_max_px"], float((again - b).abs().max()))
        c = box_ops.clip_boxes_to_image(b.view(1, 4), recv.input_hw)[0]
        out["boxes"] += 1
        out["invalid_preclip"] += not (bool(torch.isfinite(b).all()) and b[2] > b[0] and b[3] > b[1])
        out["invalid_clipped"] += not (c[2] > c[0] and c[3] > c[1])
        out["clipped"] += not torch.equal(c, b)
    if out["decode_max_px"] > BOX_TOL:
        raise RuntimeError(f"Donor box does not decode identically on recipient anchors ({out['decode_max_px']:g})")
    return out


def invariants(run, tr, keys, factors):
    """Non-person logits never change; centerness and boxes change only where allowed."""
    other = torch.ones(run.K, dtype=torch.bool, device=run.cls[0].device)
    other[PERSON] = False
    allowed = set(keys)
    ok = all(torch.equal(a[:, other], b[:, other]) for a, b in zip(tr.cls_eff, run.cls, strict=True))
    for l in range(run.L):
        changed = torch.nonzero((tr.cls_eff[l][:, PERSON] != run.cls[l][:, PERSON])
                                | (tr.ctr_eff[l][:, 0] != run.ctr[l][:, 0]))[:, 0].tolist()
        ok &= all((l, c) in allowed for c in changed)
        if "ctr" not in factors:
            ok &= torch.equal(tr.ctr_eff[l], run.ctr[l])
    ok &= set(tr.box_ov) <= allowed if "box" in factors else not tr.box_ov
    return bool(ok)


def nonperson_side_effects(run, tr, keys):
    """Non-person candidates above the floor at touched locations whose score or box changed (location-level)."""
    n = 0
    for l, loc in keys:
        before = run.base_level(l)["scores_full"].view(-1, run.K)[loc]
        after = tr.levels[l]["scores_full"].view(-1, run.K)[loc]
        mask = torch.ones(run.K, dtype=torch.bool, device=before.device)
        mask[PERSON] = False
        live = mask & ((before > run.floor) | (after > run.floor))
        moved = (before != after) | torch.tensor((l, loc) in tr.box_ov, device=before.device)
        n += int((live & moved).sum())
    return n


# ------------------------------------------------------------------------------------------------ readout
def localization(tr, gbox):
    """Whole-image scan of person candidates: localized = recipient-frame IoU >= 0.50 (with overridden boxes)."""
    run = tr.run
    g = torch.as_tensor(gbox, dtype=torch.float64).view(1, 4)
    best, n_loc, n_qual = None, 0, 0
    for l in range(run.L):
        boxes = run.decoded[l].clone()
        for (ll, loc), b in tr.box_ov.items():
            if ll == l:
                boxes[loc] = b.to(boxes)
        orig = run.to_orig(box_ops.clip_boxes_to_image(boxes, run.input_hw))
        iou = box_iou(orig.double().cpu(), g)[:, 0]
        score = tr.levels[l]["scores_full"].view(-1, run.K)[:, PERSON].cpu()
        loc_mask = iou >= IOU
        n_loc += int(loc_mask.sum())
        n_qual += int((loc_mask & (score >= OP)).sum())
        if loc_mask.any():
            s = torch.where(loc_mask, score.double(), torch.tensor(-1.0, dtype=torch.float64))
            k = int(torch.argmax(s))
            if best is None or float(s[k]) > best[2]:
                best = (l, k, float(s[k]))
    return {"localized": n_loc, "qualifying": n_qual, "best_key": None if best is None else [best[0], best[1]]}


def candidate(tr, m, key, gbox, prov=None, touched=None):
    rec = mech.candidate_record(tr, m, key, gbox)
    rec["joint_score"] = rec.pop("score")
    rec["meets_score"] = rec["joint_score"] >= OP
    rec["meets_iou"] = rec["iou_target"] >= IOU
    rec["qualifies"] = rec["meets_score"] and rec["meets_iou"]
    if rec["stage"] != "final":
        rec["assignment"] = "removed"
    elif rec.get("assigned_ann") is not None:
        rec["assignment"] = rec["assigned_ann"]
    else:
        rec["assignment"] = "crowd_ignored" if rec.get("crowd_ignored") else "unassigned"
    if prov is not None:
        rec["provenance"] = prov
    if touched is not None:
        rec["touched"] = touched
    return rec


def classify(tgt, scan, best):
    """Failure verdict: localization and operating threshold first, then the stage that removed or misassigned
    the best qualifying candidate. `best` is the best localized candidate's record."""
    out = {"success": tgt["success"], "target_matched": tgt["matched"], "target_score": tgt["score"],
           "target_iou": tgt["iou"], "target_key": tgt["key"], "localized_cells": scan["localized"],
           "qualifying_cells": scan["qualifying"], "best_localized": None, "best_localized_stage": None}
    if best is not None:
        out["best_localized"] = {k: best[k] for k in ("level", "loc", "joint_score", "iou_target", "stage",
                                                     "assignment")}
        out["best_localized_stage"] = best["stage"]
    if tgt["success"]:
        out["verdict"] = "success"
    elif scan["localized"] == 0:
        out["verdict"] = "localization"
    elif scan["qualifying"] == 0:
        out["verdict"] = "operating_threshold"
    else:
        out["verdict"] = STAGE_VERDICT[best["stage"]]
    return out


def arm_record(tr, ground, aid, support, prov, touched):
    m = mech.match(tr, ground)
    gi = m["gt_ids"].index(aid)
    gbox = m["gt_boxes"][gi]
    tgt = mech.target(m, gi)
    cands = [candidate(tr, m, k, gbox, prov[k], k in touched) for k in support]
    # Every final person detection: the full set that enters person matching, so the winner is always traceable.
    survivors = [candidate(tr, m, key, gbox, prov.get(key, "outside_support"), key in touched) for key in m["keys"]]
    scan = localization(tr, gbox)
    best = None
    if scan["best_key"] is not None:
        bk = tuple(scan["best_key"])
        best = next((c for c in cands if (c["level"], c["loc"]) == bk), None) or \
            candidate(tr, m, bk, gbox, prov.get(bk, "outside_support"), bk in touched)
    # When qualifying cells exist, the verdict follows the best qualifying candidate (highest score, IoU >= 0.50).
    outcome = classify(tgt, scan, best)
    outcome["target_provenance"] = None if tgt["key"] is None else prov.get(tuple(tgt["key"]), "outside_support")
    return {"outcome": outcome, "candidates": cands, "survivors": survivors}


# ------------------------------------------------------------------------------------------------ measure
def same(a, b):
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def measure(model, coco, device, iid, cases):
    with sse.use_source("evaluation"):
        saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    base, base_trace = ssg.run_arm(model, image, None)
    geo0 = ssg.Geometry(base, None)
    checks = Counter()
    small, rows = {}, []
    for c in cases:
        aid, dx, dy = c["ann_id"], c["dx"], c["dy"]
        arm_s, arm_l = (1.0, dx, dy), (ssg.SCALES[1], dx, dy)
        geo = ssg.Geometry(base, tuple(c["center"]))
        if (dx, dy) not in small:
            small[dx, dy] = (base, base_trace) if geo0.identity(arm_s) else \
                ssg.run_arm(model, ssg.render(image, geo0, arm_s)[0], base)
        recv, recv_tr = small[dx, dy]
        img_l = ssg.render(image, geo, arm_l)[0]
        if (dx, dy) == (0, 0) and not torch.equal(img_l, fcz.zoom_inputs(image, tuple(c["center"]))[0]):
            raise RuntimeError("Zero-shift zoom differs from the fixed-canvas runner")
        donor, donor_tr = ssg.run_arm(model, img_l, base)
        fcz.equal_grids(recv, donor)
        if recv.anchor_center_check or donor.anchor_center_check:
            raise RuntimeError("Anchor centers moved")
        checks["native_replays_exact"] += 2
        ground_r, ground_d = ssg.transform_anns(anns, geo0, arm_s), ssg.transform_anns(anns, geo, arm_l)
        # Saved native outcomes.
        m_r, m_d = mech.match(recv_tr, ground_r), mech.match(donor_tr, ground_d)
        t_r = mech.target(m_r, m_r["gt_ids"].index(aid))
        t_d = mech.target(m_d, m_d["gt_ids"].index(aid))
        if not same(t_r, c["saved_recipient"]) or not same(t_d, c["saved_donor"]):
            raise RuntimeError(f"Native outcome differs from the saved sweep for {case_id(c)}")
        checks["native_outcomes_equal"] += 2
        gd = m_d["gt_boxes"][m_d["gt_ids"].index(aid)]
        win = tuple(t_d["key"])
        w_info = ssg.cell_info(donor_tr, m_d, *win, gd)
        if not same(w_info, {k: v for k, v in c["saved_winner"].items() if not k.startswith(("in_", "is_"))}):
            raise RuntimeError(f"Donor winner differs from the saved sweep for {case_id(c)}")
        gr = m_r["gt_boxes"][m_r["gt_ids"].index(aid)]
        mapped = [ssg.cell_info(recv_tr, m_r, mm["level"], mm["loc"], gr) for mm in c["saved_recipient_mapped"]]
        if not same(mapped, c["saved_recipient_mapped"]):
            raise RuntimeError(f"Recipient mapped cells differ from the saved sweep for {case_id(c)}")
        checks["saved_cells_equal"] += len(mapped) + 1
        # Original support and exact donor logits.
        S = [tuple(k) for k in c["keys"]]
        if [float(donor.cls[l][k, PERSON]) for l, k in S] != c["donor_logits"] or \
                [float(recv.cls[l][k, PERSON]) for l, k in S] != c["recipient_logits"]:
            raise RuntimeError(f"Support logits differ from the route-gap records for {case_id(c)}")
        checks["route_logits_equal"] += len(S)
        E = expand(recv, S + [win])
        if win not in E or not set(S) <= set(E):
            raise RuntimeError("Expanded support must contain the original support and the donor winner")
        prov = {k: provenance(k, set(S), win) for k in E}
        geometry = box_checks(recv, donor, E)
        noop = mech.replay(recv, overrides(recv, E, ("cls", "ctr", "box")))
        if not mech.exact_equal(noop.outputs(), recv.native):
            raise RuntimeError("Self-transplant changed detections")
        checks["self_transplant_exact"] += 1
        arms, side = {}, {}
        for name, (support, factors) in ARMS.items():
            keys = [] if support is None else (S if support == "original" else E)
            tr = mech.replay(recv, overrides(donor, keys, factors)) if keys else recv_tr
            if not invariants(recv, tr, keys, factors):
                raise RuntimeError(f"Replay invariants failed in arm {name}")
            checks["replay_invariants"] += 1
            side[name] = nonperson_side_effects(recv, tr, keys)
            arms[name] = arm_record(tr, ground_r, aid, E, prov, set(keys))
        if arms["recipient"]["outcome"]["success"] != c["saved_recipient"]["success"]:
            raise RuntimeError("Recipient arm differs from the saved outcome")
        if arms["orig_logit"]["outcome"]["success"] != c["after_whole_native"]:
            raise RuntimeError(f"Exact-logit replay on the original support differs from route-gap for {case_id(c)}")
        checks["orig_logit_outcome_equal"] += 1
        # Donor reference: its native winner, in the donor frame and with its box read in the recipient frame.
        donor_rec = candidate(donor_tr, m_d, win, gd, prov[win], False)
        donor_rec["iou_recipient_frame"] = mech.iou1(donor_tr.box_orig(*win), gr)
        rows.append({"case": case_id(c), "image_id": iid, "ann_id": aid, "dx": dx, "dy": dy, "group": c["group"],
                     "coverage": c["coverage"], "winner_key": list(win), "winner_level": f"P{win[0] + 3}",
                     "support": {"original": len(S), "expanded": len(E),
                                 "by_level": dict(Counter(f"P{l + 3}" for l, _ in E)),
                                 "provenance": dict(Counter(prov.values())), "radius": RADIUS},
                     "geometry": geometry, "nonperson_side_effects": side, "donor_winner": donor_rec,
                     "recipient_gt_box": [float(v) for v in gr], "donor_gt_box": [float(v) for v in gd],
                     "arms": arms})
    return {"image_id": iid, "label": LABEL, "rows": rows, "checks": dict(checks)}


# ------------------------------------------------------------------------------------------------ scoring
def score(records):
    rows = [r for rec in records for r in rec["rows"]]
    res = {"label": LABEL, "unit": UNIT, "cases": len(rows), "by_group": {}, "by_arm": {}, "cases_table": [],
           "joint_required": [], "beyond_logits": [], "checks": {}, "geometry": Counter(),
           "nonperson_side_effects": {a: sum(r["nonperson_side_effects"][a] for r in rows) for a in ARMS}}
    for g in GROUPS:
        sub = [r for r in rows if r["group"] == g]
        res["by_group"][g] = {"cases": len(sub), "coverage": COVERAGE[g],
                              "rescued": {a: sum(r["arms"][a]["outcome"]["success"] for r in sub) for a in ARMS},
                              "verdicts": {a: dict(Counter(r["arms"][a]["outcome"]["verdict"] for r in sub))
                                           for a in ARMS}}
    for a in ARMS:
        res["by_arm"][a] = {"rescued": sum(r["arms"][a]["outcome"]["success"] for r in rows),
                            "verdicts": dict(Counter(r["arms"][a]["outcome"]["verdict"] for r in rows)),
                            "best_localized_stage": dict(Counter(str(r["arms"][a]["outcome"]["best_localized_stage"])
                                                                 for r in rows))}
    for r in sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["image_id"], r["ann_id"], r["dx"], r["dy"])):
        ok = {a: r["arms"][a]["outcome"]["success"] for a in ARMS}
        needs = ("logit_only" if ok["exp_logit"] else "logit_ctr" if ok["exp_logit_ctr"] and not ok["exp_logit_box"]
                 else "logit_box" if ok["exp_logit_box"] and not ok["exp_logit_ctr"]
                 else "ctr_or_box" if ok["exp_logit_ctr"] and ok["exp_logit_box"]
                 else "joint" if ok["exp_all"] else "not_rescued")
        row = {"case": r["case"], "group": r["group"], "winner": r["winner_level"],
               "expanded_cells": r["support"]["expanded"], "needs": needs,
               **{a: r["arms"][a]["outcome"]["verdict"] for a in ARMS},
               "winner_provenance": {a: r["arms"][a]["outcome"]["target_provenance"] for a in ARMS},
               "donor_winner_score": r["donor_winner"]["joint_score"],
               "donor_winner_iou_recipient_frame": r["donor_winner"]["iou_recipient_frame"]}
        res["cases_table"].append(row)
        if needs == "joint":
            res["joint_required"].append(r["case"])
        if needs not in ("logit_only", "not_rescued"):
            res["beyond_logits"].append(r["case"])
        for k, v in r["geometry"].items():
            res["geometry"][k] = max(res["geometry"][k], v) if k == "decode_max_px" else res["geometry"][k] + v
    res["needs"] = {g: dict(Counter(t["needs"] for t in res["cases_table"] if t["group"] == g)) for g in GROUPS}
    agg = Counter()
    for rec in records:
        agg.update(rec["checks"])
    res["checks"] = dict(agg)
    res["geometry"] = dict(res["geometry"])
    return res


def write_report(out, res, man):
    L = [f"# FCOS residual-miss replay on an expanded support: {LABEL.lower()}", "",
         f"**{LABEL}.** Cases come from the locked route-gap trace and the native scale × translation sweep on the "
         "300 registered images, selected using the related resize outcome. Counts are "
         f"{UNIT}; a person can contribute up to three offsets. "
         + ("Smoke subset: numbers are checks, not results. " if man.get("subset") else "")
         + f"Expanded support: radius-{RADIUS} dilation of the original P3/P4 support plus the donor's native winner "
         "on each cell's own level. Non-person logits fixed in every arm.", "",
         "## Rescues by arm and coverage group", "",
         "| Group | Cases | " + " | ".join(ARMS) + " |", "| --- | ---: | " + " | ".join("---:" for _ in ARMS) + " |"]
    for g, x in res["by_group"].items():
        L.append(f"| {g} | {x['cases']} | " + " | ".join(str(x["rescued"][a]) for a in ARMS) + " |")
    L.append(f"| all | {res['cases']} | " + " | ".join(str(res["by_arm"][a]["rescued"]) for a in ARMS) + " |")
    L += ["", "Minimal arm per case (`needs`): logit_only, logit_ctr, logit_box, ctr_or_box (either suffices), joint "
          "(only all three), not_rescued.", ""]
    for g, n in res["needs"].items():
        L.append(f"- {g}: `{json.dumps(n)}`")
    L += ["", f"Cases rescued only when centerness or geometry changes with the logits: "
          f"{', '.join(res['beyond_logits']) or 'none'}.", "",
          f"Cases rescued only by all three changed jointly: {', '.join(res['joint_required']) or 'none'}.", "",
          "## Failure verdicts by arm", "",
          "Verdict order: success; localization (no person candidate anywhere with recipient-frame IoU ≥ 0.50); "
          "operating_threshold (localized, none with joint score ≥ 0.50); otherwise the stage that removed the best "
          "qualifying candidate (topk, nms, cap) or assignment (it survived but was not matched to the target). "
          "Best-localized stage gives where the highest-scoring localized candidate stopped (below_floor = score "
          "floor).", "", "| Arm | Verdicts | Best-localized stage |", "| --- | --- | --- |"]
    for a, x in res["by_arm"].items():
        L.append(f"| {a} | `{json.dumps(x['verdicts'])}` | `{json.dumps(x['best_localized_stage'])}` |")
    L += ["", "## Per case", "", "| Case | Group | Winner | Expanded cells | Needs | " + " | ".join(ARMS)
          + " | Donor winner score | Donor box IoU, recipient frame |",
          "| --- | --- | --- | ---: | --- | " + " | ".join("---" for _ in ARMS) + " | ---: | ---: |"]
    for t in res["cases_table"]:
        L.append(f"| {t['case']} | {t['group']} | {t['winner']} | {t['expanded_cells']} | {t['needs']} | "
                 + " | ".join(t[a] for a in ARMS)
                 + f" | {t['donor_winner_score']:.3f} | {t['donor_winner_iou_recipient_frame']:.3f} |")
    L += ["", "## Geometry and checks", "",
          f"Transplanted boxes: `{json.dumps(res['geometry'])}` (decode on recipient anchors vs donor decode, px; "
          "invalid = non-finite or non-positive area).", "",
          f"Non-person candidates above the score floor whose score or box moved at touched locations, summed over "
          f"cases: `{json.dumps(res['nonperson_side_effects'])}`.", "", f"`{json.dumps(res['checks'])}`", "",
          "Limits: retrospective; cases selected with the related resize outcome; centerness and boxes are "
          "location-level, so the ctr and box arms also move non-person scores and boxes at touched locations "
          "(counted above); the donor box describes the 1.2x-zoomed person (a donor box equal to the zoomed target "
          "box would have IoU 1/1.44 = 0.69 with the recipient target), so geometry transplant tests donor geometry, "
          "not a recipient-correct box. Winner provenance per arm (original, "
          "neighborhood, winner, outside_support) is in score.json and cases.csv."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def write_csvs(out, records):
    fields = ("level", "loc", "gy", "gx", "provenance", "touched", "person_logit", "ctr_logit", "joint_score",
              "iou_target", "stage", "assignment", "meets_score", "meets_iou", "qualifies")
    rows, cases = [], []
    for rec in records:
        for r in rec["rows"]:
            for a in ARMS:
                o = r["arms"][a]
                tk = o["outcome"]["target_key"]
                for kind in ("candidates", "survivors"):
                    for c in o[kind]:
                        rows.append({"case": r["case"], "group": r["group"], "arm": a, "set": kind,
                                     **{k: c.get(k) for k in fields},
                                     "suppressor": (c.get("suppressor") or {}).get("id"),
                                     "is_target_match": tk == [c["level"], c["loc"]]})
                cases.append({"case": r["case"], "group": r["group"], "arm": a, **{
                    k: o["outcome"][k] for k in ("verdict", "success", "target_matched", "target_score", "target_iou",
                                                 "target_key", "target_provenance", "localized_cells",
                                                 "qualifying_cells", "best_localized_stage")}})
    for name, data in (("candidates.csv", rows), ("cases.csv", cases)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(data[0]) if data else ["case"])
            w.writeheader()
            w.writerows(data)


# ------------------------------------------------------------------------------------------------ tests
def fixtures():
    run = mech.synthetic_run("t", 1.0)
    h, w = run.shapes[0]
    corner = (0, 0)
    edge = expand(run, [corner])
    assert edge == [(0, 0), (0, 1), (0, w), (0, w + 1)], edge
    mid = (0, 5 * w + 6)
    assert len(expand(run, [mid])) == 9 and expand(run, [mid, mid]) == expand(run, [mid])
    assert expand(run, [(1, 3 * run.shapes[1][1] + 4)])[0][0] == 1, "dilation must stay on the seed's level"
    # Planted recipient and donor on the same grid: logit-only arm keeps boxes; box arm moves only touched boxes.
    recv = mech.synthetic_run("r", 1.0)
    donor = mech.synthetic_run("d", 1.0)
    k = mech.plant(recv, 0, 5, 6, mech.logit(0.4), mech.logit(0.5), [20, 20, 40, 60])
    mech.plant(donor, 0, 5, 6, mech.logit(0.8), mech.logit(0.9), [18, 16, 42, 64])
    keys = expand(recv, [k])
    for factors in (("cls",), ("cls", "ctr"), ("cls", "box"), ("cls", "ctr", "box")):
        tr = mech.replay(recv, overrides(donor, keys, factors))
        assert invariants(recv, tr, keys, factors), factors
    assert box_checks(recv, donor, keys)["invalid_clipped"] == 0
    noop = mech.replay(recv, overrides(recv, keys, ("cls", "ctr", "box")))
    assert mech.exact_equal(noop.outputs(), mech.replay(recv).outputs())
    # Verdict order.
    t0 = {"success": False, "matched": False, "score": None, "iou": None, "key": None}
    best = {"level": 0, "loc": 1, "joint_score": 0.6, "iou_target": 0.7, "stage": "nms_suppressed",
            "assignment": "removed"}
    assert classify(t0, {"localized": 0, "qualifying": 0}, None)["verdict"] == "localization"
    assert classify(t0, {"localized": 3, "qualifying": 0}, {**best, "joint_score": 0.4,
                                                             "stage": "below_floor"})["verdict"] == "operating_threshold"
    assert classify(t0, {"localized": 3, "qualifying": 1}, best)["verdict"] == "nms"
    assert classify(t0, {"localized": 3, "qualifying": 1}, {**best, "stage": "final"})["verdict"] == "assignment"
    assert classify({**t0, "success": True, "matched": True}, {"localized": 1, "qualifying": 1}, best)["verdict"] == "success"
    return "pass"


# ------------------------------------------------------------------------------------------------ main
def code_hashes():
    return {**rge.code_hashes(), pilot.rel(Path(__file__)): pilot.sha(Path(__file__))}


def sources():
    out = {}
    for name, d in (("route_gap_trace", ROUTE), ("native_sweep", NATIVE)):
        pins, man, _ = rge.run_pins(d)
        out[name] = {**pins, "lock_sha256": man.get("lock_sha256")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "trace", "score"))
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ids", type=int, nargs="+", help="smoke subset: images among the 22 cases")
    ap.add_argument("--root", default=str(OUT), help="output root (determinism checks only)")
    args = ap.parse_args()
    with sse.no_images():
        cases, counts = reconstruct()
    verify_counts(counts)
    if args.stage == "test":
        print(json.dumps({"label": LABEL, "counts": counts, "unit": UNIT, "fixtures": fixtures(),
                          "cases": [[case_id(c), c["group"]] for c in cases], "images_opened": len(sse.OPENED)}))
        return
    if not args.tag:
        raise SystemExit("--tag is required")
    out = Path(args.root) / args.tag
    path = out / "manifest.json"
    if args.stage == "score":
        man = json.loads(path.read_text())
        if man["code_sha256"] != code_hashes() or man["sources"] != sources():
            raise SystemExit("Code or source records changed since this trace; retrace under a fresh tag")
        records = [pilot.read_gz(out / "shards" / f"image_{i}.json.gz") for i in man["image_ids"]]
        if sum(len(r["rows"]) for r in records) != len(man["cases"]):
            raise SystemExit("Trace incomplete")
        res = score(records)
        write_report(out, res, man)
        write_csvs(out, records)
        pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path),
                                             "shards_sha256": digest_of_shards(out)})
        print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)
        return
    by_image = defaultdict(list)
    for c in cases:
        by_image[c["image_id"]].append(c)
    ids = sorted(by_image)
    if args.ids:
        if set(args.ids) - set(ids):
            raise SystemExit(f"--ids must be images among the cases: {ids}")
        ids = [i for i in ids if i in set(args.ids)]
    _, _, pos, _ = pilot.coco_and_order()
    a, b = pilot.SEALED
    registered = set(json.loads(mech.REGISTRATION.read_text())["image_ids"])
    if any(a <= pos[i] < b for i in ids) or set(ids) - registered:
        raise SystemExit("Cases must come from the 300 registered images and stay out of the sealed slice")
    chosen = [c for i in ids for c in by_image[i]]
    man = {"stage": "trace", "label": LABEL, "unit": UNIT, "image_ids": ids, "subset": bool(args.ids),
           "case_counts": counts, "cases": [[case_id(c), c["group"]] for c in chosen],
           "cases_sha256": hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
           "arms": {k: {"support": s, "factors": list(f)} for k, (s, f) in ARMS.items()},
           "support_rule": f"Chebyshev radius-{RADIUS} dilation on each level of original P3/P4 support ∪ donor "
                           "native winner; grid cells with anchors inside the unpadded input",
           "box_convention": BOX_CONVENTION, "threshold": OP, "match_iou": IOU, "floor": mech.FLOOR, "device": args.device,
           "sources": sources(), "code_sha256": code_hashes(), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
           "torch": torch.__version__, "torchvision": torchvision.__version__}
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    start = time.time()
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if not p.exists():
            with torch.inference_mode():
                pilot.write_gz(p, measure(model, coco, device, iid, by_image[iid]))
        print(f"[{i}/{len(ids)}] {iid} {time.time() - start:.0f}s", flush=True)
    print(f"Traced {len(chosen)} {UNIT} on {len(ids)} images; score with: score --tag {args.tag}", flush=True)


if __name__ == "__main__":
    main()
