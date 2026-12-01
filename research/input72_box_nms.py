"""Oracle input-72 box edits through normal NMS and one-to-one matching, class scores fixed (tuning only).

Protocol: research/input72_box_nms_protocol.md.

  plan  [--smoke] --tag T        oracle edit per census detection (matched + borderline unmatched); ground truth used
                                 only here, to choose edits
  score --plan PATH --tag T      joint patched forward per image, fixed class logits, normal postprocess, matching at
                                 IoU 0.50 and 0.75, gains/losses with causes, NMS changes counted separately

Held-out scoring is pending. [4000:5000] and the proposed final cohort stay sealed.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou
from torchvision.ops import boxes as box_ops

import input72_box_census as census
import input72_box_choice as bc
import input72_box_edit as pilot
import rome_feasibility as rome
from box_head_sensitivity import COHORT
from spatial_trace_runner import store

OUT = bc.OUT.parent / "input72_box_nms"
PROTOCOL = store.REPO / "research/input72_box_nms_protocol.md"
CENSUS_FROZEN = census.OUT / "frozen__v1.json"
CENSUS_RECORDS = census.OUT / "score__v1" / "records.json"
BORDER = (0.40, 0.50)
THRESHOLDS = (0.50, 0.75)
TOL = pilot.TOL_CHANGE
REPS, SEED = 5000, 20261206
LABEL = ("Tuning-only oracle ceiling: ground truth chooses each edit; NMS and one-to-one matching then run normally "
         "with class scores fixed. Held-out scoring is pending.")


def gt_of(coco, iid):
    anns = [a for a in coco.imgToAnns[iid] if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    boxes = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                          for a in anns], dtype=torch.float32).reshape(-1, 4)
    labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
    return anns, boxes, labels


def to_320(coco, iid, boxes):
    h, w = coco.imgs[iid]["height"], coco.imgs[iid]["width"]
    return boxes * torch.tensor([320 / w, 320 / h, 320 / w, 320 / h])


# ------------------------------------------------------------------------------------------------ plan
def plan(args):
    path = OUT / f"plan__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    _, _, _, coco, tune, tune_checks = pilot.load()
    frozen = json.loads(CENSUS_FROZEN.read_text())
    records = json.loads(CENSUS_RECORDS.read_text())["records"]
    assert [census.key(r) for r in records] == [(e["image_id"], e["anchor"], e["rank"]) for e in frozen["entries"]]
    edits, counts = [], dict(considered=len(records), matched=0, borderline=0, other_unmatched=0,
                             no_better_option=0)
    for n, r in enumerate(records):
        iid = r["image_id"]
        boxes = np.array(r["boxes"])
        if r["matched"]:
            kind, ann_id, target = "matched", r["ann_id"], np.array(r["gt_320"])
            counts["matched"] += 1
        else:
            anns, gtb, labels = gt_of(coco, iid)
            person = [k for k in range(len(anns)) if int(labels[k]) == bc.PERSON]
            if not person:
                counts["other_unmatched"] += 1
                continue
            g320 = to_320(coco, iid, gtb[person]).double().numpy()
            ious = np.array([bc.iou1(boxes[:1], g)[0] for g in g320])
            order = sorted(range(len(person)), key=lambda k: (-ious[k], anns[person[k]]["id"]))
            best = order[0]
            if not BORDER[0] <= ious[best] < BORDER[1]:
                counts["other_unmatched"] += 1
                continue
            kind, ann_id, target = "borderline", anns[person[best]]["id"], g320[best]
            counts["borderline"] += 1
        iou = bc.iou1(boxes, target)
        k = int(np.argmax(iou))                                     # earliest among ties
        if iou[k] - iou[0] <= TOL:
            counts["no_better_option"] += 1
            continue
        c = frozen["entries"][n]["candidates"][k - 1]
        edits.append(dict(index=n, image_id=iid, anchor=r["anchor"], rank=r["rank"], band=r["band"], kind=kind,
                          ann_id=ann_id, target_320=target.tolist(), option=k, candidate_id=c["id"],
                          bank_index=c["bank_index"], sign=c["sign"], amplitude=c["amplitude"],
                          isolated_box=boxes[k].tolist(), isolated_iou=[float(iou[0]), float(iou[k])]))
    images = sorted({e["image_id"] for e in edits}, key=tune.index)
    if args.smoke:
        images = images[:2]
        edits = [e for e in edits if e["image_id"] in images]
    counts.update(edits=len(edits), images=len(images),
                  edits_matched=sum(e["kind"] == "matched" for e in edits),
                  edits_borderline=sum(e["kind"] == "borderline" for e in edits))
    OUT.mkdir(parents=True, exist_ok=True)
    store.write_json(path, dict(label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL),
                                script_sha256=store.sha256(__file__), census_frozen_sha256=store.sha256(CENSUS_FROZEN),
                                census_records_sha256=store.sha256(CENSUS_RECORDS), tuning_checks=tune_checks,
                                cohort_ids_sha256=store.sha256(COHORT), borderline=list(BORDER),
                                image_scope="all 500 tuning images" if not args.smoke else "smoke images only",
                                counts=counts, edit_images=images, edits=edits,
                                sealed="tuning images only; final cohort read as IDs; [4000:5000] never read"))
    print(json.dumps(counts, indent=1))


# ------------------------------------------------------------------------------------------------ edited pass
class MultiPatch:
    """Pre-hook on features[0][-1] adding several 3x3 input-72 patterns at once, with a preservation audit."""

    def __init__(self, block, sites):
        self.sites, self.audit = sites, {}
        self.handle = block[-1].register_forward_pre_hook(self)

    def __call__(self, module, args):
        x = args[0]
        delta = torch.zeros_like(x)
        mask = torch.zeros_like(x, dtype=torch.bool)
        for (y, c), pattern in self.sites:
            delta[:, 72, y - 1:y + 2, c - 1:c + 2] += torch.as_tensor(pattern, dtype=x.dtype)
            mask[:, 72, y - 1:y + 2, c - 1:c + 2] = True
        new = x + delta
        diff = new - x
        self.audit = dict(outside_max_abs=float(diff[~mask].abs().max()),
                          inside_vs_patterns_max_abs=float((diff - delta)[mask].abs().max()))
        return (new,) + tuple(args[1:])

    def remove(self):
        self.handle.remove()


def postprocess(model, u, logits, reg, x_img):
    """Normal decode, clip, threshold, top-k, NMS and cap with fixed logits; returns final detections with provenance."""
    with torch.no_grad():
        decoded = box_ops.clip_boxes_to_image(model.box_coder.decode_single(reg, u["anchors"]), u["size"])
        pp = rome.traced_postprocess(model, logits, decoded)
        keep = pp["keep"]
        h0, w0 = x_img.shape[-2:]
        final = model.transform.postprocess([{"boxes": pp["boxes"][keep].clone(), "scores": pp["scores"][keep],
                                              "labels": pp["labels"][keep]}], u["images"].image_sizes, [(h0, w0)])[0]
    ids = list(zip(pp["anchor"][keep].tolist(), pp["labels"][keep].tolist()))
    return dict(decoded=decoded, final=final, ids=ids)


def greedy(det_boxes, det_scores, det_labels, gt_boxes, gt_labels, thr):
    """rome_feasibility.greedy_match with the IoU threshold as an argument."""
    order = sorted(range(len(det_scores)), key=lambda d: -float(det_scores[d]))
    gt_of_det, det_of_gt = {}, {}
    if len(gt_boxes) and len(det_boxes):
        ious = box_iou(det_boxes, gt_boxes)
    for d in order:
        best, best_iou = None, thr
        for g in range(len(gt_boxes)):
            if g in det_of_gt or int(gt_labels[g]) != int(det_labels[d]):
                continue
            v = float(ious[d, g])
            if v >= best_iou and (best is None or v > float(ious[d, best])):
                best, best_iou = g, v
        if best is not None:
            gt_of_det[d], det_of_gt[best] = best, d
    return gt_of_det, det_of_gt


def changes(before, after, anns, gtb, labels, thr):
    """Gains and losses at one threshold, each attributed to NMS, box geometry or assignment."""
    mb = greedy(before["final"]["boxes"], before["final"]["scores"], before["final"]["labels"], gtb, labels, thr)[1]
    ma = greedy(after["final"]["boxes"], after["final"]["scores"], after["final"]["labels"], gtb, labels, thr)[1]
    kept_b, kept_a = set(before["ids"]), set(after["ids"])
    box_b = {i: before["final"]["boxes"][k] for k, i in enumerate(before["ids"])}
    box_a = {i: after["final"]["boxes"][k] for k, i in enumerate(after["ids"])}

    def iou(boxes, ident, g):
        return float(box_iou(boxes[ident][None], gtb[g][None])[0, 0]) if ident in boxes else None

    events = []
    for g in range(len(anns)):
        hit_b, hit_a = g in mb, g in ma
        if hit_b == hit_a:
            continue
        gained = hit_a
        ident = after["ids"][ma[g]] if gained else before["ids"][mb[g]]
        other_kept = ident in (kept_b if gained else kept_a)
        if not other_kept:
            cause = "nms"
        else:
            v = iou(box_b if gained else box_a, ident, g)
            cause = "box" if v < thr else "assignment"
        events.append(dict(ann_id=anns[g]["id"], category_id=int(labels[g]), gained=gained, cause=cause,
                           detection=list(ident), iou_before=iou(box_b, ident, g), iou_after=iou(box_a, ident, g)))
    tp = lambda m, person: sum(1 for g in m if (int(labels[g]) == bc.PERSON) or not person)
    return dict(events=events, tp_before=tp(mb, True), tp_after=tp(ma, True),
                tp_before_all=tp(mb, False), tp_after_all=tp(ma, False))


def score(args):
    root = OUT / f"score__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    ppath = Path(args.plan)
    p = json.loads(ppath.read_text())
    if store.sha256(PROTOCOL) != p["protocol_sha256"] or store.sha256(CENSUS_RECORDS) != p["census_records_sha256"]:
        raise SystemExit("protocol or census records changed since the plan")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, _ = pilot.load()
    patterns, _ = pilot.bank()
    if patterns != json.loads(census.PRIOR_FROZEN.read_text())["bank"]:
        raise SystemExit("bank differs from the frozen census bank")
    census_records = json.loads(CENSUS_RECORDS.read_text())["records"]
    census_by_image = {}
    for r in census_records:
        census_by_image.setdefault(r["image_id"], []).append(r)
    by_image = {}
    for e in p["edits"]:
        by_image.setdefault(e["image_id"], []).append(e)
    images = tune if not p["smoke"] else p["edit_images"]
    checks = dict(unedited_checks_ok=True, baseline_postprocess_reproduced=True, matcher_equals_rome=True,
                  zero_edit_identical=True, preservation_outside_max_abs=0.0, preservation_inside_max_abs=0.0,
                  census_boxes_reproduced_max_abs_px=0.0, single_edit_joint_vs_isolated_max_abs_px=0.0)
    rows, edit_rows, t0 = [], [], time.time()
    for count, iid in enumerate(images, 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        logits = head_out["cls_logits"][0]
        base = postprocess(model, u, logits, u["reg"], x_img)
        checks["unedited_checks_ok"] &= all(v if isinstance(v, bool) else v < (1e-3 if "px" in k else 1e-4)
                                            for k, v in u["checks"].items())
        checks["baseline_postprocess_reproduced"] &= bool(torch.equal(base["final"]["boxes"], final["boxes"])
                                                          and torch.equal(base["final"]["labels"], final["labels"]))
        for r in census_by_image.get(iid, []):
            checks["census_boxes_reproduced_max_abs_px"] = max(checks["census_boxes_reproduced_max_abs_px"], float(
                (u["decoded"][r["anchor"]] - torch.tensor(r["boxes"][0])).abs().max()))
        anns, gtb, labels = gt_of(coco, iid)
        ours = greedy(final["boxes"], final["scores"], final["labels"], gtb, labels, 0.5)
        checks["matcher_equals_rome"] &= ours == rome.greedy_match(final["boxes"], final["scores"], final["labels"],
                                                                   gtb, labels)
        edits = by_image.get(iid, [])
        row = dict(image_id=iid, edits=len(edits))
        if edits:
            sites = [(cell_of(u, e["anchor"]), e["sign"] * e["amplitude"] * np.array(patterns[e["bank_index"]]["pattern"]))
                     for e in edits]
            zero = MultiPatch(model.backbone.features[0], [(s, np.zeros((3, 3))) for s, _ in sites])
            try:
                _, zout = pilot.forward(model, u["images"].tensors)
            finally:
                zero.remove()
            checks["zero_edit_identical"] &= bool(torch.equal(zout["bbox_regression"], head_out["bbox_regression"])
                                                  and torch.equal(zout["cls_logits"], head_out["cls_logits"]))
            patch = MultiPatch(model.backbone.features[0], sites)
            try:
                _, out = pilot.forward(model, u["images"].tensors)
            finally:
                patch.remove()
            checks["preservation_outside_max_abs"] = max(checks["preservation_outside_max_abs"],
                                                         patch.audit["outside_max_abs"])
            checks["preservation_inside_max_abs"] = max(checks["preservation_inside_max_abs"],
                                                        patch.audit["inside_vs_patterns_max_abs"])
            after = postprocess(model, u, logits, out["bbox_regression"][0], x_img)   # class logits fixed
            cells = [s for s, _ in sites]
            overlap = any(max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 2 for i, a in enumerate(cells)
                          for b in cells[i + 1:])
            for e in edits:
                joint = after["decoded"][e["anchor"]]
                diff = float((joint - torch.tensor(e["isolated_box"])).abs().max())
                if len(edits) == 1:
                    checks["single_edit_joint_vs_isolated_max_abs_px"] = max(
                        checks["single_edit_joint_vs_isolated_max_abs_px"], diff)
                tgt = torch.tensor(e["target_320"])[None]
                edit_rows.append(dict(image_id=iid, anchor=e["anchor"], kind=e["kind"], band=e["band"],
                                      joint_vs_isolated_px=diff, iou_before=e["isolated_iou"][0],
                                      iou_isolated=e["isolated_iou"][1],
                                      iou_joint=float(box_iou(joint[None].double(), tgt.double())[0, 0])))
            row["overlapping_windows"] = overlap
            row["cls_change_if_not_fixed_max_abs"] = float((out["cls_logits"] - head_out["cls_logits"]).abs().max())
        else:
            after = base
        kept_b, kept_a = set(base["ids"]), set(after["ids"])
        row["nms_entered"] = sorted(map(list, kept_a - kept_b))
        row["nms_left"] = sorted(map(list, kept_b - kept_a))
        row["moved_boxes"] = int(sum(1 for k, i in enumerate(after["ids"]) if i in kept_b and float(
            (after["final"]["boxes"][k] - base["final"]["boxes"][base["ids"].index(i)]).abs().max()) > 0))
        for thr in THRESHOLDS:
            row[str(thr)] = changes(base, after, anns, gtb, labels, thr)
        rows.append(row)
        if count % 50 == 0 or count == len(images):
            print(f"[{count}/{len(images)}] images, {sum(r['edits'] for r in rows)} edits applied, "
                  f"{time.time() - t0:.0f}s", flush=True)
    tol = dict(preservation_outside_max_abs=0.0, preservation_inside_max_abs=1e-6,
               census_boxes_reproduced_max_abs_px=1e-3, single_edit_joint_vs_isolated_max_abs_px=1e-3)
    failed = [k for k, v in tol.items() if checks[k] > v]
    failed += [k for k in ("unedited_checks_ok", "baseline_postprocess_reproduced", "matcher_equals_rome",
                           "zero_edit_identical") if not checks[k]]
    if failed:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in failed} }")
    summary = summarize(rows, edit_rows)
    root.mkdir(parents=True)
    result = dict(label=LABEL, smoke=p["smoke"], plan=store.rel(ppath), plan_sha256=store.sha256(ppath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL), images=len(rows),
                  plan_counts=p["counts"], verification=checks, tolerances=tol, summary=summary)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, images=rows, edits=edit_rows))
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(verification=checks, summary={k: v for k, v in summary.items() if k != "examples"}),
                     indent=1, default=str))


def cell_of(u, anchor):
    lay = u["layout"]
    return int(lay["y"][anchor]), int(lay["x"][anchor])


def bootstrap_total(values):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    boot = v[rng.integers(0, len(v), (REPS, len(v)))].sum(1) * 1.0
    return dict(total=float(v.sum()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                if len(v) >= 5 else None)


def summarize(rows, edit_rows):
    out = dict(images=len(rows), edited_images=sum(r["edits"] > 0 for r in rows),
               edits=sum(r["edits"] for r in rows),
               overlapping_window_images=sum(bool(r.get("overlapping_windows")) for r in rows),
               nms_entered=sum(len(r["nms_entered"]) for r in rows), nms_left=sum(len(r["nms_left"]) for r in rows),
               nms_entered_person=sum(1 for r in rows for i in r["nms_entered"] if i[1] == bc.PERSON),
               nms_left_person=sum(1 for r in rows for i in r["nms_left"] if i[1] == bc.PERSON),
               kept_boxes_moved=sum(r["moved_boxes"] for r in rows),
               cls_change_if_not_fixed_max_abs=max((r.get("cls_change_if_not_fixed_max_abs", 0.0) for r in rows),
                                                   default=0.0))
    if edit_rows:
        out["target_iou"] = {k: float(np.mean([e[k] for e in edit_rows]))
                             for k in ("iou_before", "iou_isolated", "iou_joint")}
        out["joint_vs_isolated_px"] = dict(max=float(max(e["joint_vs_isolated_px"] for e in edit_rows)),
                                           over_0_01=int(sum(e["joint_vs_isolated_px"] > 0.01 for e in edit_rows)))
        out["edits_by_kind"] = {k: sum(e["kind"] == k for e in edit_rows) for k in ("matched", "borderline")}
    for thr in THRESHOLDS:
        t = str(thr)
        ev = [e for r in rows for e in r[t]["events"]]
        person = [e for e in ev if e["category_id"] == bc.PERSON]
        res = dict(person_tp_before=sum(r[t]["tp_before"] for r in rows),
                   person_tp_after=sum(r[t]["tp_after"] for r in rows),
                   all_tp_before=sum(r[t]["tp_before_all"] for r in rows),
                   all_tp_after=sum(r[t]["tp_after_all"] for r in rows))
        for name, group in (("person", person), ("all", ev)):
            for kind in ("gained", "lost"):
                sel = [e for e in group if e["gained"] == (kind == "gained")]
                res[f"{name}_{kind}"] = len(sel)
                res[f"{name}_{kind}_by_cause"] = {c: sum(e["cause"] == c for e in sel)
                                                  for c in ("box", "nms", "assignment")}
        res["person_net"] = bootstrap_total([r[t]["tp_after"] - r[t]["tp_before"] for r in rows])
        res["all_net"] = bootstrap_total([r[t]["tp_after_all"] - r[t]["tp_before_all"] for r in rows])
        res["examples"] = [dict(e, image_id=r["image_id"]) for r in rows for e in r[t]["events"]][:20]
        out[t] = res
    return out


def report(r):
    s, v, c = r["summary"], r["verification"], r["plan_counts"]
    lines = ["# Oracle input-72 box edits through NMS and matching", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images with a planned edit; it verifies the pipeline.", ""]
    lines += [
        f"Plan: {c['considered']} census detections (score ≥ 0.10), giving {c['matched']} matched and "
        f"{c['borderline']} borderline unmatched (IoU in [0.40, 0.50) with a person). {c['other_unmatched']} other "
        f"unmatched detections stay unedited. {c['no_better_option']} targets had no candidate better than no "
        f"edit. {s['edits']} edits ({s.get('edits_by_kind', {})}) applied jointly in {s['edited_images']} of "
        f"{s['images']} images. {s['overlapping_window_images']} images had edit windows within two cells. Class "
        "logits are fixed at their unedited values; the edited forward would have moved them by up to "
        f"{s['cls_change_if_not_fixed_max_abs']:.3f}. [Protocol](../../../input72_box_nms_protocol.md) · "
        f"[Plan](../{Path(r['plan']).name})", "",
        "Verification: " + ", ".join(f"{k} {val}" if isinstance(val, bool) else f"{k} {val:.1e}"
                                     for k, val in v.items()) + ".", ""]
    if "target_iou" in s:
        ti = s["target_iou"]
        lines += [f"Edited target anchors: IoU with their target {ti['iou_before']:.4f} unedited, "
                  f"{ti['iou_isolated']:.4f} isolated, {ti['iou_joint']:.4f} after the joint forward. Joint boxes "
                  f"differed from isolated boxes by at most {s['joint_vs_isolated_px']['max']:.3f} px "
                  f"({s['joint_vs_isolated_px']['over_0_01']} edits over 0.01 px).", ""]
    lines += ["## Matches after NMS and one-to-one matching", "",
              "| IoU | Person TP before → after | Person gains (box / NMS / assignment) | Person losses (box / NMS / "
              "assignment) | Person net [95% CI] | All-class net [95% CI] |", "|---|---|---|---|---:|---:|"]
    for thr in THRESHOLDS:
        x = s[str(thr)]

        def causes(key):
            b = x[key + "_by_cause"]
            return f"{x[key]} ({b['box']} / {b['nms']} / {b['assignment']})"

        def net(n):
            ci = n["ci95"]
            return f"{n['total']:+.0f}" + (f" [{ci[0]:+.0f}, {ci[1]:+.0f}]" if ci else "")
        lines.append(f"| {thr:.2f} | {x['person_tp_before']} → {x['person_tp_after']} | {causes('person_gained')} | "
                     f"{causes('person_lost')} | {net(x['person_net'])} | {net(x['all_net'])} |")
    lines += ["", "All-class gains and losses (box / NMS / assignment):", ""]
    for thr in THRESHOLDS:
        x = s[str(thr)]
        g, l = x["all_gained_by_cause"], x["all_lost_by_cause"]
        lines.append(f"- IoU {thr:.2f}: TP {x['all_tp_before']} → {x['all_tp_after']}; gained {x['all_gained']} "
                     f"({g['box']} / {g['nms']} / {g['assignment']}), lost {x['all_lost']} "
                     f"({l['box']} / {l['nms']} / {l['assignment']}).")
    lines += ["", "## NMS changes, counted separately", "",
              f"Across all images, {s['nms_entered']} detections entered and {s['nms_left']} left the final kept set "
              f"(persons: {s['nms_entered_person']} entered, {s['nms_left_person']} left). Class scores are fixed, so "
              "the pre-NMS candidate set is unchanged and every entry or exit comes from moved boxes. "
              f"{s['kept_boxes_moved']} kept detections changed box.", ""]
    ex = [e for thr in THRESHOLDS for e in s[str(thr)]["examples"]]
    if ex:
        lines += ["## Match changes (first examples)", "", "| Image | Annotation | Class | Change | Cause | IoU before | "
                  "IoU after |", "|---|---|---:|---|---|---:|---:|"]
        f = lambda x: "—" if x is None else f"{x:.4f}"
        for e in ex[:12]:
            lines.append(f"| {e['image_id']} | {e['ann_id']} | {e['category_id']} | "
                         f"{'gain' if e['gained'] else 'loss'} | {e['cause']} | {f(e['iou_before'])} | "
                         f"{f(e['iou_after'])} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--tag", required=True)
    a.add_argument("--smoke", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--plan", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"plan": plan, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
