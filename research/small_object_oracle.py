"""Small-object box oracle versus score oracle through normal postprocessing (ground-truth-guided diagnostics).

Protocol: research/small_object_oracle_protocol.md.

  freeze [--smoke] --tag T     reconcile the census with the planning counts, choose targets, apply the shared-anchor
                               rule and record exclusions; no edit is applied
  score --frozen PATH --tag T  baseline parity, identity edits, intended-input checks, one joint run per oracle per image,
                               matching at IoU 0.50 and 0.75 with causes

Both interventions are ground-truth-guided diagnostics on already-used tuning images. Held-out scoring is pending.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_choice as bc
import input72_box_edit as pilot
import input72_box_nms as nms
import rome_feasibility as rome
from box_head_sensitivity import COHORT
from spatial_trace_runner import store

OUT = store.REPO / "research/audit/small_object_oracle"
PROTOCOL = store.REPO / "research/small_object_oracle_protocol.md"
CENSUS = store.REPO / "research/audit/rome_feasibility_tune_v1.json"
PLANNING = store.REPO / "research/audit/small_object_oracle_planning.md"
BOOST = 1.5
THRESHOLDS = (0.50, 0.75)
REPS, SEED = 5000, 20261208
SMALL = rome.SMALL_AREA_MAX
ORACLES = ("box", "score")
CAUSES = ("ranking", "nms", "cap", "geometry", "reassignment")
PLANNING_COUNTS = {"fit": (980, 738, 558, 180), "check": (677, 501, 391, 110), "all": (1657, 1239, 949, 290)}
PLANNING_STAGES = {"dropped_by_per_class_topk": 128, "dropped_by_detection_cap": 79, "nms_suppressed": 61,
                   "below_score_threshold": 20, "in_final_output": 2}
LABEL = ("Ground-truth-guided diagnostics on the 500 already-used tuning images: ground truth chooses which anchors "
         "get a box replacement or a fixed +1.5 class-logit boost. Held-out scoring is pending.")


# ------------------------------------------------------------------------------------------------ freeze
def reconcile(objects):
    counts = {}
    for cohort in ("fit", "check", "all"):
        s = [o for o in objects if cohort == "all" or o["split"] == cohort]
        miss = [o for o in s if not o["final_hit"]]
        counts[cohort] = (len(s), len(miss), sum(not o["usable"] for o in miss), sum(o["usable"] for o in miss))
    stages = Counter(o["trace"]["stage"] for o in objects if o["usable"] and not o["final_hit"])
    ok = counts == PLANNING_COUNTS and dict(stages) == PLANNING_STAGES
    return ok, {k: list(v) for k, v in counts.items()}, dict(stages)


def choose_targets(objects):
    """Per oracle: misses in its group, one target per (image, anchor) by the shared-anchor rule."""
    out = {}
    for oracle, usable in (("box", False), ("score", True)):
        group = [o for o in objects if not o["final_hit"] and o["usable"] == usable]
        by_anchor = {}
        for o in group:
            by_anchor.setdefault((o["image_id"], o["anchor"]["index"]), []).append(o)
        kept, excluded = [], []
        for objs in by_anchor.values():
            objs = sorted(objs, key=lambda o: (-o["anchor"]["decoded_iou"], o["ann_id"]))
            kept.append(objs[0])
            excluded.extend(objs[1:])
        row = lambda o, why=None: dict(image_id=o["image_id"], ann_id=o["ann_id"], category_id=o["category_id"],
                                       split=o["split"], anchor=o["anchor"]["index"],
                                       decoded_iou=o["anchor"]["decoded_iou"], baseline_stage=o["trace"]["stage"],
                                       **({"excluded": why} if why else {}))
        out[oracle] = dict(candidates=len(group), targets=[row(o) for o in kept],
                           excluded=[row(o, "shared_anchor") for o in excluded],
                           shared_anchor_groups=sum(len(v) > 1 for v in by_anchor.values()))
    return out


def freeze(args):
    path = OUT / f"frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    census = json.loads(CENSUS.read_text())
    ok, counts, stages = reconcile(census["objects"])
    if not ok:
        raise SystemExit(f"census does not reconcile with the planning counts: {counts} {stages}")
    _, _, _, coco, tune, tune_checks = pilot.load()
    assert {im["image_id"] for im in census["images"]} == set(tune)
    plan = choose_targets(census["objects"])
    images = list(tune)
    if args.smoke:
        with_target = {t["image_id"] for p in plan.values() for t in p["targets"]}
        images = [i for i in tune if i in with_target][:2]
        for p in plan.values():
            p["targets"] = [t for t in p["targets"] if t["image_id"] in images]
            p["excluded"] = [t for t in p["excluded"] if t["image_id"] in images]
    summary = {o: dict(candidates=p["candidates"], targets=len(p["targets"]), excluded_shared_anchor=len(p["excluded"]),
                       shared_anchor_groups=p["shared_anchor_groups"],
                       target_images=len({t["image_id"] for t in p["targets"]}),
                       baseline_stage=dict(Counter(t["baseline_stage"] for t in p["targets"])))
               for o, p in plan.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    store.write_json(path, dict(
        label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        census=store.rel(CENSUS), census_sha256=store.sha256(CENSUS), planning_sha256=store.sha256(PLANNING),
        reconciled=dict(counts=counts, usable_miss_stages=stages), tuning_checks=tune_checks,
        cohort_ids_sha256=store.sha256(COHORT), boost=BOOST, thresholds=list(THRESHOLDS),
        shared_anchor_rule="per oracle: keep the highest decoded IoU per (image, anchor); ties to the lower annotation id",
        sealed="tuning images only; final cohort read as IDs; [4000:5000] never read",
        images=images, summary=summary, plan=plan))
    print(json.dumps(dict(reconciled=counts, summary=summary), indent=1))


# ------------------------------------------------------------------------------------------------ runs
def run(model, u, logits, decoded, x_img):
    """Normal postprocess with provenance: candidates, NMS survivors and final kept detections by (anchor, label)."""
    with torch.no_grad():
        pp = rome.traced_postprocess(model, logits, decoded)
        keep = pp["keep"]
        h0, w0 = x_img.shape[-2:]
        final = model.transform.postprocess([{"boxes": pp["boxes"][keep].clone(), "scores": pp["scores"][keep],
                                              "labels": pp["labels"][keep]}], u["images"].image_sizes, [(h0, w0)])[0]
    ident = lambda j: (int(pp["anchor"][j]), int(pp["labels"][j]))
    return dict(final=final, ids=[ident(j) for j in keep.tolist()],
                candidates={ident(j) for j in range(len(pp["anchor"]))},
                nms_kept={ident(j) for j in pp["keep_all"].tolist()})


def same_final(a, b):
    fa, fb = a["final"], b["final"]
    return all(torch.equal(fa[k], fb[k]) for k in ("boxes", "scores", "labels"))


def cause(ident, other, box_other, g_box, thr):
    if ident not in other["candidates"]:
        return "ranking"
    if ident not in other["nms_kept"]:
        return "nms"
    if ident not in other["ids"]:
        return "cap"
    v = float(box_iou(box_other[None], g_box[None])[0, 0])
    return "geometry" if v < thr else "reassignment"


def compare(before, after, anns, gtb, labels, thr, category):
    fb, fa = before["final"], after["final"]
    mb = nms.greedy(fb["boxes"], fb["scores"], fb["labels"], gtb, labels, thr)[1]
    ma = nms.greedy(fa["boxes"], fa["scores"], fa["labels"], gtb, labels, thr)[1]
    events = []
    for g in range(len(anns)):
        if (g in mb) == (g in ma):
            continue
        gained = g in ma
        ident = after["ids"][ma[g]] if gained else before["ids"][mb[g]]
        other = before if gained else after
        box_other = other["final"]["boxes"][other["ids"].index(ident)] if ident in other["ids"] else None
        events.append(dict(ann_id=anns[g]["id"], category=category[g], class_id=int(labels[g]), gained=gained,
                           cause=cause(ident, other, box_other, gtb[g], thr), detection=list(ident)))
    tp = lambda m: Counter(category[g] for g in m)
    return dict(events=events, tp_before=dict(tp(mb)), tp_after=dict(tp(ma)),
                fp_before=len(fb["boxes"]) - len(mb), fp_after=len(fa["boxes"]) - len(ma))


def score(args):
    root = OUT / f"score__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    if store.sha256(PROTOCOL) != frozen["protocol_sha256"] or store.sha256(CENSUS) != frozen["census_sha256"]:
        raise SystemExit("protocol or census changed since freeze")
    census = json.loads(CENSUS.read_text())
    census_by_image = {}
    for o in census["objects"]:
        census_by_image.setdefault(o["image_id"], []).append(o)
    targets = {o: {} for o in ORACLES}
    for o in ORACLES:
        for t in frozen["plan"][o]["targets"]:
            targets[o].setdefault(t["image_id"], []).append(t)
    torch.set_num_threads(args.threads)
    _, model, preprocess, coco, tune, _ = pilot.load()
    assert set(frozen["images"]) <= set(tune)
    checks = dict(unedited_checks_ok=True, baseline_postprocess_reproduced=True, census_anchor_reproduced=True,
                  census_usable_reproduced=True, census_hit_reproduced=True, identity_box=True, identity_score=True,
                  box_only_planned_rows=True, box_rows_equal_planned=True, score_only_planned_entries=True,
                  score_delta_max_abs_error=0.0)
    rows, t0 = [], time.time()
    for count, iid in enumerate(frozen["images"], 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        logits, decoded = head_out["cls_logits"][0], u["decoded"]
        base = run(model, u, logits, decoded, x_img)
        checks["unedited_checks_ok"] &= all(v if isinstance(v, bool) else v < (1e-3 if "px" in k else 1e-4)
                                            for k, v in u["checks"].items())
        checks["baseline_postprocess_reproduced"] &= all(torch.equal(base["final"][k], final[k])
                                                         for k in ("boxes", "scores", "labels"))
        anns, gtb, labels = nms.gt_of(coco, iid)
        ih, iw = u["size"]
        h0, w0 = x_img.shape[-2:]
        scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
        index_of = {a["id"]: k for k, a in enumerate(anns)}
        m50 = nms.greedy(final["boxes"], final["scores"], final["labels"], gtb, labels, 0.5)[1]
        for o in census_by_image.get(iid, []):
            g = index_of[o["ann_id"]]
            best_iou, best = box_iou((gtb[g] * scale)[None], decoded).max(dim=1)
            checks["census_anchor_reproduced"] &= int(best[0]) == o["anchor"]["index"]
            checks["census_usable_reproduced"] &= (float(best_iou[0]) >= rome.USABLE_IOU) == o["usable"]
            checks["census_hit_reproduced"] &= (g in m50) == o["final_hit"]
        row = dict(image_id=iid)
        for oracle in ORACLES:
            plan = targets[oracle].get(iid, [])
            row[oracle] = dict(targets=len(plan))
            if not plan:
                continue
            target_ids = {t["ann_id"] for t in plan}
            category = ["target" if a["id"] in target_ids else ("other_small" if a["area"] <= SMALL else "non_small")
                        for a in anns]
            if oracle == "box":
                ident_dec = decoded.clone()
                for t in plan:
                    ident_dec[t["anchor"]] = decoded[t["anchor"]]
                checks["identity_box"] &= same_final(run(model, u, logits, ident_dec, x_img), base)
                edited = decoded.clone()
                planned = {}
                for t in plan:
                    planned[t["anchor"]] = gtb[index_of[t["ann_id"]]] * scale
                    edited[t["anchor"]] = planned[t["anchor"]]
                changed = set(torch.nonzero((edited != decoded).any(1))[:, 0].tolist())
                checks["box_only_planned_rows"] &= changed <= set(planned)
                checks["box_rows_equal_planned"] &= all(torch.equal(edited[a], b.to(edited.dtype))
                                                        for a, b in planned.items())
                after = run(model, u, logits, edited, x_img)
            else:
                ident_log = logits.clone()
                for t in plan:
                    ident_log[t["anchor"], t["category_id"]] += 0.0
                checks["identity_score"] &= same_final(run(model, u, ident_log, decoded, x_img), base)
                edited = logits.clone()
                for t in plan:
                    edited[t["anchor"], t["category_id"]] += BOOST
                diff = edited - logits
                nz = {tuple(x) for x in torch.nonzero(diff).tolist()}
                checks["score_only_planned_entries"] &= nz <= {(t["anchor"], t["category_id"]) for t in plan}
                checks["score_delta_max_abs_error"] = max(checks["score_delta_max_abs_error"], max(
                    float(abs(diff[t["anchor"], t["category_id"]] - BOOST)) for t in plan))
                after = run(model, u, edited, decoded, x_img)
            for thr in THRESHOLDS:
                c = compare(base, after, anns, gtb, labels, thr, category)
                c["targets_matched_after"] = sum(1 for e in c["events"] if e["category"] == "target" and e["gained"])
                row[oracle][str(thr)] = c
        rows.append(row)
        if count % 50 == 0 or count == len(frozen["images"]):
            print(f"[{count}/{len(frozen['images'])}] images, {time.time() - t0:.0f}s", flush=True)
    failed = [k for k, v in checks.items() if (v is False) or (k == "score_delta_max_abs_error" and v > 1e-5)]
    if failed:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in failed} }")
    summary = summarize(rows, frozen)
    root.mkdir(parents=True)
    result = dict(label=LABEL, smoke=frozen["smoke"], frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL), images=len(rows),
                  freeze_summary=frozen["summary"], reconciled=frozen["reconciled"], verification=checks,
                  summary=summary)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, images=rows))
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(verification=checks, summary=summary), indent=1, default=str)[:6000])


# ------------------------------------------------------------------------------------------------ summary
def per_image_values(rows, oracle, thr):
    out = []
    for r in rows:
        x = r[oracle].get(str(thr))
        n = r[oracle]["targets"]
        if x is None:
            out.append(dict(n=n, **{k: 0.0 for k in FIELDS}))
            continue
        ev = x["events"]
        cnt = lambda cat, gained: sum(1 for e in ev if e["category"] in cat and e["gained"] == gained)
        v = dict(n=n, small_gain=cnt(("target", "other_small"), True), small_loss=cnt(("target", "other_small"), False),
                 target_gain=cnt(("target",), True), other_small_gain=cnt(("other_small",), True),
                 other_small_loss=cnt(("other_small",), False), non_small_gain=cnt(("non_small",), True),
                 non_small_loss=cnt(("non_small",), False), fp_change=x["fp_after"] - x["fp_before"])
        v["small_net"] = v["small_gain"] - v["small_loss"]
        v["outside_net"] = v["other_small_gain"] + v["non_small_gain"] - v["other_small_loss"] - v["non_small_loss"]
        v["all_net"] = sum(1 if e["gained"] else -1 for e in ev)
        out.append(v)
    return out


FIELDS = ("small_gain", "small_loss", "small_net", "target_gain", "other_small_gain", "other_small_loss",
          "non_small_gain", "non_small_loss", "outside_net", "all_net", "fp_change")


def boot(values, n):
    v, d = np.asarray(values, float), np.asarray(n, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(v), (REPS, len(v)))
    tot = v[idx].sum(1)
    den = d[idx].sum(1)
    ratio = np.where(den > 0, tot / np.maximum(den, 1), np.nan)
    ok = len(v) >= 5
    return dict(total=float(v.sum()), ci95=[float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))]
                if ok else None,
                per_target=float(v.sum() / d.sum()) if d.sum() else None,
                per_target_ci95=[float(np.nanpercentile(ratio, 2.5)), float(np.nanpercentile(ratio, 97.5))]
                if ok and d.sum() else None)


def summarize(rows, frozen):
    out = {}
    for oracle in ORACLES:
        out[oracle] = dict(edited_targets=sum(r[oracle]["targets"] for r in rows),
                           edited_images=sum(r[oracle]["targets"] > 0 for r in rows))
        for thr in THRESHOLDS:
            vals = per_image_values(rows, oracle, thr)
            n = [v["n"] for v in vals]
            res = {f: boot([v[f] for v in vals], n) for f in FIELDS}
            ev = [e for r in rows for e in (r[oracle].get(str(thr)) or {}).get("events", [])]
            res["causes"] = {f"{cat}_{'gained' if g else 'lost'}": {c: sum(1 for e in ev if e["category"] == cat and
                                                                         e["gained"] == g and e["cause"] == c)
                                                                    for c in CAUSES}
                             for cat in ("target", "other_small", "non_small") for g in (True, False)}
            res["fp_before"] = sum((r[oracle].get(str(thr)) or {}).get("fp_before", 0) for r in rows)
            out[oracle][str(thr)] = res
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt(b, per=False, digits=3):
    if per:
        if b["per_target"] is None:
            return "—"
        ci = b["per_target_ci95"]
        return f"{b['per_target']:+.{digits}f}" + (f" [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]" if ci else "")
    ci = b["ci95"]
    return f"{b['total']:+.0f}" + (f" [{ci[0]:+.0f}, {ci[1]:+.0f}]" if ci else "")


def report(r):
    s, fz, v = r["summary"], r["freeze_summary"], r["verification"]
    lines = ["# Small-object box oracle versus score oracle", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images with a target; it verifies the pipeline.", ""]
    rc = r["reconciled"]["counts"]["all"]
    lines += [
        f"The census reconciled with the planning counts: {rc[0]} small objects, {rc[1]} final misses, {rc[2]} "
        f"without a usable box and {rc[3]} with one (fit and check cohorts and baseline stages also match). "
        "[Protocol](../../../small_object_oracle_protocol.md) · [Frozen targets](../" + Path(r["frozen"]).name + ")", "",
        "| Oracle | Edit | Miss group | Candidates | Excluded by shared-anchor rule | Edited targets (images) |",
        "|---|---|---|---:|---:|---:|"]
    for o, edit, grp in (("box", "decoded box := ground truth; scores fixed", "no usable box"),
                         ("score", f"target-class logit +{BOOST}; boxes fixed", "usable box")):
        f = fz[o]
        lines.append(f"| {o} | {edit} | {grp} | {f['candidates']} | {f['excluded_shared_anchor']} | {f['targets']} "
                     f"({f['target_images']}) |")
    lines += ["", "Baseline fate of the edited targets' selected anchors: " + "; ".join(
        f"{o}: " + ", ".join(f"{k} {n}" for k, n in sorted(fz[o]["baseline_stage"].items(), key=lambda x: -x[1]))
        for o in ORACLES) + ".", "",
        "Verification: " + ", ".join(f"{k} {val}" if isinstance(val, bool) else f"{k} {val:.1e}"
                                     for k, val in v.items()) + ".", ""]
    for thr in THRESHOLDS:
        lines += [f"## IoU {thr:.2f}", "",
                  "| Measure | Box oracle total [95% CI] | Box per edited target | Score oracle total [95% CI] | "
                  "Score per edited target |", "|---|---:|---:|---:|---:|"]
        names = [("small_net", "Net new small-object matches"), ("small_gain", "Small-object gains (gross)"),
                 ("small_loss", "Small-object losses (gross)"), ("target_gain", "Edited targets newly matched"),
                 ("other_small_gain", "Other small objects gained"), ("other_small_loss", "Other small objects lost"),
                 ("non_small_gain", "Non-small objects gained"), ("non_small_loss", "Non-small objects lost"),
                 ("outside_net", "Net change outside the target group"), ("all_net", "Net change, all objects"),
                 ("fp_change", "Change in false positives")]
        for k, name in names:
            b, sc = s["box"][str(thr)][k], s["score"][str(thr)][k]
            lines.append(f"| {name} | {fmt(b)} | {fmt(b, True)} | {fmt(sc)} | {fmt(sc, True)} |")
        lines += ["", "Causes (ranking / NMS / cap / geometry / reassignment):", ""]
        for o in ORACLES:
            cz = s[o][str(thr)]["causes"]
            parts = []
            for key, c in cz.items():
                if sum(c.values()):
                    parts.append(f"{key.replace('_', ' ')} " + " / ".join(str(c[x]) for x in CAUSES))
            lines.append(f"- {o} oracle: " + ("; ".join(parts) if parts else "no match changes") + ".")
        lines.append("")
    lines += [f"Edited images: box {s['box']['edited_images']}, score {s['score']['edited_images']}. Per-target values "
              "divide totals by edited targets, and their intervals resample images with numerator and denominator "
              "together. False positives are final detections left unmatched (all classes).", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--tag", required=True)
    f.add_argument("--smoke", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"freeze": freeze, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
