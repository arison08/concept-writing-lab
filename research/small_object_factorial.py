"""Box correction x score promotion on one frozen set of missed small objects (ground-truth-guided diagnostics).

Protocol: research/small_object_factorial_protocol.md. Reuses small_object_oracle (postprocess with provenance,
matching, frozen targets).

  freeze [--smoke] --tag T     union of the frozen small_object_oracle tune_v1 targets with the cross-group
                               shared-anchor rule; exclusions recorded; no edit applied
  score --frozen PATH --tag T  baseline, box, score and both conditions per image; per-target recovery classes;
                               run-level net matches and COCO small-object AP

Held-out images stay sealed; held-out scoring is pending.
"""

import argparse
import contextlib
import copy
import io
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou

import input72_box_choice as bc
import input72_box_edit as pilot
import input72_box_nms as nms
import rome_feasibility as rome
import small_object_oracle as soo
from box_head_sensitivity import COHORT
from spatial_trace_runner import store

OUT = soo.OUT
PROTOCOL = store.REPO / "research/small_object_factorial_protocol.md"
SOURCE = soo.OUT / "frozen__tune_v1.json"
SOURCE_RUN = soo.OUT / "score__tune_v1"
CONDITIONS = ("baseline", "box", "score", "both")
REPS, SEED = 5000, 20261209
LABEL = ("Ground-truth-guided diagnostics on the 500 already-used tuning images: box correction, score promotion "
         "(+1.5) and both, on one frozen set of missed small objects and anchors. Held-out scoring is pending.")


# ------------------------------------------------------------------------------------------------ freeze
def freeze(args):
    path = OUT / f"factorial_frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    src = json.loads(SOURCE.read_text())
    if src["smoke"]:
        raise SystemExit("the source must be the full tune_v1 freeze")
    union = [dict(t, group="no_usable_box") for t in src["plan"]["box"]["targets"]] + \
            [dict(t, group="usable_box") for t in src["plan"]["score"]["targets"]]
    by_anchor = {}
    for t in union:
        by_anchor.setdefault((t["image_id"], t["anchor"]), []).append(t)
    targets, excluded = [], []
    for ts in by_anchor.values():
        ts = sorted(ts, key=lambda t: (-t["decoded_iou"], t["ann_id"]))
        targets.append(ts[0])
        excluded.extend(dict(t, excluded="cross_group_shared_anchor") for t in ts[1:])
    _, _, _, coco, tune, tune_checks = pilot.load()
    order = {iid: k for k, iid in enumerate(tune)}
    targets.sort(key=lambda t: (order[t["image_id"]], t["anchor"]))
    images = list(tune)
    if args.smoke:
        with_target = {t["image_id"] for t in targets}
        images = [i for i in tune if i in with_target][:2]
        targets = [t for t in targets if t["image_id"] in images]
        excluded = [t for t in excluded if t["image_id"] in images]
    summary = dict(source_targets=len(union), excluded_within_group=dict(
                       box=len(src["plan"]["box"]["excluded"]), score=len(src["plan"]["score"]["excluded"])),
                   excluded_cross_group=len(excluded), targets=len(targets),
                   target_images=len({t["image_id"] for t in targets}),
                   by_group=dict(Counter(t["group"] for t in targets)))
    store.write_json(path, dict(
        label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        source=store.rel(SOURCE), source_sha256=store.sha256(SOURCE), census_sha256=src["census_sha256"],
        tuning_checks=tune_checks, cohort_ids_sha256=store.sha256(COHORT), boost=soo.BOOST,
        shared_anchor_rule="per (image, anchor) over the union: highest census decoded IoU; ties to the lower annotation id",
        sealed="tuning images only; final cohort read as IDs; [4000:5000] and held-out slices never read",
        images=images, summary=summary, targets=targets, excluded=excluded))
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------------------------------------ score
def coco_dets(final, iid):
    out = []
    for b, s, l in zip(final["boxes"].tolist(), final["scores"].tolist(), final["labels"].tolist()):
        out.append(dict(image_id=iid, category_id=int(l), bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], score=float(s)))
    return out


def coco_ap(coco, dets, images):
    if not dets:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        res = coco.loadRes(copy.deepcopy(dets))
        ev = COCOeval(coco, res, "bbox")
        ev.params.imgIds = list(images)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    p = ev.eval["precision"]                     # [T, R, K, A, M]; area index 1 = small, maxDets index 2 = 100

    def ap(t, area):
        x = p[t, :, :, area, 2] if t is not None else p[:, :, :, area, 2]
        x = x[x > -1]
        return float(x.mean()) if x.size else None
    return dict(ap_small=float(ev.stats[3]), ap50_small=ap(0, 1), ap75_small=ap(5, 1), ap_all=float(ev.stats[0]),
                ap50_all=float(ev.stats[1]), ap75_all=float(ev.stats[2]))


def score(args):
    root = OUT / f"factorial__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    if store.sha256(PROTOCOL) != frozen["protocol_sha256"] or store.sha256(SOURCE) != frozen["source_sha256"]:
        raise SystemExit("protocol or source targets changed since freeze")
    census = json.loads(soo.CENSUS.read_text())
    if store.sha256(soo.CENSUS) != frozen["census_sha256"]:
        raise SystemExit("census changed")
    census_by_image = {}
    for o in census["objects"]:
        census_by_image.setdefault(o["image_id"], []).append(o)
    by_image = {}
    for t in frozen["targets"]:
        by_image.setdefault(t["image_id"], []).append(t)
    prior = {r["image_id"]: r for r in json.loads((SOURCE_RUN / "records.json").read_text())["images"]} \
        if (SOURCE_RUN / "records.json").exists() else {}
    torch.set_num_threads(args.threads)
    _, model, preprocess, coco, tune, _ = pilot.load()
    assert set(frozen["images"]) <= set(tune)
    checks = dict(unedited_checks_ok=True, baseline_postprocess_reproduced=True, census_reproduced=True,
                  identity_reproduced=True, box_rows_only_planned=True, score_entries_only_planned=True,
                  both_equals_union=True, score_delta_max_abs_error=0.0, baseline_tp_equals_prior_run=True,
                  prior_images_compared=0)
    dets = {c: [] for c in CONDITIONS}
    rows, target_rows, t0 = [], [], time.time()
    for count, iid in enumerate(frozen["images"], 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        logits, decoded = head_out["cls_logits"][0], u["decoded"]
        base = soo.run(model, u, logits, decoded, x_img)
        checks["unedited_checks_ok"] &= all(v if isinstance(v, bool) else v < (1e-3 if "px" in k else 1e-4)
                                            for k, v in u["checks"].items())
        checks["baseline_postprocess_reproduced"] &= soo.same_final(base, dict(final=final))
        anns, gtb, labels = nms.gt_of(coco, iid)
        ih, iw = u["size"]
        h0, w0 = x_img.shape[-2:]
        scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
        index_of = {a["id"]: k for k, a in enumerate(anns)}
        m50 = nms.greedy(final["boxes"], final["scores"], final["labels"], gtb, labels, 0.5)[1]
        for o in census_by_image.get(iid, []):
            g = index_of[o["ann_id"]]
            best_iou, best = box_iou((gtb[g] * scale)[None], decoded).max(dim=1)
            checks["census_reproduced"] &= (int(best[0]) == o["anchor"]["index"] and
                                            (float(best_iou[0]) >= rome.USABLE_IOU) == o["usable"] and
                                            (g in m50) == o["final_hit"])
        plan = by_image.get(iid, [])
        runs = {"baseline": base}
        if plan:
            boxes = {t["anchor"]: (gtb[index_of[t["ann_id"]]] * scale).to(decoded.dtype) for t in plan}
            entries = {(t["anchor"], t["category_id"]) for t in plan}
            ident_dec, ident_log = decoded.clone(), logits.clone()
            for a in boxes:
                ident_dec[a] = decoded[a]
            for a, c in entries:
                ident_log[a, c] += 0.0
            checks["identity_reproduced"] &= soo.same_final(soo.run(model, u, ident_log, ident_dec, x_img), base)
            dec_e, log_e = decoded.clone(), logits.clone()
            for a, b in boxes.items():
                dec_e[a] = b
            for a, c in entries:
                log_e[a, c] += soo.BOOST
            rows_changed = set(torch.nonzero((dec_e != decoded).any(1))[:, 0].tolist())
            ent_changed = {tuple(x) for x in torch.nonzero(log_e != logits).tolist()}
            checks["box_rows_only_planned"] &= rows_changed <= set(boxes) and all(
                torch.equal(dec_e[a], b) for a, b in boxes.items())
            checks["score_entries_only_planned"] &= ent_changed <= entries
            checks["score_delta_max_abs_error"] = max(checks["score_delta_max_abs_error"], max(
                float(abs(log_e[a, c] - logits[a, c] - soo.BOOST)) for a, c in entries))
            runs["box"] = soo.run(model, u, logits, dec_e, x_img)
            runs["score"] = soo.run(model, u, log_e, decoded, x_img)
            runs["both"] = soo.run(model, u, log_e, dec_e, x_img)
            checks["both_equals_union"] &= rows_changed <= set(boxes) and ent_changed <= entries
        else:
            runs.update(box=base, score=base, both=base)
        for c in CONDITIONS:
            dets[c].extend(coco_dets(runs[c]["final"], iid))
        target_ids = {t["ann_id"] for t in plan}
        small = [a["area"] <= soo.SMALL for a in anns]
        row = dict(image_id=iid, targets=len(plan))
        for thr in soo.THRESHOLDS:
            matched = {}
            for c in CONDITIONS:
                f = runs[c]["final"]
                matched[c] = set(nms.greedy(f["boxes"], f["scores"], f["labels"], gtb, labels, thr)[1])
            row[str(thr)] = {c: dict(all=len(matched[c]), small=sum(1 for g in matched[c] if small[g]),
                                     fp=len(runs[c]["final"]["boxes"]) - len(matched[c])) for c in CONDITIONS}
            if iid in prior:
                for oracle in soo.ORACLES:
                    pr = prior[iid][oracle].get(str(thr))
                    if pr is not None:
                        checks["prior_images_compared"] += 1
                        checks["baseline_tp_equals_prior_run"] &= sum(pr["tp_before"].values()) == len(matched["baseline"])
            for t in plan:
                g = index_of[t["ann_id"]]
                rec = {c: g in matched[c] for c in CONDITIONS}
                assert not rec["baseline"]
                target_rows.append(dict(image_id=iid, ann_id=t["ann_id"], group=t["group"], threshold=thr,
                                        box=rec["box"], score=rec["score"], both=rec["both"]))
        rows.append(row)
        if count % 50 == 0 or count == len(frozen["images"]):
            print(f"[{count}/{len(frozen['images'])}] images, {time.time() - t0:.0f}s", flush=True)
    bad = [k for k, v in checks.items() if v is False or (k == "score_delta_max_abs_error" and v > 1e-5)]
    if bad:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in bad} }")
    ap = {c: coco_ap(coco, dets[c], frozen["images"]) for c in CONDITIONS}
    result = dict(label=LABEL, smoke=frozen["smoke"], frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL), images=len(rows),
                  freeze_summary=frozen["summary"], verification=checks,
                  recovery=recovery(target_rows), run_level=run_level(rows), ap=ap)
    root.mkdir(parents=True)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, images=rows, targets=target_rows))
    for c in CONDITIONS:
        store.write_json(root / f"detections_{c}.json", dets[c])
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(verification=checks, recovery=result["recovery"], ap=ap), indent=1, default=str)[:5000])


def classes(t):
    b, s, j = t["box"], t["score"], t["both"]
    if b and s:
        return "both_single_edits"
    if b:
        return "box_alone_only"
    if s:
        return "score_alone_only"
    if j:
        return "only_both"
    return "not_recovered"


def recovery(target_rows):
    out = {}
    for thr in soo.THRESHOLDS:
        for group in ("all", "no_usable_box", "usable_box"):
            ts = [t for t in target_rows if t["threshold"] == thr and (group == "all" or t["group"] == group)]
            c = Counter(classes(t) for t in ts)
            out[f"{thr}|{group}"] = dict(
                targets=len(ts), **{k: c.get(k, 0) for k in ("both_single_edits", "box_alone_only", "score_alone_only",
                                                            "only_both", "not_recovered")},
                box=sum(t["box"] for t in ts), score=sum(t["score"] for t in ts), either=sum(t["box"] or t["score"]
                                                                                            for t in ts),
                both_condition=sum(t["both"] for t in ts),
                single_but_not_both=sum((t["box"] or t["score"]) and not t["both"] for t in ts))
    return out


def run_level(rows):
    out = {}
    for thr in soo.THRESHOLDS:
        for c in CONDITIONS[1:]:
            for scope in ("all", "small", "fp"):
                d = np.array([r[str(thr)][c][scope] - r[str(thr)]["baseline"][scope] for r in rows], float)
                rng = np.random.default_rng(SEED)
                boot = d[rng.integers(0, len(d), (REPS, len(d)))].sum(1)
                out[f"{thr}|{c}|{scope}"] = dict(
                    total=float(d.sum()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                    if len(d) >= 5 else None)
        for scope in ("all", "small", "fp"):
            out[f"{thr}|baseline|{scope}_count"] = sum(r[str(thr)]["baseline"][scope] for r in rows)
    return out


# ------------------------------------------------------------------------------------------------ report
def report(r):
    fz, rec, rl, ap = r["freeze_summary"], r["recovery"], r["run_level"], r["ap"]
    lines = ["# Box correction × score promotion on missed small objects", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images with a target; it verifies the pipeline.", ""]
    lines += [
        f"Targets: {fz['source_targets']} frozen `small_object_oracle` tune_v1 targets (after "
        f"{fz['excluded_within_group']['box']} + {fz['excluded_within_group']['score']} within-group shared-anchor "
        f"exclusions). The cross-group shared-anchor rule removed {fz['excluded_cross_group']} more, leaving "
        f"{fz['targets']} targets in {fz['target_images']} images ({fz['by_group']}). Every condition edits the same "
        "anchors jointly per image. [Protocol](../../../small_object_factorial_protocol.md) · "
        f"[Frozen targets](../{Path(r['frozen']).name})", "",
        "Verification: " + ", ".join(f"{k} {v}" if isinstance(v, (bool, int)) else f"{k} {v:.1e}"
                                     for k, v in r["verification"].items()) + ".", ""]
    for thr in soo.THRESHOLDS:
        lines += [f"## Per-target recovery at IoU {thr:.2f}", "",
                  "| Targets | Box and score each alone | Box alone only | Score alone only | Only both | Not "
                  "recovered | Either single | Both condition | Single but not both |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for group in ("all", "no_usable_box", "usable_box"):
            x = rec[f"{thr}|{group}"]
            lines.append(f"| {group.replace('_', ' ')} ({x['targets']}) | {x['both_single_edits']} | "
                         f"{x['box_alone_only']} | {x['score_alone_only']} | {x['only_both']} | {x['not_recovered']} | "
                         f"{x['either']} | {x['both_condition']} | {x['single_but_not_both']} |")
        lines.append("")
    lines += [f"## Run level ({r['images']} images)", "",
              "| IoU | Condition | Net matches, all objects [95% CI] | Net small-object matches [95% CI] | "
              "Change in false positives |", "|---|---|---:|---:|---:|"]
    f = lambda x: f"{x['total']:+.0f}" + (f" [{x['ci95'][0]:+.0f}, {x['ci95'][1]:+.0f}]" if x["ci95"] else "")
    for thr in soo.THRESHOLDS:
        lines.append(f"| {thr:.2f} | baseline | {rl[f'{thr}|baseline|all_count']} matches | "
                     f"{rl[f'{thr}|baseline|small_count']} small matches | {rl[f'{thr}|baseline|fp_count']} FP |")
        for c in CONDITIONS[1:]:
            lines.append(f"| {thr:.2f} | {c} | {f(rl[f'{thr}|{c}|all'])} | {f(rl[f'{thr}|{c}|small'])} | "
                         f"{f(rl[f'{thr}|{c}|fp'])} |")
    lines += ["", "COCO bbox evaluation on the 500 tuning images (maxDets 100). Point estimates, no interval:", "",
              "| Condition | AP small (0.50:0.95) | AP50 small | AP75 small | AP all | AP50 all | AP75 all |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    g = lambda v: "—" if v is None else f"{100 * v:.2f}"
    for c in CONDITIONS:
        a = ap[c]
        if a is None:
            continue
        lines.append(f"| {c} | {g(a['ap_small'])} | {g(a['ap50_small'])} | {g(a['ap75_small'])} | {g(a['ap_all'])} | "
                     f"{g(a['ap50_all'])} | {g(a['ap75_all'])} |")
    lines += ["", "False positives are final detections left unmatched. Because the 300-detection cap almost always "
              "binds, their change mirrors the change in matches.", ""]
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
