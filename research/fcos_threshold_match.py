"""Records-only FCOS comparison: 1.20x inference resize versus a lower confidence threshold at the original resize,
at a matched false-positive cost.

Question: does the 1.20x resize at score 0.50 recover more people than lowering the original-size threshold until it
spends the same number of false positives?

No model runs. Both operating points are read from saved predictions:
  tuning      research/audit/fcos_aug/discovery__resize_grid_v1   (277 tuning images, baseline and scale:1.2)
  evaluation  research/audit/fcos_aug/evaluation__v1              (300 registered images, baseline and scale:1.2)

Matching and crowd handling are `fcos_aug_pilot.greedy_match` and `fcos_aug_pilot.crowd_ignored`, re-run on the saved
detections. Before any sweep the re-run must reproduce the saved per-detection status and the reported 0.50 TP and FP
counts.

Operating points are defined on the saved postprocessed output (diagnostic floor 0.05, per-level top-k 1000, 100
detections per image across classes), the same postprocessing as the confirmed 1.20x test. A threshold t keeps saved
person detections with score >= t. Greedy matching runs in descending score order, so matching only the detections
>= t gives the same assignments as matching all of them and keeping those >= t; the check stage verifies this. Every
saved image hit the 100-detection cap. For a model rerun with score_thresh = t, an image's person list is provably the
same only when it has a saved person detection with score <= t (then the cap boundary lies at or below t). The report
counts the images where this cannot be shown.

Stages:
  check     synthetic threshold-tie and crowd-ignored cases, then record validation on both sources
  select    sweep thresholds on tuning, choose and freeze one (never opens the evaluation records)
  evaluate  apply both frozen operating points to the evaluation records once
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import fcos_aug_pilot as pilot

SCRIPT = Path(__file__).resolve()
OUT = pilot.REPO / "research/audit/fcos_threshold_match"
TUNING = pilot.OUT / "discovery__resize_grid_v1"
EVALUATION = pilot.OUT / "evaluation__v1"
FIRST_BASELINE = pilot.OUT / "discovery__v1"
LOCK = pilot.OUT / "lock__v1.json"
BASE, RESIZE = "baseline", "scale:1.2"
RESIZE_THRESHOLD = 0.50
FLOOR = 0.05
BAND = (0.30, 0.50)
N_BOOT, LEVEL, SEED = 5000, 0.95, 0
PREFIX_GRID = [round(x, 2) for x in np.arange(0.05, 1.0, 0.05)]


# ------------------------------------------------------------------------------------------------ sources
def source(run_dir):
    """Manifest, records in manifest order and SHA-256 of every file read."""
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = [run_dir / "shards" / f"image_{i}.json.gz" for i in manifest["image_ids"]]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{pilot.rel(run_dir)} is incomplete: {len(missing)} shards missing")
    shard_sha = {p.name: pilot.sha(p) for p in paths}
    digest = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in shard_sha.items()).encode()).hexdigest()
    return manifest, [pilot.read_gz(p) for p in paths], {
        "run": pilot.rel(run_dir), "manifest_sha256": pilot.sha(manifest_path), "n_shards": len(paths),
        "shards_digest_sha256": digest, "shard_sha256": shard_sha}


def reported_counts(run_dir):
    """The 0.50 counts the earlier runs reported for baseline and scale:1.2."""
    if (run_dir / "score.json").exists():
        path = run_dir / "score.json"
        result = json.loads(path.read_text())["result"]
        threshold = json.loads(LOCK.read_text())["threshold"]
    else:
        path = run_dir / "summary.json"
        summary = json.loads(path.read_text())
        result = next(r for r in summary["results"] if r["arm"] == RESIZE)
        threshold = summary["threshold"]
    c = result["counts"]
    return {"file": pilot.rel(path), "file_sha256": pilot.sha(path), "threshold": threshold,
            "tp": {BASE: c["op_base"], RESIZE: c["op_arm"]}, "fp": {BASE: c["fp_base"], RESIZE: c["fp_arm"]}}


# ------------------------------------------------------------------------------------------------ matching
def statuses(rec, arm):
    """Re-run the pilot's matcher and crowd rule on saved detections. Returns per-detection scores, a status code
    (1 true positive, 0 false positive, -1 crowd-ignored), the annotation -> score map and any disagreement with the
    saved fields."""
    a = rec["arms"][arm]
    boxes = [d[:4] for d in a["dets"]]
    scores = np.array([d[4] for d in a["dets"]], dtype=float)
    gt = [x for x in rec["annotations"] if not x["crowd"]]
    crowd = [x["bbox"] for x in rec["annotations"] if x["crowd"]]
    det_to_gt, gt_to_det, _ = pilot.greedy_match(boxes, scores, [x["bbox"] for x in gt])
    ignored = pilot.crowd_ignored(boxes, crowd)
    status = np.array([1 if m >= 0 else (-1 if ig else 0) for m, ig in zip(det_to_gt, ignored)], dtype=int)
    ann_score = {str(x["ann"]): (float(scores[d]) if d >= 0 else None) for x, d in zip(gt, gt_to_det)}
    issues = []
    if "det_matched" in a:
        if [int(m >= 0) for m in det_to_gt] != a["det_matched"]:
            issues.append("det_matched")
        if [int(v) for v in ignored] != a["det_crowd_ignored"]:
            issues.append("det_crowd_ignored")
        if any(a["match"][k]["det"] != d for k, d in zip((str(x["ann"]) for x in gt), gt_to_det)):
            issues.append("annotation assignment")
    return scores, status, ann_score, issues


def counts_at(scores, status, t):
    keep = scores >= t
    return int(((status == 1) & keep).sum()), int(((status == 0) & keep).sum())


def rematch_at(rec, arm, t):
    """Independent route for the prefix property: match only the detections >= t."""
    a = rec["arms"][arm]
    kept = [d for d in a["dets"] if d[4] >= t]
    gt = [x for x in rec["annotations"] if not x["crowd"]]
    crowd = [x["bbox"] for x in rec["annotations"] if x["crowd"]]
    d2g, _, _ = pilot.greedy_match([d[:4] for d in kept], [d[4] for d in kept], [x["bbox"] for x in gt])
    ignored = pilot.crowd_ignored([d[:4] for d in kept], crowd)
    return sum(m >= 0 for m in d2g), sum(m < 0 and not ig for m, ig in zip(d2g, ignored))


def prepare(records):
    """Per image and arm: scores, statuses, annotation scores. Collects validation issues."""
    out, issues = [], {}
    for rec in records:
        row = {"image_id": rec["image_id"]}
        for arm in (BASE, RESIZE):
            s, st, ann, bad = statuses(rec, arm)
            row[arm] = {"scores": s, "status": st, "ann": ann,
                        "min_person_score": float(s.min()) if len(s) else None,
                        "cap_hit": rec["arms"][arm]["cap_hit"]}
            for b in bad:
                issues.setdefault(f"{arm}: {b}", []).append(rec["image_id"])
        out.append(row)
    return out, issues


def validate(name, records, prepared, issues, reported):
    """Saved fields must be reproduced exactly and the 0.50 totals must equal the reported ones. Then check the prefix
    property against an independent re-match on a threshold grid."""
    t = reported["threshold"]
    got = {k: {arm: sum(counts_at(p[arm]["scores"], p[arm]["status"], t)[i] for p in prepared)
               for arm in (BASE, RESIZE)} for i, k in enumerate(("tp", "fp"))}
    prefix_bad = []
    for rec, p in zip(records, prepared):
        for arm in (BASE, RESIZE):
            for g in PREFIX_GRID:
                if counts_at(p[arm]["scores"], p[arm]["status"], g) != rematch_at(rec, arm, g):
                    prefix_bad.append([rec["image_id"], arm, g])
    ok = not issues and got["tp"] == reported["tp"] and got["fp"] == reported["fp"] and not prefix_bad
    result = {"source": name, "threshold": t, "reported": {"tp": reported["tp"], "fp": reported["fp"]},
              "recomputed": got, "saved_field_disagreements": {k: v[:10] for k, v in issues.items()},
              "prefix_property_failures": prefix_bad[:10], "prefix_grid": PREFIX_GRID, "pass": ok,
              "cap": {arm: sum(p[arm]["cap_hit"] for p in prepared) for arm in (BASE, RESIZE)},
              "n_images": len(prepared)}
    if not ok:
        explain = []
        if issues:
            explain.append("saved detections are rounded to 4 decimals; an IoU at the 0.5 boundary can flip on "
                           "re-match. Inspect the listed images before sweeping.")
        if got != {"tp": reported["tp"], "fp": reported["fp"]}:
            explain.append("recomputed 0.50 totals differ from the report")
        if prefix_bad:
            explain.append("prefix property fails: thresholding saved matches is not the same as re-matching")
        result["explanation"] = explain
    return result


def support(prepared, t):
    """Images whose person list at threshold t cannot be shown identical to a rerun with score_thresh = t."""
    out = {}
    for arm, thr in ((BASE, t), (RESIZE, RESIZE_THRESHOLD)):
        risk = [p["image_id"] for p in prepared if p[arm]["min_person_score"] is None or p[arm]["min_person_score"] > thr]
        out[arm] = {"threshold": thr, "images_not_certified": len(risk),
                    "fraction_not_certified": len(risk) / len(prepared), "example_ids": risk[:10]}
    return out


# ------------------------------------------------------------------------------------------------ selection
def sweep(prepared, upper=RESIZE_THRESHOLD):
    """Candidate original-size thresholds: every distinct saved baseline person score in (floor, upper], plus upper.
    Each candidate keeps detections with score >= candidate."""
    all_scores = np.concatenate([p[BASE]["scores"] for p in prepared])
    cands = sorted({float(s) for s in all_scores if FLOOR < s <= upper} | {upper}, reverse=True)
    S = np.concatenate([p[BASE]["scores"] for p in prepared])
    ST = np.concatenate([p[BASE]["status"] for p in prepared])
    order = np.argsort(-S, kind="stable")
    S, ST = S[order], ST[order]
    rows = []
    for c in cands:
        k = np.searchsorted(-S, -c, side="right")          # number of detections with score >= c
        rows.append({"threshold": c, "tp": int((ST[:k] == 1).sum()), "fp": int((ST[:k] == 0).sum()),
                     "ignored": int((ST[:k] == -1).sum())})
    return rows, sorted({float(s) for s in all_scores})


def choose(rows, budget, distinct_scores):
    """Most true positives with FP <= budget. Ties: fewer false positives, then the higher threshold. The frozen value
    is the midpoint between the chosen candidate (lowest kept score) and the highest saved score below it, so it keeps
    exactly the same tuning detections with margin on both sides."""
    feasible = [r for r in rows if r["fp"] <= budget]
    if not feasible:
        raise SystemExit("No supported threshold meets the false-positive budget")
    best = max(feasible, key=lambda r: (r["tp"], -r["fp"], r["threshold"]))
    tied = [r for r in feasible if (r["tp"], r["fp"]) == (best["tp"], best["fp"])]
    below = [s for s in distinct_scores if s < best["threshold"]]
    value = (best["threshold"] + below[-1]) / 2 if below else best["threshold"]
    if below and below[-1] <= FLOOR:
        value = best["threshold"]
    return best, value, tied


# ------------------------------------------------------------------------------------------------ synthetic checks
def synthetic_record(dets, anns):
    return {"image_id": 0, "annotations": anns, "arms": {BASE: {"dets": dets, "cap_hit": False},
                                                         RESIZE: {"dets": dets, "cap_hit": False}}}


def synthetic_checks():
    """Threshold tie: a crowd-ignored detection between two candidates gives equal TP and FP, so the rule must take the
    higher threshold. Crowd: an unmatched detection covering a crowd region is ignored, one elsewhere is a false
    positive, and a detection on a person is a true positive even if it also overlaps the crowd box."""
    anns = [{"ann": 1, "bbox": [0, 0, 10, 20], "area": 200, "crowd": 0},
            {"ann": 2, "bbox": [100, 0, 110, 20], "area": 200, "crowd": 0},
            {"ann": 3, "bbox": [200, 0, 260, 40], "area": 2400, "crowd": 1}]
    dets = [[0, 0, 10, 20, 0.9],          # TP on ann 1
            [205, 5, 225, 35, 0.6],       # inside the crowd box: ignored
            [400, 0, 410, 20, 0.4],       # FP
            [100, 0, 110, 21, 0.3],       # TP on ann 2
            [500, 0, 510, 20, 0.2]]       # FP
    rec = synthetic_record(dets, anns)
    prepared, _ = prepare([rec])
    s, st = prepared[0][BASE]["scores"], prepared[0][BASE]["status"]
    crowd_ok = st.tolist() == [1, -1, 0, 1, 0] and counts_at(s, st, 0.05) == (2, 2)
    rows, distinct = sweep(prepared, upper=0.95)
    tie_best, tie_value, tied = choose(rows, 0, distinct)
    k1_best, k1_value, _ = choose(rows, 1, distinct)
    tie_ok = (len(tied) == 2 and tie_best["threshold"] == 0.9 and abs(tie_value - 0.75) < 1e-12
              and k1_best["threshold"] == 0.3 and abs(k1_value - 0.25) < 1e-12 and k1_best["tp"] == 2)
    return {"crowd_ignored": {"pass": bool(crowd_ok), "statuses": st.tolist(), "expected": [1, -1, 0, 1, 0]},
            "threshold_tie": {"pass": bool(tie_ok), "budget0_tied_candidates": [r["threshold"] for r in tied],
                              "budget0_choice": tie_best["threshold"], "budget0_frozen_value": tie_value,
                              "budget1_choice": k1_best["threshold"], "budget1_frozen_value": k1_value},
            "pass": bool(crowd_ok and tie_ok)}


def first_baseline_consistency(tuning_records):
    """The resize-grid baseline must equal the first discovery baseline on the same images (deterministic replay)."""
    m = json.loads((FIRST_BASELINE / "manifest.json").read_text())
    same, differ = 0, []
    for rec in tuning_records:
        p = FIRST_BASELINE / "shards" / f"image_{rec['image_id']}.json.gz"
        if rec["image_id"] not in m["image_ids"] or not p.exists():
            differ.append(rec["image_id"])
            continue
        same += pilot.read_gz(p)["arms"][BASE]["dets"] == rec["arms"][BASE]["dets"]
    return {"source": pilot.rel(FIRST_BASELINE), "identical_baseline_images": int(same),
            "n_images": len(tuning_records), "missing": differ[:10]}


# ------------------------------------------------------------------------------------------------ evaluation
def per_image(prepared, t_base):
    rows = []
    for p in prepared:
        tb, fb = counts_at(p[BASE]["scores"], p[BASE]["status"], t_base)
        tr, fr = counts_at(p[RESIZE]["scores"], p[RESIZE]["status"], RESIZE_THRESHOLD)
        b0, _ = counts_at(p[BASE]["scores"], p[BASE]["status"], RESIZE_THRESHOLD)
        cohort = {k: v for k, v in p[BASE]["ann"].items() if v is not None and BAND[0] <= v < BAND[1]}
        rec = {"image_id": p["image_id"], "tp_threshold": tb, "fp_threshold": fb, "tp_resize": tr, "fp_resize": fr,
               "tp_baseline_050": b0, "cohort": len(cohort), "cohort_both": 0, "cohort_resize_only": 0,
               "cohort_threshold_only": 0, "cohort_neither": 0, "resize_only": 0, "threshold_only": 0, "both": 0}
        for ann, sb in p[BASE]["ann"].items():
            sr = p[RESIZE]["ann"][ann]
            by_t = sb is not None and sb >= t_base
            by_r = sr is not None and sr >= RESIZE_THRESHOLD
            key = "both" if by_t and by_r else "resize_only" if by_r else "threshold_only" if by_t else None
            if key:
                rec[key] += 1
            if ann in cohort:
                rec["cohort_" + (key or "neither")] += 1
        rows.append(rec)
    return rows


def bootstrap(rows):
    A = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0] if k != "image_id"}
    n = len(rows)

    def est(X):
        c = X["cohort"].sum()
        return {"delta_tp_per_image": (X["tp_resize"].sum() - X["tp_threshold"].sum()) / n,
                "delta_fp_per_image": (X["fp_resize"].sum() - X["fp_threshold"].sum()) / n,
                "cohort_recovered_resize": (X["cohort_both"].sum() + X["cohort_resize_only"].sum()) / c if c else np.nan,
                "cohort_recovered_threshold": (X["cohort_both"].sum() + X["cohort_threshold_only"].sum()) / c if c else np.nan,
                "cohort_recovered_difference": (X["cohort_resize_only"].sum() - X["cohort_threshold_only"].sum()) / c
                if c else np.nan}

    point = est(A)
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in point}
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for k, v in est({k: v[idx] for k, v in A.items()}).items():
            draws[k].append(v)
    lo, hi = (1 - LEVEL) / 2 * 100, (1 + LEVEL) / 2 * 100
    return {k: {"point": float(point[k]), "ci": [float(np.nanpercentile(draws[k], lo)),
                                                 float(np.nanpercentile(draws[k], hi))]} for k in point}


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ commands
def cmd_check(args):
    syn = synthetic_checks()
    print(json.dumps(syn, indent=1))
    if not syn["pass"]:
        raise SystemExit("Synthetic checks failed")
    names = [("tuning", TUNING)] + ([("evaluation", EVALUATION)] if args.include_evaluation else [])
    for name, run in names:
        _, records, _ = source(run)
        prepared, issues = prepare(records)
        v = validate(name, records, prepared, issues, reported_counts(run))
        print(json.dumps({k: v[k] for k in ("source", "reported", "recomputed", "cap", "pass")}))
        if not v["pass"]:
            raise SystemExit(f"{name} validation failed: {v.get('explanation')}")


def cmd_select(args):
    out = OUT / f"select__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{pilot.rel(out)} exists; use a fresh --tag")
    syn = synthetic_checks()
    if not syn["pass"]:
        raise SystemExit(f"Synthetic checks failed: {syn}")
    manifest, records, src = source(TUNING)
    if manifest["stage"] != "discovery" or not all(0 <= p < 500 for p in tuning_positions(manifest["image_ids"])):
        raise SystemExit("Tuning source is not a tuning-slice discovery run")
    prepared, issues = prepare(records)
    reported = reported_counts(TUNING)
    v = validate("tuning", records, prepared, issues, reported)
    if not v["pass"]:
        raise SystemExit(f"Tuning validation failed: {v.get('explanation')}")
    budget = sum(counts_at(p[RESIZE]["scores"], p[RESIZE]["status"], RESIZE_THRESHOLD)[1] for p in prepared)
    resize_tp = sum(counts_at(p[RESIZE]["scores"], p[RESIZE]["status"], RESIZE_THRESHOLD)[0] for p in prepared)
    rows, distinct = sweep(prepared)
    best, value, tied = choose(rows, budget, distinct)
    tb = sum(counts_at(p[BASE]["scores"], p[BASE]["status"], value)[0] for p in prepared)
    fb = sum(counts_at(p[BASE]["scores"], p[BASE]["status"], value)[1] for p in prepared)
    if (tb, fb) != (best["tp"], best["fp"]):
        raise SystemExit("Frozen midpoint does not reproduce the chosen candidate's counts")
    OUT.mkdir(parents=True, exist_ok=True)
    sweep_path = OUT / f"sweep__{args.tag}.csv"
    if sweep_path.exists():
        raise SystemExit(f"{pilot.rel(sweep_path)} exists; use a fresh --tag")
    write_csv(sweep_path, rows)
    lim = support(prepared, value)
    rec = {
        "created": pilot.now(), "tag": args.tag, "script": pilot.rel(SCRIPT), "script_sha256": pilot.sha(SCRIPT),
        "matcher": pilot.rel(Path(pilot.__file__)), "matcher_sha256": pilot.sha(Path(pilot.__file__)),
        "command": " ".join(sys.argv), "evaluation_records_opened": False,
        "question": "Does 1.20x resize at 0.50 recover more people than a lower original-size threshold that spends "
                    "no more false positives on tuning?",
        "resize_operating_point": {"arm": RESIZE, "threshold": RESIZE_THRESHOLD},
        "rule": "Candidates are every distinct saved baseline person score in (0.05, 0.50] plus 0.50; a candidate "
                "keeps detections with score >= candidate. Choose the most tuning true positives with false "
                "positives <= the 1.20x false positives at 0.50. Ties: fewer false positives, then the higher "
                "threshold. Freeze the midpoint between the chosen candidate and the next lower saved score.",
        "tuning": {"source": {k: v for k, v in src.items() if k != "shard_sha256"}, "validation": v,
                   "first_discovery_baseline": first_baseline_consistency(records),
                   "resize_tp_050": resize_tp, "resize_fp_050": budget, "fp_budget": budget,
                   "baseline_tp_050": reported["tp"][BASE], "baseline_fp_050": reported["fp"][BASE],
                   "chosen_candidate": best, "tied_candidates": tied, "selected_tp": tb, "selected_fp": fb,
                   "fp_gap_resize_minus_threshold": budget - fb, "tp_gap_resize_minus_threshold": resize_tp - tb},
        "frozen_threshold": value,
        "supported_thresholds": {
            "range": "(0.05, 0.50]: saved detections exist only above the 0.05 floor; the sweep stops at the resize "
                     "operating threshold",
            "definition": "thresholds apply to the saved capped output (top-k 1000 per level, 100 detections per "
                          "image across classes), the same postprocessing as the confirmed test",
            "rerun_equivalence_at_frozen_threshold": lim,
            "top_k": "the records do not store per-level top-k boundaries; equivalence to a rerun with a higher "
                     "score_thresh is not checked for top-k"},
        "sweep_csv": pilot.rel(sweep_path), "sweep_sha256": pilot.sha(sweep_path), "synthetic_checks": syn,
        "shard_sha256": src["shard_sha256"]}
    pilot.write_new(out, rec)
    print(f"Tuning FP budget (1.20x at 0.50): {budget}; resize TP {resize_tp}")
    print(f"Chosen original-size threshold {value:.6f} (candidate {best['threshold']:.6f}): TP {tb}, FP {fb}, "
          f"FP gap {budget - fb}, TP gap resize minus threshold {resize_tp - tb}; tied candidates {len(tied)}")
    print(f"Images not certified rerun-equivalent: {lim[BASE]['images_not_certified']} baseline at {value:.3f}, "
          f"{lim[RESIZE]['images_not_certified']} resize at 0.50 (of {len(prepared)})")
    print(f"Saved {pilot.rel(out)} and {pilot.rel(sweep_path)}")


def overlap_with_tuning(ids):
    return set(ids) & set(json.loads((TUNING / "manifest.json").read_text())["image_ids"])


def tuning_positions(ids):
    _, _, pos, _ = pilot.coco_and_order()
    return [pos[i] for i in ids]


def cmd_evaluate(args):
    sel_path = Path(args.select)
    sel = json.loads(sel_path.read_text())
    run_dir = OUT / f"evaluation__{args.tag}"
    if (run_dir / "score.json").exists():
        raise SystemExit(f"{pilot.rel(run_dir)} is already scored")
    problems = []
    if sel["script_sha256"] != pilot.sha(SCRIPT):
        problems.append("script changed since selection")
    if sel["matcher_sha256"] != pilot.sha(Path(pilot.__file__)):
        problems.append("matcher changed since selection")
    if pilot.sha(pilot.REPO / sel["sweep_csv"]) != sel["sweep_sha256"]:
        problems.append("sweep file changed")
    _, _, tsrc = source(TUNING)
    if tsrc["shards_digest_sha256"] != sel["tuning"]["source"]["shards_digest_sha256"]:
        problems.append("tuning records changed")
    if problems:
        raise SystemExit("Refusing: " + "; ".join(problems))
    t = sel["frozen_threshold"]
    manifest, records, src = source(EVALUATION)
    if overlap_with_tuning(manifest["image_ids"]):
        raise SystemExit("Evaluation images overlap tuning")
    prepared, issues = prepare(records)
    v = validate("evaluation", records, prepared, issues, reported_counts(EVALUATION))
    if not v["pass"]:
        raise SystemExit(f"Evaluation validation failed: {v.get('explanation')}")
    rows = per_image(prepared, t)
    stats = bootstrap(rows)
    tot = {k: int(sum(r[k] for r in rows)) for k in rows[0] if k != "image_id"}
    run_dir.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "per_image.csv", rows)
    lim = support(prepared, t)
    score = {"created": pilot.now(), "select": pilot.rel(sel_path), "select_sha256": pilot.sha(sel_path),
             "script_sha256": pilot.sha(SCRIPT), "frozen_threshold": t, "resize_threshold": RESIZE_THRESHOLD,
             "label": "descriptive evaluation on 300 images previously scored for the locked 1.20x test",
             "evaluation_source": {k: v for k, v in src.items() if k != "shard_sha256"}, "validation": v,
             "totals": tot, "fp_gap_resize_minus_threshold": tot["fp_resize"] - tot["fp_threshold"],
             "bootstrap": {"n": N_BOOT, "level": LEVEL, "seed": SEED, "unit": "image"}, "estimates": stats,
             "rerun_equivalence": lim, "cohort_band": list(BAND), "shard_sha256": src["shard_sha256"],
             "per_image_csv": pilot.rel(run_dir / "per_image.csv"),
             "per_image_sha256": pilot.sha(run_dir / "per_image.csv")}
    pilot.write_new(run_dir / "score.json", score)
    report = report_lines(sel, score, len(rows))
    (run_dir / "report.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


def report_lines(sel, score, n):
    e, tot, tun = score["estimates"], score["totals"], sel["tuning"]

    def f(k, pct=False):
        p, (lo, hi) = e[k]["point"], e[k]["ci"]
        return f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{p:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lim = score["rerun_equivalence"]
    return [
        f"# FCOS 1.20x resize versus matched-FP lower threshold ({pilot.rel(OUT)})", "",
        f"Records-only and descriptive. The {n} evaluation images were already scored for the locked 1.20x test; "
        "the threshold was frozen on tuning before these records were opened.", "",
        f"- **Tuning selection:** 1.20x at 0.50 spent {tun['fp_budget']} false positives on 277 images. The "
        f"original-size threshold {score['frozen_threshold']:.4f} gave {tun['selected_tp']} true positives and "
        f"{tun['selected_fp']} false positives (FP gap {tun['fp_gap_resize_minus_threshold']}), against "
        f"{tun['resize_tp_050']} true positives for 1.20x.",
        f"- **Evaluation ({n} images):** 1.20x minus threshold: ΔTP/image {f('delta_tp_per_image')}, ΔFP/image "
        f"{f('delta_fp_per_image')}. Totals: TP {tot['tp_resize']} vs {tot['tp_threshold']}, FP {tot['fp_resize']} "
        f"vs {tot['fp_threshold']} (realized FP gap {score['fp_gap_resize_minus_threshold']}).",
        f"- **Who is found:** {tot['resize_only']} people only by 1.20x, {tot['threshold_only']} only by the lower "
        f"threshold, {tot['both']} by both.",
        f"- **Original low-confidence cohort ({tot['cohort']} matches, baseline score in [0.30, 0.50)):** 1.20x "
        f"recovered {f('cohort_recovered_resize', True)}, the lower threshold {f('cohort_recovered_threshold', True)}; "
        f"difference {f('cohort_recovered_difference', True)}. Both {tot['cohort_both']}, 1.20x only "
        f"{tot['cohort_resize_only']}, threshold only {tot['cohort_threshold_only']}, neither {tot['cohort_neither']}.",
        f"- **Support:** thresholds apply to the saved capped output. Every image hit the 100-detection cap; "
        f"{lim[BASE]['images_not_certified']} images at the frozen threshold and {lim[RESIZE]['images_not_certified']} "
        f"for 1.20x at 0.50 cannot be shown identical to a rerun with that score_thresh. Top-k boundaries are not "
        f"recorded.",
        "", "Intervals are 95% paired image bootstraps (5000 resamples, seed 0)."]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--include-evaluation", action="store_true",
                   help="also validate the evaluation records (opens them; run only after select)")
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("select")
    p.add_argument("--tag", required=True)
    p.set_defaults(fn=cmd_select)
    p = sub.add_parser("evaluate")
    p.add_argument("--tag", required=True)
    p.add_argument("--select", required=True)
    p.set_defaults(fn=cmd_evaluate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
