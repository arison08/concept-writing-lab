"""Tuning-only oracle census of input-72 box edits by detection score band.

Protocol: research/input72_box_census_protocol.md. Reuses input72_box_choice (eligibility, frozen bank, candidate
draw, exact local-head responses) with the score floor lowered to 0.10 and three score bands.

  detect [--smoke] --tag T        eligible person detections by band, unedited outputs only (no annotation read)
  freeze --detect PATH --tag T    candidates (same bank and draw rule as input72_box_choice); no responses
  score  --frozen PATH --tag T    responses and verification, replay of the prior pilots, then ground truth

Chooser training, NMS and held-out detection scoring are pending. [4000:5000] and the final cohort stay sealed.
"""

import argparse
import contextlib
import json
import time
from pathlib import Path

import numpy as np
import torch

import input72_box_choice as bc
import input72_box_edit as pilot
import rome_feasibility as rome
from box_head_sensitivity import COHORT, LocalHead
from se_gain_runner.analysis import summarize
from spatial_trace_runner import store

OUT = bc.OUT.parent / "input72_box_census"
PROTOCOL = store.REPO / "research/input72_box_census_protocol.md"
BANDS = (("low", 0.10, 0.20), ("mid", 0.20, 0.30), ("high", 0.30, float("inf")))
FLOOR = BANDS[0][1]
GAIN_MIN = 0.01
REPS, SEED = 5000, 20261205
PRIOR_DETECT = bc.OUT / "detect__v1.json"
PRIOR_FROZEN = bc.OUT / "frozen__v1.json"
PRIOR_RECORDS = bc.OUT / "score__v1" / "records.json"
LABEL = ("Tuning-only oracle census on the 500 already-used tuning images: ground truth picks the best of the frozen "
         "candidates. Chooser training, NMS and held-out detection scoring are pending.")


def band_of(score):
    for name, lo, hi in BANDS:
        if lo <= score < hi:
            return name
    return None


@contextlib.contextmanager
def floor(value):
    """Run input72_box_choice.eligible with a different score floor; every other rule is unchanged."""
    old = bc.SCORE_MIN
    bc.SCORE_MIN = value
    try:
        yield
    finally:
        bc.SCORE_MIN = old


def key(d):
    return (d["image_id"], d["anchor"], d["rank"])


# ------------------------------------------------------------------------------------------------ detect
def detect(args):
    path = OUT / f"detect__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, tune_checks = pilot.load()
    head = LocalHead(circuit)
    images, dets, rule_match, t0 = [], [], True, time.time()
    for n, iid in enumerate(tune, 1):
        u, pp, final = bc.detections(model, pilot.image_tensor(preprocess, coco, iid))
        with floor(FLOOR):
            rows = bc.eligible(u, pp, final)
        high = bc.eligible(u, pp, final)                               # the unchanged v1 rule
        rule_match &= [key(dict(r, image_id=iid)) for r in rows if r["score"] >= bc.SCORE_MIN] == \
                      [key(dict(r, image_id=iid)) for r in high]
        for r in rows:
            local = pilot.local_offsets(head, circuit, np.array(r["window"]))
            r.update(image_id=iid, band=band_of(r["score"]),
                     local_offsets_max_abs=float(abs(local - np.array(r["offsets"])).max()))
        images.append(dict(image_id=iid, n_eligible=len(rows), checks=u["checks"]))
        dets.extend(rows)
        if args.smoke and sum(im["n_eligible"] > 0 for im in images) == 2:
            break
        if n % 50 == 0:
            print(f"[{n}/{len(tune)}] {len(dets)} eligible detections, {time.time() - t0:.0f}s", flush=True)
    if args.smoke:
        images = [im for im in images if im["n_eligible"]]
    worst = pilot.worst_checks(images, [])
    worst["local_offsets_vs_head_max_abs"] = max((r["local_offsets_max_abs"] for r in dets), default=0.0)
    worst["high_band_equals_v1_rule"] = rule_match
    bad = {k: v for k, v in worst.items() if (isinstance(v, bool) and not v) or
           (not isinstance(v, bool) and v > (1e-3 if "px" in k else 1e-4))}
    if bad:
        raise SystemExit(f"unedited detector checks failed: {bad}")
    summary = {b: dict(eligible=sum(d["band"] == b for d in dets),
                       images=len({d["image_id"] for d in dets if d["band"] == b})) for b, _, _ in BANDS}
    OUT.mkdir(parents=True, exist_ok=True)
    store.write_json(path, dict(label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL),
                                script_sha256=store.sha256(__file__), choice_sha256=store.sha256(bc.__file__),
                                tuning_checks=tune_checks, ground_truth_read=False,
                                image_ids=[im["image_id"] for im in images],
                                bands=[[b, lo, "inf" if hi == float("inf") else hi] for b, lo, hi in BANDS],
                                checks=worst, summary=summary, images=images, detections=dets))
    print(json.dumps(dict(summary=summary, checks=worst), indent=1))


# ------------------------------------------------------------------------------------------------ freeze
def freeze(args):
    path = OUT / f"frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    dpath = Path(args.detect)
    d = json.loads(dpath.read_text())
    patterns, target_rms = pilot.bank()
    prior = json.loads(PRIOR_FROZEN.read_text())
    if patterns != prior["bank"] or target_rms != prior["target_rms"]:
        raise SystemExit("the bank differs from input72_box_choice frozen__v1")
    cands = bc.draw(d["detections"], len(patterns))
    entries = [dict(image_id=r["image_id"], anchor=r["anchor"], rank=r["rank"], band=r["band"],
                    candidates=[dict(id=f"{patterns[p]['donor_image']}:{patterns[p]['arm']}:{'+' if s > 0 else '-'}",
                                     bank_index=p, sign=s, amplitude=patterns[p]["amplitude"]) for p, s in c])
               for r, c in zip(d["detections"], cands, strict=True)]
    prior_entries = {(e["image_id"], e["anchor"], e["rank"]): e["candidates"] for e in prior["entries"]}
    same = all(prior_entries[k] == e["candidates"] for e in entries
               if (k := (e["image_id"], e["anchor"], e["rank"])) in prior_entries)
    if not same:
        raise SystemExit("high-band candidates differ from input72_box_choice frozen__v1")
    store.write_json(path, dict(
        label=LABEL, detect=store.rel(dpath), detect_sha256=store.sha256(dpath), smoke=d["smoke"],
        protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        choice_sha256=store.sha256(bc.__file__), prior_frozen_sha256=store.sha256(PRIOR_FROZEN),
        cohort_ids_sha256=store.sha256(COHORT), candidate_seed=bc.CAND_SEED, target_rms=target_rms,
        candidate_order="pattern draw order, then sign +, then sign -; option 0 is no edit",
        endpoints=dict(baseline_iou="matched detections", best_gain="max over 13 options minus no edit",
                       fraction_gain_at_least=GAIN_MIN, bootstrap=f"{REPS} image resamples, seed {SEED}"),
        sealed="tuning images only; final cohort read as IDs; [4000:5000] never read",
        bank_matches_prior=True, entries=entries))
    print(f"Froze {len(entries)} detections x 12 candidates; bank and high-band candidates equal the v1 manifest")


# ------------------------------------------------------------------------------------------------ score
def two_sample(a_units, b_units, field):
    """Difference of image-weighted means, resampling images independently within each group."""
    def per_image(units):
        ids = sorted({u["image_id"] for u in units})
        return np.array([np.mean([u[field] for u in units if u["image_id"] == i]) for i in ids])
    a, b = per_image(a_units), per_image(b_units)
    if not len(a) or not len(b):
        return None
    rng = np.random.default_rng(SEED)
    boot = a[rng.integers(0, len(a), (REPS, len(a)))].mean(1) - b[rng.integers(0, len(b), (REPS, len(b)))].mean(1)
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if min(len(a), len(b)) >= 5 else None
    return dict(mean=float(a.mean() - b.mean()), ci95=ci, images=[len(a), len(b)])


def score(args):
    root = OUT / f"score__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    dpath = store.REPO / frozen["detect"]
    if store.sha256(dpath) != frozen["detect_sha256"] or store.sha256(PROTOCOL) != frozen["protocol_sha256"]:
        raise SystemExit("detections or protocol changed since freeze")
    det = json.loads(dpath.read_text())
    dets = det["detections"]
    patterns, _ = pilot.bank()
    if patterns != json.loads(PRIOR_FROZEN.read_text())["bank"]:
        raise SystemExit("the bank differs from input72_box_choice frozen__v1")
    if bc.draw(dets, len(patterns)) != [[[c["bank_index"], c["sign"]] for c in e["candidates"]]
                                        for e in frozen["entries"]]:
        raise SystemExit("candidate draw no longer reproduces the frozen manifest")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, _ = pilot.load()
    head = LocalHead(circuit)
    assert set(det["image_ids"]) <= set(tune)
    checks = dict(reproduce_box_edit_pilot=bc.reproduce_pilot(head, model), eligible_set_reproduced=True,
                  zero_edit_identical=True, local_vs_patched_offsets_max_abs=0.0, local_vs_patched_box_max_abs_px=0.0,
                  no_edit_box_vs_detector_max_abs_px=0.0, preservation_outside_max_abs=0.0,
                  preservation_inside_vs_pattern_max_abs=0.0)
    by_image = {}
    for n, d in enumerate(dets):
        by_image.setdefault(d["image_id"], []).append(n)
    boxes_of, finals, t0 = [None] * len(dets), {}, time.time()
    # Stage 1: responses and verification. No annotation is read here.
    for count, (iid, members) in enumerate(by_image.items(), 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        with floor(FLOOR):
            again = bc.eligible(u, pp, final)
        fields = lambda a: (a["anchor"], a["rank"], a["offsets"], a["box_320"])
        checks["eligible_set_reproduced"] &= [fields(a) for a in again] == [fields(dets[n]) for n in members]
        finals[iid] = dict(boxes=final["boxes"], scores=final["scores"], labels=final["labels"],
                           scale=[u["size"][1] / x_img.shape[-1], u["size"][0] / x_img.shape[-2]])
        _, base = pilot.forward(model, u["images"].tensors)
        for n in members:
            d, entry = dets[n], frozen["entries"][n]
            assert (entry["image_id"], entry["anchor"], entry["rank"]) == key(d)
            E = bc.options(entry, patterns)
            anchor = u["anchors"][d["anchor"]]
            offsets, boxes = bc.responses(head, model, d["window"], d["offsets"], anchor, E)
            y, x = d["cell"]
            patch = pilot.Patch(model.backbone.features[0], (y, x), torch.as_tensor(E, dtype=torch.float32))
            try:
                _, out = pilot.forward(model, u["images"].tensors.expand(len(E), -1, -1, -1).contiguous())
            finally:
                patch.remove()
            zero = pilot.Patch(model.backbone.features[0], (y, x), torch.zeros(1, 3, 3))
            try:
                _, zout = pilot.forward(model, u["images"].tensors)
            finally:
                zero.remove()
            checks["zero_edit_identical"] &= bool(torch.equal(zout["bbox_regression"], base["bbox_regression"])
                                                  and torch.equal(zout["cls_logits"], base["cls_logits"]))
            patched = out["bbox_regression"][:, d["anchor"]].double().numpy()
            for k, v in (("local_vs_patched_offsets_max_abs", float(abs(offsets - patched).max())),
                         ("local_vs_patched_box_max_abs_px",
                          float((boxes - pilot.decode(model, patched, anchor)).abs().max())),
                         ("no_edit_box_vs_detector_max_abs_px",
                          float((boxes[0] - torch.tensor(d["box_320"])).abs().max())),
                         ("preservation_outside_max_abs", patch.audit["outside_max_abs"]),
                         ("preservation_inside_vs_pattern_max_abs", patch.audit["inside_vs_pattern_max_abs"])):
                checks[k] = max(checks[k], v)
            boxes_of[n] = boxes.double().numpy()
        if count % 25 == 0 or count == len(by_image):
            print(f"[{count}/{len(by_image)}] images, {sum(b is not None for b in boxes_of)} detections, "
                  f"{time.time() - t0:.0f}s", flush=True)
    tol = dict(local_vs_patched_offsets_max_abs=1e-4, local_vs_patched_box_max_abs_px=1e-3,
               no_edit_box_vs_detector_max_abs_px=1e-3, preservation_outside_max_abs=0.0,
               preservation_inside_vs_pattern_max_abs=1e-6)
    failed = [k for k, v in tol.items() if checks[k] > v]
    failed += [k for k in ("eligible_set_reproduced", "zero_edit_identical") if not checks[k]]
    rp = checks["reproduce_box_edit_pilot"]
    if rp and (rp["offsets_max_abs"] > 1e-9 or rp["iou_max_abs"] > 1e-6):
        failed.append("reproduce_box_edit_pilot")
    if failed:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in failed} }")

    # Stage 2: ground truth, read only now.
    records = []
    for iid, members in by_image.items():
        anns = [a for a in coco.imgToAnns[iid] if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
        gtb = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                            for a in anns], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
        f = finals[iid]
        gt_of_det, _ = rome.greedy_match(f["boxes"], f["scores"], f["labels"], gtb, labels)
        sx, sy = f["scale"]
        for n in members:
            d = dets[n]
            rec = dict(image_id=iid, anchor=d["anchor"], rank=d["rank"], score=d["score"], band=d["band"],
                       candidate_ids=["no_edit"] + [c["id"] for c in frozen["entries"][n]["candidates"]],
                       boxes=boxes_of[n].tolist(), matched=False)
            g = gt_of_det.get(d["rank"])
            if g is not None and int(labels[g]) == bc.PERSON:
                box = (gtb[g] * torch.tensor([sx, sy, sx, sy])).double().numpy()
                iou = bc.iou1(boxes_of[n], box)
                rec.update(matched=True, ann_id=anns[g]["id"], gt_320=box.tolist(), iou=iou.tolist(),
                           best=int(np.argmax(iou)), best_gain=float(iou.max() - iou[0]))
            records.append(rec)
    checks["prior_pilot_replay"] = replay_prior(records, det["smoke"])
    if checks["prior_pilot_replay"] and not checks["prior_pilot_replay"]["pass"]:
        raise SystemExit(f"prior pilot replay failed: {checks['prior_pilot_replay']}")
    table = summarize_bands(records)
    root.mkdir(parents=True)
    result = dict(label=LABEL, smoke=frozen["smoke"], frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL),
                  unedited_checks=det["checks"], verification=checks, tolerances=tol, table=table)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, records=records))
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(verification=checks, table={b: {k: (v["mean"] if isinstance(v, dict) and "mean" in v else v)
                                                          for k, v in t.items()} for b, t in table.items() if b in ("low", "mid", "high", "all")}),
                     indent=1, default=str))


def replay_prior(records, smoke):
    """The high band must reproduce input72_box_choice v1: detections, decoded boxes, match flags and IoUs."""
    if not PRIOR_RECORDS.exists():
        return None
    prior = {key(r): r for r in json.loads(PRIOR_RECORDS.read_text())["records"]}
    high = [r for r in records if r["band"] == "high"]
    ids = {r["image_id"] for r in records}
    expected = {k for k in prior if k[0] in ids}                       # smoke covers a subset of images
    got = {key(r) for r in high}
    box, iou, flags = 0.0, 0.0, True
    for r in high:
        p = prior.get(key(r))
        if p is None:
            continue
        box = max(box, float(abs(np.array(r["boxes"]) - np.array(p["boxes"])).max()))
        flags &= r["matched"] == p["matched"] and r["candidate_ids"] == p["candidate_ids"]
        if r["matched"] and p["matched"]:
            iou = max(iou, float(abs(np.array(r["iou"]) - np.array(p["iou"])).max()))
    ok = got == expected and box == 0.0 and iou == 0.0 and flags
    return {"pass": ok, "high_band": len(high), "prior_in_images": len(expected), "same_set": got == expected,
            "boxes_max_abs": box, "iou_max_abs": iou, "flags_equal": flags}


def summarize_bands(records):
    out = {}
    groups = [(b, [r for r in records if r["band"] == b]) for b, _, _ in BANDS] + [("all", records)]
    units_by = {}
    for name, rs in groups:
        m = [r for r in rs if r["matched"]]
        un = [r for r in rs if not r["matched"]]
        units = [dict(image_id=r["image_id"], baseline_iou=r["iou"][0], best_gain=r["best_gain"],
                      best_iou=max(r["iou"]), gain_at_least=float(r["best_gain"] >= GAIN_MIN),
                      best_is_no_edit=float(r["best"] == 0)) for r in m]
        units_by[name] = units
        row = dict(eligible=len(rs), eligible_images=len({r["image_id"] for r in rs}),
                   matched=len(m), matched_images=len({r["image_id"] for r in m}),
                   unmatched=len(un), unmatched_images=len({r["image_id"] for r in un}),
                   unmatched_share=len(un) / len(rs) if rs else None)
        for f in ("baseline_iou", "best_gain", "best_iou", "gain_at_least", "best_is_no_edit"):
            row[f] = summarize(units, f, REPS, SEED) if units else None
        out[name] = row
    for b in ("low", "mid"):
        out[f"{b}_minus_high_best_gain"] = two_sample(units_by[b], units_by["high"], "best_gain")
        out[f"{b}_minus_high_gain_at_least"] = two_sample(units_by[b], units_by["high"], "gain_at_least")
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt(s, pct=False, digits=4, signed=False):
    if s is None:
        return "—"
    if pct:
        f = "{:+.1f}%" if signed else "{:.1f}%"
        val = lambda v: f.format(100 * v)
    else:
        f = ("{:+." if signed else "{:.") + f"{digits}f}}"
        val = lambda v: f.format(v)
    ci = s.get("ci95")
    return val(s["mean"]) + (f" [{val(ci[0])}, {val(ci[1])}]" if ci else "")


def report(r):
    t, v = r["table"], r["verification"]
    lines = ["# Oracle census of input-72 box edits by detection score", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images with an eligible detection; it verifies the pipeline.",
                  ""]
    rp, pp = v["reproduce_box_edit_pilot"], v["prior_pilot_replay"]
    lines += [
        "Eligibility follows `input72_box_choice` exactly except for the score floor: person, interior level-0 "
        "type-5 source anchor, original-frame area ≤ 96². Membership came from unedited outputs, and ground-truth "
        "matching followed. Every detection was offered the frozen 12 quarter-strength candidates plus no edit. The "
        "best gain is the oracle's choice among those 13 options, so it is never negative. Intervals are image "
        "bootstraps. [Protocol](../../../input72_box_census_protocol.md) · "
        f"[Frozen manifest](../{Path(r['frozen']).name})", "",
        "Verification: "
        + (f"high band reproduces `input72_box_choice` v1 ({pp['high_band']} detections; boxes "
           f"{pp['boxes_max_abs']:.1e}, IoU {pp['iou_max_abs']:.1e}, match flags equal {pp['flags_equal']}); "
           if pp else "")
        + (f"`input72_box_edit` `score__v1` reproduced (offsets {rp['offsets_max_abs']:.1e}, IoU "
           f"{rp['iou_max_abs']:.1e}); " if rp else "")
        + f"anchor indexing and postprocess checks passed; eligible set reproduced {v['eligible_set_reproduced']}; "
        f"zero edit identical {v['zero_edit_identical']}; local versus patched forward "
        f"{v['local_vs_patched_offsets_max_abs']:.1e} offsets and {v['local_vs_patched_box_max_abs_px']:.1e} px; "
        f"outside-window change {v['preservation_outside_max_abs']:.1e}.", "",
        "## Coverage", "",
        "| Band | Eligible (images) | Matched (images) | Unmatched (images) | Unmatched share |",
        "|---|---:|---:|---:|---:|"]
    names = {"low": "[0.10, 0.20)", "mid": "[0.20, 0.30)", "high": "≥ 0.30", "all": "all ≥ 0.10"}
    for b in ("low", "mid", "high", "all"):
        x = t[b]
        share = "—" if x["unmatched_share"] is None else f"{x['unmatched_share']:.0%}"
        lines.append(f"| {names[b]} | {x['eligible']} ({x['eligible_images']}) | {x['matched']} ({x['matched_images']}) "
                     f"| {x['unmatched']} ({x['unmatched_images']}) | {share} |")
    lines += ["", "## Opportunity on matched detections", "",
              "| Band | Baseline IoU | Best-candidate gain | Best IoU | Gain ≥ 0.01 | No edit already best |",
              "|---|---:|---:|---:|---:|---:|"]
    for b in ("low", "mid", "high", "all"):
        x = t[b]
        lines.append(f"| {names[b]} | {fmt(x['baseline_iou'], digits=3)} | {fmt(x['best_gain'])} | "
                     f"{fmt(x['best_iou'], digits=3)} | {fmt(x['gain_at_least'], pct=True)} | "
                     f"{fmt(x['best_is_no_edit'], pct=True)} |")
    lines += ["", "| Band difference (independent image bootstrap) | Best gain | Gain ≥ 0.01 |", "|---|---:|---:|"]
    for b in ("low", "mid"):
        lines.append(f"| {names[b]} − ≥ 0.30 | {fmt(t[b + '_minus_high_best_gain'], signed=True)} | "
                     f"{fmt(t[b + '_minus_high_gain_at_least'], pct=True, signed=True)} |")
    lines += ["", "Unmatched detections are kept in the coverage counts because any later edit policy will act on "
              "them too. Their IoU cannot be scored without a matched object.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("detect")
    a.add_argument("--tag", required=True)
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--threads", type=int, default=4)
    f = sub.add_parser("freeze")
    f.add_argument("--detect", required=True)
    f.add_argument("--tag", required=True)
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"detect": detect, "freeze": freeze, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
