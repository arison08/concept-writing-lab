"""Compare 320 px and 384 px SSDLite inference on COCO person instances, with a lock and evaluation path.

Stages:
  tuning    the original comparison on the FCOS tuning cohort (277 images of [0:500]); produced tuning_v1
  smoke     CPU check of the forward, measurement, per-image, miss and scoring outputs on two tuning images
  lock      freeze the 0.30-0.50 cohort, 0.50 threshold, 0.05 floor and the recovery, added-FP and
            lost-confident-match criteria from a complete tuning run
  register  audit every documented val2017 slice for eligibility and prior exposure; register an evaluation cohort
            only if a permitted slice supplies one, otherwise save the conflict and leave evaluation pending
  evaluate  measure the registered images at 320 and 384 px and score once against the lock

The tuning run tuning_v1 used script SHA-256 ba15fe62...; that exact file is kept at
research/audit/ssdlite_aug/source_snapshots/ssdlite_aug_comparison__ba15fe62.py. The tuning stage below runs the
same measurement code. `--tag X` without a stage still means `tuning --tag X`.

Matching, cohort, scoring and miss definitions are those of fcos_aug_pilot (greedy one-to-one person matching at
IoU 0.5, COCO crowd rule, image bootstrap, miss census).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import clip_boxes_to_image

import fcos_aug_pilot as pilot


WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
CHECKPOINT = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS.url).name
ARM = "scale:1.2"
SOURCE = pilot.OUT / "discovery__v1" / "manifest.json"
RUNS = pilot.REPO / "research/audit/ssdlite_aug"
SNAPSHOT = RUNS / "source_snapshots" / "ssdlite_aug_comparison__ba15fe62.py"
FLOOR, BAND, THRESHOLD = 0.05, (0.30, 0.50), 0.50
SIZES = {"baseline": 320, ARM: 384}

# Documented val2017 slices (notes/REPRODUCIBILITY.md) and what each allows for an SSDLite confirmation.
FORBIDDEN = {
    (0, 500): "tuning slice: the 384 px comparison and the lock were made on these images",
    (500, 1500): "original held-out detector test: pending SSDLite held-out scoring (input72 box-edit and "
                 "small-object protocols); the FCOS confirmation also registered 300 of its person images",
    (1500, 2500): "independent detector audit reserve",
    (4000, 5000): "sealed for the fitted rank-one edit evaluation",
}
USED = {
    (2500, 2600): "fixed-anchor group ablation (SSDLite channel ablations scored per image)",
    (2600, 2700): "occlusion and patching pilot",
    (2700, 2800): "height-donor pilot",
    (2800, 2900): "foreground cue discovery and validation",
    (2900, 3000): "boundary pilot; the far-background validation half is reserved and excluded explicitly",
    (3000, 3200): "fresh shortlist test (SSDLite joint 53/72 swaps on every image); marked used",
    (3200, 4000): "ROME confirmation: SSDLite person / L0 tall small-miss target and +1.5 oracle boost; marked used",
}


# ------------------------------------------------------------------------------------------------ model
@torch.inference_mode()
def forward(model, image, size):
    transform = model.transform
    transform.fixed_size = (size, size)
    try:
        original = [tuple(image.shape[-2:])]
        batch, _ = transform([image])
        assert batch.image_sizes == [(size, size)]
        features = list(model.backbone(batch.tensors).values())
        head = model.head(features)
        anchors = model.anchor_generator(batch, features)
        detections = model.postprocess_detections(head, anchors, batch.image_sizes)
        detections = transform.postprocess(detections, batch.image_sizes, original)[0]
        boxes = model.box_coder.decode_single(head["bbox_regression"][0], anchors[0])
        boxes = resize_boxes(clip_boxes_to_image(boxes, batch.image_sizes[0]), batch.image_sizes[0], original[0])
        scores = head["cls_logits"][0].softmax(dim=-1)[:, pilot.PERSON]
        counts = [f.shape[-2] * f.shape[-1] * n for f, n in
                  zip(features, model.anchor_generator.num_anchors_per_location(), strict=True)]
        levels = torch.repeat_interleave(torch.arange(len(counts), device=image.device),
                                         torch.tensor(counts, device=image.device))
        meta = {"input_hw": [size, size], "clip_fraction": 0.0,
                "cap_hit": len(detections["scores"]) >= model.detections_per_img}
        return detections, {"boxes": boxes, "scores": scores, "level": levels}, meta
    finally:
        transform.fixed_size = (320, 320)


@torch.inference_mode()
def check_forward(model, image):
    for size in (320, 384):
        observed, raw, _ = forward(model, image, size)
        model.transform.fixed_size = (size, size)
        try:
            expected = model([image])[0]
        finally:
            model.transform.fixed_size = (320, 320)
        assert all(torch.equal(observed[key], expected[key]) for key in expected)
        assert len(raw["boxes"]) == len(raw["scores"]) == len(raw["level"])


def load_model(device):
    return ssdlite320_mobilenet_v3_large(weights=WEIGHTS, score_thresh=FLOOR).to(device).eval()


def device_of(name):
    return torch.device(name or ("cuda" if torch.cuda.is_available() else "cpu"))


def checks(model, coco, iid, device):
    """Forward equals model() at both sizes, repeat is exact, and the matcher passes the pilot's two-person case."""
    image = pilot.load_image(coco, iid, device)[0]
    check_forward(model, image)
    a, b = forward(model, image, 320)[0], forward(model, image, 320)[0]
    out = {"image_id": iid, "forward_equals_model_both_sizes": True,
           "repeat_exact": all(torch.equal(a[k], b[k]) for k in a), "matching_synthetic": pilot.matching_check()}
    out["pass"] = out["repeat_exact"] and out["matching_synthetic"]["pass"]
    return out


# ------------------------------------------------------------------------------------------------ measurement
def measure(run, ids, model, coco, device):
    shards = run / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for index, iid in enumerate(ids, 1):
        path = shards / f"image_{iid}.json.gz"
        if path.exists():
            records.append(pilot.read_gz(path))
            continue
        image, sha = pilot.load_image(coco, iid, device)
        anns = pilot.person_anns(coco, iid)
        arms = {key: pilot.arm_record(*forward(model, image, size), anns) for key, size in SIZES.items()}
        record = {"image_id": iid, "file_sha256": sha, "annotations": anns, "arms": arms}
        pilot.write_gz(path, record)
        records.append(record)
        print(f"[{index}/{len(ids)}] image {iid}", flush=True)
    return records


def open_run(run, manifest, fixed_keys=None):
    path = run / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        same = old == manifest if fixed_keys is None else all(old.get(k) == manifest.get(k) for k in fixed_keys)
        if not same or (run / "summary.json").exists() or (run / "score.json").exists():
            raise SystemExit("Run exists with different inputs or is complete. Use a fresh tag.")
    else:
        pilot.write_new(path, manifest)


def per_image_rows(records):
    rows = []
    for rec in records:
        t, _ = pilot.image_tallies(rec, ARM, BAND[0], THRESHOLD)
        rows.append({"image_id": rec["image_id"], **t,
                     "cap_hit_320": rec["arms"]["baseline"]["cap_hit"], "cap_hit_384": rec["arms"][ARM]["cap_hit"]})
    return rows


def write_outputs(run, records):
    summary, rows = pilot.score_arm(records, ARM, BAND[0], THRESHOLD, 5000, 0.95, 0)
    census, misses = pilot.miss_census(records, FLOOR)
    pilot.write_rows(run / "cohort_rows.csv", rows)
    pilot.write_rows(run / "miss_rows.csv", misses)
    pilot.write_rows(run / "per_image.csv", per_image_rows(records))
    return summary, census


def common_manifest(ids, device):
    return {"image_ids": ids, "source_sha256": pilot.sha(SOURCE),
            "script_sha256": pilot.sha(Path(__file__)), "matcher_sha256": pilot.sha(Path(pilot.__file__)),
            "weights_sha256": pilot.sha(CHECKPOINT), "device": str(device), "torch": torch.__version__,
            "torchvision": pilot.torchvision.__version__, "sizes": [320, 384],
            "floor": FLOOR, "band": list(BAND), "bootstrap": {"n": 5000, "level": 0.95, "seed": 0}}


# ------------------------------------------------------------------------------------------------ tuning and smoke
def cmd_tuning(args):
    """The original comparison (unchanged measurement; adds per_image.csv)."""
    source = json.loads(SOURCE.read_text())
    coco, _, positions, _ = pilot.coco_and_order()
    ids = source["image_ids"][:args.limit]
    if not ids or any(not 0 <= positions[i] < 500 for i in ids):
        raise SystemExit("Expected a nonempty COCO tuning cohort")
    device = torch.device(args.device)
    model = load_model(device)
    check_forward(model, pilot.load_image(coco, ids[0], device)[0])
    run = RUNS / args.tag
    open_run(run, common_manifest(ids, device))
    records = measure(run, ids, model, coco, device)
    summary, census = write_outputs(run, records)
    pilot.write_new(run / "summary.json", {"result": summary, "baseline_miss_census": census})
    print("\n".join(pilot.table([summary])))
    print(f"Baseline misses: {census}")


def cmd_smoke(args):
    """Two tuning images on CPU through measurement, per-image and miss records, and the evaluation scorer with a
    throwaway lock. Not an experiment result."""
    source = json.loads(SOURCE.read_text())
    coco, _, positions, _ = pilot.coco_and_order()
    ids = source["image_ids"][:args.limit]
    if any(not 0 <= positions[i] < 500 for i in ids):
        raise SystemExit("Smoke uses tuning images only")
    device = device_of(args.device)
    model = load_model(device)
    chk = checks(model, coco, ids[0], device)
    if not chk["pass"]:
        raise SystemExit(f"Checks failed: {chk}")
    run = RUNS / f"confirm_smoke__{args.tag}"
    open_run(run, {**common_manifest(ids, device), "stage": "smoke", "checks": chk})
    records = measure(run, ids, model, coco, device)
    fake_lock = {"band_lo": BAND[0], "threshold": THRESHOLD, "floor": FLOOR, "min_recovery": 0.0,
                 "fp_budget_per_image": 1.0, "lost_budget_per_image": 1.0, "min_cohort": 1,
                 "bootstrap": {"n": 200, "level": 0.95, "seed": 0}}
    score = score_against(records, fake_lock)
    write_outputs(run, records)
    pilot.write_new(run / "summary.json", {"label": "smoke check, not a result", **score})
    print(json.dumps({"checks": chk["pass"], "verdict_path_ok": "verdict" in score,
                      "files": sorted(p.name for p in run.iterdir())}, indent=1))


# ------------------------------------------------------------------------------------------------ lock
def tuning_source(run):
    man = json.loads((run / "manifest.json").read_text())
    paths = [run / "shards" / f"image_{i}.json.gz" for i in man["image_ids"]]
    if not (run / "summary.json").exists() or not all(p.exists() for p in paths):
        raise SystemExit(f"{pilot.rel(run)} is not a complete tuning run")
    digest = hashlib.sha256("\n".join(f"{p.name}:{pilot.sha(p)}" for p in paths).encode()).hexdigest()
    return man, paths, {"run": pilot.rel(run), "manifest_sha256": pilot.sha(run / "manifest.json"),
                        "summary_sha256": pilot.sha(run / "summary.json"), "shards_digest_sha256": digest}


def cmd_lock(args):
    out = RUNS / f"lock__{args.tag}.json"
    run = Path(args.tuning)
    man, paths, src = tuning_source(run)
    if man["floor"] != FLOOR or man["band"] != list(BAND) or man["sizes"] != [320, 384]:
        raise SystemExit("Tuning run settings differ from the fixed cohort, floor or sizes")
    if man["weights_sha256"] != pilot.sha(CHECKPOINT):
        raise SystemExit("Weights differ from the tuning run")
    records = [pilot.read_gz(p) for p in paths]
    tuning_est, _ = pilot.score_arm(records, ARM, BAND[0], THRESHOLD, args.n_boot, args.level, args.seed)
    rule = (f"Evaluate SSDLite at 320 px (baseline) and 384 px on the registered images with score floor {FLOOR}. "
            f"Cohort: non-crowd person annotations whose 320 px greedy one-to-one match (IoU >= {pilot.IOU}) scores in "
            f"[{BAND[0]}, {BAND[1]}). Primary endpoint: fraction of the entire cohort whose same-annotation 384 px "
            f"match scores >= {THRESHOLD}. Confirmed only if, with {int(args.level * 100)}% paired image-bootstrap "
            f"intervals ({args.n_boot} resamples, seed {args.seed}): (1) the primary lower bound exceeds "
            f"{args.min_recovery}; (2) the upper bound of added false positives per image at >= {THRESHOLD} is at "
            f"most {args.fp_budget}; (3) the upper bound of 320 px confident matches lost per image is at most "
            f"{args.lost_budget}. Fewer than {args.min_cohort} cohort objects gives no verdict. Net confident true "
            f"positives, lost-match rate and the miss census are reported, not tested.")
    lock = {"created": pilot.now(), "tag": args.tag, "model": str(WEIGHTS), "sizes": SIZES, "band_lo": BAND[0],
            "band_hi": BAND[1], "threshold": THRESHOLD, "floor": FLOOR, "match_iou": pilot.IOU,
            "primary_endpoint": "recovered_fraction", "min_recovery": args.min_recovery,
            "fp_budget_per_image": args.fp_budget, "lost_budget_per_image": args.lost_budget,
            "min_cohort": args.min_cohort, "bootstrap": {"n": args.n_boot, "level": args.level, "seed": args.seed},
            "decision_rule": rule, "tuning": {**src, "n_images": len(records), "estimate": tuning_est},
            "note": args.note, "script_sha256": pilot.sha(Path(__file__)),
            "matcher_sha256": pilot.sha(Path(pilot.__file__)), "weights_sha256": pilot.sha(CHECKPOINT),
            "device": man["device"]}
    pilot.write_new(out, lock)
    print(rule)
    print(f"Tuning estimate: {pilot.fmt(tuning_est, 'recovered_fraction', True)} recovered; "
          f"Δ FP/image {pilot.fmt(tuning_est, 'delta_fp_per_image')}; lost/image "
          f"{pilot.fmt(tuning_est, 'op_lost_per_image')}")
    print(f"Saved {pilot.rel(out)}")


# ------------------------------------------------------------------------------------------------ register
def own_hits_dropped(per_file, pool):
    """Coincidental integers in this study's own tuning or smoke shards and run files: dropped only when the file's
    images (read structurally) lie outside the pool. FCOS study files are handled by the pilot's rule."""
    per_file, dropped = pilot.own_tuning_hits(per_file, pool)
    real = {}
    for f, h in per_file.items():
        p = pilot.REPO / f
        if p.is_relative_to(RUNS):
            if p.parent.name == "shards" and pilot.read_gz(p)["image_id"] not in pool:
                dropped[f] = h
                continue
            if (p.parent / "manifest.json").exists() and p.parent != RUNS and p.parent.name != "source_snapshots":
                if not set(json.loads((p.parent / "manifest.json").read_text())["image_ids"]) & pool:
                    dropped[f] = h
                    continue
            if p.name.startswith("lock__") and "image_ids" not in json.loads(p.read_text()):
                dropped[f] = h
                continue
        real[f] = h
    return real, dropped


def scan(pool, valid, skip):
    import phase_fresh_transfer as pft
    per_file, _, coverage = pft.exposure_scan(valid, pool, skip)
    per_file, dropped = own_hits_dropped(per_file, pool)
    hits = {}
    for f, h in per_file.items():
        for found in h.values():
            for iid in found:
                hits.setdefault(iid, set()).add(f)
    coverage["own_study_files_dropped"] = len(dropped)
    return per_file, hits, coverage, pft


def cmd_register(args):
    out = RUNS / f"registration__{args.tag}.json"
    audit_out = RUNS / f"registration_audit__{args.tag}.json"
    md = RUNS / f"registration_audit__{args.tag}.md"
    if out.exists() or audit_out.exists():
        raise SystemExit("Registration files exist; use a fresh --tag")
    coco, ids, pos, shuffle = pilot.coco_and_order()
    used_pool = {i for (a, b) in USED for i in ids[a:b]}
    per_file, hits, coverage, pft = scan(used_pool, set(ids), [out, audit_out, md])
    explicit = pft.known_exclusions(pos)
    slices = []
    for (a, b), role in sorted({**FORBIDDEN, **USED}.items()):
        status = "forbidden" if (a, b) in FORBIDDEN else "used"
        row = {"slice": [a, b], "role": role, "status": status}
        if status == "used":
            person = [i for i in ids[a:b] if pilot.eligible(coco, i)]
            excl = [i for i in person if any(i in s for s in explicit.values())]
            clean = [i for i in person if i not in hits and i not in excl]
            row.update(person_images=len(person), explicit_exclusions=len(excl),
                       person_images_with_record_hits=sum(i in hits for i in person), clean_person_images=len(clean),
                       top_hit_files=sorted({f for i in person for f in hits.get(i, ())})[:8])
        slices.append(row)
    allowed = [tuple(s["slice"]) for s in slices if s["status"] == "used"]
    choice = tuple(args.slice) if args.slice else None
    conflict = None
    if choice is None:
        clean_total = sum(s.get("clean_person_images", 0) for s in slices)
        conflict = (f"No permitted slice supplies a cohort without prior exposure. Tuning [0:500], the pending SSDLite "
                    f"held-out slice [500:1500], the audit reserve [1500:2500] and the sealed [4000:5000] are "
                    f"excluded by the split rules. The remaining documented slices [2500:4000] are all marked used "
                    f"for SSDLite mechanism or ROME tests; {clean_total} person images there have no record hit "
                    f"(need {args.n}). Registering from a used slice needs an explicit --slice and --accept-prior-use "
                    f"with a reason.")
    elif choice not in allowed:
        conflict = f"[{choice[0]}:{choice[1]}] is not a permitted slice: {FORBIDDEN.get(choice, 'not documented')}"
    elif not args.accept_prior_use:
        conflict = f"[{choice[0]}:{choice[1]}] is marked used; pass --accept-prior-use with a reason to register it"
    chosen, rejected = [], []
    if conflict is None:
        a, b = choice
        for iid in ids[a:b]:
            if not pilot.eligible(coco, iid):
                continue
            reasons = sorted(k for k, s in explicit.items() if iid in s)
            if reasons:
                rejected.append({"image_id": iid, "reasons": reasons})
                continue
            chosen.append(iid)
            if len(chosen) == args.n:
                break
        if len(chosen) < args.n:
            conflict = f"Only {len(chosen)} eligible images in [{a}:{b}] after explicit exclusions (need {args.n})"
    audit = {"created": pilot.now(), "tag": args.tag, "shuffle_checks": shuffle, "slices": slices,
             "scan": coverage, "files_with_used_slice_hits": len(per_file), "conflict": conflict,
             "requested_slice": list(choice) if choice else None, "accept_prior_use": args.accept_prior_use,
             "images_opened": 0}
    pilot.write_new(audit_out, audit)
    lines = [f"# SSDLite confirmation registration audit ({args.tag})", "",
             "| Slice | Status | Role | Person images | With record hits | Explicit exclusions | Clean |",
             "|---|---|---|---:|---:|---:|---:|"]
    for s in slices:
        lines.append(f"| [{s['slice'][0]}:{s['slice'][1]}] | {s['status']} | {s['role']} | {s.get('person_images', '')} "
                     f"| {s.get('person_images_with_record_hits', '')} | {s.get('explicit_exclusions', '')} "
                     f"| {s.get('clean_person_images', '')} |")
    lines += ["", f"**Result:** {conflict or f'registered {len(chosen)} images'}", ""]
    md.write_text("\n".join(lines))
    print("\n".join(lines))
    if conflict:
        print("Evaluation stays pending.")
        return
    reg = {"created": pilot.now(), "tag": args.tag, "slice": list(choice), "image_ids": chosen,
           "image_ids_sha256": pilot.audit_tools.ids_sha(chosen), "positions": [pos[i] for i in chosen],
           "rejected": rejected, "audit": pilot.rel(audit_out), "audit_sha256": pilot.sha(audit_out),
           "accepted_prior_use": args.accept_prior_use,
           "prior_exposure_by_image": {str(i): sorted(hits.get(i, ())) for i in chosen if i in hits},
           "selection_rule": f"first {args.n} IDs of the slice in shuffle order with a non-crowd person, a local file "
                             f"and no explicit exclusion; record hits are recorded as accepted prior use"}
    pilot.write_new(out, reg)
    print(f"Registered {len(chosen)} images; saved {pilot.rel(out)}")


# ------------------------------------------------------------------------------------------------ evaluate
def score_against(records, lock):
    bs = lock["bootstrap"]
    res, _ = pilot.score_arm(records, ARM, lock["band_lo"], lock["threshold"], bs["n"], bs["level"], bs["seed"])
    census, _ = pilot.miss_census(records, lock["floor"])
    c1 = res["ci"]["recovered_fraction"][0] > lock["min_recovery"]
    c2 = res["ci"]["delta_fp_per_image"][1] <= lock["fp_budget_per_image"]
    c3 = res["ci"]["op_lost_per_image"][1] <= lock["lost_budget_per_image"]
    verdict = "confirmed within budget" if c1 and c2 and c3 else "not confirmed within budget"
    if res["counts"]["cohort"] < lock["min_cohort"]:
        verdict = f"underpowered: cohort {res['counts']['cohort']} < {lock['min_cohort']}; no verdict"
    return {"result": res, "criteria": {"recovery_lower_bound_above_min": c1, "fp_upper_bound_within_budget": c2,
                                        "lost_upper_bound_within_budget": c3},
            "verdict": verdict, "baseline_miss_census": census}


def cmd_evaluate(args):
    lock_path, reg_path = Path(args.lock), Path(args.registration)
    lock, reg = json.loads(lock_path.read_text()), json.loads(reg_path.read_text())
    run = RUNS / f"evaluation__{args.tag}"
    problems = []
    if lock["script_sha256"] != pilot.sha(Path(__file__)):
        problems.append("script changed since lock")
    if lock["matcher_sha256"] != pilot.sha(Path(pilot.__file__)):
        problems.append("matcher changed since lock")
    if lock["weights_sha256"] != pilot.sha(CHECKPOINT):
        problems.append("weights changed since lock")
    _, _, src = tuning_source(pilot.REPO / lock["tuning"]["run"])
    if src["shards_digest_sha256"] != lock["tuning"]["shards_digest_sha256"]:
        problems.append("tuning records changed since lock")
    if pilot.audit_tools.ids_sha(reg["image_ids"]) != reg["image_ids_sha256"]:
        problems.append("registration IDs do not match their hash")
    tuning_ids = set(json.loads((pilot.REPO / lock["tuning"]["run"] / "manifest.json").read_text())["image_ids"])
    if tuning_ids & set(reg["image_ids"]):
        problems.append("registered images overlap tuning")
    if problems:
        raise SystemExit("Refusing: " + "; ".join(problems))
    coco, ids, _, _ = pilot.coco_and_order()
    if not (run / "manifest.json").exists():
        _, hits, _, _ = scan(set(reg["image_ids"]), set(ids), [reg_path, run])
        known = {int(k): set(v) for k, v in reg.get("prior_exposure_by_image", {}).items()}
        new = {i: sorted(f - known.get(i, set())) for i, f in hits.items() if f - known.get(i, set())}
        if new:
            raise SystemExit(f"New record hits since registration: {dict(list(new.items())[:5])}")
    device = device_of(args.device)
    if str(device) != lock["device"] and not args.allow_device_change:
        raise SystemExit(f"Lock used {lock['device']}; pass --allow-device-change to run on {device}")
    model = load_model(device)
    chk = checks(model, coco, reg["image_ids"][0], device)
    if not chk["pass"]:
        raise SystemExit(f"Checks failed: {chk}")
    manifest = {**common_manifest(reg["image_ids"], device), "stage": "evaluation", "lock": pilot.rel(lock_path),
                "lock_sha256": pilot.sha(lock_path), "registration": pilot.rel(reg_path),
                "registration_sha256": pilot.sha(reg_path), "checks": chk}
    run.mkdir(parents=True, exist_ok=True)
    open_run(run, manifest, fixed_keys=("image_ids", "script_sha256", "weights_sha256", "device", "lock_sha256",
                                        "registration_sha256"))
    records = measure(run, reg["image_ids"], model, coco, device)
    score = score_against(records, lock)
    write_outputs(run, records)
    pilot.write_new(run / "score.json", {"created": pilot.now(), "lock": pilot.rel(lock_path),
                                         "registration": pilot.rel(reg_path), **score,
                                         "decision_rule": lock["decision_rule"]})
    lines = [f"# SSDLite 320 vs 384 px confirmation ({args.tag})", "", f"**Verdict: {score['verdict']}.**", "",
             lock["decision_rule"], ""] + pilot.table([score["result"]]) + [
        "", f"- Criteria: {score['criteria']}.", f"- {len(records)} registered images.",
        f"- Baseline misses: {score['baseline_miss_census']}.", ""]
    (run / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ cli
def main():
    argv = sys.argv[1:]
    if argv and argv[0].startswith("--"):
        argv = ["tuning"] + argv                       # original invocation: --tag X [--device D] [--limit N]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("tuning")
    p.add_argument("--tag", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, help="Use a separate tag for a smoke run")
    p.set_defaults(fn=cmd_tuning)

    p = sub.add_parser("smoke")
    p.add_argument("--tag", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=2)
    p.set_defaults(fn=cmd_smoke)

    p = sub.add_parser("lock")
    p.add_argument("--tag", required=True)
    p.add_argument("--tuning", required=True)
    p.add_argument("--min-recovery", type=float, required=True)
    p.add_argument("--fp-budget", type=float, required=True, help="max upper bound of added FP per image")
    p.add_argument("--lost-budget", type=float, required=True, help="max upper bound of lost confident matches/image")
    p.add_argument("--min-cohort", type=int, default=40)
    p.add_argument("--level", type=float, default=0.95)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--note", default="")
    p.set_defaults(fn=cmd_lock)

    p = sub.add_parser("register")
    p.add_argument("--tag", required=True)
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--slice", type=int, nargs=2)
    p.add_argument("--accept-prior-use", default="", help="reason for registering from a slice marked used")
    p.set_defaults(fn=cmd_register)

    p = sub.add_parser("evaluate")
    p.add_argument("--tag", required=True)
    p.add_argument("--lock", required=True)
    p.add_argument("--registration", required=True)
    p.add_argument("--device")
    p.add_argument("--allow-device-change", action="store_true")
    p.set_defaults(fn=cmd_evaluate)

    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
