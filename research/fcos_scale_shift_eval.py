"""Locked retrospective follow-up of the FCOS scale × translation grid on previously scored images.

The 300 registered evaluation images already carry FCOS results, so every output here is labelled a locked
retrospective follow-up on previously scored images. Cohorts (low-confidence resize-only and neither-recovered
people) and baseline candidates come from the locked mechanism evaluation records. Rendering, eligibility, matching,
replay and scoring are the development runner's own functions (`fcos_scale_shift_grid`), called unchanged; only the
record and image loaders are swapped. Stages:

  test      synthetic fixtures, scoring fixtures and stale-hash rejection (no images)
  lock      pin IDs, cohort source, registration, weights, code, development artifacts and analysis settings
  evaluate  native 1.00×/1.20× × 3×3 offsets (`--dry-run` validates the lock and stops before any image is opened)
  c4        prespecified C4 replay at (−8,0), (0,0), (+8,0), no gate

`--fixture development` runs the same path on development images and trace v2 records for smoke tests.
"""
import argparse
import builtins
import contextlib
import csv
import hashlib
import json
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

import fcos_aug_pilot as pilot
import fcos_fixed_canvas_zoom as fcz
import fcos_fpn_direction as fpn
import fcos_mechanism as mech
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_scale_shift_eval"
EVAL_SOURCE = mech.OUT / "evaluation__v1"
DEV_NATIVE = ssg.OUT / "v1"
DEV_C4 = ssg.OUT / "c4_v1"
LABEL = "Locked retrospective follow-up on previously scored images"
PRIMARY = {"cohort": "resize_only", "measure": "success", "statistic": "scale_effect_shifted_only",
           "definition": "1.20x − 1.00x recovery at score >= 0.50 and IoU >= 0.50, averaged within person over the "
                         "eight nonzero offsets (one resampling per arm), then over eligible people; unmatched "
                         "targets count as failures; paired 95% percentile image bootstrap"}
FIXTURES = ("evaluation", "development")
OPENED = []                       # every image the loaders open in this process


# ------------------------------------------------------------------------------------------------ sources
def source_dir(fixture):
    return EVAL_SOURCE if fixture == "evaluation" else fpn.SOURCE


def load_record(fixture, iid):
    return pilot.read_gz(source_dir(fixture) / "shards" / f"image_{iid}.json.gz")


@contextlib.contextmanager
def use_source(fixture):
    """Point the development runner's record and image loaders at the chosen source for the duration."""
    def record(iid):
        return load_record(fixture, iid)

    def image_input(coco, iid, device):
        rec = record(iid)
        OPENED.append(iid)
        image, digest = pilot.load_image(coco, iid, device)
        if digest != rec["file_sha256"]:
            raise RuntimeError(f"Image changed for {iid}")
        return rec, image

    old = fpn.load_record, fpn.image_input
    fpn.load_record, fpn.image_input = record, image_input
    try:
        yield
    finally:
        fpn.load_record, fpn.image_input = old


@contextlib.contextmanager
def no_images():
    """Any attempt to open an image file or call the image loader raises."""
    old_open, old_load = Image.open, pilot.load_image

    def refuse(*_a, **_k):
        raise RuntimeError("Dry run attempted to open an image")

    Image.open, pilot.load_image = refuse, refuse
    real_open = builtins.open

    def guarded(file, *a, **k):
        if str(file).startswith(str(pilot.COCO_ROOT / "val2017")):
            raise RuntimeError("Dry run attempted to open an image")
        return real_open(file, *a, **k)

    builtins.open = guarded
    try:
        yield
    finally:
        Image.open, pilot.load_image, builtins.open = old_open, old_load, real_open


# ------------------------------------------------------------------------------------------------ split guards
def tuning_and_dev():
    fit, test = fpn.registry()
    return set(mech.tuning_registry()), set(fit), set(test)


def check_split(fixture, ids, pos):
    tuning, fit, dev = tuning_and_dev()
    registered = json.loads(mech.REGISTRATION.read_text())["image_ids"]
    a, b = pilot.SEALED
    if any(a <= pos[i] < b for i in ids):
        raise SystemExit("Sealed-slice IDs selected")
    if fixture == "evaluation":
        if ids != registered:
            raise SystemExit("Evaluation IDs must be exactly the 300 registered IDs, in registration order")
        if ids != json.loads((EVAL_SOURCE / "manifest.json").read_text())["image_ids"]:
            raise SystemExit("Registration differs from the mechanism evaluation cohort")
        lo, hi = pilot.EVAL_CANDIDATE
        if any(not lo <= pos[i] < hi for i in ids):
            raise SystemExit(f"Evaluation IDs outside [{lo}:{hi}]")
        if set(ids) & (tuning | fit | dev):
            raise SystemExit("Evaluation IDs overlap tuning or development images")
        return {"fixture": fixture, "slice": [lo, hi], "n": len(ids), "tuning_overlap": 0, "dev_overlap": 0,
                "sealed_overlap": 0}
    # Development fixture: the development runner's own guard.
    if set(ids) - dev:
        raise SystemExit("Development fixture IDs must come from the 93-image development split")
    return {"fixture": fixture, **ssg.guard(ids, pos)}


# ------------------------------------------------------------------------------------------------ lock
def code_hashes():
    return {**ssg.code_hashes(), pilot.rel(Path(ssg.__file__)): pilot.sha(Path(ssg.__file__)),
            pilot.rel(Path(__file__)): pilot.sha(Path(__file__))}


def artifact(path, shards=True):
    out = {"path": pilot.rel(path), "manifest_sha256": pilot.sha(path / "manifest.json"),
           "score_sha256": pilot.sha(path / "score.json")}
    if shards:
        out["shards_sha256"] = digest_of_shards(path)
    return out


def development_pins():
    native = json.loads((DEV_NATIVE / "score.json").read_text())
    for d in (DEV_NATIVE, DEV_C4):
        man = json.loads((d / "manifest.json").read_text())
        if any(pilot.sha(pilot.REPO / f) != h for f, h in man["code_sha256"].items()):
            raise SystemExit(f"Development code changed since {pilot.rel(d)}")
    if not native["c4_gate"]["sizeable"]:
        raise SystemExit("The development C4 gate did not pass")
    return {"native": artifact(DEV_NATIVE), "c4": artifact(DEV_C4), "c4_gate": native["c4_gate"]}


def cohort(fixture, ids):
    rows = []
    for iid in ids:
        rec = load_record(fixture, iid)
        for o in rec["objects"]:
            if o["group"] == "low_conf" and o["outcome"] in ssg.COHORTS:
                rows.append({"image_id": iid, "ann_id": o["ann_id"], "outcome": o["outcome"], "bbox": o["bbox"],
                             "baseline": o["orig"]})
    return rows


def settings():
    return {"label": LABEL, "scales": list(ssg.SCALES), "offsets_input_px": list(ssg.OFFSETS),
            "shifts": [list(s) for s in ssg.SHIFTS], "operating_threshold": mech.OP, "match_iou": pilot.IOU,
            "score_floor": mech.FLOOR, "cohorts": list(ssg.COHORTS), "cohort_rule": "group low_conf, outcome in "
            "cohorts, from the source records", "eligibility": "fcos_scale_shift_grid.eligibility: target box "
            "uncropped and all original, mapped and 3x3-neighborhood cells supported in all 18 arms; computed "
            "from the baseline run before any new arm", "neighborhood_radius_cells": ssg.NBHD,
            "most_offsets": ssg.MOST, "primary": PRIMARY,
            "denominators": "all eligible people per cohort; unmatched targets count as failures; C4 rows use people "
                            "with P3/P4 candidates, reported per offset",
            "bootstrap": {"samples": ssg.BOOT, "seed": fpn.SEED, "unit": "image", "interval": "percentile 95%"},
            "c4": {"shifts": [list(s) for s in ssg.C4_SHIFTS], "stages": list(fcz.STAGES),
                   "directions": {"small": "1.00x recipient, 1.20x donor", "large": "1.20x recipient, 1.00x donor"},
                   "gate": "none on retrospective outcomes; the development gate passed and is pinned",
                   "fixed": "recipient GroupNorm moments, centerness, geometry and unselected class logits"},
            "rendering": "bilinear grid_sample, align_corners=False, border padding, one resampling per arm; 1.00x "
                         "zero shift is the untouched image", "device": "cuda"}


def lock_payload(fixture, ids, pos):
    split = check_split(fixture, ids, pos)
    src = source_dir(fixture)
    pins = {"weights_sha256": pilot.sha(pilot.CHECKPOINT), "code_sha256": code_hashes(),
            "registration": {"path": pilot.rel(mech.REGISTRATION), "sha256": pilot.sha(mech.REGISTRATION)},
            "cohort_source": artifact(src), "development": development_pins(),
            "torch": torch.__version__, "torchvision": torchvision.__version__}
    if fixture == "evaluation":
        pins["cohort_source"]["mechanism_lock_sha256"] = pilot.sha(mech.OUT / "lock__v1.json")
        src_score = json.loads((src / "score.json").read_text())
        if not src_score["checks"]["all_pass"]:
            raise SystemExit("Mechanism evaluation records did not pass their checks")
    people = cohort(fixture, ids)
    return {"fixture": fixture, "image_ids": ids, "image_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "split": split, "pins": pins, "settings": settings(),
            "cohort": {"rows": people, "counts": dict(Counter(r["outcome"] for r in people)),
                       "images_with_cohort": len({r["image_id"] for r in people})}}


def validate(lock, pos):
    """Recompute every pin; any difference raises. Opens no image."""
    fresh = lock_payload(lock["fixture"], lock["image_ids"], pos)
    for key in ("image_ids", "split", "pins", "settings", "cohort"):
        if fresh[key] != lock[key]:
            diff = sorted(k for k in fresh[key] if fresh[key].get(k) != lock[key].get(k)) \
                if isinstance(fresh[key], dict) else key
            raise SystemExit(f"Lock check failed: {key} differs ({diff}); write a fresh lock")
    return {"validated": sorted(("image_ids", "split", "pins", "settings", "cohort"))}


def lock_path(tag, root):
    return root / f"lock__{tag}.json"


def read_lock(path):
    lock = json.loads(Path(path).read_text())
    if lock.get("kind") != "fcos_scale_shift_eval_lock":
        raise SystemExit("Not a scale × translation evaluation lock")
    return lock


# ------------------------------------------------------------------------------------------------ native evaluation
def run_native(args, root, lock, lock_file, pos):
    out = root / f"evaluation__{args.tag}"
    path = out / "manifest.json"
    man = {"stage": "native", "label": LABEL, "fixture": lock["fixture"], "lock": pilot.rel(lock_file),
           "lock_sha256": pilot.sha(lock_file), "image_ids": lock["image_ids"], "device": str(args.device),
           "code_sha256": code_hashes()}
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    v1_device = lock["fixture"] == "development" and str(device) == json.loads(
        (fcz.OUT / "v1" / "manifest.json").read_text())["device"]
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records, start = [], time.time()
    ids = lock["image_ids"]
    with use_source(lock["fixture"]):
        for i, iid in enumerate(ids, 1):
            p = shards / f"image_{iid}.json.gz"
            if p.exists():
                rec = pilot.read_gz(p)
            else:
                with torch.inference_mode():
                    rec = ssg.measure(model, coco, device, iid, v1_device)
                pilot.write_gz(p, rec)
                rec = pilot.read_gz(p)            # score the saved form, so resumed runs are byte-identical
            records.append(rec)
            if i % 10 == 0 or i == len(ids):
                print(f"[{i}/{len(ids)}] native {time.time() - start:.0f}s", flush=True)
    res = score_native(records, lock)
    if lock["fixture"] == "development":
        res["development_shards_equal"] = compare_dev_native(records)
    write_cases(out, records, lock)
    write_native_report(out, res, lock, man)
    pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


def compare_dev_native(records):
    """Development fixture: the locked path must reproduce the completed development shards exactly."""
    same = sum(pilot.read_gz(DEV_NATIVE / "shards" / f"image_{r['image_id']}.json.gz") == r for r in records)
    return {"images_compared": len(records), "identical": same}


def zero_shift_reference(records, lock):
    """The 1.00x zero-shift arm is the untouched image; compare its target with the source records' baseline."""
    ref = {(r["image_id"], r["ann_id"]): r["baseline"] for r in lock["cohort"]["rows"]}
    n, same_key, worst, missing, rows = 0, 0, 0.0, 0, []
    for rec in records:
        for p in rec["persons"]:
            old = ref.get((rec["image_id"], p["ann_id"]))
            if old is None:
                missing += 1
                continue
            new = p["arms"][ssg.ZERO]["target"] if p["eligible"] else p["baseline"]
            n += 1
            same = new["key"] == old["key"] and new["matched"] == old["matched"] and new["success"] == old["success"]
            same_key += same
            d = abs(new["score"] - old["score"]) if new["matched"] and old["matched"] else 0.0
            worst = max(worst, d)
            if not same or d > 0:
                rows.append({"image_id": rec["image_id"], "ann_id": p["ann_id"], "same_candidate": same,
                             "abs_score_diff": d})
    zoom_ref = sum(r["checks"].get("v1_compared", 0) for r in records)
    return {"untouched_compared": n, "untouched_same_candidate": same_key, "untouched_max_abs_score_diff": worst,
            "untouched_missing_reference": missing, "untouched_discrepancies": rows,
            "zoom_1.20_zero_shift": (f"compared with fixed-canvas zoom v1 in {zoom_ref} people"
                                     if zoom_ref else "no existing fixed-canvas 1.20x render for these images; "
                                     "the zero-shift render is checked bit for bit against the fixed-canvas runner's "
                                     "zoom code and annotation transform")}


def score_native(records, lock):
    res = ssg.score_native(records)
    res.pop("c4_gate", None)              # the replay is prespecified in the lock; no retrospective gate
    for e in res["exclusions"].values():  # canonical order, so resumed and fresh scores are byte-identical
        e["by_reason"] = dict(sorted(e["by_reason"].items()))
    res["label"] = LABEL
    res["primary"] = {**PRIMARY, "n": None, "images": None, "estimate": None}
    c = res["cohorts"].get(PRIMARY["cohort"])
    if c:
        res["primary"].update(n=c["n"], images=c["images"],
                              estimate=c["readout1"][PRIMARY["measure"]][PRIMARY["statistic"]])
    res["zero_shift_reference"] = zero_shift_reference(records, lock)
    res["cohort_counts"] = lock["cohort"]["counts"]
    res["images_with_cohort"] = lock["cohort"]["images_with_cohort"]
    return res


def write_cases(out, records, lock):
    ssg.write_cases(out, records)
    with open(out / "cases.csv") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["label"] = LABEL
    with open(out / "cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]) if rows else ["label"])
        w.writeheader()
        w.writerows(rows)


def write_native_report(out, res, lock, man):
    fmt = ssg.fmt
    p = res["primary"]
    L = [f"# FCOS scale × translation: {LABEL.lower()}", "",
         f"**{LABEL}.** These {len(lock['image_ids'])} images already have FCOS results "
         f"(`{lock['pins']['cohort_source']['path']}`). Lock `{man['lock']}` (sha256 `{man['lock_sha256'][:12]}…`). "
         "Rendering, eligibility, matching and scoring are the development runner's functions, unchanged."
         if lock["fixture"] == "evaluation" else
         f"**Development-fixture smoke of the locked evaluation path.** Not a result.", "",
         "## Primary endpoint", "",
         f"Primary: {PRIMARY['definition']}.", "",
         f"- Resize-only eligible people: {p['n']} on {p['images']} images. "
         f"Effect: **{fmt(p['estimate'], True)}** percentage points.", "",
         "## Eligibility and sample sizes", "",
         "| Cohort | Source people | Eligible | Excluded people by reason |", "| --- | ---: | ---: | --- |"]
    for c, e in res["exclusions"].items():
        L.append(f"| {c} | {e['cases']} | {e['eligible']} | {json.dumps(e['by_reason'])} |")
    L += ["", "Reasons are counted per person, and a person can have several; eligibility was fixed from the "
          "baseline run before any new arm.", "",
          "## Recovery and logits, 1.20x − 1.00x", "",
          "| Cohort | People | Images | Measure | Eight nonzero offsets | Nine offsets | Mean at 1.20x | Mean at 1.00x |",
          "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        for m in ssg.MEASURES:
            s = r["readout1"][m]
            pct = m == "success"
            L.append(f"| {c} | {r['n']} | {r['images']} | {m} | {fmt(s['scale_effect_shifted_only'], pct)} | "
                     f"{fmt(s['scale_effect'], pct)} | {fmt(s['mean_at_1.20'], pct)} | {fmt(s['mean_at_1.00'], pct)} |")
    L += ["", "Recovery in percentage points. `fixed` = person logits at the original candidate cells; `mapped` = "
          "their transformed cells; `nbhd` = maximum over 3×3 neighborhoods of mapped cells. The nine-offset column "
          "includes the zero-shift pair, whose 1.00x arm is unresampled.", "",
          "Per offset (dx, dy), 1.20x − 1.00x with 95% intervals:", "",
          "| Cohort | Measure | " + " | ".join(f"{dx:+d},{dy:+d}" for dx, dy in ssg.SHIFTS) + " |",
          "| --- | --- |" + " ---: |" * len(ssg.SHIFTS)]
    for c, r in res["cohorts"].items():
        for m in ssg.MEASURES:
            cells = [fmt(x, m == "success") for x in r["readout1"][m]["per_offset"]]
            L.append(f"| {c} | {m} | " + " | ".join(cells) + " |")
    L += ["", f"People by number of offsets (of 9) where only 1.20x recovers or the mapped logit rises "
          f"(most ≥ {ssg.MOST}):", ""]
    for c, r in res["cohorts"].items():
        b = r["benefit"]
        L.append(f"- {c}: recovery gain {json.dumps(b['recovery_gain_offsets'])}; recovery loss "
                 f"{json.dumps(b['recovery_loss_offsets'])}; mapped logit up {json.dumps(b['mapped_logit_up_offsets'])}.")
    L += ["", "## Candidate changes", ""]
    for c, r in res["cohorts"].items():
        w = r["readout2"]
        L.append(f"- {c}: {w.get('gain', 0)} offset pairs where only 1.20x recovers. Winner in the mapped "
                 f"neighborhood {w.get('gain_winner_in_nbhd', 0)}, its highest-logit cell "
                 f"{w.get('gain_winner_is_nbhd_best', 0)}, an original fixed cell {w.get('gain_winner_in_fixed', 0)}, "
                 f"same level as the 1.00x winner {w.get('gain_same_level_as_low_winner', 0)} "
                 f"(1.00x matched in {w.get('gain_low_matched', 0)}). Successes with winner in neighborhood: 1.20x "
                 f"{w.get('success_1.20_winner_in_nbhd', 0)}/{w.get('success_1.20', 0)}, 1.00x "
                 f"{w.get('success_1.00_winner_in_nbhd', 0)}/{w.get('success_1.00', 0)}.")
    L += ["", "## Translation variation (descriptive)", "",
          "| Cohort | Measure | Mean S | Translation SD | Interaction RMS | Wald p |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        for m in ssg.MEASURES:
            x = r["readout3"][m]
            pv = f"{x['systematic_p']:.3f}" if x["systematic_p"] is not None else "—"
            L.append(f"| {c} | {m} | {fmt(x['mean_scale_effect'])} | {fmt(x['translation_sd_within_scale'])} | "
                     f"{fmt(x['interaction_rms'])} | {pv} |")
    z = res["zero_shift_reference"]
    L += ["", "## Zero-shift reference", "",
          f"- 1.00x zero shift versus the source records' baseline: {z['untouched_same_candidate']}/"
          f"{z['untouched_compared']} same candidate and outcome; max |Δscore| {z['untouched_max_abs_score_diff']:.2e}; "
          f"{len(z['untouched_discrepancies'])} discrepancies listed in score.json.",
          f"- 1.20x zero shift: {z['zoom_1.20_zero_shift']}.", "",
          "## Checks", "", f"`{json.dumps(res['checks'])}`"
          + (f"; development shards identical: `{json.dumps(res['development_shards_equal'])}`"
             if "development_shards_equal" in res else ""), "",
          "Limits: the images were scored in earlier FCOS work, and the cohorts come from those records. Whole-scene "
          "zoom changes context as well as person scale. Translation changes resampling and candidate assignment."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ C4 replay
def run_c4(args, root, lock, lock_file):
    src = root / f"evaluation__{args.source}"
    src_man = json.loads((src / "manifest.json").read_text())
    if not (src / "score.json").exists():
        raise SystemExit("The native evaluation is not finished")
    if src_man["lock_sha256"] != pilot.sha(lock_file) or src_man["code_sha256"] != code_hashes():
        raise SystemExit("The native evaluation used a different lock or code")
    if json.loads((src / "score.json").read_text())["manifest_sha256"] != pilot.sha(src / "manifest.json"):
        raise SystemExit("Native score does not belong to its manifest")
    out = root / f"c4__{args.tag}"
    path = out / "manifest.json"
    man = {"stage": "c4", "label": LABEL, "fixture": lock["fixture"], "lock": pilot.rel(lock_file),
           "lock_sha256": pilot.sha(lock_file), "source": pilot.rel(src), "source_score_sha256": pilot.sha(src / "score.json"),
           "source_shards_sha256": digest_of_shards(src), "image_ids": lock["image_ids"],
           "c4_shifts": lock["settings"]["c4"]["shifts"], "device": str(args.device), "code_sha256": code_hashes()}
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
    records, start = [], time.time()
    ids = lock["image_ids"]
    with use_source(lock["fixture"]):
        for i, iid in enumerate(ids, 1):
            p = shards / f"image_{iid}.json.gz"
            if p.exists():
                rec = pilot.read_gz(p)
            else:
                with torch.inference_mode():
                    rec = ssg.c4_measure(model, coco, device, pilot.read_gz(src / "shards" / f"image_{iid}.json.gz"))
                pilot.write_gz(p, rec)
                rec = pilot.read_gz(p)            # score the saved form, so resumed runs are byte-identical
            records.append(rec)
            if i % 10 == 0 or i == len(ids):
                print(f"[{i}/{len(ids)}] c4 {time.time() - start:.0f}s", flush=True)
    native = [pilot.read_gz(src / "shards" / f"image_{iid}.json.gz") for iid in ids]
    res = c4_score(records, native)
    if lock["fixture"] == "development":
        res["development_rows_equal"] = compare_dev_c4(records)
    write_c4_report(out, res, lock, man)
    pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


def c4_score(records, native):
    """Development scoring plus recoveries, reversals, shared support and a conditional subgroup."""
    base = ssg.c4_score(records)
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (ssg.BOOT, n))
    eligible = Counter()
    for r in native:
        for p in r["persons"]:
            if p["eligible"]:
                eligible[p["outcome"]] += 1
    large_ok = {}
    for r in records:
        for row in r["rows"]:
            if row["side"] == "large" and row["mode"] == "c5_full":
                large_ok[row["ann_id"], row["dx"], row["dy"]] = row["before"]
    groups = defaultdict(list)
    for i, r in enumerate(records):
        for row in r["rows"]:
            key = (row["outcome"], row["dx"], row["dy"], row["side"], row["mode"])
            groups[key + ("all",)].append((i, row))
            if large_ok.get((row["ann_id"], row["dx"], row["dy"])):
                groups[key + ("large_recovered",)].append((i, row))
    results = []
    for key, rows in sorted(groups.items()):
        a = np.zeros((n, 6))
        for i, x in rows:
            a[i] += x["changed"], 1, x["logit_mse"], x["zero_mse"], x["native_mse"], x["native_zero_mse"]
        results.append({"outcome": key[0], "dx": key[1], "dy": key[2], "side": key[3], "mode": key[4],
                        "subset": key[5], "n": len(rows), "images": len({i for i, _ in rows}),
                        "eligible": eligible[key[0]],
                        "candidate_locations": int(sum(x["candidate_locations"] for _, x in rows)),
                        "recoveries": sum(not x["before"] and x["after"] for _, x in rows),
                        "reversals": sum(x["before"] and not x["after"] for _, x in rows),
                        "before_success": sum(x["before"] for _, x in rows),
                        "r2_vs_c5": ssg.estimate(a, lambda t: 1 - ssg.div(t[..., 2], t[..., 3]), idx),
                        "r2_vs_native": ssg.estimate(a, lambda t: 1 - ssg.div(t[..., 4], t[..., 5]), idx)})
    return {"label": LABEL, "results": results, "checks": base["checks"],
            "eligible_people": dict(eligible)}


def compare_dev_c4(records):
    """Development fixture: every C4 shard must equal the completed development c4_v1 shard."""
    same = sum(pilot.read_gz(DEV_C4 / "shards" / f"image_{r['image_id']}.json.gz") == r for r in records)
    return {"images_compared": len(records), "identical": same, "rows": sum(len(r["rows"]) for r in records)}


def write_c4_report(out, res, lock, man):
    fmt = ssg.fmt
    L = [f"# FCOS C4 replay at −8, 0 and +8 px: {LABEL.lower()}" if lock["fixture"] == "evaluation"
         else "# FCOS C4 replay: development-fixture smoke of the locked path (not a result)", "",
         f"Offsets fixed in lock `{man['lock']}`; no retrospective gate. Within each offset the 1.00x and 1.20x arms "
         "share the identical feature grid. Local C4 (`b0_local`) and full C5 transfers are native-index swaps at "
         "the mapped 1.00x candidate cells; recipient GroupNorm moments, centerness, geometry and unselected class "
         "logits stay fixed. `small` = 1.00x recipient, 1.20x donor (recoveries); `large` = 1.20x recipient, "
         "1.00x donor (reversals). R² against native fits the actual native logit difference between the scales on "
         "the same cells. n counts people with P3/P4 candidates; support = candidate locations summed over them.", "",
         "| Cohort | dx,dy | Recipient | n / eligible | Support | C4 R² vs native | C5 R² vs native | "
         "C4 R² vs C5 | C4 recov./rev. | C5 recov./rev. |",
         "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    table = {(r["outcome"], r["dx"], r["dy"], r["side"], r["mode"], r["subset"]): r for r in res["results"]}

    def rows(subset):
        for c in ssg.COHORTS:
            for dx, dy in ssg.C4_SHIFTS:
                for side in ("small", "large"):
                    b0 = table.get((c, dx, dy, side, "b0_local", subset))
                    c5 = table.get((c, dx, dy, side, "c5_full", subset))
                    if b0 is None or c5 is None:
                        continue
                    yield (f"| {c} | {dx:+d},{dy:+d} | {side} | {b0['n']}/{b0['eligible']} | "
                           f"{b0['candidate_locations']} | {fmt(b0['r2_vs_native'])} | {fmt(c5['r2_vs_native'])} | "
                           f"{fmt(b0['r2_vs_c5'])} | {b0['recoveries']}/{b0['reversals']} | "
                           f"{c5['recoveries']}/{c5['reversals']} |")
    L += list(rows("all"))
    L += ["", "**Conditional subgroup: people whose native 1.20x arm recovered at that offset.** Denominators are "
          "the subgroup sizes; this conditions on the outcome and is not the main analysis.", "",
          L[4], L[5]] + list(rows("large_recovered"))
    extra = f"; development rows equal: `{json.dumps(res['development_rows_equal'])}`" \
        if "development_rows_equal" in res else ""
    L += ["", f"Checks: `{json.dumps(res['checks'])}`{extra}. Intermediate block stages are in score.json."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ tests
def fixture_person(outcome, success, logit, members=(("0", 1),)):
    """success, logit: 2×9 arrays (scale × shift)."""
    arms = []
    for s in range(2):
        for t in range(len(ssg.SHIFTS)):
            ok = bool(success[s][t])
            cell = {"stage": "final" if ok else "below_floor"}
            arm = {"target": {"success": ok, "matched": ok, "key": [0, 1] if ok else None},
                   "fixed_mean": logit[s][t], "mapped_mean": logit[s][t], "nbhd_max": logit[s][t] + 1,
                   "nbhd": {"best": cell}}
            if ok:
                arm["winner"] = {"in_nbhd": True, "in_fixed": True, "is_nbhd_best": True}
            arms.append(arm)
    return {"ann_id": 0, "outcome": outcome, "eligible": True, "exclusions": {}, "arms": arms,
            "members": [[0, 1]], "baseline": {"score": 0.4}}


def scoring_fixture():
    z = [[0] * 9, [0] * 9]
    a = [[0] * 9, [1, 1, 1, 1, 0, 1, 1, 1, 1]]          # 1.20x recovers at all nonzero offsets, not at zero
    b = [[0] * 9, [0, 0, 0, 0, 1, 0, 0, 0, 0]]          # recovers only at zero shift: primary sees nothing
    flat = [[0.0] * 9, [0.5] * 9]
    records = [{"image_id": 1, "persons": [fixture_person("resize_only", a, flat)], "checks": {"identity_untouched": True}},
               {"image_id": 2, "persons": [fixture_person("resize_only", b, flat),
                                           fixture_person("resize_only", z, flat)], "checks": {"identity_untouched": True}}]
    res = ssg.score_native(records)["cohorts"]["resize_only"]["readout1"]["success"]
    assert abs(res["scale_effect_shifted_only"]["value"] - 1 / 3) < 1e-12, res["scale_effect_shifted_only"]
    assert abs(res["scale_effect"]["value"] - (8 / 9 + 1 / 9) / 3) < 1e-12
    # C4 scoring: recoveries in the small direction, reversals in the large direction, conditional subset.
    row = lambda side, mode, before, after: {"ann_id": 7, "outcome": "resize_only", "dx": 0, "dy": 0, "side": side,
                                            "mode": mode, "changed": before != after, "before": before,
                                            "after": after, "logit_mse": 0.1, "zero_mse": 1.0, "native_mse": 0.5,
                                            "native_zero_mse": 1.0, "candidate_locations": 3}
    recs = [{"image_id": 1, "checks": {}, "rows": [row("small", "b0_local", False, True),
                                                   row("small", "c5_full", False, True),
                                                   row("large", "b0_local", True, False),
                                                   row("large", "c5_full", True, True)]}]
    nat = [{"persons": [{"outcome": "resize_only", "eligible": True}]}]
    out = {(r["side"], r["mode"], r["subset"]): r for r in c4_score(recs, nat)["results"]}
    assert out["small", "b0_local", "all"]["recoveries"] == 1 and out["large", "b0_local", "all"]["reversals"] == 1
    assert out["large", "c5_full", "all"]["reversals"] == 0 and out["small", "b0_local", "large_recovered"]["n"] == 1
    assert abs(out["small", "b0_local", "all"]["r2_vs_c5"]["value"] - 0.9) < 1e-12
    assert abs(out["small", "b0_local", "all"]["r2_vs_native"]["value"] - 0.5) < 1e-12
    return "pass"


def stale_lock_checks(pos):
    """A lock with any changed pin, setting or ID list is refused; an intact one validates. Opens no image."""
    dev_ids = [i for i in fpn.registry()[1] if i in (504000, 82085, 342128)]
    good = {"kind": "fcos_scale_shift_eval_lock", **lock_payload("development", dev_ids, pos)}
    with no_images():
        validate(good, pos)
        refused = {}
        for name, edit in {
            "code": lambda d: d["pins"]["code_sha256"].update({"research/fcos_scale_shift_grid.py": "0" * 64}),
            "weights": lambda d: d["pins"].update(weights_sha256="0" * 64),
            "registration": lambda d: d["pins"]["registration"].update(sha256="0" * 64),
            "development_artifact": lambda d: d["pins"]["development"]["native"].update(score_sha256="0" * 64),
            "offsets": lambda d: d["settings"].update(offsets_input_px=[-4, 0, 4]),
            "threshold": lambda d: d["settings"].update(operating_threshold=0.45),
            "cohort": lambda d: d["cohort"]["rows"].pop(),
        }.items():
            bad = json.loads(json.dumps(good))
            edit(bad)
            try:
                validate(bad, pos)
                refused[name] = False
            except SystemExit:
                refused[name] = True
        assert all(refused.values()), refused
        for bad_ids, fixture in ((dev_ids, "evaluation"), ([fpn.registry()[0][0]], "development")):
            try:
                check_split(fixture, bad_ids, pos)
                raise AssertionError("split guard accepted bad IDs")
            except SystemExit:
                pass
    return {"refused": refused, "opened_images": len(OPENED)}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "lock", "evaluate", "c4"))
    ap.add_argument("--tag")
    ap.add_argument("--lock", help="lock file for evaluate and c4")
    ap.add_argument("--fixture", choices=FIXTURES, default="evaluation", help="lock only")
    ap.add_argument("--ids", type=int, nargs="+", help="development fixture only: subset of the 93-image split")
    ap.add_argument("--source", help="c4: native evaluation tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="evaluate/c4: validate the lock and stop before images")
    ap.add_argument("--root", default=str(OUT), help="output root (tests only)")
    args = ap.parse_args()
    root = Path(args.root)
    synthetic = ssg.synthetic_checks()
    _, _, pos, _ = pilot.coco_and_order()
    if args.stage == "test":
        print({"synthetic": synthetic, "scoring": scoring_fixture(), "stale_lock": stale_lock_checks(pos)})
        return
    if not args.tag:
        raise SystemExit("--tag is required")
    if args.stage == "lock":
        if args.fixture == "evaluation":
            if args.ids:
                raise SystemExit("The evaluation lock always uses all 300 registered IDs")
            ids = json.loads(mech.REGISTRATION.read_text())["image_ids"]
        else:
            if not args.ids:
                raise SystemExit("The development fixture needs explicit --ids")
            _, test = fpn.registry()
            ids = [i for i in test if i in set(args.ids)]
        with no_images():
            payload = {"kind": "fcos_scale_shift_eval_lock", "created": pilot.now(), **lock_payload(args.fixture, ids, pos)}
        path = lock_path(args.tag, root)
        pilot.write_new(path, payload)
        c = payload["cohort"]
        print(f"Wrote {path} ({payload['fixture']}: {len(ids)} images, cohort {c['counts']} on "
              f"{c['images_with_cohort']} images); no image opened", flush=True)
        return
    if not args.lock:
        raise SystemExit("--lock is required")
    lock_file = Path(args.lock)
    lock = read_lock(lock_file)
    if args.device != lock["settings"]["device"]:
        raise SystemExit(f"The lock fixes device {lock['settings']['device']}")
    with no_images():
        checked = validate(lock, pos)
    if args.dry_run:
        print(json.dumps({"stage": args.stage, "lock": str(lock_file), "fixture": lock["fixture"],
                          "images": len(lock["image_ids"]), "cohort": lock["cohort"]["counts"], **checked,
                          "images_opened": len(OPENED)}), flush=True)
        if OPENED:
            raise SystemExit("Dry run opened an image")
        return
    if args.stage == "evaluate":
        return run_native(args, root, lock, lock_file, pos)
    if not args.source:
        raise SystemExit("c4 requires --source (the native evaluation tag)")
    return run_c4(args, root, lock, lock_file)


if __name__ == "__main__":
    main()
