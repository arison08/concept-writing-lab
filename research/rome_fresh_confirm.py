"""Fresh-slice confirmation of the frozen ROME target: person / L0 / tall 1:3 usable-box misses, +1.5 oracle boost.

Target (frozen before any fresh image is read; rules from research/rome_feasibility.py):
  COCO category person, non-crowd, annotation area <= 32**2, bbox w and h > 0;
  selected anchor = argmax IoU(clipped decoded pre-NMS box, ground truth) over all anchors, class scores unused;
  selected anchor at feature level 0 with anchor type tall_1to3; best decoded IoU >= 0.50;
  final miss under normal postprocessing and one-to-one greedy matching at IoU >= 0.50.
Loss mechanism of the selected anchor's person candidate under unchanged postprocessing:
  score_ranking = below_score_threshold | dropped_by_per_class_topk | dropped_by_detection_cap
  nms           = nms_suppressed
  assignment    = survived, but greedy matching gave it to another object
  other         = anything else (unresolved)
Oracle boost (fixed, no grid): for one target at a time, add +1.5 to the raw person logit at its selected anchor.
Every other logit, every box coordinate, and the postprocessor stay unchanged. Then rerun softmax, top-k, NMS, the
global cap, and one-to-one matching. The run reports recovery and any object that was matched before the boost and
is unmatched after it (any class, any size), with the cause traced for its old detection. The intervention code is
rome_oracle_boost.evaluate_object with its grid set to [0, +1.5]. Delta 0 must reproduce model([image]) exactly.

Slices (COCO val2017, sorted IDs, random.Random(0).shuffle):
  confirmation      ids[3200:4000]  scored once by this script (--manifest)
  edit evaluation   ids[4000:5000]  reserved for evaluating a later fitted edit; recorded here by bounds and
                                    SHA-256 only, and never read by this script
  earlier use       ids[0:3200], including tuning [0:500] and the corrected-circuit slice [3000:3200]

Modes (run one at a time, in this order):
  --smoke                 Tuning images only (the three images holding the first three tuning targets). Rebuilds
                          the census for those images, compares every small-object record with
                          rome_feasibility_tune_v1.json, then applies +1.5 and compares with
                          rome_oracle_boost_tune_v1.json. Reads no fresh image.
  --write-manifest        Registers the confirmation slice. Checks it against every reserved slice and every image
                          ID found in saved JSON manifests and text logs, freezes the target, boost and confirmation
                          criteria, and records script and tuning-result SHA-256 hashes. Reads annotations only.
  --manifest FILE         Fresh run. Verifies the manifest and hashes, then scores the confirmation slice once.

Usage:
  .venv/bin/python research/rome_fresh_confirm.py --smoke --tag smoke
  .venv/bin/python research/rome_fresh_confirm.py --write-manifest --tag v1
  .venv/bin/python research/rome_fresh_confirm.py --manifest research/audit/rome_fresh_manifest_v1.json --tag v1
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from pycocotools.coco import COCO
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_feasibility as rf  # noqa: E402
import rome_oracle_boost as rob  # noqa: E402

REPO = rf.REPO
AUDIT = rf.AUDIT
COCO_ROOT = rf.COCO_ROOT
CONFIRM_SLICE = (3200, 4000)
EDIT_EVAL_SLICE = (4000, 5000)
RESERVED_SLICES = [(0, 500), (500, 1500), (1500, 2500), (2500, 2600), (2600, 2700), (2700, 2800),
                   (2800, 2850), (2850, 2900), (2900, 3000), (3000, 3200), EDIT_EVAL_SLICE]
BOOST = 1.5
TARGET = {"category_id": rob.TARGET_CLASS, "level": rob.TARGET_LEVEL, "anchor_type": rob.TARGET_TYPE}
# Confirmation criteria, frozen in the manifest before scoring.
CRITERIA = {
    "min_target_objects": 12,
    "min_target_images": 10,
    "max_top_image_share": 0.25,
    "min_recovered_fraction_at_boost": 2 / 3,
    "max_lost_matches_per_recovered": 0.10,
}
BOOT_REPS = 5000
BOOT_SEED = 20261201
TUNE_CENSUS = AUDIT / "rome_feasibility_tune_v1.json"
TUNE_ORACLE = AUDIT / "rome_oracle_boost_tune_v1.json"
SCRIPTS = [Path(__file__).resolve(), Path(rf.__file__).resolve(), Path(rob.__file__).resolve()]
SCAN_ROOTS = ["research", "detector", "comparison", "tracking", "harness", "notes"]
ID_KEY = re.compile(r"image|img|(^|_)ids?$|^(fit|check)$", re.I)
COUNT_KEY = re.compile(r"^(n|num)_", re.I)
TEXT_ID = re.compile(r"\b(?:image|img)(?:[ _]?id)?s?[\s:=#]*(\d{1,6})\b", re.I)
OWN_PREFIX = "rome_fresh_"


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def load_coco():
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))


def shuffled(coco):
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    return ids


# ------------------------------------------------------------------------------------------------ freshness
def _ints(v):
    if isinstance(v, bool):
        return
    if isinstance(v, int):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from _ints(x)


def _walk(obj, hits):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if ID_KEY.search(k) and not COUNT_KEY.search(k):
                hits.update(_ints(v))
            _walk(v, hits)
    elif isinstance(obj, list):
        for x in obj:
            _walk(x, hits)


def scan_saved(valid):
    used, per_file, unreadable, n = set(), {}, [], 0
    for root in SCAN_ROOTS:
        base = REPO / root
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file() or f.name.startswith(OWN_PREFIX) or "__pycache__" in f.parts:
                continue
            hits = set()
            try:
                if f.suffix == ".json":
                    n += 1
                    _walk(json.loads(f.read_text()), hits)
                elif f.suffix == ".jsonl":
                    n += 1
                    for line in f.read_text().splitlines():
                        if line.strip():
                            _walk(json.loads(line), hits)
                elif f.suffix in (".txt", ".md", ".csv", ".log"):
                    n += 1
                    hits.update(int(m) for m in TEXT_ID.findall(f.read_text(errors="replace")))
                else:
                    continue
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                unreadable.append(f"{f.relative_to(REPO)}: {e}")
                continue
            found = hits & valid
            if found:
                per_file[str(f.relative_to(REPO))] = len(found)
                used |= found
    return used, per_file, unreadable, n


def freshness(coco, fresh_ids):
    ids = shuffled(coco)
    pos = {iid: k for k, iid in enumerate(ids)}
    reserved = set().union(*(set(ids[a:b]) for a, b in RESERVED_SLICES))
    used, per_file, unreadable, n = scan_saved(set(ids))
    fresh = set(fresh_ids)
    missing = [i for i in fresh_ids if not (COCO_ROOT / "val2017" / coco.imgs[i]["file_name"]).exists()]
    outside = sorted(pos[i] for i in used - reserved - fresh)
    return {
        "reserved_slices": [list(s) for s in RESERVED_SLICES],
        "overlap_with_reserved_slices": sorted(fresh & reserved),
        "files_scanned": n,
        "files_with_image_ids": per_file,
        "ids_in_saved_files": len(used),
        "saved_ids_outside_reserved_slices_positions": outside,
        "overlap_with_saved_files": sorted(fresh & used),
        "unreadable_files": unreadable,
        "missing_image_files": missing,
        "id_rule": f"JSON keys matching {ID_KEY.pattern!r} (counts matching {COUNT_KEY.pattern!r} excluded); "
                   f"text files matching {TEXT_ID.pattern!r}; only valid val2017 IDs counted; "
                   f"files starting with {OWN_PREFIX!r} excluded",
    }


# ------------------------------------------------------------------------------------------------ model helpers
def load_model():
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert model.score_thresh == rob.SCORE_THRESH
    return weights, model, weights.transforms(), weights.meta["categories"]


def is_target(o):
    return (o["category_id"] == TARGET["category_id"] and o["anchor"]["level"] == TARGET["level"]
            and o["anchor"]["type_name"] == TARGET["anchor_type"] and o["usable"] and not o["final_hit"])


def census_images(model, preprocess, coco, image_ids, split, names):
    valid_ids = sorted(coco.cats)
    images, objects, cache = [], [], {}
    t0 = time.time()
    for n, iid in enumerate(image_ids, 1):
        rec, objs = rf.process_image(model, preprocess, coco, iid, split, cache, names, valid_ids)
        images.append(rec)
        objects.extend(objs)
        if n % 50 == 0 or n == len(image_ids):
            print(f"[census {n}/{len(image_ids)}] {time.time() - t0:.0f}s", flush=True)
    return images, objects


def census_checks(images, objects):
    def worst(k):
        v = [r["checks"][k] for r in images if k in r["checks"]]
        return max(v) if v else 0.0
    c = {
        "anchor_geometry_max_abs_px": worst("anchor_geometry_max_abs_px"),
        "readout_cls_max_abs": worst("readout_cls_max_abs"),
        "readout_reg_max_abs": worst("readout_reg_max_abs"),
        "postprocess_box_max_abs_px": worst("postprocess_box_max_abs_px"),
        "postprocess_score_max_abs": worst("postprocess_score_max_abs"),
        "final_score_vs_anchor_softmax_max_abs": worst("final_score_vs_anchor_softmax_max_abs"),
        "iou_320_vs_orig_frame_max_abs": worst("iou_320_vs_orig_frame_max_abs"),
        "postprocess_same_count_all": all(r["checks"]["postprocess_same_count"] for r in images),
        "postprocess_labels_equal_all": all(r["checks"].get("postprocess_labels_equal", False) for r in images),
        "decoded_clipped_in_frame_all": all(r["checks"]["decoded_clipped_in_frame"] for r in images),
        "one_to_one_all": all(r["checks"]["one_to_one"] for r in images),
        "objects_with_tied_best_anchor": sum(o["anchor"]["n_tied_best"] > 1 for o in objects),
    }
    ok = (c["anchor_geometry_max_abs_px"] <= rf.TOL_ANCHOR_PX and c["readout_cls_max_abs"] <= rf.TOL_READOUT
          and c["readout_reg_max_abs"] <= rf.TOL_READOUT and c["postprocess_box_max_abs_px"] <= rf.TOL_BOX_PX
          and c["postprocess_score_max_abs"] <= rf.TOL_SCORE
          and c["final_score_vs_anchor_softmax_max_abs"] <= rf.TOL_SCORE
          and c["iou_320_vs_orig_frame_max_abs"] <= rf.TOL_IOU_FRAME and c["postprocess_same_count_all"]
          and c["postprocess_labels_equal_all"] and c["decoded_clipped_in_frame_all"] and c["one_to_one_all"])
    return c, ok


def boost_targets(model, preprocess, coco, targets):
    rob.BOOSTS = [0.0, BOOST]  # evaluate_object reads this module-level grid at call time
    out, cache = [], {}
    for rec in targets:
        if rec["image_id"] not in cache:
            cache = {rec["image_id"]: rob.forward(model, preprocess, coco, rec["image_id"])}
        r = rob.evaluate_object(model, cache[rec["image_id"]], rec)
        assert [b["delta"] for b in r["boosts"]] == [0.0, BOOST]
        out.append(r)
    return out


def boost_checks(results):
    c = {k: all(r["checks"][k] for r in results) for k in
         ("baseline_matches_model_output", "anchor_still_argmax", "baseline_target_unmatched",
          "baseline_stage_matches_census", "boost_changes_one_logit_only", "delta0_identical_to_baseline")}
    c.update({k: max((r["checks"][k] for r in results), default=0.0) for k in
              ("decoded_iou_abs_diff", "person_logit_abs_diff", "p_correct_abs_diff")})
    ok = all(v for k, v in c.items() if not k.endswith("_diff")) and all(
        c[k] <= 1e-5 for k in ("decoded_iou_abs_diff", "person_logit_abs_diff", "p_correct_abs_diff"))
    return c, ok


# ------------------------------------------------------------------------------------------------ reporting
def detail(o):
    t = o["trace"]
    return t["stage"] + (f"/{t['detail']}" if t.get("detail") else "")


def boot_fraction(rows, seed):
    by = {}
    for r in rows:
        by.setdefault(r["image_id"], []).append(r["recovered"])
    imgs = sorted(by)
    if not imgs:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(BOOT_REPS):
        pick = rng.integers(0, len(imgs), len(imgs))
        rec = [x for k in pick for x in by[imgs[k]]]
        vals.append(np.mean(rec))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(objects, targets, results, n_images):
    groups = Counter(o["group"] for o in objects)
    rows = []
    for t, r in zip(targets, results):
        b = r["boosts"][1]
        rows.append({"image_id": t["image_id"], "ann_id": t["ann_id"], "mechanism": r["mechanism"],
                     "trace": detail(t), "census_group": t["group"], "tier": t["tier"],
                     "recovered": b["recovered"], "same_anchor": b["match"]["same_anchor"] if b["match"] else None,
                     "p_before": t["logits"]["p_correct"], "p_after": b["p_person_at_anchor"],
                     "cap_last_score_after": b["cap_last_score"], "target_after": b["target_candidate"],
                     "lost": b["lost_objects"], "gained_other": b["gained_other_objects"],
                     "decoded_iou": t["anchor"]["decoded_iou"], "area": t["area"]})
    by_mech = {}
    for mech in ("score_ranking", "nms", "assignment", "other", "all"):
        m = [x for x in rows if mech == "all" or x["mechanism"] == mech]
        if not m:
            continue
        rec = [x for x in m if x["recovered"]]
        by_mech[mech] = {
            "objects": len(m), "images": len({x["image_id"] for x in m}),
            "recovered": len(rec), "recovered_images": len({x["image_id"] for x in rec}),
            "recovered_fraction": len(rec) / len(m),
            "recovered_fraction_image_bootstrap_95": boot_fraction(m, BOOT_SEED),
            "recovered_by_other_anchor": sum(x["same_anchor"] is False for x in rec),
            "objects_with_lost_match": sum(bool(x["lost"]) for x in m),
            "lost_matches": sum(len(x["lost"]) for x in m),
            "lost_person_matches": sum(y["category_id"] == 1 for x in m for y in x["lost"]),
            "gained_other_matches": sum(len(x["gained_other"]) for x in m),
            "traces": dict(Counter(x["trace"] for x in m)),
            "not_recovered_target_stage_after": dict(Counter(
                x["target_after"]["stage"] + (f"/{x['target_after']['detail']}" if x["target_after"].get("detail")
                                              else "") for x in m if not x["recovered"])),
        }
    img_counts = Counter(x["image_id"] for x in rows)
    a = by_mech.get("all", {"objects": 0, "images": 0, "recovered": 0, "lost_matches": 0})
    top_share = max(img_counts.values()) / len(rows) if rows else None
    crit = {
        "min_target_objects": a["objects"] >= CRITERIA["min_target_objects"],
        "min_target_images": a["images"] >= CRITERIA["min_target_images"],
        "max_top_image_share": top_share is not None and top_share <= CRITERIA["max_top_image_share"],
        "min_recovered_fraction_at_boost": bool(rows) and a["recovered"] / a["objects"]
        >= CRITERIA["min_recovered_fraction_at_boost"],
        "max_lost_matches_per_recovered": a["recovered"] > 0 and a["lost_matches"] / a["recovered"]
        <= CRITERIA["max_lost_matches_per_recovered"],
    }
    lost_causes = Counter(y["old_det_now"]["stage"] + (f"/{y['old_det_now']['detail']}"
                                                         if y["old_det_now"].get("detail") else "")
                          for x in rows for y in x["lost"])
    person_cell = [o for o in objects if o["category_id"] == TARGET["category_id"]
                   and o["anchor"]["level"] == TARGET["level"] and o["anchor"]["type_name"] == TARGET["anchor_type"]]
    return {
        "n_images_scored": n_images,
        "small_objects": len(objects),
        "census_groups_all_small": dict(sorted(groups.items())),
        "person_L0_tall_1to3_groups": dict(sorted(Counter(o["group"] for o in person_cell).items())),
        "targets_by_census_group": dict(Counter(x["census_group"] for x in rows)),
        "by_mechanism": by_mech,
        "max_targets_one_image": max(img_counts.values()) if rows else 0,
        "top_image_share": top_share,
        "lost_match_causes": dict(lost_causes),
        "criteria": CRITERIA, "criteria_met": crit,
        "verdict": "confirmed" if rows and all(crit.values()) else "not_confirmed",
        "rows": rows,
    }


def tuning_reference():
    cen = json.loads(TUNE_CENSUS.read_text())
    orc = json.loads(TUNE_ORACLE.read_text())
    tgts = [o for o in cen["objects"] if is_target(o)]
    rec15 = [o for o in orc["objects"] if any(b["delta"] == BOOST and b["recovered"] for b in o["boosts"])]
    return {"images": 500, "targets": len(tgts), "target_images": len({o["image_id"] for o in tgts}),
            "mechanisms": dict(Counter(rob.mechanism_of(o["trace"]["stage"], o["trace"].get("detail")) for o in tgts)),
            "recovered_at_boost": len(rec15), "oracle_objects": len(orc["objects"])}


def write_md(path, title, meta, summ, checks, ok, tune_ref):
    L = [f"# {title}", ""]
    for line in meta:
        L.append(line)
    L += ["", f"## Checks: {'PASSED' if ok else 'FAILED'}", ""]
    for k, v in checks.items():
        L.append(f"- {k}: {v}")
    L += ["", f"## Verdict: {summ['verdict']}", ""]
    for k, v in summ["criteria_met"].items():
        L.append(f"- {k} ({summ['criteria'][k]:.3g}): {'met' if v else 'NOT met'}")
    L.append(f"- top image share {rf.fmt(summ['top_image_share'])}, max targets in one image "
             f"{summ['max_targets_one_image']}")
    L += ["", "## Targets and recovery at +1.5 by loss mechanism", "",
          "| mechanism | objects | images | recovered | recovered images | fraction | 95% image bootstrap | "
          "rescued by other anchor | objects with a lost match | lost matches (person) | gained other |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"]
    for mech, b in summ["by_mechanism"].items():
        ci = b["recovered_fraction_image_bootstrap_95"]
        L.append(f"| {mech} | {b['objects']} | {b['images']} | {b['recovered']} | {b['recovered_images']} | "
                 f"{b['recovered_fraction']:.3f} | {'–' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | "
                 f"{b['recovered_by_other_anchor']} | {b['objects_with_lost_match']} | {b['lost_matches']} "
                 f"({b['lost_person_matches']}) | {b['gained_other_matches']} |")
    L.append("")
    for mech, b in summ["by_mechanism"].items():
        L.append(f"- {mech}: traces {b['traces']}; unrecovered after boost {b['not_recovered_target_stage_after']}")
    L.append(f"- lost-match causes: {summ['lost_match_causes'] or 'none'}")
    L += ["", "## Context", "",
          f"- Small objects scored: {summ['small_objects']} in {summ['n_images_scored']} images. Census groups: "
          f"{summ['census_groups_all_small']}",
          f"- person / L0 / tall 1:3 by census group: {summ['person_L0_tall_1to3_groups']}",
          f"- Targets by census group: {summ['targets_by_census_group']}"]
    if tune_ref:
        L.append(f"- Tuning reference (post hoc cell): {tune_ref['targets']} targets in {tune_ref['target_images']} "
                 f"of 500 images, mechanisms {tune_ref['mechanisms']}, {tune_ref['recovered_at_boost']}/"
                 f"{tune_ref['oracle_objects']} recovered at +{BOOST}")
    L += ["", "## Per target", "",
          "| image | ann | area | trace | IoU | p before | p after | recovered | same anchor | lost |",
          "|---:|---:|---:|---|---:|---:|---:|---|---|---|"]
    for x in summ["rows"]:
        lost = "; ".join(f"ann {y['ann_id']} cat {y['category_id']} ({y['old_det_now']['stage']})" for y in x["lost"])
        L.append(f"| {x['image_id']} | {x['ann_id']} | {x['area']:.0f} | {x['trace']} | {x['decoded_iou']:.3f} | "
                 f"{x['p_before']:.3g} | {x['p_after']:.3g} | {x['recovered']} | {rf.fmt(x['same_anchor'])} | "
                 f"{lost or '–'} |")
    path.write_text("\n".join(L) + "\n")


def outputs(tag):
    jf, mf = AUDIT / f"{OWN_PREFIX}{tag}.json", AUDIT / f"{OWN_PREFIX}{tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit(f"Output tag '{tag}' already exists. Choose a fresh --tag.")
    return jf, mf


# ------------------------------------------------------------------------------------------------ modes
def mode_smoke(args):
    jf, mf = outputs(args.tag)
    coco = load_coco()
    tune, tchk = rf.tuning_ids(coco)
    cen = json.loads(TUNE_CENSUS.read_text())
    orc = json.loads(TUNE_ORACLE.read_text())
    img_ids = []
    for o in orc["objects"]:
        if o["image_id"] not in img_ids:
            img_ids.append(o["image_id"])
    img_ids = img_ids[:3]
    assert set(img_ids) <= set(tune)
    split = {o["image_id"]: o["split"] for o in cen["objects"]}
    weights, model, preprocess, names = load_model()
    with torch.inference_mode():
        images, objects = [], []
        for iid in img_ids:
            im, ob = census_images(model, preprocess, coco, [iid], split[iid], names)
            images += im
            objects += ob
        cchk, cok = census_checks(images, objects)
        saved = {o["ann_id"]: o for o in cen["objects"] if o["image_id"] in img_ids}
        rep = {"objects_rebuilt": len(objects), "objects_saved": len(saved), "group_mismatch": 0,
               "anchor_mismatch": 0, "tier_mismatch": 0, "trace_mismatch": 0, "p_correct_max_abs": 0.0,
               "decoded_iou_max_abs": 0.0}
        for o in objects:
            s = saved[o["ann_id"]]
            rep["group_mismatch"] += o["group"] != s["group"]
            rep["anchor_mismatch"] += o["anchor"]["index"] != s["anchor"]["index"]
            rep["tier_mismatch"] += o["tier"] != s["tier"]
            rep["trace_mismatch"] += detail(o) != detail(s)
            rep["p_correct_max_abs"] = max(rep["p_correct_max_abs"], abs(o["logits"]["p_correct"]
                                                                         - s["logits"]["p_correct"]))
            rep["decoded_iou_max_abs"] = max(rep["decoded_iou_max_abs"], abs(o["anchor"]["decoded_iou"]
                                                                             - s["anchor"]["decoded_iou"]))
        targets = sorted([o for o in objects if is_target(o)], key=lambda o: (o["image_id"], o["ann_id"]))
        results = boost_targets(model, preprocess, coco, targets)
    bchk, bok = boost_checks(results)
    saved_orc = {o["ann_id"]: o for o in orc["objects"]}
    orc_rep = {"targets_rebuilt": len(targets),
               "targets_saved": sum(o["image_id"] in img_ids for o in orc["objects"]),
               "recovered_mismatch": 0, "lost_count_mismatch": 0, "p_after_max_abs": 0.0}
    for r in results:
        s = next(b for b in saved_orc[r["ann_id"]]["boosts"] if b["delta"] == BOOST)
        b = r["boosts"][1]
        orc_rep["recovered_mismatch"] += b["recovered"] != s["recovered"]
        orc_rep["lost_count_mismatch"] += b["n_lost"] != s["n_lost"]
        orc_rep["p_after_max_abs"] = max(orc_rep["p_after_max_abs"],
                                         abs(b["p_person_at_anchor"] - s["p_person_at_anchor"]))
    repro_ok = (rep["objects_rebuilt"] == rep["objects_saved"] and not any(
        rep[k] for k in ("group_mismatch", "anchor_mismatch", "tier_mismatch", "trace_mismatch"))
        and rep["p_correct_max_abs"] <= 1e-6 and rep["decoded_iou_max_abs"] <= 1e-6
        and orc_rep["targets_rebuilt"] == orc_rep["targets_saved"] and not orc_rep["recovered_mismatch"]
        and not orc_rep["lost_count_mismatch"] and orc_rep["p_after_max_abs"] <= 1e-6)
    ok = cok and bok and repro_ok
    checks = {"census": cchk, "boost": bchk, "census_vs_saved_tuning": rep, "boost_vs_saved_tuning_oracle": orc_rep}
    summ = summarize(objects, targets, results, len(img_ids))
    jf.write_text(json.dumps({"mode": "smoke_tuning_images_only", "image_ids": img_ids, "checks_passed": ok,
                              "checks": checks, "summary": summ, "objects": objects, "boost_results": results},
                             indent=1) + "\n")
    write_md(mf, f"ROME fresh-confirmation smoke on tuning images ({args.tag})",
             [f"Tuning images {img_ids}. No fresh image read. Boost +{BOOST}."], summ,
             {**cchk, **bchk, **{f"census_vs_saved.{k}": v for k, v in rep.items()},
              **{f"oracle_vs_saved.{k}": v for k, v in orc_rep.items()}}, ok, None)
    print(json.dumps(checks, indent=1))
    print(f"wrote {rel(jf)} and {rel(mf)}; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def mode_manifest(args):
    mpath = AUDIT / f"{OWN_PREFIX}manifest_{args.tag}.json"
    if mpath.exists():
        raise SystemExit(f"{mpath} already exists. Choose a fresh --tag.")
    coco = load_coco()
    ids = shuffled(coco)
    fresh = ids[CONFIRM_SLICE[0]:CONFIRM_SLICE[1]]
    tune, tchk = rf.tuning_ids(coco)
    assert not set(fresh) & set(tune)
    rep = freshness(coco, fresh)
    problems = [k for k in ("overlap_with_reserved_slices", "overlap_with_saved_files", "missing_image_files",
                            "unreadable_files") if rep[k]]
    if problems:
        raise SystemExit("confirmation slice rejected: " + json.dumps({k: rep[k] for k in problems})[:3000])
    evals = ids[EDIT_EVAL_SLICE[0]:EDIT_EVAL_SLICE[1]]
    manifest = {
        "purpose": "Fresh confirmation of the frozen ROME target (person / L0 / tall 1:3 usable-box misses) and "
                   "its fixed +1.5 oracle boost. Written before any confirmation image is read.",
        "split": {"dataset": "COCO val2017", "order": "sorted image IDs, random.Random(0).shuffle",
                  "slice": list(CONFIRM_SLICE), "image_ids": fresh, "n_images": len(fresh),
                  "sha256": ids_sha(fresh), "use": "score every image once; no fitting, no further split"},
        "reserved_for_fitted_edit_evaluation": {
            "slice": list(EDIT_EVAL_SLICE), "n_images": len(evals), "sha256": ids_sha(evals),
            "note": "not read by this script; IDs deliberately not listed so later freshness scans stay clean"},
        "freshness_check": rep,
        "target": {**TARGET, "definition": "COCO person, iscrowd 0, area <= 1024, bbox w,h > 0; selected anchor = "
                   "argmax IoU(clipped decoded box, GT) over all anchors, class scores unused; level 0, tall_1to3; "
                   "decoded IoU >= 0.50; final miss under normal postprocessing with one-to-one greedy COCO-order "
                   "matching at IoU >= 0.50 against all non-crowd GT"},
        "mechanisms": {"score_ranking": ["below_score_threshold", "dropped_by_per_class_topk",
                                         "dropped_by_detection_cap"],
                       "nms": ["nms_suppressed"], "assignment": ["in_final_output/assigned_to_other_object"],
                       "other": "anything else"},
        "intervention": {"boost": BOOST, "what": "raw person logit at the selected anchor, one target at a time; "
                         "all other logits and all box coordinates fixed; normal softmax, top-k, NMS, cap and "
                         "one-to-one matching rerun"},
        "endpoints": {"primary": "recovered fraction at +1.5 over all targets",
                      "reported": "target objects and unique images by mechanism; recovery and recovered images "
                                  "by mechanism; every lost match with its traced cause; matches gained elsewhere",
                      "interval": f"95% percentile image bootstrap, {BOOT_REPS} resamples, numpy seed {BOOT_SEED}",
                      "confirmation_criteria": CRITERIA,
                      "decision": "confirmed only if every criterion is met"},
        "model": {"weights": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1", "torch": torch.__version__,
                  "torchvision": torchvision.__version__},
        "tuning_results": {str(p.relative_to(REPO)): sha256(p) for p in (TUNE_CENSUS, TUNE_ORACLE,
                                                                          rf.SPLIT_FILE)},
        "tuning_reference": tuning_reference(),
        "scripts": {str(p.relative_to(REPO)): sha256(p) for p in SCRIPTS},
    }
    with mpath.open("x") as f:
        json.dump(manifest, f, indent=1)
    print(f"confirmation slice ids[{CONFIRM_SLICE[0]}:{CONFIRM_SLICE[1]}]: {len(fresh)} images; "
          f"{rep['ids_in_saved_files']} saved IDs in {len(rep['files_with_image_ids'])} files; overlap 0; "
          f"missing 0; edit-evaluation reserve ids[{EDIT_EVAL_SLICE[0]}:{EDIT_EVAL_SLICE[1]}] recorded by hash")
    if rep["saved_ids_outside_reserved_slices_positions"]:
        print(f"note: saved IDs outside reserved slices at positions "
              f"{rep['saved_ids_outside_reserved_slices_positions'][:20]}")
    print(f"saved: {rel(mpath)}")


def mode_run(args):
    jf, mf = outputs(args.tag)
    mpath = Path(args.manifest).resolve()
    man = json.loads(mpath.read_text())
    for p, h in man["scripts"].items():
        if sha256(REPO / p) != h:
            raise SystemExit(f"{p} changed since the manifest was written; write a new manifest tag.")
    for p, h in man["tuning_results"].items():
        if sha256(REPO / p) != h:
            raise SystemExit(f"{p} changed since the manifest was written.")
    coco = load_coco()
    ids = shuffled(coco)
    fresh = ids[CONFIRM_SLICE[0]:CONFIRM_SLICE[1]]
    if fresh != man["split"]["image_ids"] or ids_sha(fresh) != man["split"]["sha256"]:
        raise SystemExit("confirmation IDs disagree with the manifest.")
    evals = ids[EDIT_EVAL_SLICE[0]:EDIT_EVAL_SLICE[1]]
    assert ids_sha(evals) == man["reserved_for_fitted_edit_evaluation"]["sha256"] and not set(evals) & set(fresh)
    assert man["intervention"]["boost"] == BOOST and man["endpoints"]["confirmation_criteria"] == CRITERIA
    weights, model, preprocess, names = load_model()
    with torch.inference_mode():
        images, objects = census_images(model, preprocess, coco, fresh, "confirm", names)
        cchk, cok = census_checks(images, objects)
        targets = sorted([o for o in objects if is_target(o)], key=lambda o: (o["image_id"], o["ann_id"]))
        print(f"{len(targets)} targets in {len({o['image_id'] for o in targets})} images; applying +{BOOST}",
              flush=True)
        results = boost_targets(model, preprocess, coco, targets)
    bchk, bok = boost_checks(results) if results else ({}, True)
    ok = cok and bok
    summ = summarize(objects, targets, results, len(fresh))
    tref = man["tuning_reference"]
    jf.write_text(json.dumps({"manifest": str(rel(mpath)), "manifest_sha256": sha256(mpath),
                              "checks_passed": ok, "checks": {"census": cchk, "boost": bchk}, "summary": summ,
                              "images": images, "objects": objects, "boost_results": results}, indent=1) + "\n")
    write_md(mf, f"ROME target confirmation on fresh ids[{CONFIRM_SLICE[0]}:{CONFIRM_SLICE[1]}] ({args.tag})",
             [f"Manifest `{rel(mpath)}` (written before scoring). Target person / L0 / tall 1:3, "
              f"usable-box small misses. Oracle +{BOOST} at the selected anchor, one target at a time. "
              f"Edit-evaluation slice ids[{EDIT_EVAL_SLICE[0]}:{EDIT_EVAL_SLICE[1]}] untouched."],
             summ, {**cchk, **bchk}, ok, tref)
    print(json.dumps({k: v for k, v in summ.items() if k not in ("rows",)}, indent=1, default=str)[:6000])
    print(f"wrote {rel(jf)} and {rel(mf)}; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--write-manifest", action="store_true")
    g.add_argument("--manifest")
    p.add_argument("--tag", required=True)
    args = p.parse_args()
    if args.smoke:
        mode_smoke(args)
    elif args.write_manifest:
        mode_manifest(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
