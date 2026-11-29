"""Oracle logit-boost feasibility for the person / L0 / tall-1:3 usable-box misses (tuning images only).

This is an ORACLE test. Ground truth chose each object's anchor (rome_feasibility.py: highest decoded-box IoU), and
each object is boosted alone. It asks whether a large enough raw person-logit increase at that one anchor turns the
miss into a matched detection through the unchanged postprocessor, and what it displaces. It does not test a weight
edit. A real edit moves every anchor whose feature resembles the key, so collateral effects here are a lower bound.

Targets. From the saved census (default research/audit/rome_feasibility_tune_v1.json): category person (id 1),
selected anchor at level 0, type tall_1to3, usable decoded box (IoU >= 0.5), final miss. That is census groups 2 and 4.
This cell was chosen post hoc after both fit and check were seen, so fit and check are reported separately but neither
is independent confirmation. Image IDs must lie in the saved tuning split (rome_feasibility_split.json, ids[0:500]).
The script asserts that no image comes from the held-out [500:1500], reserve [1500:2500], pilot slices [2500:3000], or
the corrected-circuit slice [3000:3200]. No image outside the census targets is loaded.

Intervention. For one object at a time, and each boost delta in BOOSTS:
  logits' = logits;  logits'[selected anchor, person] += delta      (one raw logit; every other entry unchanged)
Regression outputs, anchors, and decoded/clipped boxes are computed once and reused, so box coordinates stay fixed.
Then the normal postprocess is rerun: softmax over 91 columns, score > 0.001, per-class top-k 300, per-class NMS 0.55,
a global cap of 300, rescaling to the original frame, and one-to-one greedy COCO-order matching at IoU >= 0.5 against
all non-crowd ground truth of every class and size. The traced postprocessor and matcher are the ones verified in
rome_feasibility.py. Softmax couples the columns, so the boost also lowers the other classes' scores at that anchor.
This side effect is part of the test.

Per object and boost: recovered (target matched), which detection matched it (same anchor or not), the stage reached by
the boosted candidate, person probability at the anchor, objects that were matched at delta=0 and are now unmatched
(any class, with the cause traced for their old detection), newly matched objects, and the final-detection set change.
Minimum recovering boost = smallest grid delta > 0 that recovers the object. Clean minimum = smallest delta that
recovers it with no lost object. A recovery at one delta that fails at a larger delta is flagged non-monotonic.

Baseline mechanism (from the delta=0 trace, checked against the saved census trace):
  score_ranking: below_score_threshold, dropped_by_per_class_topk, dropped_by_detection_cap
  nms:           nms_suppressed (any suppressor)
  assignment:    survived but greedy matching gave it to another object
  other:         anything else (reported as unresolved)

Checks (failure exits 1): delta=0 reproduces model([image]) exactly, the saved census record (anchor index still the
geometric argmax, decoded IoU, person logit, p_correct, final miss, trace stage), and each boosted logit tensor differs
from the original in exactly one entry. Every matching is asserted one-to-one.

Usage:
  .venv/bin/python research/rome_oracle_boost.py --smoke --tag smoke
  .venv/bin/python research/rome_oracle_boost.py --tag tune_v1
"""
import argparse
import contextlib
import io
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.ops import box_iou, boxes as box_ops

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_feasibility as rf  # noqa: E402

REPO = rf.REPO
AUDIT = rf.AUDIT
COCO_ROOT = rf.COCO_ROOT
DEFAULT_SOURCE = AUDIT / "rome_feasibility_tune_v1.json"
TARGET_CLASS = 1
TARGET_LEVEL = 0
TARGET_TYPE = "tall_1to3"
BOOSTS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]
SCORE_THRESH = 0.001  # asserted equal to model.score_thresh in main
PROTECTED = {"heldout_500_1500": (500, 1500), "reserve_1500_2500": (1500, 2500), "pilots_2500_3000": (2500, 3000),
             "corrected_circuit_3000_3200": (3000, 3200)}
MECHANISM = {"below_score_threshold": "score_ranking", "dropped_by_per_class_topk": "score_ranking",
             "dropped_by_detection_cap": "score_ranking", "nms_suppressed": "nms",
             "unresolved_nms_no_suppressor_found": "other"}


def mechanism_of(stage, detail):
    if stage == "in_final_output":
        return "assignment" if detail == "assigned_to_other_object" else "other"
    return MECHANISM.get(stage, "other")


def candidate_stage(pp, anchor, label, cap, gt_of_det, target_g):
    """Fate of one (anchor, label) candidate in a traced postprocess."""
    hits = ((pp["anchor"] == anchor) & (pp["labels"] == label)).nonzero().flatten()
    if float(pp["scores_all"][anchor, label]) <= SCORE_THRESH:
        return {"stage": "below_score_threshold"}
    if not len(hits):
        return {"stage": "dropped_by_per_class_topk"}
    j = int(hits[0])
    where = (pp["keep_all"] == j).nonzero().flatten()
    if not len(where):
        return {"stage": "nms_suppressed", "score": float(pp["scores"][j])}
    r = int(where[0])
    if r >= cap:
        return {"stage": "dropped_by_detection_cap", "nms_rank": r, "score": float(pp["scores"][j])}
    og = gt_of_det.get(r)
    detail = ("matched_target" if og == target_g and target_g is not None else
              "matched_other_object" if og is not None else "unmatched")
    return {"stage": "in_final_output", "detail": detail, "nms_rank": r, "score": float(pp["scores"][j])}


def load_targets(source, tune_ids, ids_all):
    data = json.loads(Path(source).read_text())
    if not data.get("checks_passed"):
        raise SystemExit(f"{source} did not pass its own checks.")
    objs = [o for o in data["objects"] if o["category_id"] == TARGET_CLASS and o["anchor"]["level"] == TARGET_LEVEL
            and o["anchor"]["type_name"] == TARGET_TYPE and o["usable"] and not o["final_hit"]]
    tune = set(tune_ids)
    for name, (a, b) in PROTECTED.items():
        bad = {o["image_id"] for o in objs} & set(ids_all[a:b])
        assert not bad, f"target images fall in protected slice {name}: {sorted(bad)}"
    assert all(o["image_id"] in tune for o in objs), "a target image is outside the tuning split"
    objs.sort(key=lambda o: (o["split"] != "fit", o["image_id"], o["ann_id"]))
    return data, objs


def forward(model, preprocess, coco, image_id):
    info = coco.imgs[image_id]
    img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
    x = preprocess(img)
    images, _ = model.transform([x])
    feats = list(model.backbone(images.tensors).values())
    head = model.head(feats)
    anchors = model.anchor_generator(images, feats)[0]
    ih, iw = images.image_sizes[0]
    decoded = model.box_coder.decode_single(head["bbox_regression"][0], anchors)
    anns = [a for a in coco.imgToAnns[image_id] if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    gt = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                       for a in anns], dtype=torch.float32).reshape(-1, 4)
    return {
        "x": x, "images": images, "orig": tuple(x.shape[-2:]), "logits": head["cls_logits"][0],
        "dec_c": box_ops.clip_boxes_to_image(decoded, (ih, iw)), "scale": torch.tensor([iw / x.shape[-1],
                                                                                         ih / x.shape[-2]] * 2),
        "anns": anns, "gt": gt, "gt_lab": torch.tensor([a["category_id"] for a in anns], dtype=torch.int64),
        "ref": model([x])[0],
    }


def run_pp(model, fw, logits):
    pp = rf.traced_postprocess(model, logits, fw["dec_c"])
    final = model.transform.postprocess(
        [{"boxes": pp["boxes"][pp["keep"]].clone(), "scores": pp["scores"][pp["keep"]],
          "labels": pp["labels"][pp["keep"]]}], fw["images"].image_sizes, [fw["orig"]])[0]
    gt_of_det, det_of_gt = rf.greedy_match(final["boxes"], final["scores"], final["labels"], fw["gt"], fw["gt_lab"])
    return pp, final, gt_of_det, det_of_gt


def evaluate_object(model, fw, rec):
    i = rec["anchor"]["index"]
    g = next(k for k, a in enumerate(fw["anns"]) if a["id"] == rec["ann_id"])
    cap = model.detections_per_img
    checks = {}

    # --- census reproduction at delta = 0
    gt320 = fw["gt"][g:g + 1] * fw["scale"]
    ious = box_iou(gt320, fw["dec_c"])[0]
    checks["anchor_still_argmax"] = int(ious.argmax()) == i
    checks["decoded_iou_abs_diff"] = abs(float(ious[i]) - rec["anchor"]["decoded_iou"])
    checks["person_logit_abs_diff"] = abs(float(fw["logits"][i, TARGET_CLASS]) - rec["logits"]["correct"])

    base_pp, base_final, base_g2d, base_d2g = run_pp(model, fw, fw["logits"])
    ref = fw["ref"]
    checks["baseline_matches_model_output"] = (
        len(ref["boxes"]) == len(base_final["boxes"]) and torch.equal(ref["labels"], base_final["labels"])
        and (len(ref["boxes"]) == 0 or (float((ref["boxes"] - base_final["boxes"]).abs().max()) == 0.0
                                        and float((ref["scores"] - base_final["scores"]).abs().max()) == 0.0)))
    checks["p_correct_abs_diff"] = abs(float(base_pp["scores_all"][i, TARGET_CLASS]) - rec["logits"]["p_correct"])
    checks["baseline_target_unmatched"] = g not in base_d2g
    base_stage = candidate_stage(base_pp, i, TARGET_CLASS, cap, base_g2d, g)
    checks["baseline_stage_matches_census"] = base_stage["stage"] == rec["trace"]["stage"]
    mech = mechanism_of(rec["trace"]["stage"], rec["trace"].get("detail"))

    base_matched = {fw["anns"][k]["id"]: d for k, d in base_d2g.items()}
    base_src = base_pp["anchor"][base_pp["keep"]]
    base_pairs = {(int(a), int(l)) for a, l in zip(base_src, base_final["labels"])}
    ann_by_id = {a["id"]: a for a in fw["anns"]}

    rows = []
    one_entry = True
    for delta in BOOSTS:
        lg = fw["logits"].clone()
        lg[i, TARGET_CLASS] += delta
        nz = int((lg != fw["logits"]).sum())
        one_entry &= nz == (1 if delta else 0)
        pp, final, g2d, d2g = run_pp(model, fw, lg)
        matched = {fw["anns"][k]["id"]: d for k, d in d2g.items()}
        src = pp["anchor"][pp["keep"]]
        pairs = {(int(a), int(l)) for a, l in zip(src, final["labels"])}
        recovered = g in d2g
        lost = []
        for aid in sorted(set(base_matched) - set(matched)):
            d = base_matched[aid]
            pa, pl = int(base_src[d]), int(base_final["labels"][d])
            gi = next(k for k, a in enumerate(fw["anns"]) if a["id"] == aid)
            st = candidate_stage(pp, pa, pl, cap, g2d, gi)
            a = ann_by_id[aid]
            lost.append({"ann_id": aid, "category_id": a["category_id"], "area": a["area"],
                         "small": a["area"] <= rf.SMALL_AREA_MAX, "old_det_anchor": pa,
                         "old_det_from_boosted_anchor": pa == i, "old_det_now": st})
        gained = sorted(set(matched) - set(base_matched) - {rec["ann_id"]})
        tgt = candidate_stage(pp, i, TARGET_CLASS, cap, g2d, g)
        match = None
        if recovered:
            d = d2g[g]
            match = {"anchor": int(src[d]), "same_anchor": int(src[d]) == i, "score": float(final["scores"][d]),
                     "label": int(final["labels"][d])}
        rows.append({
            "delta": delta, "recovered": recovered, "match": match, "target_candidate": tgt,
            "p_person_at_anchor": float(pp["scores_all"][i, TARGET_CLASS]),
            "cap_last_score": float(pp["scores"][pp["keep"][-1]]) if len(pp["keep"]) else None,
            "person_topk_last_score": float(pp["scores"][pp["labels"] == TARGET_CLASS].min())
            if bool((pp["labels"] == TARGET_CLASS).any()) else None,
            "lost_objects": lost, "n_lost": len(lost), "n_lost_person": sum(x["category_id"] == 1 for x in lost),
            "gained_other_objects": gained,
            "final_dets_dropped": len(base_pairs - pairs), "final_dets_added": len(pairs - base_pairs),
        })
    checks["boost_changes_one_logit_only"] = one_entry
    checks["delta0_identical_to_baseline"] = (not rows[0]["recovered"] and rows[0]["n_lost"] == 0
                                              and rows[0]["final_dets_dropped"] == 0)

    rec_d = [r["delta"] for r in rows if r["recovered"] and r["delta"] > 0]
    clean_d = [r["delta"] for r in rows if r["recovered"] and r["delta"] > 0 and r["n_lost"] == 0]
    first = rec_d[0] if rec_d else None
    non_mono = bool(first is not None and any(not r["recovered"] for r in rows if r["delta"] > first))
    at_min = next((r for r in rows if r["delta"] == first), None)
    return {
        "image_id": rec["image_id"], "split": rec["split"], "ann_id": rec["ann_id"], "area": rec["area"],
        "census_group": rec["group"], "census_tier": rec["tier"], "census_trace": rec["trace"],
        "mechanism": mech, "anchor": rec["anchor"], "baseline_logits": rec["logits"],
        "background_minus_person_logit": rec["logits"]["background"] - rec["logits"]["correct"],
        "min_recovering_boost": first, "min_clean_boost": clean_d[0] if clean_d else None,
        "non_monotonic": non_mono,
        "lost_at_min_boost": at_min["n_lost"] if at_min else None,
        "p_person_at_min_boost": at_min["p_person_at_anchor"] if at_min else None,
        "recovered_by_same_anchor_at_min": at_min["match"]["same_anchor"] if at_min else None,
        "checks": checks, "boosts": rows,
    }


def summarize(results):
    out = {}
    for sp in ("fit", "check", "all"):
        rs = [r for r in results if sp == "all" or r["split"] == sp]
        block = {}
        for mech in ("score_ranking", "nms", "assignment", "other", "all"):
            m = [r for r in rs if mech == "all" or r["mechanism"] == mech]
            if not m:
                continue
            mins = [r["min_recovering_boost"] for r in m if r["min_recovering_boost"] is not None]
            block[mech] = {
                "objects": len(m), "images": len({r["image_id"] for r in m}),
                "recovered_at_any_boost": len(mins),
                "median_min_boost": float(np.median(mins)) if mins else None,
                "min_boosts": sorted(mins),
                "recovered_clean_at_some_boost": sum(r["min_clean_boost"] is not None for r in m),
                "collateral_loss_at_min_boost": sum((r["lost_at_min_boost"] or 0) > 0 for r in m),
                "non_monotonic": sum(r["non_monotonic"] for r in m),
                "recovered_by_other_anchor_at_min": sum(r["recovered_by_same_anchor_at_min"] is False for r in m),
                "cumulative_recovered": {str(d): sum(any(b["recovered"] for b in r["boosts"] if 0 < b["delta"] <= d)
                                                     for r in m) for d in BOOSTS[1:]},
                "recovered_at_delta": {str(d): sum(b["recovered"] for r in m for b in r["boosts"] if b["delta"] == d)
                                       for d in BOOSTS[1:]},
                "objects_with_loss_at_delta": {str(d): sum(b["n_lost"] > 0 for r in m for b in r["boosts"]
                                                           if b["delta"] == d) for d in BOOSTS[1:]},
                "total_lost_at_delta": {str(d): sum(b["n_lost"] for r in m for b in r["boosts"] if b["delta"] == d)
                                        for d in BOOSTS[1:]},
            }
        out[sp] = block
    causes = Counter()
    for r in results:
        b = next((b for b in r["boosts"] if b["delta"] == r["min_recovering_boost"]), None)
        for x in (b["lost_objects"] if b else []):
            causes[x["old_det_now"]["stage"] + "/" + str(x["old_det_now"].get("detail"))] += 1
    out["lost_object_causes_at_min_boost"] = dict(causes)
    return out


def write_md(path, meta, summary, results, ok, check_agg):
    L = [f"# Oracle person-logit boost, person / L0 / {TARGET_TYPE} usable-box misses ({meta['tag']})", ""]
    L.append("Oracle test: ground truth chose the anchor, and each object is boosted alone. Only the selected "
             "anchor's raw person logit changes. Box coordinates are fixed. The normal softmax, top-k, NMS, cap and "
             "one-to-one matching are rerun. The cell was chosen post hoc after both tuning halves were seen. "
             "Tuning images only.")
    L.append(f"Source census: `{meta['source']}`. Boost grid: {BOOSTS[1:]}.")
    L.append("")
    L.append(f"## Checks: {'PASSED' if ok else 'FAILED'}")
    L.append("")
    for k, v in check_agg.items():
        L.append(f"- {k}: {v}")
    L.append("")
    L.append("## Recovery by baseline loss mechanism")
    L.append("")
    L.append("| split | mechanism | objects | images | recovered | median min boost | clean recovery | loss at min "
             "boost | non-monotonic | rescued by other anchor |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp in ("fit", "check", "all"):
        for mech, b in summary[sp].items():
            L.append(f"| {sp} | {mech} | {b['objects']} | {b['images']} | {b['recovered_at_any_boost']} | "
                     f"{rf.fmt(b['median_min_boost'])} | {b['recovered_clean_at_some_boost']} | "
                     f"{b['collateral_loss_at_min_boost']} | {b['non_monotonic']} | "
                     f"{b['recovered_by_other_anchor_at_min']} |")
    L.append("")
    L.append("## Cumulative recovery and collateral loss by boost (all 24-object pool unless smoke)")
    L.append("")
    L.append("| delta | " + " | ".join(f"cum. recovered ({m})" for m in summary["all"] if m != "all")
             + " | cum. recovered (all) | objects with a loss | total lost objects |")
    L.append("|---:|" + "---:|" * (len(summary["all"]) + 2))
    for d in BOOSTS[1:]:
        k = str(d)
        cells = [str(summary["all"][m]["cumulative_recovered"][k]) for m in summary["all"] if m != "all"]
        a = summary["all"]["all"]
        L.append(f"| {d} | " + " | ".join(cells) + f" | {a['cumulative_recovered'][k]} | "
                 f"{a['objects_with_loss_at_delta'][k]} | {a['total_lost_at_delta'][k]} |")
    L.append("")
    L.append(f"Causes for objects lost at each object's minimum boost: {summary['lost_object_causes_at_min_boost']}")
    L.append("")
    L.append("## Per object")
    L.append("")
    L.append("| split | image | ann | area | census trace | mechanism | bg−person | p base | min boost | p at min | "
             "clean min | lost at min | same anchor |")
    L.append("|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        tr = r["census_trace"]
        L.append(f"| {r['split']} | {r['image_id']} | {r['ann_id']} | {r['area']:.0f} | {tr['stage']}"
                 f"{'/' + tr['detail'] if tr.get('detail') else ''} | {r['mechanism']} | "
                 f"{r['background_minus_person_logit']:.2f} | {r['baseline_logits']['p_correct']:.3g} | "
                 f"{rf.fmt(r['min_recovering_boost'])} | {rf.fmt(r['p_person_at_min_boost'])} | "
                 f"{rf.fmt(r['min_clean_boost'])} | {rf.fmt(r['lost_at_min_boost'])} | "
                 f"{rf.fmt(r['recovered_by_same_anchor_at_min'])} |")
    L.append("")
    path.write_text("\n".join(L) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default=str(DEFAULT_SOURCE))
    p.add_argument("--tag", required=True)
    p.add_argument("--smoke", action="store_true", help="first 3 target objects")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_json = AUDIT / f"rome_oracle_boost_{args.tag}.json"
    out_md = AUDIT / f"rome_oracle_boost_{args.tag}_summary.md"
    if (out_json.exists() or out_md.exists()) and not args.overwrite:
        raise SystemExit(f"{out_json.name} or its summary exists; choose a new --tag.")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    preprocess = weights.transforms()
    assert model.score_thresh == SCORE_THRESH
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    tune, tune_checks = rf.tuning_ids(coco)
    split = json.loads(rf.SPLIT_FILE.read_text())
    assert split["tuning_sha256"] == tune_checks["sha256"] and set(split["fit"]) | set(split["check"]) == set(tune)
    ids_all = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids_all)
    data, targets = load_targets(args.source, tune, ids_all)
    for o in targets:
        assert o["image_id"] in set(split[o["split"]]), "census split label disagrees with the saved split file"
    if args.smoke:
        targets = targets[:3]
    print(f"{len(targets)} target objects in {len({o['image_id'] for o in targets})} images", flush=True)

    results, cache = [], {}
    t0 = time.time()
    with torch.inference_mode():
        for n, rec in enumerate(targets, 1):
            if rec["image_id"] not in cache:
                cache = {rec["image_id"]: forward(model, preprocess, coco, rec["image_id"])}
            r = evaluate_object(model, cache[rec["image_id"]], rec)
            results.append(r)
            print(f"[{n}/{len(targets)}] {rec['split']} image {rec['image_id']} ann {rec['ann_id']} "
                  f"{r['mechanism']:<13} min boost {rf.fmt(r['min_recovering_boost'])} clean "
                  f"{rf.fmt(r['min_clean_boost'])} lost@min {rf.fmt(r['lost_at_min_boost'])} "
                  f"{time.time() - t0:.0f}s", flush=True)

    tol = 1e-5
    agg = {
        "tuning_split_sha256": tune_checks["sha256"],
        "protected_slices_untouched": list(PROTECTED),
        "baseline_matches_model_output_all": all(r["checks"]["baseline_matches_model_output"] for r in results),
        "anchor_still_argmax_all": all(r["checks"]["anchor_still_argmax"] for r in results),
        "baseline_target_unmatched_all": all(r["checks"]["baseline_target_unmatched"] for r in results),
        "baseline_stage_matches_census_all": all(r["checks"]["baseline_stage_matches_census"] for r in results),
        "boost_changes_one_logit_only_all": all(r["checks"]["boost_changes_one_logit_only"] for r in results),
        "delta0_identical_to_baseline_all": all(r["checks"]["delta0_identical_to_baseline"] for r in results),
        "max_decoded_iou_abs_diff": max(r["checks"]["decoded_iou_abs_diff"] for r in results),
        "max_person_logit_abs_diff": max(r["checks"]["person_logit_abs_diff"] for r in results),
        "max_p_correct_abs_diff": max(r["checks"]["p_correct_abs_diff"] for r in results),
        "one_to_one": "asserted in every matching call",
    }
    ok = (all(v for k, v in agg.items() if k.endswith("_all"))
          and agg["max_decoded_iou_abs_diff"] <= tol and agg["max_person_logit_abs_diff"] <= tol
          and agg["max_p_correct_abs_diff"] <= tol)
    summary = summarize(results)
    meta = {"tag": args.tag, "smoke": args.smoke, "source": str(Path(args.source).resolve().relative_to(REPO)),
            "weights": str(weights), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "target": {"category_id": TARGET_CLASS, "level": TARGET_LEVEL, "anchor_type": TARGET_TYPE,
                       "census_groups": ["2_usable_weak_miss", "4_usable_strong_miss"]},
            "boosts": BOOSTS, "postprocess": {"score_thresh": model.score_thresh, "topk": model.topk_candidates,
                                              "nms": model.nms_thresh, "cap": model.detections_per_img},
            "match_iou": rf.MATCH_IOU, "oracle": True, "post_hoc_cell": True}
    out_json.write_text(json.dumps({"meta": meta, "checks_passed": ok, "checks": agg, "summary": summary,
                                    "objects": results}, indent=1) + "\n")
    write_md(out_md, meta, summary, results, ok, agg)
    print(json.dumps(agg, indent=1))
    print(json.dumps({sp: {m: {k: b[k] for k in ("objects", "recovered_at_any_boost", "median_min_boost",
                                                 "recovered_clean_at_some_boost", "collateral_loss_at_min_boost")}
                           for m, b in summary[sp].items()} for sp in ("fit", "check")}, indent=1))
    print(f"wrote {out_json} and {out_md}; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
