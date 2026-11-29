"""Frozen validation question: does normalized cancellation catch more opposite-sign reversals than |S|?

QUESTION (one endpoint, chosen after discovery):
  Among pairs with a nonzero raw shortlist prediction for into_active:dw, flag 20% of pairs. Does flagging by
  smallest normalized cancellation catch a larger fraction of opposite-sign reversals than flagging by smallest |S|?

DATA. research/audit/shortlist_fresh_v1.json, rows with direction into_active and offset dw. These are 7,669 matched
pairs from 193 images of COCO val2017 [3000:3200], written by research/shortlist_fresh_test.py.
Records only: no image or model is loaded, so [4000:5000] and every other slice stay untouched.
  S   = pred_raw_shortlist = contrib_229 + contrib_173 + contrib_43 (exact contributions, frozen shortlist)
  M   = measured (real regression-head change)
  c_j = contrib_j
Gate before scoring: |S - (c229 + c173 + c43)| <= 1e-4 on every row and the slice/seal checks pass. Otherwise stop
without computing the endpoint.

PRIOR EXPOSURE of these rows (recorded in the manifest): the fresh test scored MAE for the raw, corrected and
direction-only predictions and image-weighted sign agreement (into_active:dw raw 0.80). No breakdown of sign-error
types, no count of reversals, no contribution ratio, and no per-pair flag has been computed on them. The manifest
lists every repository file that names the rows file. The endpoint was chosen on discovery
(research/audit/cancellation_sign_errors_v1.json): cancellation 43/67 vs |S| 32/67, difference +0.164
[-0.071, +0.322]. So this is the first test of the endpoint, on a slice previously used for a different question.

FROZEN RULE.
  cat(x)         0 if |x| < 0.05, else sign(x)                                  (shortlist_validation.py rule)
  population     pairs with cat(S) != 0
  reversal       cat(S) != 0, cat(M) != 0, cat(S) = -cat(M)
  abs flag       u = -|S|
  cancellation   u = -|S| / (|c229| + |c173| + |c43|). In the population the denominator is >= |S| >= 0.05, so
                 all-zero contributions cannot occur (checked).
  flag rate      q = 0.20 of the population, pooled across images. Pairs tied at the cutoff share the remaining
                 slots fractionally (expected value of a random tie-break). Exact float equality defines a tie.
  endpoint       D = (reversals caught by cancellation - reversals caught by abs) / reversals
  interval       paired image bootstrap: resample the images with replacement, BOOT_REPS replicates, numpy seed
                 BOOT_SEED. Each replicate recomputes the population, ranking, cutoff and fractional ties. 95% percentile.
  decision       cancellation better if the lower bound > 0; magnitude better if the upper bound < 0; otherwise no
                 detectable difference. Requires >= 30 reversals in >= 10 images, otherwise descriptive only.
  secondary      (descriptive, no decision) all sign errors and the moved-but-predicted-zero errors in the
                 population; error rate among flagged pairs; flag rates 10% and 30%; the two-group ratio
                 |S| / (|c229| + |c173 + c43|); the all-pairs readout; reversal concentration by image.

MODES (in order):
  --discovery-check            Run this frozen scorer on the discovery rows and require it to reproduce the saved
                               discovery counts. Reads no evaluation value.
  --write-manifest --tag T     Record the rule, the prior exposure, file hashes, and the discovery check. Reads only
                               the evaluation rows' image IDs, row count and field names, not S, M or contributions.
  --manifest FILE --tag T      Verify hashes, apply the gate, score once.

Usage:
  .venv/bin/python research/cancellation_frozen_test.py --discovery-check
  .venv/bin/python research/cancellation_frozen_test.py --write-manifest --tag v1
  .venv/bin/python research/cancellation_frozen_test.py --manifest research/audit/cancellation_frozen_manifest_v1.json --tag v1
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cancellation_sign_errors as cse  # noqa: E402

AUDIT = cse.AUDIT
REPO = cse.REPO
EVAL_ROWS = AUDIT / "shortlist_fresh_v1.json"
EVAL_SUMMARY = AUDIT / "shortlist_fresh_v1_summary.md"
DISC_ROWS = AUDIT / "cancellation_discovery_rows_v1.json"
DISC_RESULT = AUDIT / "cancellation_sign_errors_v1.json"
EVAL_SLICE = (3000, 3200)
SEALED = {"rome_edit_evaluation_4000_5000": (4000, 5000)}
CONDITION = ("into_active", "dw")
Q = 0.20
SECONDARY_Q = [0.10, 0.30]
MIN_REVERSALS, MIN_REVERSAL_IMAGES = 30, 10
BOOT_REPS = 5000
BOOT_SEED = 20261205
TOL = 1e-4
FIELDS = ["image_id", "direction", "offset", "measured", "pred_raw_shortlist", "contrib_229", "contrib_173",
          "contrib_43"]
PRIOR_EXPOSURE = (
    "shortlist_fresh_v1 (registered by research/audit/shortlist_fresh_manifest_v1.json) scored image-weighted MAE "
    "for raw, corrected and direction-only predictions and image-weighted sign agreement under the 0.05 rule "
    "(into_active:dw raw 0.80). No sign-error type breakdown, reversal count, contribution ratio or per-pair flag "
    "has been computed on these rows. The cancellation endpoint was chosen on discovery only.")


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ scorer
def to_rows(raw):
    out = []
    for r in raw:
        if (r["direction"], r["offset"]) != CONDITION:
            continue
        out.append({"image_id": r["image_id"], "S": r["pred_raw_shortlist"], "M": r["measured"],
                    "c229": r["contrib_229"], "c173": r["contrib_173"], "c43": r["contrib_43"],
                    "etype": cse.error_type(r["pred_raw_shortlist"], r["measured"])})
    return out


def population(rows):
    return [r for r in rows if cse.cat(r["S"]) != 0]


def score_once(rows, q=Q):
    """Frozen readout on the nonzero-prediction population. Reuses the discovery helpers unchanged."""
    pop = population(rows)
    ro = cse.readout(pop, q, 0.0)
    return pop, ro


def endpoint(ro):
    a, c = ro["abs_sum"]["opposite_sign"], ro["cancellation"]["opposite_sign"]
    if not a["errors"]:
        return None
    return c["caught_fraction"] - a["caught_fraction"]


def gate(rows):
    err = max(abs(r["S"] - (r["c229"] + r["c173"] + r["c43"])) for r in rows)
    pop = population(rows)
    den_min = min(abs(r["c229"]) + abs(r["c173"]) + abs(r["c43"]) for r in pop) if pop else None
    return {"sum_identity_max_abs": err, "population_min_abs_contribution_sum": den_min,
            "passed": err <= TOL and (den_min is None or den_min >= cse.NEAR_ZERO - 1e-12)}


# ------------------------------------------------------------------------------------------------ modes
def discovery_check():
    rows = to_rows(json.loads(DISC_ROWS.read_text())["rows"])
    _, ro = score_once(rows)
    saved = json.loads(DISC_RESULT.read_text())["point_q20"]["nonzero_predictions_only"]
    keys = [(f, e) for f in ("abs_sum", "cancellation", "cancellation_2grp") for e in
            ("any", "opposite_sign", "moved_pred_zero")]
    diffs = {f"{f}:{e}": abs(ro[f][e]["caught"] - saved[f][e]["caught"]) for f, e in keys}
    out = {"discovery_rows": rel(DISC_ROWS), "discovery_rows_sha256": sha256(DISC_ROWS),
           "discovery_result": rel(DISC_RESULT), "discovery_result_sha256": sha256(DISC_RESULT),
           "reversals": ro["abs_sum"]["opposite_sign"]["errors"],
           "caught_abs": ro["abs_sum"]["opposite_sign"]["caught"],
           "caught_cancellation": ro["cancellation"]["opposite_sign"]["caught"],
           "endpoint_D": endpoint(ro), "max_count_difference_vs_saved": max(diffs.values()),
           "gate": gate(rows)}
    out["passed"] = out["max_count_difference_vs_saved"] <= 1e-9 and out["gate"]["passed"]
    return out


def slice_check(image_ids):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(Path.home() / "data/coco/annotations/instances_val2017.json"))
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    s = set(image_ids)
    res = {"inside_eval_slice": s <= set(ids[EVAL_SLICE[0]:EVAL_SLICE[1]])}
    for name, (a, b) in SEALED.items():
        res[f"disjoint_from_{name}"] = not s & set(ids[a:b])
    return res


def exposure_scan():
    names = ["shortlist_fresh_v1"]          # rows, records, summary, log, manifest
    hits = []
    for root in ("research", "notes", "detector", "comparison", "harness"):
        for f in sorted((REPO / root).rglob("*")):
            if f.suffix not in (".py", ".md", ".txt") or not f.is_file() or f.name.startswith("cancellation_frozen"):
                continue
            t = f.read_text(errors="replace")
            if any(n in t for n in names):
                hits.append(rel(f))
    return hits


def mode_manifest(args):
    mpath = AUDIT / f"cancellation_frozen_manifest_{args.tag}.json"
    if mpath.exists():
        raise SystemExit(f"{mpath.name} exists. Choose a fresh --tag.")
    dc = discovery_check()
    if not dc["passed"]:
        raise SystemExit(f"discovery check failed: {dc}")
    data = json.loads(EVAL_ROWS.read_text())
    raw = [r for r in data["rows"] if (r["direction"], r["offset"]) == CONDITION]
    missing = [f for f in FIELDS if f not in raw[0]]
    if missing:
        raise SystemExit(f"evaluation rows lack fields {missing}")
    img = sorted({r["image_id"] for r in raw})
    sc = slice_check(img)
    if not all(sc.values()):
        raise SystemExit(f"slice check failed: {sc}")
    manifest = {
        "question": "Among nonzero raw shortlist predictions (|S| >= 0.05) for into_active:dw, at 20% flagged, does "
                    "normalized cancellation |S|/sum|c| catch a larger fraction of opposite-sign reversals than |S|?",
        "written_before_scoring": True,
        "evaluation_rows": {"path": rel(EVAL_ROWS), "sha256": sha256(EVAL_ROWS), "condition": ":".join(CONDITION),
                            "rows": len(raw), "images": len(img), "fields_present": FIELDS,
                            "slice": list(EVAL_SLICE), "slice_check": sc,
                            "read_for_manifest": "image IDs, row count and field names only"},
        "prior_exposure": {"statement": PRIOR_EXPOSURE, "eval_summary": rel(EVAL_SUMMARY),
                           "eval_summary_sha256": sha256(EVAL_SUMMARY),
                           "repository_files_naming_the_rows": exposure_scan()},
        "discovery": dc,
        "rule": {"zero_rule": "cat(x) = 0 if |x| < 0.05 else sign(x)", "population": "cat(S) != 0",
                 "reversal": "cat(S) != 0, cat(M) != 0, cat(S) = -cat(M)", "abs_flag": "u = -|S|",
                 "cancellation_flag": "u = -|S| / (|c229| + |c173| + |c43|)", "flag_rate": Q,
                 "ties": "fractional sharing of remaining slots at the cutoff; exact float equality",
                 "endpoint": "caught fraction of reversals, cancellation minus abs",
                 "interval": f"paired image bootstrap, {BOOT_REPS} replicates, numpy seed {BOOT_SEED}, 95% percentile; "
                             "population, ranking, cutoff and ties recomputed per replicate",
                 "decision": "better if lower bound > 0; worse if upper bound < 0; else no detectable difference",
                 "minimum_support": f">= {MIN_REVERSALS} reversals in >= {MIN_REVERSAL_IMAGES} images, else descriptive",
                 "gate": f"|S - sum c| <= {TOL} on all rows and slice/seal checks, else stop before scoring",
                 "secondary": "all population sign errors; moved_pred_zero; error rate among flagged; q = 0.10 and "
                              "0.30; two-group ratio; all-pairs readout; reversal concentration by image"},
        "scripts": {rel(Path(__file__)): sha256(Path(__file__)), rel(Path(cse.__file__)): sha256(Path(cse.__file__))},
        "sealed": "records only; no image or model loaded; [4000:5000] untouched",
    }
    with mpath.open("x") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: manifest[k] for k in ("question", "evaluation_rows", "prior_exposure")}, indent=1))
    print(f"discovery check reproduced: reversals {dc['reversals']}, abs {dc['caught_abs']:.0f}, cancellation "
          f"{dc['caught_cancellation']:.0f}, D {dc['endpoint_D']:+.3f}")
    print(f"saved {rel(mpath)}")


def mode_run(args):
    jf = AUDIT / f"cancellation_frozen_{args.tag}.json"
    mf = AUDIT / f"cancellation_frozen_{args.tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit("this frozen test has already been scored under that tag; it is scored once.")
    mpath = Path(args.manifest).resolve()
    man = json.loads(mpath.read_text())
    for p, h in man["scripts"].items():
        if sha256(REPO / p) != h:
            raise SystemExit(f"{p} changed since the manifest was written.")
    if sha256(EVAL_ROWS) != man["evaluation_rows"]["sha256"]:
        raise SystemExit("evaluation rows changed since the manifest was written.")
    for k in ("discovery_rows", "discovery_result"):
        if sha256(REPO / man["discovery"][k]) != man["discovery"][f"{k}_sha256"]:
            raise SystemExit(f"{k} changed since the manifest was written.")
    rows = to_rows(json.loads(EVAL_ROWS.read_text())["rows"])
    sc = slice_check([r["image_id"] for r in rows])
    g = gate(rows)
    if not (g["passed"] and all(sc.values())):
        raise SystemExit(f"gate failed before scoring: {g} {sc}")

    pop, ro = score_once(rows)
    D = endpoint(ro)
    rev = [r for r in pop if r["etype"] == "opposite_sign"]
    rev_imgs = Counter(r["image_id"] for r in rev)
    imgs = sorted({r["image_id"] for r in rows})
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)
    rng = np.random.default_rng(BOOT_SEED)
    bd, ba, bc = [], [], []
    for _ in range(BOOT_REPS):
        pick = rng.integers(0, len(imgs), len(imgs))
        rs = [r for k in pick for r in by_img[imgs[k]]]
        _, rb = score_once(rs)
        d = endpoint(rb)
        if d is not None:
            bd.append(d)
            ba.append(rb["abs_sum"]["opposite_sign"]["caught_fraction"])
            bc.append(rb["cancellation"]["opposite_sign"]["caught_fraction"])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    lo, hi = ci(bd)
    supported = len(rev) >= MIN_REVERSALS and len(rev_imgs) >= MIN_REVERSAL_IMAGES
    verdict = ("descriptive only: below minimum support" if not supported else
               "cancellation better" if lo > 0 else "magnitude better" if hi < 0 else "no detectable difference")
    secondary = {"q20": ro, "other_q": {str(q): cse.readout(pop, q, 0.0) for q in SECONDARY_Q},
                 "all_pairs_q20": cse.readout(rows, Q, 0.0),
                 "reversal_concentration": {"images_with_reversals": len(rev_imgs),
                                            "max_reversals_one_image": max(rev_imgs.values()) if rev_imgs else 0,
                                            "top5_image_share": (sum(v for _, v in rev_imgs.most_common(5)) / len(rev))
                                            if rev else None}}
    result = {"manifest": rel(mpath), "manifest_sha256": sha256(mpath), "gate": g, "slice_check": sc,
              "rows": len(rows), "images": len(imgs), "population": len(pop),
              "population_images": len({r["image_id"] for r in pop}),
              "reversals": len(rev), "reversal_images": len(rev_imgs),
              "caught_abs": ro["abs_sum"]["opposite_sign"]["caught"],
              "caught_cancellation": ro["cancellation"]["opposite_sign"]["caught"],
              "fraction_abs": ro["abs_sum"]["opposite_sign"]["caught_fraction"],
              "fraction_cancellation": ro["cancellation"]["opposite_sign"]["caught_fraction"],
              "fraction_abs_ci95": ci(ba), "fraction_cancellation_ci95": ci(bc),
              "endpoint_D": D, "endpoint_ci95": [lo, hi], "boot_reps_used": len(bd),
              "minimum_support_met": supported, "verdict": verdict, "secondary": secondary,
              "discovery_reference": man["discovery"]}
    jf.write_text(json.dumps(result, indent=1) + "\n")
    s = secondary
    L = [f"# Frozen test: cancellation vs magnitude for reversals, into_active:dw ({args.tag})", "",
         f"Manifest `{rel(mpath)}` (written before scoring). Rows `{rel(EVAL_ROWS)}`, val2017 [3000:3200], records "
         f"only. Prior exposure: {PRIOR_EXPOSURE}", "",
         f"Gate: {g}. Slice: {sc}.", "",
         f"## Verdict: {verdict}", "",
         f"Population (|S| ≥ 0.05): {len(pop)} of {len(rows)} pairs, {result['population_images']} images. "
         f"Reversals: {len(rev)} in {len(rev_imgs)} images.", "",
         "| flag | reversals caught | fraction [95% image CI] |", "|---|---:|---|",
         f"| abs | {result['caught_abs']:.2f} / {len(rev)} | {result['fraction_abs']:.3f} "
         f"[{ci(ba)[0]:.3f}, {ci(ba)[1]:.3f}] |",
         f"| cancellation | {result['caught_cancellation']:.2f} / {len(rev)} | {result['fraction_cancellation']:.3f} "
         f"[{ci(bc)[0]:.3f}, {ci(bc)[1]:.3f}] |", "",
         f"**Endpoint D = {D:+.3f} [{lo:+.3f}, {hi:+.3f}]** ({len(bd)} bootstrap replicates). Discovery: "
         f"{man['discovery']['endpoint_D']:+.3f} ({man['discovery']['caught_cancellation']:.0f} vs "
         f"{man['discovery']['caught_abs']:.0f} of {man['discovery']['reversals']}).", "",
         "## Secondary (descriptive)", "",
         "| readout | abs | cancellation | 2-group |", "|---|---:|---:|---:|"]
    for lab, r in (("all population sign errors, q 0.20", s["q20"]),
                   ("moved_pred_zero, q 0.20", s["q20"]), ("reversals, q 0.10", s["other_q"]["0.1"]),
                   ("reversals, q 0.30", s["other_q"]["0.3"])):
        e = "any" if "all population" in lab else ("moved_pred_zero" if "moved" in lab else "opposite_sign")
        L.append(f"| {lab} | " + " | ".join(
            "–" if r[f][e]["caught_fraction"] is None else f"{r[f][e]['caught_fraction']:.3f}"
            for f in ("abs_sum", "cancellation", "cancellation_2grp")) + " |")
    L.append("| error rate among flagged, q 0.20 | " + " | ".join(
        f"{s['q20'][f]['error_rate_among_flagged']:.3f}" for f in ("abs_sum", "cancellation", "cancellation_2grp"))
        + " |")
    L.append(f"\nAll-pairs readout (all sign errors caught at 20%): " + ", ".join(
        f"{f} {s['all_pairs_q20'][f]['any']['caught_fraction']:.3f}" for f in ("abs_sum", "cancellation")))
    L.append(f"Reversal concentration: {s['reversal_concentration']}")
    mf.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {rel(jf)} and {rel(mf)}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--discovery-check", action="store_true")
    g.add_argument("--write-manifest", action="store_true")
    g.add_argument("--manifest")
    ap.add_argument("--tag")
    args = ap.parse_args()
    if args.discovery_check:
        dc = discovery_check()
        print(json.dumps(dc, indent=1))
        sys.exit(0 if dc["passed"] else 1)
    if not args.tag:
        ap.error("--tag is required")
    mode_manifest(args) if args.write_manifest else mode_run(args)


if __name__ == "__main__":
    main()
