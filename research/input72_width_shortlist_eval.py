"""Records-only evaluation of the fixed eight-channel shortlist on input 72's natural-versus-shuffle width effect.

EXPLORATORY: the 333 texture pairs were already scored (headroom detector test, width routes, width channels). This
script loads no image and no model. It reads the saved 672-channel contribution vectors and measured width changes in
research/audit/natural_surround_runs/headroom_width_channels__v1 and never writes there.

Before scoring it verifies:
  - coverage: every manifest image has a shard, 333 unique cells across 46 images, 672 channels per direction;
  - the two channel lists equal the frozen lists (original three + reversal_channels_manifest_v1 list / control);
  - reconstruction: the 672-channel sum equals the measured width change in each direction (<= 1e-5);
  - that the producer's own saved set summaries are reproduced from the same records.

Predictors of the oriented (natural minus shuffle) type-5 width change, per reciprocal direction:
  shortlist  sum over [229, 173, 43, 621, 255, 554, 596, 135]
  control    sum over [229, 173, 43, 653, 484, 65, 331, 402]  (frozen magnitude control)
  zero       0
  constant   per direction, median of the other 45 images' cells with equal total weight per image (leave one image out)

Primary readout per cell: the mean over the two directions of |prediction - measured|, so opposite errors cannot
cancel. Image-weighted MAE, paired image-bootstrap differences, three-way sign agreement (|x| < 0.05 is zero), and the
largest misses are reported.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "research/audit/natural_surround_runs/headroom_width_channels__v1"
REVERSAL = REPO / "research/audit/reversal_channels_manifest_v1.json"
OUT = REPO / "research/audit/input72_width_shortlist"
ORIGINAL = [229, 173, 43]
DIRS = ("into_shuffle", "into_natural")
KEY = {"into_shuffle": "shuf", "into_natural": "nat"}     # recipient key in the saved records
PREDICTORS = ("shortlist", "control", "zero", "constant")
EXPECT = {"images": 46, "cells": 333, "channels": 672}
TOL = 1e-5
ZERO_BAND = 0.05
REPS, SEED = 5000, 20261206
CONTRASTS = [("shortlist", "control"), ("shortlist", "zero"), ("shortlist", "constant"),
             ("control", "zero"), ("control", "constant"), ("constant", "zero")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ load and verify
def frozen_lists():
    nom = json.loads(REVERSAL.read_text())["nomination"]
    return ORIGINAL + list(nom["frozen_list"]), ORIGINAL + list(nom["frozen_control"])


def load_and_verify():
    man = json.loads((SRC / "manifest.json").read_text())
    saved = json.loads((SRC / "score.json").read_text())
    shortlist, control = frozen_lists()
    checks = {"shortlist_equals_frozen": man["shortlist"] == shortlist,
              "control_equals_frozen": man["magnitude_control"] == control,
              "smoke": man["smoke"]}
    rows, missing, shard_sha = [], [], {}
    for iid in man["image_ids"]:
        p = SRC / "shards" / f"image_{iid}.json.gz"
        if not p.exists():
            missing.append(iid)
            continue
        shard_sha[p.name] = sha(p)
        with gzip.open(p, "rt") as fh:
            payload = json.load(fh)
        if payload["image_id"] != iid:
            raise SystemExit(f"shard {p.name} holds image {payload['image_id']}")
        for u in payload["units"]:
            rows.append({"image_id": iid, "cell": tuple(u["cell"]), "error": u["error"],
                         "v": {d: np.asarray(u["channels"][KEY[d]], dtype=np.float64) for d in DIRS},
                         "y": {d: float(u["width"][KEY[d]]) for d in DIRS}})
    keys = [(r["image_id"], r["cell"]) for r in rows]
    recon = max(abs(r["v"][d].sum() - r["y"][d]) for r in rows for d in DIRS)
    checks |= {"missing_shards": missing, "images_with_cells": len({r["image_id"] for r in rows}),
               "cells": len(rows), "unique_cells": len(set(keys)),
               "channel_lengths": sorted({len(r["v"][d]) for r in rows for d in DIRS}),
               "reconstruction_max_abs": recon, "producer_max_error": max(r["error"] for r in rows),
               "producer_score_cells": saved["cells"]}
    # the producer's saved set summaries, recomputed from these records
    worst = 0.0
    for d in DIRS:
        for name, ids in (("total", None), ("shortlist", shortlist), ("magnitude_control", control)):
            by = {}
            for r in rows:
                v = r["v"][d]
                by.setdefault(r["image_id"], []).append(float(v.sum() if ids is None else v[ids].sum()))
            mine = float(np.mean([np.mean(x) for x in by.values()]))
            worst = max(worst, abs(mine - saved["sets"][d][name]["mean"]))
    checks["producer_summary_max_abs"] = worst
    checks["pass"] = bool(checks["shortlist_equals_frozen"] and checks["control_equals_frozen"] and not checks["smoke"]
                          and not missing and checks["images_with_cells"] == EXPECT["images"]
                          and checks["cells"] == checks["unique_cells"] == EXPECT["cells"] == saved["cells"]
                          and checks["channel_lengths"] == [EXPECT["channels"]] and recon <= TOL
                          and checks["producer_max_error"] <= TOL and worst <= 1e-9)
    prov = {"source": str(SRC.relative_to(REPO)), "manifest_sha256": sha(SRC / "manifest.json"),
            "score_sha256": sha(SRC / "score.json"), "shards_sha256": shard_sha,
            "producer_script_sha256": man["script_sha256"], "reversal_manifest_sha256": sha(REVERSAL)}
    return rows, (shortlist, control), checks, prov


# ------------------------------------------------------------------------------------------------ predictors
def weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    v, w = np.asarray(values)[order], np.asarray(weights)[order]
    cum = np.cumsum(w)
    half = cum[-1] / 2
    k = int(np.searchsorted(cum, half - 1e-12))
    if abs(cum[k] - half) <= 1e-12 and k + 1 < len(v):
        return float((v[k] + v[k + 1]) / 2)
    return float(v[k])


def loio_constants(rows):
    """Per direction and held-out image: median of the other images' cells, each image carrying total weight 1."""
    per_image = {}
    for r in rows:
        per_image.setdefault(r["image_id"], []).append(r)
    out = {}
    for held in per_image:
        out[held] = {}
        for d in DIRS:
            vals, wts = [], []
            for iid, rs in per_image.items():
                if iid == held:
                    continue
                vals += [r["y"][d] for r in rs]
                wts += [1.0 / len(rs)] * len(rs)
            out[held][d] = weighted_median(vals, wts)
    return out


def sign3(x):
    return 0 if abs(x) < ZERO_BAND else (1 if x > 0 else -1)


def predictions(rows, lists):
    shortlist, control = lists
    const = loio_constants(rows)
    for r in rows:
        r["pred"] = {d: {"shortlist": float(r["v"][d][shortlist].sum()), "control": float(r["v"][d][control].sum()),
                         "zero": 0.0, "constant": const[r["image_id"]][d]} for d in DIRS}
    return const


# ------------------------------------------------------------------------------------------------ scoring
def per_image(rows, field):
    by = {}
    for r in rows:
        by.setdefault(r["image_id"], []).append(r[field])
    ids = sorted(by)
    return ids, np.array([np.mean(by[i]) for i in ids])


def summarize(rows, field):
    ids, a = per_image(rows, field)
    rng = np.random.default_rng(SEED)
    b = a[rng.integers(0, len(ids), size=(REPS, len(ids)))].mean(1)
    return {"mean": float(a.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "images": len(ids), "cells": len(rows)}


def score(rows):
    table = []
    for r in rows:
        t = {"image_id": r["image_id"]}
        for m in PREDICTORS:
            errs = {d: abs(r["pred"][d][m] - r["y"][d]) for d in DIRS}
            agree = {d: float(sign3(r["pred"][d][m]) == sign3(r["y"][d])) for d in DIRS}
            t[f"e:{m}"] = (errs["into_shuffle"] + errs["into_natural"]) / 2
            t[f"s:{m}"] = (agree["into_shuffle"] + agree["into_natural"]) / 2
            for d in DIRS:
                t[f"e:{m}:{d}"] = errs[d]
                t[f"s:{m}:{d}"] = agree[d]
                t[f"bias:{m}:{d}"] = r["pred"][d][m] - r["y"][d]
        for a, b in CONTRASTS:
            t[f"de:{a}-{b}"] = t[f"e:{a}"] - t[f"e:{b}"]
            t[f"ds:{a}-{b}"] = t[f"s:{a}"] - t[f"s:{b}"]
        table.append(t)
    res = {"primary_mae": {m: summarize(table, f"e:{m}") for m in PREDICTORS},
           "primary_differences": {f"{a}-{b}": summarize(table, f"de:{a}-{b}") for a, b in CONTRASTS},
           "sign_agreement": {m: summarize(table, f"s:{m}") for m in PREDICTORS},
           "sign_differences": {f"{a}-{b}": summarize(table, f"ds:{a}-{b}") for a, b in CONTRASTS},
           "by_direction": {d: {m: {"mae": summarize(table, f"e:{m}:{d}"), "sign": summarize(table, f"s:{m}:{d}"),
                                    "bias": summarize(table, f"bias:{m}:{d}")} for m in PREDICTORS} for d in DIRS}}
    res["measured_sign_counts"] = {d: {str(k): sum(sign3(r["y"][d]) == k for r in rows) for k in (-1, 0, 1)}
                                   for d in DIRS}
    res["measured_mean"] = {d: summarize([{"image_id": r["image_id"], "y": r["y"][d]} for r in rows], "y") for d in DIRS}
    res["directions_opposite_sign"] = sum(sign3(r["y"]["into_shuffle"]) * sign3(r["y"]["into_natural"]) < 0 for r in rows)
    order = sorted(range(len(rows)), key=lambda i: -table[i]["e:shortlist"])
    res["largest_misses"] = [{
        "image_id": rows[i]["image_id"], "cell": list(rows[i]["cell"]), "shortlist_error": table[i]["e:shortlist"],
        "control_error": table[i]["e:control"], "constant_error": table[i]["e:constant"],
        **{d: {"measured": rows[i]["y"][d], **{m: rows[i]["pred"][d][m] for m in ("shortlist", "control", "constant")},
               "remainder": rows[i]["y"][d] - rows[i]["pred"][d]["shortlist"]} for d in DIRS}}
        for i in order[:10]]
    res["largest_miss_images"] = sorted({m["image_id"] for m in res["largest_misses"]})
    return res


# ------------------------------------------------------------------------------------------------ report
def f(s, k=1.0, d=4):
    ci = s["ci95"]
    return f"{k * s['mean']:+.{d}f} [{k * ci[0]:+.{d}f}, {k * ci[1]:+.{d}f}]"


def markdown(rec):
    c, r = rec["checks"], rec["results"]
    L = ["# Input 72 width effect: fixed eight-channel shortlist (exploratory, records only)", "",
         "**Exploratory.** These 333 natural/shuffle texture pairs on 46 previously used validation images were already "
         "scored for the headroom detector test, the width-route replay and the width-channel decomposition. Nothing "
         "was refitted, no image or model was loaded, and both channel lists are the frozen ones.", "",
         f"Source `{rec['provenance']['source']}` (manifest sha256 {rec['provenance']['manifest_sha256'][:12]}).", "",
         "## Checks before scoring", "",
         f"- Coverage: {c['cells']} unique cells across {c['images_with_cells']} images; missing shards "
         f"{c['missing_shards'] or 'none'}; 672 channels per direction: {c['channel_lengths'] == [672]}.",
         f"- Lists equal the frozen lists: shortlist {c['shortlist_equals_frozen']}, control {c['control_equals_frozen']}.",
         f"- 672-channel sum minus measured width change: max |Δ| {c['reconstruction_max_abs']:.2e} (bar 1e-5); "
         f"producer replay error {c['producer_max_error']:.2e}.",
         f"- Producer's saved set means recomputed: max |Δ| {c['producer_summary_max_abs']:.1e}.",
         f"- **{'All checks passed' if c['pass'] else 'CHECKS FAILED'}.**", "",
         "## Primary readout", "",
         "Per cell, the mean of the absolute errors in the two reciprocal directions (natural minus shuffle "
         "orientation). Image-weighted, 95% paired image bootstrap (5,000 replicates).", "",
         "| Predictor | MAE | Sign agreement (abs < 0.05 counts as 0) |", "|---|---:|---:|"]
    for m in PREDICTORS:
        L.append(f"| {m} | {f(r['primary_mae'][m])} | {f(r['sign_agreement'][m], 100, 1)}% |")
    L += ["", "| Difference | MAE | Sign agreement (points) |", "|---|---:|---:|"]
    for k in r["primary_differences"]:
        L.append(f"| {k} | {f(r['primary_differences'][k])} | {f(r['sign_differences'][k], 100, 1)} |")
    L += ["", "## By direction (secondary)", "",
          "| Direction | measured mean | predictor | MAE | sign agreement | mean signed error |", "|---|---:|---|---:|---:|---:|"]
    for d in DIRS:
        for m in PREDICTORS:
            b = r["by_direction"][d][m]
            L.append(f"| {d} | {f(r['measured_mean'][d])} | {m} | {f(b['mae'])} | {f(b['sign'], 100, 1)}% | {f(b['bias'])} |")
    L += ["", f"Measured sign categories (−, 0, +): into_shuffle {r['measured_sign_counts']['into_shuffle']}, "
              f"into_natural {r['measured_sign_counts']['into_natural']}. Cells whose two directions have opposite "
              f"nonzero signs: {r['directions_opposite_sign']}.", "",
          "## Largest shortlist misses", "",
          "| Image | cell | shortlist err | control err | constant err | into_shuffle measured / shortlist | "
          "into_natural measured / shortlist |", "|---:|---|---:|---:|---:|---:|---:|"]
    for m in r["largest_misses"]:
        L.append(f"| {m['image_id']} | {tuple(m['cell'])} | {m['shortlist_error']:.3f} | {m['control_error']:.3f} | "
                 f"{m['constant_error']:.3f} | {m['into_shuffle']['measured']:+.3f} / {m['into_shuffle']['shortlist']:+.3f} | "
                 f"{m['into_natural']['measured']:+.3f} / {m['into_natural']['shortlist']:+.3f} |")
    L += ["", "## Reading", "", rec["reading"], "", "## Proposed decision rule for a new audited image group", "",
          rec["decision_rule"], ""]
    return "\n".join(L)


DECISION_RULE = """Proposed, not frozen. Apply it only to an image group that is disjoint from these 46, has passed
the same frozen shared-headroom pixel gate, and has its own audit of prior exposure.

1. **Preconditions (before any scoring).** At least 40 images and 250 pixel-eligible cells. Every cell's
   672-channel sum must reconstruct the measured width change within 1e-5 in both directions. Both lists stay exactly
   as frozen here. The constant is the leave-one-image-out, image-weighted median within the new group.
2. **Primary.** The same reciprocal-mean absolute error. Image-weighted, 5,000-replicate paired image bootstrap.
   The shortlist **beats the magnitude control** if the upper 95% bound of shortlist − control is below 0. It is
   **no better** if the lower bound is at or above 0. Otherwise the result is **inconclusive**.
3. **Gate on usefulness.** The claim "the shortlist tracks input 72's width effect better than the control" holds
   only if the shortlist also beats zero and the leave-one-image-out constant, each with an upper 95% bound below 0.
   Requiring all three to pass is an intersection-union test, so no multiplicity correction is needed. Passing
   all three means the sum carries per-cell information beyond the average effect.
4. **Secondary, reported regardless.** Per-direction MAE and mean signed error, three-way sign agreement with the
   0.05 band, and the largest misses with their omitted-channel remainder.

No result here was used to choose these lists, so the lists can be carried over unchanged. The 0.05 sign band, the
error definition and the control were all fixed before scoring here."""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reading", default="(to be written after reading the numbers)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"eval__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{out.relative_to(REPO)} exists; use a fresh --tag")
    rows, lists, checks, prov = load_and_verify()
    if not checks["pass"]:
        print(json.dumps(checks, indent=1, default=str))
        raise SystemExit("verification failed; nothing scored")
    const = predictions(rows, lists)
    rec = {"exploratory": True, "provenance": prov, "script_sha256": sha(__file__), "checks": checks,
           "lists": {"shortlist": lists[0], "control": lists[1]}, "zero_band": ZERO_BAND,
           "bootstrap": {"reps": REPS, "seed": SEED},
           "constants": {"loio_by_image": const, "range": {d: [min(v[d] for v in const.values()),
                                                                 max(v[d] for v in const.values())] for d in DIRS}},
           "results": score(rows), "reading": args.reading, "decision_rule": DECISION_RULE,
           "cells": [{"image_id": r["image_id"], "cell": list(r["cell"]), "measured": r["y"], "pred": r["pred"]}
                     for r in rows]}
    out.write_text(json.dumps(rec, indent=1) + "\n")
    out.with_suffix(".md").write_text(markdown(rec))
    res = rec["results"]
    print(json.dumps({"mae": {m: round(res["primary_mae"][m]["mean"], 4) for m in PREDICTORS},
                      "diff": {k: [round(x, 4) for x in [v["mean"], *v["ci95"]]] for k, v in res["primary_differences"].items()},
                      "sign": {m: round(res["sign_agreement"][m]["mean"], 3) for m in PREDICTORS},
                      "constant_range": rec["constants"]["range"]}, indent=1))
    print(out.relative_to(REPO))


if __name__ == "__main__":
    main()
