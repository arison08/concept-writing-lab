"""Locked retrospective follow-up of the FCOS C5-route gap test on previously scored images.

Repeats the development route-gap replay (`fcos_fpn_route_gap`) on the 300 registered images, using the completed
locked scale × translation native sweep and C4 replay in `research/audit/fcos_scale_shift_eval/` for cohort
membership, eligibility, candidate locations and C5 reference rows. The development `measure` runs unchanged; only
its source directories and the record/image loaders are swapped. Stages:

  test   synthetic fixtures, scoring fixture, stale-lock and split checks (no evaluation image)
  lock   pin IDs, upstream locks and runs, the completed development route-gap run, code, weights and analysis
  trace  per-image records (`--dry-run` validates the lock and stops before any image is opened)
  score  locked comparisons and report

`--fixture development` runs the same path on development images for smoke tests.
"""
import argparse
import contextlib
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_fpn_route_gap as rg
import fcos_mechanism as mech
import fcos_scale_shift_eval as sse
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_fpn_route_gap_eval"
DEV_RUN = rg.OUT / "v1"
LABEL = sse.LABEL
SOURCES = {"evaluation": {"native": sse.OUT / "evaluation__v1", "c4": sse.OUT / "c4__v1",
                          "lock": sse.OUT / "lock__v1.json"},
           "development": {"native": ssg.OUT / "v1", "c4": ssg.OUT / "c4_v1", "lock": None}}
COHORTS = rg.COHORTS
PRIMARY = {"cohort": "resize_only", "from": "c5", "to": "c5+c4",
           "statistic": "(SSE_c5 − SSE_c5+c4) / SSE_c5 against native donor − recipient person logits at the P3/P4 "
                        "candidates, pooled over candidates, the three offsets and both directions (development "
                        "scorer weighting); paired 95% percentile image bootstrap"}
CONTRASTS = (("add C4 to C5 (primary)", "c5", "c5+c4"),
             ("add C3 after C4", "c5+c4", "c5+c3+c4"),
             ("combined: add C4+C3 to C5", "c5", "c5+c3+c4"),
             ("add C3 to C5", "c5", "c5+c3"),
             ("add C4 after C3", "c5+c3", "c5+c3+c4"))
FOCUS = ("add C4 to C5 (primary)", "add C3 after C4", "combined: add C4+C3 to C5")
ORDERING = ("ordering holds when R²(c5) < R²(c5+c4) < R²(c5+c3+c4) and the 95% intervals of both the primary "
            "fraction and the C3-after-C4 R² gain exclude zero")


# ------------------------------------------------------------------------------------------------ sources
@contextlib.contextmanager
def use_fixture(fixture):
    """Point the development route-gap runner at the chosen native sweep, C4 replay and image source."""
    old = rg.NATIVE, rg.C4REF
    rg.NATIVE, rg.C4REF = SOURCES[fixture]["native"], SOURCES[fixture]["c4"]
    try:
        with sse.use_source(fixture):
            yield
    finally:
        rg.NATIVE, rg.C4REF = old


def code_hashes():
    return {**rg.code_hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                                   for f in (rg.__file__, sse.__file__, __file__)}}


def run_pins(path):
    out = sse.artifact(path)
    man = json.loads((path / "manifest.json").read_text())
    score = json.loads((path / "score.json").read_text())
    if score.get("manifest_sha256") != out["manifest_sha256"]:
        raise SystemExit(f"{pilot.rel(path)} score does not belong to its manifest")
    if any(pilot.sha(pilot.REPO / f) != h for f, h in man["code_sha256"].items()):
        raise SystemExit(f"Code changed since {pilot.rel(path)}")
    return out, man, score


def development_reference():
    pins, man, score = run_pins(DEV_RUN)
    c = score["checks"]
    if not (c["c4_v1_rows_equal"] == c["c4_v1_rows"] == c["c5_reference_exact"] == c["c5_reference_rows"] > 0
            and c["noop_exact"] == c["noop_levels"] and c["whole_native_vs_donor_max"] == 0):
        raise SystemExit("The development route-gap run did not pass its checks")
    r = score["cohorts"]["resize_only"]
    return {**pins, "image_ids_sha256": hashlib.sha256(json.dumps(man["image_ids"]).encode()).hexdigest(),
            "resize_only_r2": {a: r["arms"][a]["r2_vs_zero"]["value"] for a in ("c5", "c5+c4", "c5+c3", "c5+c3+c4")},
            "resize_only_fraction_c5_to_c5+c4": r["contrasts"]["add C4 to C5"]["fraction_of_from_error"]["value"]}


def cohort(native_dir, ids):
    rows, excluded = [], Counter()
    for iid in ids:
        for p in pilot.read_gz(native_dir / "shards" / f"image_{iid}.json.gz")["persons"]:
            if p["eligible"]:
                rows.append({"image_id": iid, "ann_id": p["ann_id"], "outcome": p["outcome"]})
            else:
                excluded[p["outcome"]] += 1
    return {"eligible": rows, "eligible_counts": dict(Counter(r["outcome"] for r in rows)),
            "ineligible_counts": dict(excluded), "images_with_eligible": len({r["image_id"] for r in rows})}


def settings():
    return {"label": LABEL, "offsets": [list(s) for s in ssg.C4_SHIFTS], "directions": list(rg.SIDES),
            "levels": ["P3", "P4"], "patch_radius_cells": fpn.RADIUS, "groupnorm": "recipient moments frozen",
            "arms": list(rg.ARMS), "local_arms": {k: list(v) for k, v in rg.LOCAL.items()},
            "primary": PRIMARY, "contrasts": [list(c) for c in CONTRASTS], "ordering_rule": ORDERING,
            "weighting": "pooled squared error over candidates (fcos_fpn_route_gap.per_image)",
            "bootstrap": {"samples": ssg.BOOT, "seed": fpn.SEED, "unit": "image", "interval": "percentile 95%"},
            "threshold": mech.OP, "match_iou": pilot.IOU, "tolerances": {"feature": rg.TOL_FEATURE,
            "delta": rg.TOL_DELTA, "logit": rg.TOL_LOGIT}, "device": "cuda",
            "c4_meaning": "FPN source path (P4 lateral and top-down into P3), not the C4 backbone-state swap"}


def lock_payload(fixture, ids, pos):
    split = sse.check_split(fixture, ids, pos)
    srcs = SOURCES[fixture]
    native, native_man, _ = run_pins(srcs["native"])
    c4, c4_man, _ = run_pins(srcs["c4"])
    if native_man["image_ids"] != (ids if fixture == "evaluation" else fpn.registry()[1]):
        raise SystemExit("Native sweep image IDs differ from the selected cohort")
    pins = {"weights_sha256": pilot.sha(pilot.CHECKPOINT), "code_sha256": code_hashes(),
            "registration": {"path": pilot.rel(mech.REGISTRATION), "sha256": pilot.sha(mech.REGISTRATION)},
            "native_sweep": native, "c4_replay": c4, "development_route_gap": development_reference(),
            "torch": torch.__version__, "torchvision": torchvision.__version__}
    if fixture == "evaluation":
        up = sse.read_lock(srcs["lock"])
        sse.validate(up, pos)
        lock_sha = pilot.sha(srcs["lock"])
        if native_man["lock_sha256"] != lock_sha or c4_man["lock_sha256"] != lock_sha:
            raise SystemExit("Native sweep or C4 replay used a different scale × translation lock")
        if c4_man["source_score_sha256"] != native["score_sha256"]:
            raise SystemExit("C4 replay was not run on this native sweep")
        if up["image_ids"] != ids:
            raise SystemExit("Upstream lock IDs differ")
        pins["upstream_locks"] = {"scale_shift_eval": {"path": pilot.rel(srcs["lock"]), "sha256": lock_sha},
                                  "mechanism": {"path": pilot.rel(mech.OUT / "lock__v1.json"),
                                                "sha256": pilot.sha(mech.OUT / "lock__v1.json")}}
    return {"fixture": fixture, "image_ids": ids,
            "image_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(), "split": split,
            "pins": pins, "settings": settings(), "cohort": cohort(srcs["native"], ids)}


def validate(lock, pos):
    with sse.no_images():
        fresh = lock_payload(lock["fixture"], lock["image_ids"], pos)
    for key in ("image_ids", "split", "pins", "settings", "cohort"):
        if fresh[key] != lock[key]:
            diff = sorted(k for k in fresh[key] if fresh[key].get(k) != lock[key].get(k)) \
                if isinstance(fresh[key], dict) else key
            raise SystemExit(f"Lock check failed: {key} differs ({diff}); write a fresh lock")
    return {"validated": ["cohort", "image_ids", "pins", "settings", "split"]}


def read_lock(path):
    lock = json.loads(Path(path).read_text())
    if lock.get("kind") != "fcos_fpn_route_gap_eval_lock":
        raise SystemExit("Not a route-gap evaluation lock")
    return lock


# ------------------------------------------------------------------------------------------------ scoring
def contrasts(a, col, idx):
    est = lambda f: ssg.estimate(a, f, idx)
    n = max(1, a[:, col["n"]].sum())
    z = lambda t: t[..., col["zero_sse"]]
    out = {}
    for name, x, y in CONTRASTS:
        sx = lambda t, x=x: t[..., col[f"{x}_sse"]]
        sy = lambda t, y=y: t[..., col[f"{y}_sse"]]
        out[name] = {"from": x, "to": y,
                     "fraction_of_from_error": est(lambda t, sx=sx, sy=sy: ssg.div(sx(t) - sy(t), sx(t))),
                     "r2_gain": est(lambda t, sx=sx, sy=sy: ssg.div(sx(t) - sy(t), z(t))),
                     "r2_from": est(lambda t, sx=sx: 1 - ssg.div(sx(t), z(t))),
                     "r2_to": est(lambda t, sy=sy: 1 - ssg.div(sy(t), z(t))),
                     "mae_change": float((a[:, col[f"{y}_abs"]].sum() - a[:, col[f"{x}_abs"]].sum()) / n)}
    return out


def summary(records, keep, idx):
    a, col, units = rg.per_image(records, keep)
    if not units:
        return None
    base = rg.summarize(a, col, idx)
    return {"units": units, "keys": base["keys"], "images": base["images"], "zero_rmse": base["zero_rmse"],
            "zero_mae": base["zero_mae"], "arms": base["arms"], "contrasts": contrasts(a, col, idx)}


def ordering(r):
    v = {a: r["arms"][a]["r2_vs_zero"]["value"] for a in ("c5", "c5+c4", "c5+c3+c4")}
    p = r["contrasts"]["add C4 to C5 (primary)"]["fraction_of_from_error"]["ci"]
    g = r["contrasts"]["add C3 after C4"]["r2_gain"]["ci"]
    return {"r2": v, "points_ordered": v["c5"] < v["c5+c4"] < v["c5+c3+c4"],
            "primary_ci_excludes_zero": bool(p and p[0] > 0), "c3_after_c4_ci_excludes_zero": bool(g and g[0] > 0),
            "holds": bool(v["c5"] < v["c5+c4"] < v["c5+c3+c4"] and p and p[0] > 0 and g and g[0] > 0)}


def score(records, lock):
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (ssg.BOOT, n))
    res = {"label": LABEL, "primary": PRIMARY, "ordering_rule": ORDERING, "cohorts": {}, "by_offset": {},
           "leave_one_offset_out": {}, "concentration": {}, "thresholds": {}, "counts": {}, "checks": {}}
    eligible = {(r["image_id"], r["ann_id"]): r["outcome"] for r in lock["cohort"]["eligible"]}
    seen = Counter()
    for rec in records:
        for row in rec["rows"]:
            seen[rec["image_id"], row["ann_id"]] += 1
    full = len(ssg.C4_SHIFTS) * len(rg.SIDES)
    for c in COHORTS:
        keep = lambda r, c=c: r["outcome"] == c
        s = summary(records, keep, idx)
        people = [k for k, o in eligible.items() if o == c]
        missing = [list(k) for k in people if seen[k] == 0]
        partial = [list(k) + [seen[k]] for k in people if 0 < seen[k] < full]
        res["counts"][c] = {"eligible_people": len(people),
                            "eligible_images": len({i for i, _ in people}),
                            "people_replayed": len(people) - len(missing),
                            "excluded_no_p3_p4": missing, "partial_coverage": partial,
                            "units": s["units"] if s else 0, "contributing_images": s["images"] if s else 0}
        if s is None:
            continue
        res["cohorts"][c] = {**s, "ordering": ordering(s)}
        res["concentration"][c] = {name: rg.concentration(records, keep, x, y) for name, x, y in CONTRASTS
                                   if name in FOCUS}
        res["thresholds"][c] = {side: rg.threshold_table(records, lambda r, c=c, side=side:
                                                         r["outcome"] == c and r["side"] == side) for side in rg.SIDES}
        for dx, dy in ssg.C4_SHIFTS:
            for side in rg.SIDES:
                k = lambda r, c=c, dx=dx, dy=dy, side=side: (r["outcome"], r["dx"], r["dy"], r["side"]) == (c, dx, dy, side)
                t = summary(records, k, idx)
                if t:
                    res["by_offset"][f"{c}|{dx:+d},{dy:+d}|{side}"] = t
            k = lambda r, c=c, dx=dx, dy=dy: r["outcome"] == c and (r["dx"], r["dy"]) != (dx, dy)
            t = summary(records, k, idx)
            if t:
                res["leave_one_offset_out"][f"{c}|drop {dx:+d},{dy:+d}"] = {
                    name: t["contrasts"][name] for name in FOCUS}
    agg = Counter()
    for rec in records:
        for k, v in rec["checks"].items():
            agg[k] = max(agg[k], v) if k.endswith(("_max", "_feature", "_logit", "_diff")) else agg[k] + v
    res["checks"] = dict(agg)
    res["development"] = lock["pins"]["development_route_gap"]
    return res


# ------------------------------------------------------------------------------------------------ report
def write_report(out, res, lock, man):
    f = ssg.fmt
    dev = res["development"]
    L = [f"# FCOS C5-route gap: {LABEL.lower()}" if lock["fixture"] == "evaluation"
         else "# FCOS C5-route gap: development-fixture smoke of the locked path (not a result)", "",
         (f"**{LABEL}.** These {len(lock['image_ids'])} registered images already carry FCOS results. Cohorts, "
          "eligibility, candidate cells and C5 reference rows come from the locked scale × translation sweep. "
          if lock["fixture"] == "evaluation" else "Development fixture. ")
         + f"Lock `{man['lock']}` (sha256 `{man['lock_sha256'][:12]}…`). Offsets (−8,0), (0,0), (+8,0); both "
         "recipient directions; the development local P3/P4 patch with recipient GroupNorm frozen; the "
         "classification tower is rerun for every joint transfer. C4 is the FPN source path (P4 lateral and "
         "top-down into P3), not the C4 backbone-state swap before layer4. Errors are against the native donor − "
         "recipient person-logit change at the same candidates, with identical support in every paired arm.", "",
         "## Primary: C5-only error removed by adding C4", ""]
    for c in COHORTS:
        r = res["cohorts"].get(c)
        if r is None:
            continue
        p = r["contrasts"]["add C4 to C5 (primary)"]
        tag = "Primary" if c == PRIMARY["cohort"] else "Separate cohort"
        L.append(f"- **{tag}, {c}:** fraction removed **{f(p['fraction_of_from_error'])}**; R² vs native "
                 f"{f(p['r2_from'])} → {f(p['r2_to'])} (gain {f(p['r2_gain'])}).")
    L += ["", f"Development reference (resize-only): R² C5 {dev['resize_only_r2']['c5']:+.3f}, C5+C4 "
          f"{dev['resize_only_r2']['c5+c4']:+.3f}, C5+C4+C3 {dev['resize_only_r2']['c5+c3+c4']:+.3f}; fraction removed "
          f"by C4 {dev['resize_only_fraction_c5_to_c5+c4']:+.3f}.", "",
          "## C3 after C4, the combined step and ordering", "",
          "| Cohort | Contrast | From → to | R² from | R² to | Absolute R² gain | Fraction of residual removed | ΔMAE |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in COHORTS:
        r = res["cohorts"].get(c)
        if r is None:
            continue
        for name, x in r["contrasts"].items():
            L.append(f"| {c} | {name} | {x['from']} → {x['to']} | {f(x['r2_from'])} | {f(x['r2_to'])} | "
                     f"{f(x['r2_gain'])} | {f(x['fraction_of_from_error'])} | {x['mae_change']:+.3f} |")
    L += ["", f"Ordering rule: {ORDERING}.", ""]
    for c in COHORTS:
        if c in res["cohorts"]:
            o = res["cohorts"][c]["ordering"]
            L.append(f"- {c}: points ordered {o['points_ordered']}; primary interval excludes zero "
                     f"{o['primary_ci_excludes_zero']}; C3-after-C4 gain interval excludes zero "
                     f"{o['c3_after_c4_ci_excludes_zero']}; **ordering holds: {o['holds']}**.")
    L += ["", "## Sample sizes and exclusions", "",
          "| Cohort | Eligible people | Eligible images | People replayed | No P3/P4 candidates | Partial coverage | "
          "Person-offset-directions | Contributing images |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c, k in res["counts"].items():
        L.append(f"| {c} | {k['eligible_people']} | {k['eligible_images']} | {k['people_replayed']} | "
                 f"{len(k['excluded_no_p3_p4'])} | {len(k['partial_coverage'])} | {k['units']} | "
                 f"{k['contributing_images']} |")
    L += ["", "People without P3/P4 candidates are listed in score.json (`counts`).", "",
          "## Concentration", "",
          f"Top-{rg.TOP} share = signed reduction from the {rg.TOP} people with the largest absolute change over the "
          "total; it exceeds 1 when other people's error rose.", ""]
    for c, d in res["concentration"].items():
        for name, x in d.items():
            share = "—" if x[f"top{rg.TOP}_people_share"] is None else f"{x[f'top{rg.TOP}_people_share']:.2f}"
            L.append(f"- {c}, {name}: error fell in {x['units_improved']}/{x['units']} person-offset-directions "
                     f"(rose in {x['units_worse']}); {x['people_improved']}/{x['people']} people improved; top "
                     f"{rg.TOP} people carry {share} of the reduction.")
    L += ["", "## Per offset and direction", "",
          "| Cohort | dx,dy | Recipient | Units | C5 R² | C5+C4 R² | C5+C4+C3 R² | C4 fraction removed | "
          "C3-after-C4 R² gain | Combined fraction removed |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, r in res["by_offset"].items():
        c, off, side = key.split("|")
        k = r["contrasts"]
        L.append(f"| {c} | {off} | {side} | {r['units']} | {f(r['arms']['c5']['r2_vs_zero'])} | "
                 f"{f(r['arms']['c5+c4']['r2_vs_zero'])} | {f(r['arms']['c5+c3+c4']['r2_vs_zero'])} | "
                 f"{f(k['add C4 to C5 (primary)']['fraction_of_from_error'])} | {f(k['add C3 after C4']['r2_gain'])} | "
                 f"{f(k['combined: add C4+C3 to C5']['fraction_of_from_error'])} |")
    L += ["", "Leave one offset out:", "", "| Cohort | Dropped | C4 fraction removed | C3-after-C4 R² gain | "
          "Combined fraction removed |", "| --- | --- | ---: | ---: | ---: |"]
    for key, k in res["leave_one_offset_out"].items():
        c, drop = key.split("|")
        L.append(f"| {c} | {drop} | {f(k['add C4 to C5 (primary)']['fraction_of_from_error'])} | "
                 f"{f(k['add C3 after C4']['r2_gain'])} | {f(k['combined: add C4+C3 to C5']['fraction_of_from_error'])} |")
    L += ["", "## All local arms", "", "| Cohort | Arm | R² vs native | RMSE | MAE |", "| --- | --- | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        L.append(f"| {c} | no change | +0.000 | {r['zero_rmse']:.3f} | {r['zero_mae']:.3f} |")
        for a in rg.ARMS:
            x = r["arms"][a]
            label = a if a in rg.LOCAL else f"{a} (reference)"
            L.append(f"| {c} | {label} | {f(x['r2_vs_zero'])} | {x['rmse']:.3f} | {x['mae']:.3f} |")
    L += ["", "## Detection rescues and reversals (secondary)", "",
          "Candidate person logits replaced; recipient boxes, centerness and other class logits fixed. Rescues in the "
          "1.00x-recipient direction, reversals in the 1.20x-recipient direction.", "",
          "| Cohort | Arm | Rescues / n | Reversals / n |", "| --- | --- | ---: | ---: |"]
    for c, t in res["thresholds"].items():
        for a in ("reference_c5",) + tuple(rg.LOCAL)[1:]:
            s, g = t["small"][a], t["large"][a]
            L.append(f"| {c} | {a} | {s.get('rescues', 0)}/{s.get('n', 0)} | {g.get('reversals', 0)}/{g.get('n', 0)} |")
    extra = ""
    if "development_records_identical" in res:
        extra = f"; development records identical: `{json.dumps(res['development_records_identical'])}`"
    L += ["", "## Checks", "", f"`{json.dumps(res['checks'])}`{extra}", "",
          "Limits: previously scored images whose cohorts were selected with the related resize outcome; only P3/P4 "
          "candidates; selected person logits enter postprocessing; GroupNorm moments frozen on the local patch."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ tests
def scoring_fixture():
    def row(rec, don, arms):
        full = {a: arms.get(a, rec) for a in rg.ARMS}
        return {"ann_id": 1, "outcome": "resize_only", "dx": 0, "dy": 0, "side": "small", "recipient": rec,
                "donor": don, "arms": full, "before": False, "after": {a: False for a in rg.ARMS + ("reference_c5",)},
                "members_p5_plus": 0, "coverage": {}}
    recs = [{"image_id": 1, "checks": {}, "rows": [row([0.0, 0.0], [1.0, 1.0],
                                                       {"c5": [0.5, 0.5], "c5+c4": [0.9, 0.9], "c5+c3+c4": [1.0, 1.0]})]},
            {"image_id": 2, "checks": {}, "rows": [row([0.0], [2.0], {"c5": [1.0], "c5+c4": [1.5], "c5+c3+c4": [1.9]})]}]
    idx = np.random.default_rng(0).integers(0, 2, (50, 2))
    s = summary(recs, lambda r: True, idx)["contrasts"]
    # zero 6; c5 1.5; c5+c4 0.02 + 0.25 = 0.27; c5+c3+c4 0 + 0.01 = 0.01.
    assert abs(s["add C4 to C5 (primary)"]["fraction_of_from_error"]["value"] - (1.5 - 0.27) / 1.5) < 1e-12
    assert abs(s["add C3 after C4"]["fraction_of_from_error"]["value"] - (0.27 - 0.01) / 0.27) < 1e-12
    assert abs(s["add C3 after C4"]["r2_gain"]["value"] - (0.27 - 0.01) / 6) < 1e-12
    assert abs(s["combined: add C4+C3 to C5"]["r2_to"]["value"] - (1 - 0.01 / 6)) < 1e-12
    return "pass"


def stale_lock_checks(pos):
    dev = [i for i in fpn.registry()[1] if i in (504000, 82085, 342128)]
    good = {"kind": "fcos_fpn_route_gap_eval_lock", **lock_payload("development", dev, pos)}
    validate(good, pos)
    refused = {}
    for name, edit in {
        "code": lambda d: d["pins"]["code_sha256"].update({"research/fcos_fpn_route_gap.py": "0" * 64}),
        "weights": lambda d: d["pins"].update(weights_sha256="0" * 64),
        "native_sweep": lambda d: d["pins"]["native_sweep"].update(shards_sha256="0" * 64),
        "c4_replay": lambda d: d["pins"]["c4_replay"].update(score_sha256="0" * 64),
        "development_run": lambda d: d["pins"]["development_route_gap"].update(score_sha256="0" * 64),
        "registration": lambda d: d["pins"]["registration"].update(sha256="0" * 64),
        "offsets": lambda d: d["settings"].update(offsets=[[-4, 0], [0, 0], [4, 0]]),
        "primary": lambda d: d["settings"]["primary"].update(to="c5+c3+c4"),
        "cohort": lambda d: d["cohort"]["eligible"].pop(),
    }.items():
        bad = json.loads(json.dumps(good))
        edit(bad)
        try:
            validate(bad, pos)
            refused[name] = False
        except SystemExit:
            refused[name] = True
    assert all(refused.values()), refused
    for ids, fixture in ((dev, "evaluation"), ([fpn.registry()[0][0]], "development")):
        try:
            sse.check_split(fixture, ids, pos)
            raise AssertionError("split guard accepted bad IDs")
        except SystemExit:
            pass
    return {"refused": refused, "images_opened": len(sse.OPENED)}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "lock", "trace", "score"))
    ap.add_argument("--tag")
    ap.add_argument("--lock")
    ap.add_argument("--fixture", choices=("evaluation", "development"), default="evaluation", help="lock only")
    ap.add_argument("--ids", type=int, nargs="+", help="development fixture only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", default=str(OUT), help="output root (tests only)")
    args = ap.parse_args()
    root = Path(args.root)
    _, _, pos, _ = pilot.coco_and_order()
    if args.stage == "test":
        print(json.dumps({"synthetic": rg.synthetic_checks(), "scoring": scoring_fixture(),
                          "stale_lock": stale_lock_checks(pos)}))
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
            ids = [i for i in fpn.registry()[1] if i in set(args.ids)]
        with sse.no_images():
            payload = {"kind": "fcos_fpn_route_gap_eval_lock", "created": pilot.now(),
                       **lock_payload(args.fixture, ids, pos)}
        path = root / f"lock__{args.tag}.json"
        pilot.write_new(path, payload)
        c = payload["cohort"]
        print(f"Wrote {path} ({payload['fixture']}: {len(ids)} images; eligible {c['eligible_counts']} on "
              f"{c['images_with_eligible']} images); no image opened", flush=True)
        return
    out = root / f"trace__{args.tag}"
    if args.stage == "score":
        man = json.loads((out / "manifest.json").read_text())
        lock_file = pilot.REPO / man["lock"] if not Path(man["lock"]).is_absolute() else Path(man["lock"])
        if man["code_sha256"] != code_hashes() or pilot.sha(lock_file) != man["lock_sha256"]:
            raise SystemExit("Code or lock changed since this trace; retrace under a fresh tag")
        lock = read_lock(lock_file)
        validate(lock, pos)
        records = [pilot.read_gz(out / "shards" / f"image_{i}.json.gz") for i in lock["image_ids"]]
        res = score(records, lock)
        if lock["fixture"] == "development":
            res["development_records_identical"] = {"images": len(records), "identical": sum(
                pilot.read_gz(DEV_RUN / "shards" / f"image_{r['image_id']}.json.gz") == r for r in records)}
        write_report(out, res, lock, man)
        rg.write_cases(out, records)
        pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(out / "manifest.json"),
                                             "shards_sha256": digest_of_shards(out)})
        print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)
        return
    if not args.lock:
        raise SystemExit("--lock is required")
    lock_file = Path(args.lock).resolve()
    lock = read_lock(lock_file)
    if args.device != lock["settings"]["device"]:
        raise SystemExit(f"The lock fixes device {lock['settings']['device']}")
    checked = validate(lock, pos)
    if args.dry_run:
        print(json.dumps({"stage": "trace", "lock": str(lock_file), "fixture": lock["fixture"],
                          "images": len(lock["image_ids"]), "eligible": lock["cohort"]["eligible_counts"], **checked,
                          "images_opened": len(sse.OPENED)}), flush=True)
        if sse.OPENED:
            raise SystemExit("Dry run opened an image")
        return
    rel = lambda p: pilot.rel(p) if str(p).startswith(str(pilot.REPO)) else str(p)
    man = {"stage": "trace", "label": LABEL, "fixture": lock["fixture"], "lock": rel(lock_file),
           "lock_sha256": pilot.sha(lock_file), "image_ids": lock["image_ids"], "device": args.device,
           "code_sha256": code_hashes()}
    path = out / "manifest.json"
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
    start = time.time()
    ids = lock["image_ids"]
    with use_fixture(lock["fixture"]):
        for i, iid in enumerate(ids, 1):
            p = shards / f"image_{iid}.json.gz"
            if not p.exists():
                with torch.inference_mode():
                    pilot.write_gz(p, rg.measure(model, coco, device, iid))
            if i % 10 == 0 or i == len(ids):
                print(f"[{i}/{len(ids)}] trace {time.time() - start:.0f}s", flush=True)
    print(f"Traced {len(ids)} images; score with: score --tag {args.tag}"
          + (f" --root {root}" if root != OUT else ""), flush=True)


if __name__ == "__main__":
    main()
