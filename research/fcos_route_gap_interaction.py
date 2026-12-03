"""Signed C3 × C4 interaction in the saved FCOS route-gap replay, and how much interaction scoring adds.

Records-only secondary analysis of the locked retrospective route-gap trace (`fcos_fpn_route_gap_eval/trace__v1`),
joined to the native scale × translation records (`fcos_scale_shift_eval/evaluation__v1`) for recipient
centerness. No model is loaded and no image is opened. The analysis was not prespecified in either lock; it is
descriptive.

Paired-interaction method adapted from `research/pairwise_interaction.py`. C5 is the common baseline. On the
identical candidate keys of each replay row (one person, one offset, one recipient direction):

    interaction = joint(C5+C3+C4) − (C5+C3) − (C5+C4) + C5          on raw person logits
    additive    = (C5+C3) + (C5+C4) − C5                            additive-logit prediction of the joint arm

so observed joint − additive = interaction exactly. With recipient centerness logit t held fixed (detection
replays preserve centerness), the engine score is g(z) = sqrt(sigmoid(z) · sigmoid(t)). Then

    score interaction        = g(joint) − g(C5+C3) − g(C5+C4) + g(C5)
                             = [g(joint) − g(additive)]  +  [g(additive) − g(C5+C3) − g(C5+C4) + g(C5)]
                               observed − additive score     nonlinearity term: nonzero even when logits add

C3 does not feed P4, so on P4 candidates the C3 arms equal their C3-free counterparts and every quantity is
exactly zero; this is asserted bitwise. Main tables therefore use P3 candidates.

Threshold disagreements at 0.50 (score ≥ 0.50 counts as above) compare the observed joint arm with the additive
prediction per candidate. They are candidate threshold crossings, not detection outcomes: the additive
prediction has no detection replay, and final outcomes also depend on top-k, NMS, the cap and assignment.

Stages: `test` (synthetic checks, no records needed), `run --tag T` (refuses an existing tag).
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ROUTE = REPO / "research/audit/fcos_fpn_route_gap_eval/trace__v1"
ROUTE_LOCK = REPO / "research/audit/fcos_fpn_route_gap_eval/lock__v1.json"
NATIVE = REPO / "research/audit/fcos_scale_shift_eval/evaluation__v1"
OUT = REPO / "research/audit/fcos_route_gap_interaction"

COHORTS = ("resize_only", "neither")
SIDES = ("small", "large")                       # small: 1.00x recipient, 1.20x donor; large: the reverse
DIRECTION = {"small": "1.00x recipient", "large": "1.20x recipient"}
OFFSETS = ((-8, 0), (0, 0), (8, 0))
LEVELS = {0: "P3", 1: "P4"}
ARM = {"base": "c5", "c3": "c5+c3", "c4": "c5+c4", "joint": "c5+c3+c4"}
OP = 0.50                                        # operating threshold (fcos_mechanism.OP), score >= OP is above
BOOT, SEED = 5000, 17                            # repository image-bootstrap convention
TOL_SCORE = 1e-6                                 # saved float32 engine score versus float64 formula


# ------------------------------------------------------------------------------------------------ io
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_gz(path):
    with gzip.open(path, "rt") as fh:
        return json.load(fh)


def shard_digest(run_dir):
    """Same construction as phase_engine.store.digest_of_shards for a run with only shards/."""
    h = hashlib.sha256()
    for p in sorted((Path(run_dir) / "shards").glob("*.json.gz")):
        h.update(f"shards/{p.name}".encode())
        h.update(sha(p).encode())
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


# ------------------------------------------------------------------------------------------------ scoring formula
def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


def engine_score(cls, ctr):
    """torchvision FCOS postprocess score: sqrt(sigmoid(class logit) * sigmoid(centerness logit))."""
    return np.sqrt(sigmoid(cls) * sigmoid(ctr))


def terms(base, c3, c4, joint, ctr=None):
    """Interaction terms for aligned candidate arrays. ctr=None returns the logit terms only."""
    base, c3, c4, joint = (np.asarray(v, dtype=np.float64) for v in (base, c3, c4, joint))
    add = c3 + c4 - base
    out = {"additive": add, "interaction": joint - c3 - c4 + base,
           "joint_effect": joint - base, "c3_effect": c3 - base, "c4_effect": c4 - base}
    if ctr is not None:
        g = {k: engine_score(v, ctr) for k, v in (("base", base), ("c3", c3), ("c4", c4), ("joint", joint),
                                                  ("additive", add))}
        out.update({f"score_{k}": v for k, v in g.items()})
        out["score_interaction"] = g["joint"] - g["c3"] - g["c4"] + g["base"]
        out["score_obs_minus_add"] = g["joint"] - g["additive"]
        out["score_nonlinearity"] = g["additive"] - g["c3"] - g["c4"] + g["base"]
        out["above_joint"] = g["joint"] >= OP
        out["above_additive"] = g["additive"] >= OP
    return out


def score_curvature(z, ctr):
    """Second derivative of g in z: sqrt(sigmoid(t)) * 1/4 * sqrt(s) (1 - s) (1 - 3 s), s = sigmoid(z)."""
    s = sigmoid(z)
    return np.sqrt(sigmoid(ctr)) * 0.25 * np.sqrt(s) * (1 - s) * (1 - 3 * s)


# ------------------------------------------------------------------------------------------------ join and checks
def native_cells(arm):
    """Every native recipient cell a scale × translation arm saved, keyed (level, loc)."""
    cells = {}
    pool = arm["fixed"] + arm["mapped"] + [arm["nbhd"]["best"]] + ([arm["winner"]] if "winner" in arm else [])
    for c in pool:
        k = (c["level"], c["loc"])
        if k in cells and (cells[k]["logit"], cells[k]["ctr"]) != (c["logit"], c["ctr"]):
            raise RuntimeError(f"Native arm stores conflicting values for cell {k}")
        cells[k] = c
    return cells


def native_arm(person, scale, dx, dy):
    found = [a for a in person["arms"] if math.isclose(a["arm"][0], scale, abs_tol=1e-9)
             and a["arm"][1] == dx and a["arm"][2] == dy]
    if len(found) != 1:
        raise RuntimeError(f"Expected one native arm for scale {scale} offset ({dx},{dy}), found {len(found)}")
    return found[0]


def join_image(route, native, checks, scales=None):
    """Verify one image's route-gap rows against its native record; return candidate dicts.

    Raises on any alignment, direction, offset or identity failure. Missing recipient centerness is not a failure:
    the candidate is returned with ctr None and counted."""
    iid = route["image_id"]
    if native["image_id"] != iid:
        raise RuntimeError(f"Image mismatch {iid} vs {native['image_id']}")
    persons = {p["ann_id"]: p for p in native["persons"]}
    if scales is None:
        all_scales = sorted({a["arm"][0] for p in native["persons"] for a in p.get("arms", [])})
        if len(all_scales) != 2 or not math.isclose(all_scales[0], 1.0):
            raise RuntimeError(f"Unexpected native scales {all_scales}")
        scales = {"small": all_scales[0], "large": all_scales[1]}
    other = {"small": "large", "large": "small"}
    by_unit = defaultdict(dict)
    for row in route["rows"]:
        unit = (row["ann_id"], row["dx"], row["dy"])
        if row["side"] not in SIDES or row["side"] in by_unit[unit]:
            raise RuntimeError(f"Bad or duplicate side in {iid} {unit}")
        if (row["dx"], row["dy"]) not in OFFSETS:
            raise RuntimeError(f"Offset {(row['dx'], row['dy'])} outside the replayed set")
        by_unit[unit][row["side"]] = row
    cands = []
    for (aid, dx, dy), sides in sorted(by_unit.items()):
        p = persons.get(aid)
        if p is None or not p["eligible"]:
            raise RuntimeError(f"Route row {iid}/{aid} has no eligible native person")
        if set(sides) != set(SIDES):
            raise RuntimeError(f"{iid}/{aid} ({dx},{dy}) lacks a recipient direction")
        arms = {s: native_arm(p, scales[s], dx, dy) for s in SIDES}
        cells = {s: native_cells(arms[s]) for s in SIDES}
        # Candidate keys: the 1.00x-mapped member cells at P3/P4, identical in both directions.
        expect = sorted({(c["level"], c["loc"]) for c in arms["small"]["mapped"] if c["level"] in LEVELS})
        for side, row in sides.items():
            keys = [tuple(k) for k in row["keys"]]
            if keys != expect:
                raise RuntimeError(f"{iid}/{aid} ({dx},{dy}) {side}: keys differ from the native mapped cells")
            n = len(keys)
            for name in ("recipient", "donor", *row["arms"]):
                v = row[name] if name in ("recipient", "donor") else row["arms"][name]
                if len(v) != n:
                    raise RuntimeError(f"{iid}/{aid} {side}: arm {name} is not aligned with the keys")
            if row["outcome"] != p["outcome"]:
                raise RuntimeError(f"{iid}/{aid}: cohort {row['outcome']} vs native {p['outcome']}")
            if row["arms"]["noop"] != row["recipient"]:
                raise RuntimeError(f"{iid}/{aid} {side}: no-op arm differs from recipient logits")
        a, b = sides["small"], sides["large"]
        if a["recipient"] != b["donor"] or a["donor"] != b["recipient"]:
            raise RuntimeError(f"{iid}/{aid} ({dx},{dy}): recipient and donor are not swapped between directions")
        for side, row in sides.items():
            rc, dc = cells[side], cells[other[side]]
            for i, k in enumerate(expect):
                if k in rc:
                    checks["recipient_logit_joined"] += 1
                    if rc[k]["logit"] != row["recipient"][i]:
                        raise RuntimeError(f"{iid}/{aid} {side} {k}: recipient logit differs from native "
                                           f"{DIRECTION[side]} arm")
                    err = abs(float(engine_score(rc[k]["logit"], rc[k]["ctr"])) - rc[k]["score"])
                    checks["native_score_formula_max_err"] = max(checks["native_score_formula_max_err"], err)
                    if err > TOL_SCORE:
                        raise RuntimeError(f"Saved native score disagrees with the FCOS formula by {err:g}")
                if k in dc:
                    checks["donor_logit_joined"] += 1
                    if dc[k]["logit"] != row["donor"][i]:
                        raise RuntimeError(f"{iid}/{aid} {side} {k}: donor logit differs from the opposite scale")
                if k in rc and k in dc and rc[k]["logit"] != dc[k]["logit"]:
                    checks["direction_informative_keys"] += 1
            ar = row["arms"]
            for i, (level, loc) in enumerate(expect):
                if level == 1 and not (ar["c3"][i] == ar["noop"][i] and ar["c5+c3"][i] == ar["c5"][i]
                                       and ar["c5+c3+c4"][i] == ar["c5+c4"][i]):
                    raise RuntimeError(f"{iid}/{aid} {side}: C3 changed a P4 logit")
                c = rc.get((level, loc))
                cands.append({"image_id": iid, "ann_id": aid, "outcome": row["outcome"], "side": side,
                              "dx": dx, "dy": dy, "level": level, "loc": loc,
                              "recipient": row["recipient"][i], "donor": row["donor"][i],
                              **{k: ar[v][i] for k, v in ARM.items()},
                              "ctr": None if c is None else c["ctr"]})
            checks["rows"] += 1
    return cands


def row_sse(row):
    d = np.asarray(row["donor"])
    out = {"candidates": len(d), "zero_sse": float(np.square(np.asarray(row["recipient"]) - d).sum())}
    for a in ARM.values():
        out[f"{a}_sse"] = float(np.square(np.asarray(row["arms"][a]) - d).sum())
    return out


def check_cases(records, cases_path, checks):
    """The rows read here reproduce the route-gap scorer's saved per-row SSE (cases.csv)."""
    saved = {}
    with open(cases_path) as fh:
        for r in csv.DictReader(fh):
            saved[int(r["image_id"]), int(r["ann_id"]), int(r["dx"]), int(r["dy"]), r["side"]] = r
    seen = 0
    for rec in records:
        for row in rec["rows"]:
            s = saved[rec["image_id"], row["ann_id"], row["dx"], row["dy"], row["side"]]
            for k, v in row_sse(row).items():
                if not math.isclose(float(s[k]), v, rel_tol=1e-12, abs_tol=1e-12):
                    raise RuntimeError(f"cases.csv {k} differs for {rec['image_id']}/{row['ann_id']}")
            seen += 1
    if seen != len(saved):
        raise RuntimeError(f"cases.csv has {len(saved)} rows, shards {seen}")
    checks["cases_rows_reproduced"] = seen


# ------------------------------------------------------------------------------------------------ table
def build(cands):
    """Columnar arrays plus every derived term. Score terms are NaN where centerness is missing."""
    t = {k: np.array([c[k] for c in cands]) for k in ("image_id", "ann_id", "dx", "dy", "level", "loc")}
    t["outcome"] = np.array([c["outcome"] for c in cands])
    t["side"] = np.array([c["side"] for c in cands])
    for k in ("recipient", "donor", *ARM):
        t[k] = np.array([c[k] for c in cands], dtype=np.float64)
    t["scored"] = np.array([c["ctr"] is not None for c in cands])
    t["ctr"] = np.array([np.nan if c["ctr"] is None else c["ctr"] for c in cands], dtype=np.float64)
    lt = terms(t["base"], t["c3"], t["c4"], t["joint"])
    t.update(lt)
    st = terms(t["base"], t["c3"], t["c4"], t["joint"], np.where(t["scored"], t["ctr"], 0.0))
    for k, v in st.items():
        if k.startswith("score_") or k.startswith("above_"):
            t[k] = np.where(t["scored"], v, np.nan) if v.dtype.kind == "f" else (v & t["scored"])
    return t


# Per-candidate sum columns; statistics are ratios of pooled sums, resampled by image.
def columns(t):
    I, J = t["interaction"], t["joint_effect"]
    d, r = t["donor"], t["recipient"]
    m = t["scored"].astype(float)
    z = lambda v: np.where(t["scored"], v, 0.0)
    cols = {"n": np.ones_like(I), "I": I, "absI": np.abs(I), "I2": I ** 2, "J2": J ** 2,
            "C32": t["c3_effect"] ** 2, "C42": t["c4_effect"] ** 2, "Z2": (d - r) ** 2,
            "EJ2": (d - t["joint"]) ** 2, "EA2": (d - t["additive"]) ** 2, "EB2": (d - t["base"]) ** 2,
            "ns": m, "Is": z(I), "absIs": z(np.abs(I)), "I2s": z(I ** 2)}
    for k, v in (("S", "score_interaction"), ("D", "score_obs_minus_add"), ("N", "score_nonlinearity")):
        x = z(t[v])
        cols[k], cols[f"abs{k}"], cols[f"{k}2"] = x, np.abs(x), x ** 2
    cols["up"] = (t["above_joint"] & ~t["above_additive"]).astype(float)
    cols["down"] = (~t["above_joint"] & t["above_additive"] & t["scored"]).astype(float)
    cols["aboveJ"] = t["above_joint"].astype(float)
    cols["aboveA"] = t["above_additive"].astype(float)
    return cols


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


LOGIT_STATS = {
    "mean": lambda s: div(s["I"], s["n"]),
    "mean_abs": lambda s: div(s["absI"], s["n"]),
    "rms": lambda s: np.sqrt(div(s["I2"], s["n"])),
    "rms_joint_effect": lambda s: np.sqrt(div(s["J2"], s["n"])),
    "rms_c3_effect": lambda s: np.sqrt(div(s["C32"], s["n"])),
    "rms_c4_effect": lambda s: np.sqrt(div(s["C42"], s["n"])),
    "rms_ratio_to_joint_effect": lambda s: np.sqrt(div(s["I2"], s["J2"])),
    "additive_r2_for_joint_effect": lambda s: 1 - div(s["I2"], s["J2"]),
    "r2_native_c5": lambda s: 1 - div(s["EB2"], s["Z2"]),
    "r2_native_joint": lambda s: 1 - div(s["EJ2"], s["Z2"]),
    "r2_native_additive": lambda s: 1 - div(s["EA2"], s["Z2"]),
    "r2_native_joint_minus_additive": lambda s: div(s["EA2"] - s["EJ2"], s["Z2"]),
}
SCORE_STATS = {
    "coverage": lambda s: div(s["ns"], s["n"]),
    "logit_mean": lambda s: div(s["Is"], s["ns"]),
    "logit_mean_abs": lambda s: div(s["absIs"], s["ns"]),
    "logit_rms": lambda s: np.sqrt(div(s["I2s"], s["ns"])),
    **{f"{name}_{stat}": f for name, k in (("score_interaction", "S"), ("obs_minus_add", "D"),
                                           ("nonlinearity", "N"))
       for stat, f in (("mean", lambda s, k=k: div(s[k], s["ns"])),
                       ("mean_abs", lambda s, k=k: div(s[f"abs{k}"], s["ns"])),
                       ("rms", lambda s, k=k: np.sqrt(div(s[f"{k}2"], s["ns"]))))},
}


def summarize(t, cols, mask, boot=True):
    names = list(cols)
    img = t["image_id"][mask]
    images = np.unique(img)
    res = {"candidates": int(mask.sum()), "images": int(len(images)),
           "people": int(len({(a, b) for a, b in zip(t["image_id"][mask], t["ann_id"][mask])})),
           "rows": int(len({tuple(x) for x in zip(t["image_id"][mask], t["ann_id"][mask], t["dx"][mask],
                                                   t["dy"][mask], t["side"][mask])})),
           "scored_candidates": int(t["scored"][mask].sum())}
    if not len(images):
        return res
    A = np.zeros((len(images), len(names)))
    pos = np.searchsorted(images, img)
    for j, k in enumerate(names):
        np.add.at(A[:, j], pos, cols[k][mask])
    total = dict(zip(names, A.sum(0)))
    draws = None
    if boot:
        idx = np.random.default_rng(SEED).integers(0, len(images), (BOOT, len(images)))
        draws = dict(zip(names, A[idx].sum(1).T))
    for group, stats in (("logit", LOGIT_STATS), ("score", SCORE_STATS)):
        res[group] = {}
        for k, f in stats.items():
            v = float(f(total))
            entry = {"value": v if np.isfinite(v) else None}
            if draws is not None:
                d = np.asarray(f(draws))
                d = d[np.isfinite(d)]
                entry["ci"] = np.percentile(d, (2.5, 97.5)).tolist() if len(d) else None
            res[group][k] = entry
    res["thresholds"] = {"joint_above_additive_below": int(total["up"]),
                         "joint_below_additive_above": int(total["down"]),
                         "joint_above": int(total["aboveJ"]), "additive_above": int(total["aboveA"])}
    return res


# ------------------------------------------------------------------------------------------------ analysis
def analyse(t):
    cols = columns(t)
    res = {"main_p3": {}, "pooled_p3p4": {}, "by_offset_p3": {}, "by_level": {}, "coverage": {}}
    p3 = t["level"] == 0
    for c in COHORTS:
        for s in SIDES + ("both",):
            m = (t["outcome"] == c) & ((t["side"] == s) if s != "both" else True)
            res["main_p3"][f"{c}|{s}"] = summarize(t, cols, m & p3)
            res["pooled_p3p4"][f"{c}|{s}"] = summarize(t, cols, m)
            if s == "both":
                continue
            for dx, dy in OFFSETS:
                mo = m & p3 & (t["dx"] == dx) & (t["dy"] == dy)
                res["by_offset_p3"][f"{c}|{s}|{dx:+d},{dy:+d}"] = summarize(t, cols, mo, boot=False)
            for lv, name in LEVELS.items():
                ml = m & (t["level"] == lv)
                res["by_level"][f"{c}|{s}|{name}"] = summarize(t, cols, ml, boot=False)
                res["coverage"][f"{c}|{s}|{name}"] = {"candidates": int(ml.sum()),
                                                      "scored": int((ml & t["scored"]).sum())}
    # Replay rows with every candidate scored (sensitivity for the row-level reading of the coverage rule).
    full = defaultdict(lambda: True)
    for key, sc in zip(zip(t["image_id"], t["ann_id"], t["dx"], t["side"]), t["scored"]):
        full[key] &= bool(sc)
    full_mask = np.array([full[k] for k in zip(t["image_id"], t["ann_id"], t["dx"], t["side"])])
    res["fully_scored_rows_p3"] = {}
    for c in COHORTS:
        for s in SIDES:
            m = (t["outcome"] == c) & (t["side"] == s) & p3 & full_mask
            r = summarize(t, cols, m)
            res["fully_scored_rows_p3"][f"{c}|{s}"] = r
    rows = Counter((o, s) for o, s, *_ in set(zip(t["outcome"], t["side"], t["image_id"], t["ann_id"], t["dx"])))
    rows_full = Counter((o, s) for o, s, i, a, d in {(o, s, i, a, d) for o, s, i, a, d, f in
                        zip(t["outcome"], t["side"], t["image_id"], t["ann_id"], t["dx"], full_mask) if f})
    res["row_coverage"] = {f"{c}|{s}": {"rows": rows[c, s], "fully_scored": rows_full[c, s]}
                           for c in COHORTS for s in SIDES}
    ident = np.nanmax(np.abs(t["score_interaction"] - t["score_obs_minus_add"] - t["score_nonlinearity"]))
    ident_logit = float(np.max(np.abs((t["joint"] - t["additive"]) - t["interaction"])))
    near = t["scored"] & ((np.abs(t["score_joint"] - OP) < TOL_SCORE) | (np.abs(t["score_additive"] - OP) < TOL_SCORE))
    res["identities"] = {"score_decomposition_max_err": float(ident), "logit_joint_minus_additive_max_err": ident_logit,
                         "p4_interaction_max_abs": float(np.max(np.abs(t["interaction"][t["level"] == 1]), initial=0)),
                         "p4_score_interaction_max_abs": float(np.nanmax(np.abs(t["score_interaction"][t["level"] == 1]),
                                                                         initial=0)),
                         "candidates_within_tol_of_threshold": int(near.sum())}
    dis = t["scored"] & (t["above_joint"] != t["above_additive"])
    res["disagreements"] = [
        {"image_id": int(t["image_id"][i]), "ann_id": int(t["ann_id"][i]), "outcome": str(t["outcome"][i]),
         "side": str(t["side"][i]), "dx": int(t["dx"][i]), "level": LEVELS[int(t["level"][i])],
         "loc": int(t["loc"][i]), "c5": float(t["base"][i]), "c5+c3": float(t["c3"][i]),
         "c5+c4": float(t["c4"][i]), "joint": float(t["joint"][i]), "additive": float(t["additive"][i]),
         "interaction": float(t["interaction"][i]), "ctr": float(t["ctr"][i]),
         "score_joint": float(t["score_joint"][i]), "score_additive": float(t["score_additive"][i]),
         "direction": "joint above, additive below" if t["above_joint"][i] else "joint below, additive above"}
        for i in np.flatnonzero(dis)]
    # Sign agreement of the nonlinearity term with the local curvature prediction g''(C5) * dC3 * dC4.
    m = t["scored"] & p3 & (np.abs(t["c3_effect"] * t["c4_effect"]) > 0)
    pred = score_curvature(t["base"][m], t["ctr"][m]) * t["c3_effect"][m] * t["c4_effect"][m]
    obs = t["score_nonlinearity"][m]
    res["curvature"] = {"candidates": int(m.sum()), "sign_agreement": float(np.mean(np.sign(pred) == np.sign(obs))),
                        "r2_second_order": float(1 - np.sum((obs - pred) ** 2) / np.sum(obs ** 2))}
    return res


# ------------------------------------------------------------------------------------------------ inputs
def pins():
    man = json.loads((ROUTE / "manifest.json").read_text())
    nman = json.loads((NATIVE / "manifest.json").read_text())
    lock = json.loads(ROUTE_LOCK.read_text())
    if man["lock_sha256"] != sha(ROUTE_LOCK) or rel(REPO / man["lock"]) != rel(ROUTE_LOCK):
        raise RuntimeError("Route-gap trace does not name this lock")
    if man["fixture"] != "evaluation" or nman["fixture"] != "evaluation":
        raise RuntimeError("Expected the locked evaluation fixture")
    ids = man["image_ids"]
    if set(ids) != set(nman["image_ids"]) or ids != lock["image_ids"] or len(ids) != len(set(ids)):
        raise RuntimeError("Route-gap, lock and native image IDs disagree")
    sp = lock["split"]
    if (sp["tuning_overlap"], sp["dev_overlap"], sp["sealed_overlap"]) != (0, 0, 0) or sp["slice"] != [500, 1500]:
        raise RuntimeError(f"Locked split check not clean: {sp}")
    files = {rel(p): sha(p) for p in (ROUTE / "manifest.json", ROUTE / "score.json", ROUTE / "cases.csv",
                                      ROUTE_LOCK, NATIVE / "manifest.json", NATIVE / "score.json")}
    return ids, {"files": files, "route_shards_sha256": shard_digest(ROUTE), "native_shards_sha256": shard_digest(NATIVE),
                 "split": sp, "route_lock_sha256": man["lock_sha256"], "native_lock": nman["lock"]}


def load(ids):
    route, native = [], {}
    names = {p.name for p in (ROUTE / "shards").glob("*.json.gz")}
    if names != {f"image_{i}.json.gz" for i in ids}:
        raise RuntimeError("Route-gap shards do not match the registered IDs")
    for iid in sorted(ids):
        r = read_gz(ROUTE / "shards" / f"image_{iid}.json.gz")
        if r["image_id"] != iid:
            raise RuntimeError(f"Shard {iid} names image {r['image_id']}")
        route.append(r)
        if r["rows"]:
            native[iid] = read_gz(NATIVE / "shards" / f"image_{iid}.json.gz")
    return route, native


# ------------------------------------------------------------------------------------------------ output
CSV_FIELDS = ("image_id", "ann_id", "outcome", "side", "recipient_scale", "dx", "dy", "level", "loc",
              "recipient", "donor", "c5", "c5+c3", "c5+c4", "joint", "additive", "interaction",
              "joint_effect", "c3_effect", "c4_effect", "ctr", "scored",
              "score_c5", "score_c5+c3", "score_c5+c4", "score_joint", "score_additive",
              "score_interaction", "score_obs_minus_add", "score_nonlinearity",
              "above_joint", "above_additive", "threshold_disagreement")


def write_candidates(path, t):
    src = {"c5": "base", "c5+c3": "c3", "c5+c4": "c4", "score_c5": "score_base", "score_c5+c3": "score_c3",
           "score_c5+c4": "score_c4"}
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CSV_FIELDS)
    for i in range(len(t["image_id"])):
        sc = bool(t["scored"][i])
        row = []
        for f in CSV_FIELDS:
            if f == "recipient_scale":
                v = "1.00" if t["side"][i] == "small" else "1.20"
            elif f == "level":
                v = LEVELS[int(t["level"][i])]
            elif f == "threshold_disagreement":
                v = int(t["above_joint"][i] != t["above_additive"][i]) if sc else ""
            else:
                x = t[src.get(f, f)][i]
                if f in ("above_joint", "above_additive", "scored"):
                    v = int(x) if (sc or f == "scored") else ""
                elif isinstance(x, (np.floating, float)):
                    v = "" if np.isnan(x) else repr(float(x))
                else:
                    v = x.item() if hasattr(x, "item") else x
            row.append(v)
        w.writerow(row)
    with gzip.GzipFile(path, "wb", mtime=0) as fh:
        fh.write(buf.getvalue().encode())


def ci(e, f="{:+.4f}"):
    if e is None or e.get("value") is None:
        return "—"
    s = f.format(e["value"])
    if e.get("ci"):
        s += " [" + ", ".join(f.format(x) for x in e["ci"]) + "]"
    return s


def write_report(out, res, man):
    L = ["# FCOS route-gap C3 × C4 interaction (records only)", "",
         "Locked retrospective follow-up on previously scored images. This records-only secondary analysis of "
         "`fcos_fpn_route_gap_eval/trace__v1` was not prespecified in either lock, so it is descriptive. No model was "
         "loaded and no image was opened. Recipient centerness comes from the native scale × translation records "
         "(`fcos_scale_shift_eval/evaluation__v1`).", "",
         "With C5 as the common baseline, on the identical candidate keys of each replay row (one person, one "
         "offset, one recipient direction): interaction = joint(C5+C3+C4) − (C5+C3) − (C5+C4) + C5 on raw person "
         "logits. The additive prediction for the joint arm is (C5+C3) + (C5+C4) − C5, so observed − additive equals "
         "the interaction. Scores use the FCOS engine formula sqrt(sigmoid(person logit) · sigmoid(centerness)) with "
         "recipient centerness fixed, as in the detection replays. Intervals are 95% percentile bootstraps over "
         f"contributing images ({BOOT} draws, seed {SEED}); candidates are pooled within each resample.", "",
         "C3 does not feed P4. On every P4 candidate the C3 arms were bitwise equal to their C3-free counterparts, "
         "so every P4 interaction term is exactly 0. **Main tables use P3 candidates**; pooled P3+P4 values are "
         "given for comparison with the route-gap report.", ""]
    ids = res["identities"]
    ch = man["checks"]
    L += ["## Checks before scoring", "",
          f"- Rows: {ch['rows']} replay rows from {ch['images_with_rows']} images; every row reproduced the route-gap "
          f"scorer's saved per-row SSE in `cases.csv` ({ch['cases_rows_reproduced']} rows).",
          "- Candidate alignment: in every row the keys are unique and equal the person's 1.00×-mapped P3/P4 member "
          "cells in the native record. They are identical in both recipient directions, and every arm is aligned "
          "with them.",
          f"- Recipient direction: recipient logits equal the native arm at the recipient scale and offset "
          f"({ch['recipient_logit_joined']} joined candidates, exact), donor logits equal the opposite scale "
          f"({ch['donor_logit_joined']} joined, exact), and the two directions swap recipient and donor exactly. The "
          f"two scales differ at {ch['direction_informative_keys']} of these keys, so the check can tell the "
          "directions apart. The no-op arm equals the recipient logits everywhere.",
          "- Offsets: (−8,0), (0,0) and (+8,0) only, each joined to the native arm with the same [scale, dx, dy]. "
          "Identity: every row's person is eligible in the native record with the same cohort label.",
          f"- Saved native scores equal the formula within {ch['native_score_formula_max_err']:.2e}. Score "
          f"decomposition identity holds within {ids['score_decomposition_max_err']:.1e}. P4 maximum |interaction| is "
          f"{ids['p4_interaction_max_abs']:g}, and {ids['candidates_within_tol_of_threshold']} candidates lie within "
          f"{TOL_SCORE:g} of the 0.50 threshold.", ""]

    def tbl(section, title, rows_fn, head):
        L.extend([f"## {title}", "", head, "| " + " | ".join("---" if i < 2 else "---:" for i in range(head.count('|') - 1)) + " |"])
        for c in COHORTS:
            for s in SIDES + ("both",):
                key = f"{c}|{s}"
                if key in res[section]:
                    L.append(rows_fn(c, s, res[section][key]))
        L.append("")

    lab = lambda s: DIRECTION.get(s, "both directions")
    tbl("main_p3", "Raw-logit interaction on P3 candidates",
        lambda c, s, r: f"| {c} | {lab(s)} | {r['candidates']} / {r['rows']} / {r['people']} / {r['images']} | "
                        f"{ci(r['logit']['mean'])} | {ci(r['logit']['mean_abs'], '{:.4f}')} | "
                        f"{ci(r['logit']['rms'], '{:.4f}')} | {ci(r['logit']['rms_joint_effect'], '{:.3f}')} | "
                        f"{ci(r['logit']['rms_ratio_to_joint_effect'], '{:.3f}')} |",
        "| Cohort | Recipient | Candidates / rows / people / images | Signed mean | Mean abs | RMS | "
        "RMS joint effect (joint − C5) | RMS interaction / RMS joint effect |")
    tbl("main_p3", "Main effects on P3 candidates (RMS, logits)",
        lambda c, s, r: f"| {c} | {lab(s)} | {ci(r['logit']['rms_c3_effect'], '{:.4f}')} | "
                        f"{ci(r['logit']['rms_c4_effect'], '{:.4f}')} | {ci(r['logit']['rms'], '{:.4f}')} |",
        "| Cohort | Recipient | C3 added to C5 | C4 added to C5 | Interaction |")
    tbl("main_p3", "Additive prediction versus observed joint arm (P3)",
        lambda c, s, r: f"| {c} | {lab(s)} | {ci(r['logit']['additive_r2_for_joint_effect'], '{:.4f}')} | "
                        f"{ci(r['logit']['r2_native_c5'], '{:.3f}')} | {ci(r['logit']['r2_native_joint'], '{:.4f}')} | "
                        f"{ci(r['logit']['r2_native_additive'], '{:.4f}')} | "
                        f"{ci(r['logit']['r2_native_joint_minus_additive'], '{:+.4f}')} |",
        "| Cohort | Recipient | Additive R² for the joint effect | R² vs native change: C5 | Observed joint | "
        "Additive | Joint − additive |")
    L += ["Additive R² for the joint effect is 1 − Σ(joint − additive)² / Σ(joint − C5)². R² against native change "
          "scores each arm against the native donor − recipient person logit, as in the route-gap report.", ""]
    tbl("pooled_p3p4", "Pooled P3+P4 candidates (P4 contributes exact zeros)",
        lambda c, s, r: f"| {c} | {lab(s)} | {r['candidates']} | {ci(r['logit']['mean'])} | "
                        f"{ci(r['logit']['mean_abs'], '{:.4f}')} | {ci(r['logit']['rms'], '{:.4f}')} | "
                        f"{ci(r['logit']['r2_native_joint'], '{:.4f}')} | {ci(r['logit']['r2_native_additive'], '{:.4f}')} |",
        "| Cohort | Recipient | Candidates | Signed mean | Mean abs | RMS | R² native: joint | R² native: additive |")
    L += ["## By offset (P3, descriptive)", "",
          "| Cohort | Recipient | Offset | Candidates | Signed mean | Mean abs | RMS | RMS / joint effect | "
          "Score interaction RMS | Observed − additive score RMS | Nonlinearity RMS | Crossings up / down |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, r in res["by_offset_p3"].items():
        c, s, o = key.split("|")
        lg, sc, th = r["logit"], r["score"], r["thresholds"]
        L.append(f"| {c} | {lab(s)} | {o} | {r['candidates']} | {lg['mean']['value']:+.4f} | "
                 f"{lg['mean_abs']['value']:.4f} | {lg['rms']['value']:.4f} | {lg['rms_ratio_to_joint_effect']['value']:.3f} | "
                 f"{sc['score_interaction_rms']['value']:.5f} | {sc['obs_minus_add_rms']['value']:.5f} | "
                 f"{sc['nonlinearity_rms']['value']:.5f} | {th['joint_above_additive_below']} / "
                 f"{th['joint_below_additive_above']} |")
    L += ["", "## By pyramid level (descriptive)", "",
          "| Cohort | Recipient | Level | Candidates | Signed mean | Mean abs | RMS | RMS joint effect |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, r in res["by_level"].items():
        c, s, lv = key.split("|")
        lg = r["logit"]
        L.append(f"| {c} | {lab(s)} | {lv} | {r['candidates']} | {lg['mean']['value']:+.4f} | "
                 f"{lg['mean_abs']['value']:.4f} | {lg['rms']['value']:.4f} | {lg['rms_joint_effect']['value']:.3f} |")
    L += ["", "## Scoring: logit interaction, score interaction, and the nonlinearity term (P3, scored candidates)", "",
          "Every quantity in a row uses the same scored candidates. Score interaction = observed − additive score + "
          "nonlinearity term, exactly. The nonlinearity term is the score interaction that additive logits would "
          "produce.", "",
          "| Cohort | Recipient | Scored / candidates | Logit interaction RMS | Score interaction: mean | RMS | "
          "Observed − additive score: mean | RMS | Nonlinearity: mean | RMS |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c in COHORTS:
        for s in SIDES + ("both",):
            r = res["main_p3"][f"{c}|{s}"]
            sc = r["score"]
            L.append(f"| {c} | {lab(s)} | {r['scored_candidates']} / {r['candidates']} | "
                     f"{ci(sc['logit_rms'], '{:.4f}')} | {ci(sc['score_interaction_mean'], '{:+.5f}')} | "
                     f"{ci(sc['score_interaction_rms'], '{:.5f}')} | {ci(sc['obs_minus_add_mean'], '{:+.5f}')} | "
                     f"{ci(sc['obs_minus_add_rms'], '{:.5f}')} | {ci(sc['nonlinearity_mean'], '{:+.5f}')} | "
                     f"{ci(sc['nonlinearity_rms'], '{:.5f}')} |")
    cv = res["curvature"]
    L += ["", f"The nonlinearity term follows the local curvature of the score: g''(C5) · (C3 effect) · (C4 effect) "
          f"has the same sign on {cv['sign_agreement']:.1%} of {cv['candidates']} P3 candidates and second-order R² "
          f"{cv['r2_second_order']:.3f}. g'' is negative when sigmoid(logit) > 1/3, so the sign depends on the "
          "candidate's logit as well as on whether C3 and C4 push in the same direction.", ""]
    L += ["## Candidate threshold disagreements at 0.50 (scored candidates)", "",
          "Observed joint arm versus the additive-logit prediction, per candidate. These are candidate threshold "
          "crossings, not detection outcomes. The additive prediction has no detection replay, and a final detection "
          "also depends on per-level top-k, NMS, the cap and assignment.", "",
          "| Cohort | Recipient | Level | Scored candidates | Joint ≥ 0.50, additive < 0.50 | Joint < 0.50, additive ≥ 0.50 | "
          "Joint ≥ 0.50 | Additive ≥ 0.50 |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in COHORTS:
        for s in SIDES:
            for lv in ("P3", "P4"):
                r = res["by_level"][f"{c}|{s}|{lv}"]
                th = r["thresholds"]
                L.append(f"| {c} | {lab(s)} | {lv} | {r['scored_candidates']} | {th['joint_above_additive_below']} | "
                         f"{th['joint_below_additive_above']} | {th['joint_above']} | {th['additive_above']} |")
    if res["disagreements"]:
        L += ["", "| Image | Person | Cohort | Recipient | dx | Level/loc | C5 | C5+C3 | C5+C4 | Joint | Additive | "
              "Ctr | Score joint | Score additive |",
              "| ---: | ---: | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for d in res["disagreements"]:
            L.append(f"| {d['image_id']} | {d['ann_id']} | {d['outcome']} | {lab(d['side'])} | {d['dx']:+d} | "
                     f"{d['level']}/{d['loc']} | {d['c5']:.3f} | {d['c5+c3']:.3f} | {d['c5+c4']:.3f} | "
                     f"{d['joint']:.3f} | {d['additive']:.3f} | {d['ctr']:.3f} | {d['score_joint']:.4f} | "
                     f"{d['score_additive']:.4f} |")
    L += ["", "## Centerness join coverage", "",
          "Recipient centerness comes from the same person's native arm at the recipient scale and offset, using "
          "every cell that record saved (fixed members, mapped members, neighbourhood best, winner). Candidates "
          "without a saved cell are left unscored in the score analysis and kept in the logit analysis.", "",
          "| Cohort | Recipient | Level | Candidates | Scored | Coverage |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for key, v in res["coverage"].items():
        c, s, lv = key.split("|")
        L.append(f"| {c} | {lab(s)} | {lv} | {v['candidates']} | {v['scored']} | {v['scored'] / max(1, v['candidates']):.1%} |")
    L += ["", "| Cohort | Recipient | Replay rows | Rows with every candidate scored |", "| --- | --- | ---: | ---: |"]
    for key, v in res["row_coverage"].items():
        c, s = key.split("|")
        L.append(f"| {c} | {lab(s)} | {v['rows']} | {v['fully_scored']} |")
    L += ["", "Sensitivity: restricting the score analysis to fully scored rows (P3).", "",
          "| Cohort | Recipient | Candidates | Score interaction RMS | Observed − additive RMS | Nonlinearity RMS | "
          "Crossings up / down |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, r in res["fully_scored_rows_p3"].items():
        c, s = key.split("|")
        if "score" not in r:
            continue
        sc, th = r["score"], r["thresholds"]
        L.append(f"| {c} | {lab(s)} | {r['candidates']} | {ci(sc['score_interaction_rms'], '{:.5f}')} | "
                 f"{ci(sc['obs_minus_add_rms'], '{:.5f}')} | {ci(sc['nonlinearity_rms'], '{:.5f}')} | "
                 f"{th['joint_above_additive_below']} / {th['joint_below_additive_above']} |")
    L += ["", "## Files", "", "- `candidates.csv.gz`: one row per candidate with all four arms, the additive prediction, "
          "interaction terms, recipient centerness (blank if not joined), engine scores and threshold flags.",
          "- `score.json`: every table above with intervals. `manifest.json`: input hashes, checks and settings.", ""]
    (out / "report.md").write_text("\n".join(L))


# ------------------------------------------------------------------------------------------------ test
def synthetic_checks():
    res = {}
    # 1. Exactly additive logits still give a nonzero score interaction.
    b, a3, a4 = -1.0, 0.0, 0.0
    j = a3 + a4 - b
    tt = terms([b], [a3], [a4], [j], ctr=[0.0])
    g = lambda z: math.sqrt(1 / (1 + math.exp(-z)) * 0.5)
    hand = g(1.0) - g(0.0) - g(0.0) + g(-1.0)
    res["additive_logit_interaction_zero"] = float(tt["interaction"][0]) == 0.0
    res["additive_score_interaction_nonzero"] = abs(float(tt["score_interaction"][0])) > 1e-3
    res["score_interaction_hand"] = abs(float(tt["score_interaction"][0]) - hand) < 1e-12
    res["obs_minus_add_zero"] = float(tt["score_obs_minus_add"][0]) == 0.0
    res["nonlinearity_equals_score_interaction"] = float(tt["score_nonlinearity"][0]) == float(tt["score_interaction"][0])
    res["synthetic_values"] = {"logits": [b, a3, a4, j], "score_interaction": float(tt["score_interaction"][0])}
    # 2. Second-order curvature: small additive steps, sign flips across sigmoid = 1/3.
    for z0, sign in ((-3.0, +1), (2.0, -1)):
        e = 1e-3
        t2 = terms([z0], [z0 + e], [z0 + e], [z0 + 2 * e], ctr=[0.3])
        pred = float(score_curvature(z0 + e, 0.3)) * e * e      # centered second difference
        res[f"curvature_z{z0:+.0f}"] = (np.sign(t2["score_nonlinearity"][0]) == sign
                                        and abs(t2["score_nonlinearity"][0] - pred) < 1e-3 * abs(pred) + 1e-12)
    # 3. Threshold disagreements in both directions (ctr 2: g >= 0.5 iff logit >= about -0.925).
    t3 = terms([-2.0, -2.0], [-1.5, -1.2], [-1.5, -1.2], [-0.8, -1.1], ctr=[2.0, 2.0])
    res["crossing_up"] = bool(t3["above_joint"][0] and not t3["above_additive"][0])
    res["crossing_down"] = bool(not t3["above_joint"][1] and t3["above_additive"][1])
    # 4. Join on a synthetic image: P3 and P4 keys, one 1.20x centerness missing, then corrupted variants.
    route, native = synthetic_records()
    checks = Counter({"native_score_formula_max_err": 0.0})
    cands = join_image(route, native, checks)
    t = build(cands)
    res["join_candidates"] = len(cands) == 6
    res["join_unscored_one"] = int((~t["scored"]).sum()) == 1
    res["join_p4_zero"] = bool(np.all(t["interaction"][t["level"] == 1] == 0))
    res["join_p3_nonzero"] = bool(np.all(t["interaction"][t["level"] == 0] != 0))
    res["join_direction_informative"] = checks["direction_informative_keys"] > 0
    for name, mutate in CORRUPTIONS.items():
        r2, n2 = synthetic_records()
        mutate(r2, n2)
        try:
            join_image(r2, n2, Counter({"native_score_formula_max_err": 0.0}))
            res[f"refuses_{name}"] = False
        except RuntimeError:
            res[f"refuses_{name}"] = True
    # 5. Bootstrap: one image gives a degenerate interval at the point estimate; summaries run end to end.
    s = summarize(t, columns(t), np.ones(len(cands), bool))
    e = s["logit"]["rms"]
    res["bootstrap_single_image"] = e["ci"] is not None and np.allclose(e["ci"], e["value"])
    res["decomposition_identity"] = bool(np.nanmax(np.abs(t["score_interaction"] - t["score_obs_minus_add"]
                                                          - t["score_nonlinearity"])) < 1e-12)
    res = {k: bool(v) if isinstance(v, (bool, np.bool_)) else v for k, v in res.items()}
    passed = all(v for v in res.values() if isinstance(v, bool))
    return res, passed


def synthetic_records():
    """One image, one person, offset (0,0), two P3 keys and one P4 key; 1.20x arm lacks one P3 key."""
    keys = [(0, 10), (0, 11), (1, 5)]
    small_r = [-1.0, -0.5, -2.0]
    large_r = [-0.4, 0.1, -1.5]
    ctr = {"small": [0.2, 0.4, -0.1], "large": [0.3, 0.5, 0.0]}

    def arms(recv, donor):
        d = np.array(donor) - np.array(recv)
        c5 = np.array(recv) + 0.5 * d
        c3 = np.array([0.1, -0.05, 0.0]) * np.sign(d)          # C3 has no P4 effect
        c4 = 0.3 * d
        inter = np.array([0.02, -0.03, 0.0])
        out = {"noop": list(recv), "c5": c5.tolist(), "c5+c3": (c5 + c3).tolist(), "c5+c4": (c5 + c4).tolist(),
               "c5+c3+c4": (c5 + c3 + c4 + inter).tolist()}
        out["c3"] = (np.array(recv) + c3).tolist()
        return out

    rows = [{"ann_id": 7, "outcome": "resize_only", "dx": 0, "dy": 0, "side": s, "keys": [list(k) for k in keys],
             "recipient": list(r), "donor": list(d), "arms": arms(r, d)}
            for s, r, d in (("small", small_r, large_r), ("large", large_r, small_r))]

    def cell(k, logit, c):
        return {"level": k[0], "loc": k[1], "logit": logit, "ctr": c, "score": float(engine_score(logit, c))}

    def narm(scale, logits, cs, drop=()):
        cells = [cell(k, lg, c) for k, lg, c in zip(keys, logits, cs) if k not in drop]
        return {"arm": [scale, 0, 0], "fixed": cells, "mapped": [cell(k, lg, c) for k, lg, c in zip(keys, logits, cs)]
                if scale == 1.0 else cells, "nbhd": {"best": cells[0]}}

    persons = [{"ann_id": 7, "eligible": True, "outcome": "resize_only",
                "arms": [narm(1.0, small_r, ctr["small"]), narm(1.2, large_r, ctr["large"], drop=((0, 11),))]}]
    return {"image_id": 1, "rows": rows}, {"image_id": 1, "persons": persons}


def _swap_direction(r, n):
    a, b = r["rows"]
    a["side"], b["side"] = "large", "small"


def _p4_c3(r, n):
    r["rows"][0]["arms"]["c5+c3"][2] += 0.1


def _keys(r, n):
    r["rows"][1]["keys"][0] = [0, 12]


def _offset(r, n):
    for row in r["rows"]:
        row["dx"] = 8


def _cohort(r, n):
    n["persons"][0]["outcome"] = "neither"


def _length(r, n):
    r["rows"][0]["arms"]["c5+c4"].pop()


def _unpaired(r, n):
    r["rows"][1]["donor"][0] += 1e-3


CORRUPTIONS = {"swapped_direction": _swap_direction, "c3_changes_p4": _p4_c3, "misaligned_keys": _keys,
               "missing_offset_arm": _offset, "cohort_mismatch": _cohort, "arm_length": _length,
               "unpaired_directions": _unpaired}


# ------------------------------------------------------------------------------------------------ main
def run(tag):
    out = OUT / tag
    if out.exists():
        raise SystemExit(f"{rel(out)} exists; choose a fresh tag")
    syn, passed = synthetic_checks()
    if not passed:
        raise SystemExit(f"Synthetic checks failed: {syn}")
    start = time.time()
    ids, pin = pins()
    route, native = load(ids)
    checks = Counter({"native_score_formula_max_err": 0.0})
    check_cases(route, ROUTE / "cases.csv", checks)
    cands = []
    for r in route:
        if r["rows"]:
            cands += join_image(r, native[r["image_id"]], checks)
    checks["images_with_rows"] = len(native)
    checks["candidates"] = len(cands)
    t = build(cands)
    res = analyse(t)
    saved = json.loads((ROUTE / "score.json").read_text())["cohorts"]
    for c in COHORTS:
        mine = res["pooled_p3p4"][f"{c}|both"]["logit"]["r2_native_joint"]["value"]
        theirs = saved[c]["arms"]["c5+c3+c4"]["r2_vs_zero"]["value"]
        checks[f"route_gap_r2_{c}_abs_diff"] = abs(mine - theirs)
        if abs(mine - theirs) > 1e-9:
            raise RuntimeError(f"Pooled joint R² {mine} does not reproduce the route-gap score {theirs}")
    out.mkdir(parents=True)
    write_candidates(out / "candidates.csv.gz", t)
    score = {"label": "Locked retrospective follow-up on previously scored images; records-only secondary analysis, "
                      "not prespecified", "settings": {"threshold": OP, "bootstrap": BOOT, "seed": SEED,
                                                       "main_population": "P3 candidates",
                                                       "offsets": [list(o) for o in OFFSETS]},
             "synthetic": syn, **res}
    (out / "score.json").write_text(json.dumps(score, indent=1, sort_keys=True))
    code = {rel(__file__): sha(__file__), rel(REPO / "research/pairwise_interaction.py"):
            sha(REPO / "research/pairwise_interaction.py")}
    man = {"stage": "run", "tag": tag, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "inputs": pin,
           "code_sha256": code, "checks": dict(checks), "seconds": round(time.time() - start, 1),
           "images_opened": 0, "model_loaded": False}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    write_report(out, res, man)
    print(f"wrote {rel(out)} ({len(cands)} candidates, {checks['rows']} rows, {man['seconds']} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("test")
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.stage == "test":
        res, passed = synthetic_checks()
        print(json.dumps(res, indent=1))
        print("PASS" if passed else "FAIL")
        raise SystemExit(0 if passed else 1)
    run(a.tag)


if __name__ == "__main__":
    main()
