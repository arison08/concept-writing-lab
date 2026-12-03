"""Which FPN paths, patch extent or GroupNorm account for the C5-route gap in the FCOS scale × translation replay?

Development replay on the 93-image split. For each eligible person in the saved scale × translation run
(`fcos_scale_shift_grid/v1`) and each prespecified horizontal offset (−8, 0, +8 input px), the 1.00x and 1.20x
renders share the identical feature grid. Both recipient directions are replayed. P3 and P4 are split exactly into
their C3, C4 and C5 sources (`fcos_fpn_sources.pyramid_parts`); donor-minus-recipient components are added to the
recipient map on the existing local patch, and the classification head is recomputed for every combination with
recipient GroupNorm moments frozen. Reference arms transfer whole donor levels with frozen or recomputed
GroupNorm, and the local transfer with recomputed GroupNorm. Every arm is scored against the actual native
donor-minus-recipient person-logit change at the mapped candidate cells. P5–P7 are never changed: the candidate
set is the P3/P4 set of the earlier C5 replay.

Stages: `test` (synthetic fixtures, CPU), `trace` (per-image shards, resumable), `score` (report).
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_c5_routing as routing
import fcos_fixed_canvas_zoom as fcz
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_fpn_sources as src
import fcos_mechanism as mech
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_fpn_route_gap"
NATIVE = ssg.OUT / "v1"                 # saved cases, eligibility and members
C4REF = ssg.OUT / "c4_v1"               # previous C5-only replay rows to reproduce
PERSON = pilot.PERSON
LEVELS = (0, 1)                         # P3, P4: the levels the earlier C5 replay covers
SOURCES = ("c3", "c4", "c5")
LOCAL = OrderedDict((("noop", ()), ("c5", ("c5",)), ("c3", ("c3",)), ("c4", ("c4",)), ("c3+c4", ("c3", "c4")),
                     ("c5+c3", ("c5", "c3")), ("c5+c4", ("c5", "c4")), ("c5+c3+c4", ("c5", "c3", "c4"))))
REFERENCE = ("whole_frozen", "whole_native", "local_native")
ARMS = tuple(LOCAL) + REFERENCE
COHORTS = ssg.COHORTS
SIDES = ("small", "large")              # small: 1.00x recipient, 1.20x donor; large: the reverse
PRIMARY = {"cohort": "resize_only", "from": "c5", "to": "c5+c3+c4",
           "statistic": "(SSE_c5 − SSE_c5+c3+c4) / SSE_c5 against native donor − recipient person logits, pooled "
                        "over candidates, offsets and both directions; 95% percentile image bootstrap"}
CONTRASTS = (("add C3+C4 to C5 (primary)", "c5", "c5+c3+c4"), ("add C3 to C5", "c5", "c5+c3"),
             ("add C4 to C5", "c5", "c5+c4"), ("C3+C4 without C5 vs C5", "c5", "c3+c4"),
             ("whole level, frozen GN (extent)", "c5+c3+c4", "whole_frozen"),
             ("native GN on local patch", "c5+c3+c4", "local_native"),
             ("native GN on whole level", "whole_frozen", "whole_native"),
             ("whole level after native GN (extent)", "local_native", "whole_native"))
TOL_FEATURE = src.TOL                   # telescoped components against native pyramid features (fcos_fpn_sources)
TOL_DELTA = 1e-3                        # path deltas versus telescoped or whole-map differences (float32 cancellation)
TOL_LOGIT = 2e-3                        # logits from arithmetically equivalent but reordered replays
TOP = 5


# ------------------------------------------------------------------------------------------------ arms
def route(value, shapes, level):
    """Sequential nearest top-down transport from C5's grid, as in fcos_c5_routing.route."""
    for l in range(1, level - 1, -1):
        value = F.interpolate(value, size=shapes[l], mode="nearest")
    return value


def path_deltas(net, body_r, body_d, shapes, level):
    """Donor − recipient change carried by each FPN source path into one level. Biases cancel, so each path is
    inner-projection difference → nearest top-down transport → unbiased 3×3 smoothing. C5's path is the earlier
    replay's arithmetic exactly."""
    inner = lambda body, i: net.get_result_from_inner_blocks(body[i], i)
    weight = net.layer_blocks[level][0].weight
    smooth = lambda v: F.conv2d(v, weight, padding=1)
    out = {"c5": smooth(route(inner(body_d, 2) - inner(body_r, 2), shapes, level))}
    d4 = inner(body_d, 1) - inner(body_r, 1)
    out["c4"] = smooth(d4 if level == 1 else F.interpolate(d4, size=shapes[0], mode="nearest"))
    if level == 0:
        out["c3"] = smooth(inner(body_d, 0) - inner(body_r, 0))
    return out


def arm_logits(head, f, d, delta, y, x, loc):
    """Logits at `loc` for every arm on one level. f, d: recipient and donor FPN maps [1, C, H, W]; delta: path
    changes from path_deltas; y, x: local patch cells."""
    clean, stats = gn.logits(head, f)
    out, diag = {}, {}
    full_local = None
    for arm, names in LOCAL.items():
        patched = f.clone()
        for s in names:
            if s in delta:
                patched[0, :, y, x] += delta[s][0, :, y, x]
        out[arm] = gn.logits(head, patched, stats)[0].flatten()[loc]
        if arm == "c5+c3+c4":
            full_local = patched
    copy = f.clone()
    copy[0, :, y, x] = d[0, :, y, x]
    diag["local_sum_vs_copy_feature"] = float((full_local - copy).abs().max())
    diag["path_sum_vs_map_feature"] = float((sum(delta.values()) - (d - f)).abs().max())
    diag["local_sum_vs_copy_logit"] = float((gn.logits(head, copy, stats)[0].flatten()[loc] - out["c5+c3+c4"]).abs().max())
    diag["noop_exact"] = bool(torch.equal(out["noop"], clean.flatten()[loc]))
    out["whole_frozen"] = gn.logits(head, d, stats)[0].flatten()[loc]
    whole_native = gn.logits(head, d)[0].flatten()
    out["whole_native"] = whole_native[loc]
    out["local_native"] = gn.logits(head, full_local)[0].flatten()[loc]
    diag["whole_native_full_map"] = whole_native
    diag["changed_sources"] = sorted(delta)
    return out, diag


# ------------------------------------------------------------------------------------------------ capture
def capture(model, image, checks):
    body = []
    hook = model.backbone.fpn.register_forward_pre_hook(lambda _m, a: body.append(list(a[0].values())))
    try:
        run, trace, states, maps = fcz.capture(model, image)
    finally:
        hook.remove()
    if len(body) != 1 or not torch.equal(body[0][2], states[-1]):
        raise RuntimeError("FPN input C5 differs from the layer4 output")
    parts = src.pyramid_parts(model.backbone.fpn, body[0], maps, checks)
    return {"run": run, "trace": trace, "states": states, "maps": maps, "parts": parts, "body": body[0]}


def replay_invariants(tr, run):
    other = torch.ones(run.K, dtype=torch.bool, device=run.cls[0].device)
    other[PERSON] = False
    return (not tr.box_ov and all(torch.equal(a, b) for a, b in zip(tr.ctr_eff, run.ctr, strict=True))
            and all(torch.equal(a[:, other], b[:, other]) for a, b in zip(tr.cls_eff, run.cls, strict=True)))


def side_row(model, recv, donor, keys_all, ground, aid, before, reference, checks):
    run = recv["run"]
    head = model.head.classification_head
    keys = [k for k in keys_all if k[0] in LEVELS]
    per_level, coverage = [], {}
    for level in LEVELS:
        lk = [k for k in keys if k[0] == level]
        if not lk:
            continue
        geo = fpn.geometry(run, run, lk, level, run.cls[level].device)
        if geo is None:
            continue
        y, x, _ = geo
        loc = torch.tensor([k[1] for k in lk], device=y.device)
        f, d = recv["maps"][level], donor["maps"][level]
        delta = path_deltas(model.backbone.fpn, recv["body"], donor["body"], run.shapes, level)
        out, diag = arm_logits(head, f, d, delta, y, x, loc)
        native_r = run.cls[level][:, PERSON]
        native_d = donor["run"].cls[level][:, PERSON]
        if not torch.equal(gn.logits(head, f)[0].flatten(), native_r):
            raise RuntimeError("Classification tower differs from native logits")
        checks["noop_exact"] += diag["noop_exact"]
        checks["noop_levels"] += 1
        for k in ("local_sum_vs_copy_feature", "local_sum_vs_copy_logit", "path_sum_vs_map_feature"):
            checks[k] = max(checks[k], diag[k])
        if diag["path_sum_vs_map_feature"] > TOL_DELTA or diag["local_sum_vs_copy_logit"] > TOL_LOGIT:
            raise RuntimeError(f"Source paths do not add to the donor map: {diag['path_sum_vs_map_feature']:g}")
        err = float((diag["whole_native_full_map"] - native_d).abs().max())
        checks["whole_native_vs_donor_max"] = max(checks["whole_native_vs_donor_max"], err)
        if err > TOL_LOGIT:
            raise RuntimeError(f"Whole-level native GroupNorm transfer misses donor logits by {err:g}")
        # Path deltas versus the telescoped fcos_fpn_sources components (same split, different float order).
        for s_name, v in delta.items():
            comp = donor["parts"][level][s_name] - recv["parts"][level][s_name]
            checks["path_vs_telescoped_feature"] = max(checks["path_vs_telescoped_feature"],
                                                       float((v - comp).abs().max()))
        if checks["path_vs_telescoped_feature"] > TOL_DELTA:
            raise RuntimeError("Path deltas disagree with the telescoped FPN source split")
        h, w = f.shape[-2:]
        coverage[f"P{level + 3}"] = {"candidates": len(lk), "patch_cells": int(len(y)), "level_cells": h * w,
                                     "sources": diag["changed_sources"]}
        per_level.append((lk, out, native_r[loc], native_d[loc]))
    if not per_level:
        return None, coverage
    ordered = [k for lk, *_ in per_level for k in lk]
    rec = torch.cat([r for *_, r, _ in per_level])
    don = torch.cat([dd for *_, dd in per_level])
    arms = {a: torch.cat([o[a] for _, o, _, _ in per_level]) for a in ARMS}
    ref = torch.stack([reference[k] for k in ordered])
    checks["c5_vs_reference_logit"] = max(checks["c5_vs_reference_logit"], float((arms["c5"] - ref).abs().max()))
    checks["c5_reference_exact"] += bool(torch.equal(arms["c5"], ref))
    checks["c5_reference_rows"] += 1
    if checks["c5_vs_reference_logit"] > TOL_LOGIT:
        raise RuntimeError("C5 arm differs from the earlier C5 replay")
    after = {}
    for a in ARMS + ("reference_c5",):
        values = ref if a == "reference_c5" else arms[a]
        tr = mech.replay(run, {k: {"cls": v} for k, v in zip(ordered, values, strict=True)})
        if not replay_invariants(tr, run):
            raise RuntimeError("Detection replay changed boxes, centerness or unselected class logits")
        checks["replay_invariants"] += 1
        m = mech.match(tr, ground)
        after[a] = mech.target(m, m["gt_ids"].index(aid))["success"]
    return {"keys": [list(k) for k in ordered], "recipient": rec.tolist(), "donor": don.tolist(),
            "arms": {a: v.tolist() for a, v in arms.items()}, "reference_c5": ref.tolist(),
            "before": before, "after": after}, coverage


def reference_row(model, recv, donor, keys_all, before, after):
    """The earlier c5_full row, recomputed with the earlier code path (fcz.replay_levels)."""
    run = recv["run"]
    project = lambda t: model.backbone.fpn.get_result_from_inner_blocks(t, -1)
    modes = fcz.replay_levels(model, run, recv["maps"], keys_all,
                              {"c5_full": project(donor["states"][-1]) - project(recv["states"][-1])})
    ov = modes["c5_full"]
    if not ov:
        return {}, None
    teacher = torch.stack(list(ov.values()))
    native = torch.stack([run.cls[l][k, PERSON] for l, k in ov])
    full_donor = torch.stack([donor["run"].cls[l][k, PERSON] for l, k in ov])
    return ov, {"logit_mse": 0.0, "zero_mse": float((teacher - native).square().mean()),
                "native_mse": float((full_donor - teacher).square().mean()),
                "native_zero_mse": float((full_donor - native).square().mean()),
                "candidate_locations": len(ov), "before": before, "after": after}


# ------------------------------------------------------------------------------------------------ measure
def measure(model, coco, device, iid):
    src_rec = pilot.read_gz(NATIVE / "shards" / f"image_{iid}.json.gz")
    live = [p for p in src_rec["persons"] if p["eligible"]]
    checks = Counter({"native_pyramids": 0, "sum_max": 0.0, "grid_checks": 0, "logits_match_native_stage": 0,
                      "noop_exact": 0, "noop_levels": 0, "replay_invariants": 0, "c4_v1_rows_equal": 0,
                      "c4_v1_rows": 0, "c5_reference_exact": 0, "c5_reference_rows": 0})
    for k in ("local_sum_vs_copy_feature", "local_sum_vs_copy_logit", "whole_native_vs_donor_max",
              "path_sum_vs_map_feature", "path_vs_telescoped_feature", "c5_vs_reference_logit",
              "c4_v1_max_abs_diff"):
        checks[k] = 0.0
    out = {"image_id": iid, "rows": [], "checks": checks}
    if not live:
        out["checks"] = dict(checks)
        return out
    saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    base = capture(model, image, checks)
    geo0 = ssg.Geometry(base["run"], None)
    small = {}
    for dx, dy in ssg.C4_SHIFTS:
        arm = (1.0, dx, dy)
        small[dx, dy] = base if geo0.identity(arm) else capture(model, ssg.render(image, geo0, arm)[0], checks)
    old = defaultdict(dict)
    for r in pilot.read_gz(C4REF / "shards" / f"image_{iid}.json.gz")["rows"]:
        if r["mode"] == "c5_full":
            old[r["ann_id"], r["dx"], r["dy"]][r["side"]] = r
    for p in live:
        aid = p["ann_id"]
        geo = ssg.Geometry(base["run"], tuple(p["center"]))
        members = [tuple(k) for k in p["members"]]
        for dx, dy in ssg.C4_SHIFTS:
            t = ssg.SHIFTS.index((dx, dy))
            caps = {"small": small[dx, dy],
                    "large": capture(model, ssg.render(image, geo, (ssg.SCALES[1], dx, dy))[0], checks)}
            for i, side in enumerate(SIDES):
                fcz.equal_grids(base["run"], caps[side]["run"])
                if caps[side]["run"].anchor_center_check != 0:
                    raise RuntimeError("Anchor centers moved")
                checks["grid_checks"] += 1
                stored = p["arms"][i * len(ssg.SHIFTS) + t]
                if [float(caps[side]["run"].cls[l][k, PERSON]) for l, k in members] != \
                        [c["logit"] for c in stored["fixed"]]:
                    raise RuntimeError("Native logits differ from the saved scale × translation run")
                checks["logits_match_native_stage"] += 1
            keys_all = sorted({(l, y * geo.shapes[l][1] + x) for l, k in members
                               for y, x in [geo0.mapped((1.0, dx, dy), l, k)]})
            grounds = {"small": ssg.transform_anns(anns, geo0, (1.0, dx, dy)),
                       "large": ssg.transform_anns(anns, geo, (ssg.SCALES[1], dx, dy))}
            befores = {}
            for side in SIDES:
                m = mech.match(caps[side]["trace"], grounds[side])
                befores[side] = mech.target(m, m["gt_ids"].index(aid))["success"]
            for side in SIDES:
                recv, donor = caps[side], caps["large" if side == "small" else "small"]
                ov, ref = reference_row(model, recv, donor, keys_all, befores[side], None)
                if ref is None:
                    continue
                row, coverage = side_row(model, recv, donor, keys_all, grounds[side], aid, befores[side], ov, checks)
                ref["after"] = row["after"]["reference_c5"]
                ref["changed"] = ref["before"] != ref["after"]
                prev = old.get((aid, dx, dy), {}).get(side)
                if prev is not None:
                    checks["c4_v1_rows"] += 1
                    same = all(prev[k] == ref[k] for k in ("zero_mse", "native_mse", "native_zero_mse",
                                                         "candidate_locations", "before", "after", "changed"))
                    checks["c4_v1_rows_equal"] += same
                    checks["c4_v1_max_abs_diff"] = max(checks["c4_v1_max_abs_diff"], *(
                        abs(prev[k] - ref[k]) for k in ("zero_mse", "native_mse", "native_zero_mse")))
                out["rows"].append({"ann_id": aid, "outcome": p["outcome"], "dx": dx, "dy": dy, "side": side,
                                    "members_p5_plus": sum(1 for l, _ in keys_all if l not in LEVELS),
                                    "coverage": coverage, "reference": ref, **row})
    out["checks"] = dict(checks)
    return out


# ------------------------------------------------------------------------------------------------ scoring
def row_stats(row):
    d = np.asarray(row["donor"])
    r = np.asarray(row["recipient"])
    s = {"n": len(d), "zero_sse": float(np.square(r - d).sum()), "zero_abs": float(np.abs(r - d).sum())}
    for a in ARMS:
        v = np.asarray(row["arms"][a])
        if len(v) != len(d):
            raise RuntimeError("Paired arms have different candidate denominators")
        s[f"{a}_sse"] = float(np.square(v - d).sum())
        s[f"{a}_abs"] = float(np.abs(v - d).sum())
    return s


def per_image(records, keep):
    """(n_images, columns) sums: n_keys, zero_sse, zero_abs, then sse and abs per arm."""
    cols = ["n", "zero_sse", "zero_abs"] + [f"{a}_{m}" for a in ARMS for m in ("sse", "abs")]
    a = np.zeros((len(records), len(cols)))
    units = 0
    for i, rec in enumerate(records):
        for row in rec["rows"]:
            if keep(row):
                s = row_stats(row)
                a[i] += [s[c] for c in cols]
                units += 1
    return a, {c: j for j, c in enumerate(cols)}, units


def summarize(a, col, idx):
    est = lambda f: ssg.estimate(a, f, idx)
    z = lambda t: t[..., col["zero_sse"]]
    res = {"keys": int(a[:, col["n"]].sum()), "images": int((a[:, col["n"]] > 0).sum()),
           "zero_rmse": float(np.sqrt(a[:, col["zero_sse"]].sum() / max(1, a[:, col["n"]].sum()))),
           "zero_mae": float(a[:, col["zero_abs"]].sum() / max(1, a[:, col["n"]].sum())), "arms": {}, "contrasts": {}}
    n = a[:, col["n"]].sum()
    for arm in ARMS:
        s = lambda t, arm=arm: t[..., col[f"{arm}_sse"]]
        res["arms"][arm] = {"r2_vs_zero": est(lambda t, s=s: 1 - ssg.div(s(t), z(t))),
                            "rmse": float(np.sqrt(a[:, col[f"{arm}_sse"]].sum() / max(1, n))),
                            "mae": float(a[:, col[f"{arm}_abs"]].sum() / max(1, n))}
    for name, x, y in CONTRASTS:
        sx = lambda t, x=x: t[..., col[f"{x}_sse"]]
        sy = lambda t, y=y: t[..., col[f"{y}_sse"]]
        res["contrasts"][name] = {
            "from": x, "to": y,
            "fraction_of_from_error": est(lambda t, sx=sx, sy=sy: ssg.div(sx(t) - sy(t), sx(t))),
            "r2_gain": est(lambda t, sx=sx, sy=sy: ssg.div(sx(t) - sy(t), z(t))),
            "mae_change": float((a[:, col[f"{y}_abs"]].sum() - a[:, col[f"{x}_abs"]].sum()) / max(1, n))}
    # Normalization interaction: GN gain on the local patch versus on the whole level, in zero-change units.
    gl = lambda t: ssg.div(t[..., col["c5+c3+c4_sse"]] - t[..., col["local_native_sse"]], z(t))
    gw = lambda t: ssg.div(t[..., col["whole_frozen_sse"]] - t[..., col["whole_native_sse"]], z(t))
    res["gn_local_minus_whole"] = est(lambda t: gl(t) - gw(t))
    return res


def concentration(records, keep, x, y):
    units, people = [], defaultdict(float)
    for rec in records:
        for row in rec["rows"]:
            if keep(row):
                s = row_stats(row)
                d = s[f"{x}_sse"] - s[f"{y}_sse"]
                units.append(d)
                people[rec["image_id"], row["ann_id"]] += d
    total = sum(units)
    top = sorted(people.values(), key=abs, reverse=True)[:TOP]
    return {"units": len(units), "units_improved": sum(d > 0 for d in units),
            "units_worse": sum(d < 0 for d in units), "people": len(people),
            "people_improved": sum(v > 0 for v in people.values()), "total_sse_reduction": total,
            f"top{TOP}_people_share": (sum(top) / total) if total else None}


def threshold_table(records, keep):
    out = {}
    for a in ARMS + ("reference_c5",):
        c = Counter()
        for rec in records:
            for row in rec["rows"]:
                if keep(row):
                    b, after = row["before"], row["after"][a]
                    c["n"] += 1
                    c["rescues"] += (not b) and after
                    c["reversals"] += b and not after
                    c["before_success"] += b
        out[a] = dict(c)
    return out


def score(records):
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (ssg.BOOT, n))
    res = {"primary": PRIMARY, "cohorts": {}, "by_offset": {}, "concentration": {}, "leave_one_offset_out": {},
           "thresholds": {}, "coverage": {}, "checks": {}}
    for c in COHORTS:
        keep = lambda r, c=c: r["outcome"] == c
        a, col, units = per_image(records, keep)
        if not units:
            continue
        res["cohorts"][c] = {**summarize(a, col, idx), "units": units,
                             "people": len({(rec["image_id"], r["ann_id"]) for rec in records for r in rec["rows"]
                                            if keep(r)})}
        res["concentration"][c] = concentration(records, keep, PRIMARY["from"], PRIMARY["to"])
        res["thresholds"][c] = {s: threshold_table(records, lambda r, c=c, s=s: r["outcome"] == c and r["side"] == s)
                                for s in SIDES}
        for dx, dy in ssg.C4_SHIFTS:
            for s in SIDES:
                k = lambda r, c=c, dx=dx, dy=dy, s=s: (r["outcome"], r["dx"], r["dy"], r["side"]) == (c, dx, dy, s)
                b, bcol, u = per_image(records, k)
                if u:
                    res["by_offset"][f"{c}|{dx:+d},{dy:+d}|{s}"] = {**summarize(b, bcol, idx), "units": u}
            k = lambda r, c=c, dx=dx, dy=dy: r["outcome"] == c and (r["dx"], r["dy"]) != (dx, dy)
            b, bcol, u = per_image(records, k)
            if u:
                sx, sy = bcol[f"{PRIMARY['from']}_sse"], bcol[f"{PRIMARY['to']}_sse"]
                res["leave_one_offset_out"][f"{c}|drop {dx:+d},{dy:+d}"] = ssg.estimate(
                    b, lambda t: ssg.div(t[..., sx] - t[..., sy], t[..., sx]), idx)
    cov = Counter()
    for rec in records:
        for row in rec["rows"]:
            cov["rows"] += 1
            cov["members_p5_plus"] += row["members_p5_plus"]
            for lvl, v in row["coverage"].items():
                cov[f"{lvl}_candidates"] += v["candidates"]
                cov[f"{lvl}_patch_cells"] += v["patch_cells"]
                cov[f"{lvl}_level_cells"] += v["level_cells"]
    res["coverage"] = {**cov, "sources_by_level": {"P3": ["c3", "c4", "c5"], "P4": ["c4", "c5"]},
                       "unchanged_levels": "P5, P6 and P7 in every arm (no P5–P7 candidates are replayed)"}
    agg = Counter()
    for rec in records:
        for k, v in rec["checks"].items():
            if k.endswith(("_max", "_feature", "_logit", "_diff")):
                agg[k] = max(agg[k], v)
            else:
                agg[k] += v
    res["checks"] = dict(agg)
    return res


# ------------------------------------------------------------------------------------------------ report
def write_report(out, res, man):
    f = ssg.fmt
    L = ["# FCOS C5-route gap: FPN sources, patch extent and GroupNorm", "",
         f"Development replay on {len(man['image_ids'])} images of the 93-image split, using the saved scale × "
         "translation cases, eligibility and mapped candidate cells at (−8,0), (0,0) and (+8,0). Within each offset "
         "the 1.00x and 1.20x renders share the identical grid; both recipient directions are pooled unless shown. "
         "Every arm recomputes the classification head; joint arms are replayed jointly, never summed. The target is "
         "the native donor − recipient person-logit change at the same P3/P4 candidates. C4 here is the FPN path "
         "(direct P4 lateral and top-down into P3), not the earlier swap of C4 activations before layer4.", "",
         "## Primary: native-logit error removed by adding C3+C4 to C5 on the same patch", ""]
    for c, r in res["cohorts"].items():
        p = r["contrasts"]["add C3+C4 to C5 (primary)"]
        tag = "Primary" if c == PRIMARY["cohort"] else "Separate cohort"
        L.append(f"- **{tag}, {c}** ({r['people']} people, {r['units']} person-offset-directions, {r['keys']} "
                 f"candidate logits, {r['images']} images): fraction of C5-only error removed "
                 f"**{f(p['fraction_of_from_error'])}**; R² vs native {f(r['arms']['c5']['r2_vs_zero'])} → "
                 f"{f(r['arms']['c5+c3+c4']['r2_vs_zero'])}; MAE {r['arms']['c5']['mae']:.3f} → "
                 f"{r['arms']['c5+c3+c4']['mae']:.3f} (no change {r['zero_mae']:.3f}).")
    L += ["", "## All arms against the native change", "",
          "| Cohort | Arm | Patch | GroupNorm | R² vs native [95% CI] | RMSE | MAE |", "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        L.append(f"| {c} | no change | — | — | +0.000 | {r['zero_rmse']:.3f} | {r['zero_mae']:.3f} |")
        for a in ARMS:
            x = r["arms"][a]
            patch = "whole P3/P4" if a.startswith("whole") else "local"
            norm = "native" if a.endswith("native") else "frozen"
            L.append(f"| {c} | {a} | {patch} | {norm} | {f(x['r2_vs_zero'])} | {x['rmse']:.3f} | {x['mae']:.3f} |")
    L += ["", "## Contrasts (paired, same candidates)", "",
          "Fraction = reduction in squared error as a share of the first arm's error. R² gain = the same reduction in "
          "units of the no-change error. The extent and normalization rows are a sequence of overlapping contrasts; "
          "they are not additive shares. Contrasts ending at `whole_native` remove all remaining error by construction "
          "(it reproduces the donor logits), so read their R² gain. With frozen GroupNorm the classification head "
          f"sees {fpn.RADIUS} cells around each candidate (four 3×3 tower convolutions and the 3×3 classifier), which "
          "is the patch radius; local and whole-level frozen arms can then differ only where the patch is clipped at "
          "the image edge. Patch extent can matter mainly through recomputed GroupNorm statistics.", "",
          "| Cohort | Contrast | From → to | Fraction of error removed | R² gain | ΔMAE |", "| --- | --- | --- | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        for name, x in r["contrasts"].items():
            L.append(f"| {c} | {name} | {x['from']} → {x['to']} | {f(x['fraction_of_from_error'])} | "
                     f"{f(x['r2_gain'])} | {x['mae_change']:+.3f} |")
        L.append(f"| {c} | GN gain local − GN gain whole | — | — | {f(r['gn_local_minus_whole'])} | — |")
    L += ["", "## Is the primary contrast driven by a few people or offsets?", ""]
    for c, x in res["concentration"].items():
        share = "—" if x[f"top{TOP}_people_share"] is None else f"{x[f'top{TOP}_people_share']:.2f}"
        L.append(f"- {c}: error fell in {x['units_improved']}/{x['units']} person-offset-directions (rose in "
                 f"{x['units_worse']}); {x['people_improved']}/{x['people']} people improved overall; the top {TOP} "
                 f"people account for {share} of the total reduction.")
    L += ["", "| Cohort | dx,dy | Recipient | Units | C5 R² | C5+C3+C4 R² | Fraction removed | Whole frozen R² | "
          "Local native R² |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, r in res["by_offset"].items():
        c, off, s = key.split("|")
        L.append(f"| {c} | {off} | {s} | {r['units']} | {f(r['arms']['c5']['r2_vs_zero'])} | "
                 f"{f(r['arms']['c5+c3+c4']['r2_vs_zero'])} | "
                 f"{f(r['contrasts']['add C3+C4 to C5 (primary)']['fraction_of_from_error'])} | "
                 f"{f(r['arms']['whole_frozen']['r2_vs_zero'])} | {f(r['arms']['local_native']['r2_vs_zero'])} |")
    L += ["", "Leave one offset out (primary fraction): " + "; ".join(
        f"{k} {f(v)}" for k, v in res["leave_one_offset_out"].items()) + ".", "",
          "## Threshold outcomes (secondary)", "",
          "Rescues in the 1.00x-recipient direction and reversals in the 1.20x-recipient direction, with candidate "
          "person logits replaced and boxes, centerness and other class logits fixed.", "",
          "| Cohort | Arm | 1.00x recipient: rescues / n | 1.20x recipient: reversals / n |", "| --- | --- | ---: | ---: |"]
    for c, t in res["thresholds"].items():
        for a in ARMS + ("reference_c5",):
            s, g = t["small"][a], t["large"][a]
            L.append(f"| {c} | {a} | {s.get('rescues', 0)}/{s.get('n', 0)} | {g.get('reversals', 0)}/{g.get('n', 0)} |")
    cv = res["coverage"]
    L += ["", "## Coverage and checks", "",
          f"Levels: P3 sources {cv['sources_by_level']['P3']}, P4 sources {cv['sources_by_level']['P4']}; "
          f"{cv['unchanged_levels']}. Candidates P3 {cv.get('P3_candidates', 0)}, P4 {cv.get('P4_candidates', 0)}; "
          f"patch cells P3 {cv.get('P3_patch_cells', 0)} of {cv.get('P3_level_cells', 0)}, P4 "
          f"{cv.get('P4_patch_cells', 0)} of {cv.get('P4_level_cells', 0)} (summed over rows); mapped members on "
          f"P5–P7 outside the analysis {cv.get('members_p5_plus', 0)}.", "",
          f"`{json.dumps(res['checks'])}`", "",
          f"Tolerances: telescoped source split vs native maps {TOL_FEATURE:g}; path deltas vs telescoped split and "
          f"donor maps {TOL_DELTA:g}; reordered equivalent logit replays {TOL_LOGIT:g}. The C5 arm uses the earlier "
          "replay's arithmetic and is compared with it exactly. Whole-level "
          "native GroupNorm is an accounting identity: it must return the donor's native logits. The local patch, "
          "frozen moments and P3/P4-only transfer are the earlier replay's conventions."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def write_cases(out, records):
    rows = []
    for rec in records:
        for row in rec["rows"]:
            s = row_stats(row)
            rows.append({"image_id": rec["image_id"], "ann_id": row["ann_id"], "outcome": row["outcome"],
                         "dx": row["dx"], "dy": row["dy"], "side": row["side"], "candidates": s["n"],
                         "zero_sse": s["zero_sse"], **{f"{a}_sse": s[f"{a}_sse"] for a in ARMS},
                         "before": row["before"], **{f"after_{a}": row["after"][a] for a in ARMS}})
    with open(out / "cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]) if rows else ["image_id"])
        w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------------------------------------ tests
def synthetic_checks():
    """CPU checks on the real FPN and classification head with random backbone features."""
    model = pilot.load_model(torch.device("cpu"), mech.FLOOR)
    net, head = model.backbone.fpn, model.head.classification_head
    g = torch.Generator().manual_seed(0)
    shapes = ((512, 24, 32), (1024, 12, 16), (2048, 6, 8))
    with torch.inference_mode():
        bodies = [[torch.randn(1, *s, generator=g).relu() for s in shapes] for _ in range(2)]
        checks = {"sum_max": 0.0, "native_pyramids": 0}
        maps, parts = [], []
        for body in bodies:
            native = list(net(OrderedDict(zip("012", body))).values())
            maps.append(native)
            parts.append(src.pyramid_parts(net, body, native, checks))
        # Path deltas add to the full feature change and match the telescoped source split.
        shapes = [m.shape[-2:] for m in maps[0]]
        deltas = [path_deltas(net, bodies[0], bodies[1], shapes, level) for level in LEVELS]
        same = [path_deltas(net, bodies[0], bodies[0], shapes, level) for level in LEVELS]
        for level in LEVELS:
            total = sum(deltas[level].values())
            assert float((total - (maps[1][level] - maps[0][level])).abs().max()) <= TOL_DELTA
            for s, v in deltas[level].items():
                assert float((v - (parts[1][level][s] - parts[0][level][s])).abs().max()) <= TOL_DELTA
                assert not same[level][s].any()
        y, x = torch.meshgrid(torch.arange(4, 10), torch.arange(5, 12), indexing="ij")
        y, x = y.flatten(), x.flatten()
        loc = torch.tensor([7 * 32 + 8, 5 * 32 + 6])
        # Donor = recipient: every arm returns the native logits.
        out, diag = arm_logits(head, maps[0][0], maps[0][0], same[0], y, x, loc)
        clean = gn.logits(head, maps[0][0])[0].flatten()[loc]
        assert all(torch.equal(v, clean) for v in out.values()), "identical donor changed a logit"
        assert diag["noop_exact"]
        # Different donor: whole native GN equals donor logits exactly; local sum equals copying donor features.
        out, diag = arm_logits(head, maps[0][0], maps[1][0], deltas[0], y, x, loc)
        assert torch.equal(out["whole_native"], gn.logits(head, maps[1][0])[0].flatten()[loc])
        assert diag["local_sum_vs_copy_feature"] <= TOL_DELTA and diag["local_sum_vs_copy_logit"] <= TOL_LOGIT
        assert diag["changed_sources"] == ["c3", "c4", "c5"]
        _, diag4 = arm_logits(head, maps[0][1], maps[1][1], deltas[1], y // 2, x // 2, loc // 4)
        assert diag4["changed_sources"] == ["c4", "c5"], "P4 must have no C3 source"
        # A patch covering the whole level equals the whole-level frozen arm.
        h, w = maps[0][0].shape[-2:]
        ally, allx = [t.flatten() for t in torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")]
        out_all, _ = arm_logits(head, maps[0][0], maps[1][0], deltas[0], ally, allx, loc)
        assert float((out_all["c5+c3+c4"] - out_all["whole_frozen"]).abs().max()) <= TOL_LOGIT
        assert float((out_all["local_native"] - out_all["whole_native"]).abs().max()) <= TOL_LOGIT
        # The C5 path is the earlier replay's routing: fcos_c5_routing.route arithmetic, unbiased 3×3 conv.
        project = lambda t: net.get_result_from_inner_blocks(t, -1)
        for level in LEVELS:
            value = project(bodies[1][2]) - project(bodies[0][2])
            for l in range(1, level - 1, -1):
                value = F.interpolate(value, size=shapes[l], mode="nearest")
            assert torch.equal(F.conv2d(value, net.layer_blocks[level][0].weight, padding=1), deltas[level]["c5"])
        # The head is nonlinear: separately measured source effects need not add.
        nonadd = float(((out["c3"] - out["noop"]) + (out["c4"] - out["noop"]) + (out["c5"] - out["noop"])
                        - (out["c5+c3+c4"] - out["noop"])).abs().max())
    # Scoring fixture with known answers.
    def row(outcome, side, rec, don, arms):
        full = {a: arms.get(a, rec) for a in ARMS}
        return {"ann_id": 1, "outcome": outcome, "dx": 0, "dy": 0, "side": side, "recipient": rec, "donor": don,
                "arms": full, "before": False, "after": {a: False for a in ARMS + ("reference_c5",)},
                "members_p5_plus": 0, "coverage": {}}
    recs = [{"image_id": 1, "checks": {}, "rows": [row("resize_only", "small", [0.0, 0.0], [1.0, 1.0],
                                                         {"c5": [0.5, 0.5], "c5+c3+c4": [0.75, 0.75]})]},
            {"image_id": 2, "checks": {}, "rows": [row("resize_only", "small", [0.0], [2.0],
                                                         {"c5": [1.0], "c5+c3+c4": [1.0]})]}]
    r = score(recs)["cohorts"]["resize_only"]
    # SSE c5 = 0.25 + 0.25 + 1 = 1.5; SSE c5+c3+c4 = 0.0625·2 + 1 = 1.125; fraction = 0.375/1.5 = 0.25.
    assert abs(r["contrasts"]["add C3+C4 to C5 (primary)"]["fraction_of_from_error"]["value"] - 0.25) < 1e-12
    assert abs(r["arms"]["c5"]["r2_vs_zero"]["value"] - (1 - 1.5 / 6)) < 1e-12
    try:
        bad = json.loads(json.dumps(recs))
        bad[0]["rows"][0]["arms"]["c3"] = [0.0]
        score(bad)
        raise AssertionError("unequal candidate denominators were accepted")
    except RuntimeError:
        pass
    return {"passed": True, "telescoped_sum_max": checks["sum_max"], "head_nonadditivity_max": nonadd,
            "tolerances": {"feature": TOL_FEATURE, "delta": TOL_DELTA, "logit": TOL_LOGIT}}


# ------------------------------------------------------------------------------------------------ main
def code_hashes():
    return {**ssg.code_hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                                    for f in (ssg.__file__, src.__file__, routing.__file__, __file__)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "trace", "score"))
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ids", type=int, nargs="+", help="explicit development images (smoke)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.stage == "test":
        print(json.dumps(synthetic_checks()))
        return
    if not args.tag:
        raise SystemExit("--tag is required")
    out = OUT / args.tag
    path = out / "manifest.json"
    if args.stage == "score":
        man = json.loads(path.read_text())
        if man["code_sha256"] != code_hashes():
            raise SystemExit("Code changed since this trace; retrace under a fresh tag")
        records = [pilot.read_gz(out / "shards" / f"image_{i}.json.gz") for i in man["image_ids"]]
        res = score(records)
        write_report(out, res, man)
        write_cases(out, records)
        pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path),
                                             "shards_sha256": digest_of_shards(out)})
        print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)
        return
    native_man = json.loads((NATIVE / "manifest.json").read_text())
    ids = native_man["image_ids"]
    _, dev = fpn.registry()
    if ids != dev:
        raise SystemExit("The saved scale × translation run must cover the 93-image development split")
    if args.ids:
        if set(args.ids) - set(ids):
            raise SystemExit("--ids must come from the development split")
        ids = [i for i in ids if i in set(args.ids)]
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("No images selected")
    _, _, pos, _ = pilot.coco_and_order()
    reserves = ssg.guard(ids, pos)
    for d in (NATIVE, C4REF):
        m = json.loads((d / "manifest.json").read_text())
        if any(pilot.sha(pilot.REPO / f) != h for f, h in m["code_sha256"].items()):
            raise SystemExit(f"Code changed since {pilot.rel(d)}")
    device = torch.device(args.device)
    man = {"stage": "trace", "image_ids": ids, "device": str(device), "levels": ["P3", "P4"], "arms": list(ARMS),
           "local_arms": {k: list(v) for k, v in LOCAL.items()}, "reference_arms": list(REFERENCE),
           "c4_shifts": [list(s) for s in ssg.C4_SHIFTS], "primary": PRIMARY, "patch_radius_cells": fpn.RADIUS,
           "tolerances": {"feature": TOL_FEATURE, "delta": TOL_DELTA, "logit": TOL_LOGIT}, "bootstrap": {"samples": ssg.BOOT,
           "seed": fpn.SEED, "unit": "image"}, "reserves": reserves,
           "native_source": {"path": pilot.rel(NATIVE), "manifest_sha256": pilot.sha(NATIVE / "manifest.json"),
                             "score_sha256": pilot.sha(NATIVE / "score.json"), "shards_sha256": digest_of_shards(NATIVE)},
           "c5_reference": {"path": pilot.rel(C4REF), "manifest_sha256": pilot.sha(C4REF / "manifest.json"),
                            "score_sha256": pilot.sha(C4REF / "score.json"), "shards_sha256": digest_of_shards(C4REF)},
           "code_sha256": code_hashes(), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
           "torch": torch.__version__, "torchvision": torchvision.__version__}
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    start = time.time()
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if not p.exists():
            with torch.inference_mode():
                pilot.write_gz(p, measure(model, coco, device, iid))
        if i % 10 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] trace {time.time() - start:.0f}s", flush=True)
    print(f"Traced {len(ids)} images; score with: score --tag {args.tag}", flush=True)


if __name__ == "__main__":
    main()
