"""Where inside the FCOS classification tower does the C3 × C4 person-logit interaction arise? (smoke)

Development smoke for the route-gap four-arm contrast. For each saved route-gap replay row (person, offset,
recipient direction, level), the four local arms C5, C5+C3, C5+C4 and C5+C3+C4 are rebuilt exactly as in
`fcos_fpn_route_gap.arm_logits` (same patch, same path deltas, recipient GroupNorm moments frozen) and the signed
contrast

    C = arm(C5+C3+C4) − arm(C5+C3) − arm(C5+C4) + arm(C5)

is measured at the summed tower input, immediately before and after each of the four tower ReLUs, and at the
person logits. With frozen moments every tower block is conv → affine GroupNorm → ReLU, so C must be zero up to
floating-point error at the input and before ReLU 1; ReLU 1 is the earliest point where it can arise. P4 is the
structural-zero control: C3 does not feed P4, so its arms are bitwise identical in pairs and C is exactly zero
everywhere.

At each ReLU the inherited (pre) and outgoing (post) contrasts are split by gate pattern across the four arms:
all on (C passes unchanged), all off (inherited C suppressed) and switching (C changed). Sums of squares are
saved per class, so suppression in some units cannot hide creation in others.

Two numerical paths:
- float32, the native path (cuDNN defaults, TF32 included), which must reproduce the saved development route-gap
  arm logits bit for bit; the reported floor at the input and before ReLU 1 is its rounding;
- float64 replay of the tower on a crop around the candidates, built from float64 recipient maps and path deltas,
  where the input and pre-ReLU-1 contrasts must vanish to 1e-9.
The saved logit interaction is reconstructed from the post-ReLU-4 contrast through the bias-free person filter of
the final classification convolution (biases cancel because the contrast weights sum to zero).

Contrasts are measured over each point's dependency region: grid cells within 5 (input), 4 (ReLU 1), 3, 2 and 1
(ReLU 4) cells of a candidate, the cells that can reach a candidate logit.

Frozen-gate replay. In all four arms every ReLU gate is first fixed to the C5 arm's native pattern; the tower is
then the same affine map for every arm and the logit contrast L_0 vanishes up to rounding. Gates are released in
forward order (ReLU 1, then 2, 3, 4): at step s ReLUs 1..s act on each arm's own pre-activation and the later ReLUs
keep the C5 gates, with downstream activations recomputed. L_4 is the native interaction. The signed increment of
release s is Δ_s = L_s − L_{s−1}; the increments telescope to L_4 − L_0. They depend on the release order and are
contributions under that intervention; their RMS values do not add. The signed alignment Σ Δ_s · I / Σ I² (I the
full interaction) does add to 1 − Σ L_0 · I / Σ I². The C5 arm is unchanged at every step.

Stages: `test` (synthetic CPU checks), `trace` (development IDs, per-image shards), `score` (report with 95% image
bootstrap intervals). Smoke numbers are not interpreted.
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_fpn_route_gap as rg
import fcos_mechanism as mech
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_tower_interaction"
ROUTE = rg.OUT / "v1"                   # completed development route-gap trace: saved arm logits to reproduce
PERSON = pilot.PERSON
ARMS = ("c5", "c5+c3", "c5+c4", "c5+c3+c4")
SIGN = (1.0, -1.0, -1.0, 1.0)           # contrast weights in ARMS order; they sum to zero
RELUS = (1, 2, 3, 4)
POINTS = ("input",) + tuple(f"{s}{k}" for k in RELUS for s in ("pre", "post"))
REACH = {"input": 5, **{f"{s}{k}": 5 - k for k in RELUS for s in ("pre", "post")}}
CLASSES = ("on", "off", "switch")
DIRECTION = {"small": "1.00x recipient", "large": "1.20x recipient"}
TOL_ZERO64 = 1e-9                       # float64 contrast at the input and before ReLU 1
TOL_RECON = rg.TOL_LOGIT                # float32 post-ReLU-4 reconstruction versus the saved logit interaction
TOL_IDENT64 = 1e-9                      # float64 reconstruction versus float64 logit contrast (algebraic identity)
TOL_FROZEN = rg.TOL_LOGIT               # float32 all-frozen logit contrast (TF32 rounding of identical affine maps)
STEPS = (0,) + RELUS                    # frozen-gate replay: ReLUs 1..s released


# ------------------------------------------------------------------------------------------------ tower probes
def arm_inputs(f, delta, y, x, dtype=None):
    """Recipient map plus path deltas on the patch, added in the order of fcos_fpn_route_gap.arm_logits."""
    if dtype is not None:
        f, delta = f.to(dtype), {k: v.to(dtype) for k, v in delta.items()}
    out = []
    for arm in ARMS:
        patched = f.clone()
        for s in rg.LOCAL[arm]:
            if s in delta:
                patched[0, :, y, x] += delta[s][0, :, y, x]
        out.append(patched)
    return out


def tower(head, x, stats, weights=None, gates=None, release=4, probe=True):
    """gn.logits with probes. weights: optional float64 copies of (conv layers, cls_logits). ReLUs after `release`
    multiply by the fixed 0/1 masks in `gates` instead of gating on their own input; release=4 is the native path."""
    probes, k, i = {"input": x}, 0, 0
    for j, layer in enumerate(head.conv):
        if isinstance(layer, nn.GroupNorm):
            x = gn.fixed_norm(x, stats[i])
            i += 1
        elif isinstance(layer, nn.ReLU):
            k += 1
            if probe:
                probes[f"pre{k}"] = x.clone()
            x = layer(x) if k <= release else x * gates[k]
            if probe:
                probes[f"post{k}"] = x
        else:
            x = layer(x) if weights is None else F.conv2d(x, *weights[j], padding=1)
    cls = head.cls_logits(x) if weights is None else F.conv2d(x, *weights["cls"], padding=1)
    return cls[0, PERSON], probes


def frozen_steps(head, arms, stats, c5_probes, loc, weights=None):
    """Logits of every arm with ReLUs 1..s released and later ReLUs fixed to the C5 arm's native gates."""
    gates = {k: (c5_probes[f"pre{k}"] > 0).to(arms[0].dtype) for k in RELUS}
    return [[tower(head, a, stats, weights, gates, s, probe=False)[0].flatten()[loc] for a in arms] for s in STEPS]


def frozen_record(steps, native):
    """Cumulative contrasts L_s and checks for one numerical path. native: the four native arm logits."""
    L = [contrast(out) for out in steps]
    return {"steps": [v.tolist() for v in L],
            "released_exact": all(torch.equal(a, b) for a, b in zip(steps[-1], native, strict=True)),
            "c5_invariant": all(torch.equal(out[0], native[0]) for out in steps),
            "zero_max": float(L[0].abs().max())}


def contrast(values):
    return sum(s * v.double() for s, v in zip(SIGN, values, strict=True))


def reach_mask(shape, cells, r, device):
    m = torch.zeros(shape, device=device)
    m[cells[:, 0], cells[:, 1]] = 1
    return F.max_pool2d(m[None, None], 2 * r + 1, stride=1, padding=r)[0, 0] > 0


def relu_classes(pre, post, mask):
    """pre, post: four [1, C, H, W] arm tensors at one ReLU. Per gate class: units and sums of squares of the
    inherited contrast, the outgoing contrast and their change, over the masked cells."""
    gates = torch.stack([(p[0] > 0) for p in pre])[:, :, mask]               # [4, C, cells]
    cin, cout = contrast(pre)[0][:, mask], contrast(post)[0][:, mask]
    on, off = gates.all(0), ~gates.any(0)
    cls = {"on": on, "off": off, "switch": ~(on | off)}
    res = {}
    for name, m in cls.items():
        res[name] = {"units": int(m.sum()), "ss_in": float(cin[m].square().sum()),
                     "ss_out": float(cout[m].square().sum()), "ss_change": float((cout - cin)[m].square().sum())}
    res["identity_on_exact"] = bool(torch.equal(cout[on], cin[on]))
    res["identity_off_zero"] = bool((cout[off] == 0).all())
    return res, gates


def probe_level(head, f, delta, stats, y, x, loc, cells, weights64):
    """Every probe for one level: float32 native path on the full map and float64 replay on a crop."""
    dev = f.device
    h, w = f.shape[-2:]
    arms = arm_inputs(f, delta, y, x)
    runs = [tower(head, a, stats) for a in arms]
    logits = [r[0].flatten()[loc] for r in runs]
    # float64 crop: candidates ± 5 cells. Probes inside a point's dependency region are exact on the crop.
    y0, y1 = int(cells[:, 0].min()) - 5, int(cells[:, 0].max()) + 6
    x0, x1 = int(cells[:, 1].min()) - 5, int(cells[:, 1].max()) + 6
    y0, x0, y1, x1 = max(0, y0), max(0, x0), min(h, y1), min(w, x1)
    crop = lambda t: t[..., y0:y1, x0:x1]
    inside = (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
    if not bool(inside.all()):
        raise RuntimeError("Patch leaves the float64 crop")
    stats64 = [(crop(a).double(), crop(b).double(), c.double()) for a, b, c in stats]
    arms64 = arm_inputs(crop(f), {k: crop(v) for k, v in delta.items()}, y - y0, x - x0, torch.float64)
    runs64 = [tower(head, a, stats64, weights64) for a in arms64]
    loc_crop = (cells[:, 0] - y0) * (x1 - x0) + (cells[:, 1] - x0)
    logits64 = [r[0].flatten()[loc_crop] for r in runs64]

    rec = {"points": {}, "relu": {}}
    for p in POINTS:
        mask = reach_mask((h, w), cells, REACH[p], dev)
        c = contrast([r[1][p] for r in runs])[0][:, mask]
        j = (runs[3][1][p].double() - runs[0][1][p].double())[0][:, mask]
        c64 = contrast([r[1][p] for r in runs64])[0][:, crop(mask)]
        j64 = (runs64[3][1][p] - runs64[0][1][p])[0][:, crop(mask)]
        if c64.numel() != c.numel():
            raise RuntimeError("Float64 crop does not cover the dependency region")
        rec["points"][p] = {"units": int(c.numel()), "ss": float(c.square().sum()), "ss_joint": float(j.square().sum()),
                            "max_abs": float(c.abs().max()), "ss64": float(c64.square().sum()),
                            "ss_joint64": float(j64.square().sum()), "max_abs64": float(c64.abs().max())}
    for k in RELUS:
        mask = reach_mask((h, w), cells, REACH[f"post{k}"], dev)
        r32, g32 = relu_classes([r[1][f"pre{k}"] for r in runs], [r[1][f"post{k}"] for r in runs], mask)
        r64, g64 = relu_classes([r[1][f"pre{k}"] for r in runs64], [r[1][f"post{k}"] for r in runs64], crop(mask))
        r32["gate_mismatch_f64"] = int((g32 != g64).any(0).sum())
        r32["classes64"] = {c: r64[c] for c in CLASSES}
        r32["identity64_on_exact"], r32["identity64_off_zero"] = r64["identity_on_exact"], r64["identity_off_zero"]
        rec["relu"][k] = r32
    # Reconstruct the logit contrast from the post-ReLU-4 contrast through the bias-free person filter.
    wp = head.cls_logits.weight[PERSON:PERSON + 1].double()
    post4 = contrast([r[1]["post4"] for r in runs])
    recon = F.conv2d(post4, wp, padding=1)[0, 0].flatten()[loc]
    post4_64 = contrast([r[1]["post4"] for r in runs64])
    recon64 = F.conv2d(post4_64, wp, padding=1)[0, 0].flatten()[loc_crop]
    lc, lc64 = contrast(logits), contrast(logits64)
    rec["logit"] = {"interaction": lc.tolist(), "recon_max_err": float((recon - lc).abs().max()),
                    "recon64_identity_max_err": float((recon64 - lc64).abs().max()),
                    "f64_vs_f32_interaction_max": float((lc64 - lc).abs().max()),
                    "f64_vs_f32_logit_max": float(max((a.double() - b).abs().max() for a, b in zip(logits, logits64)))}
    rec["frozen"] = {"f32": frozen_record(frozen_steps(head, arms, stats, runs[0][1], loc), logits),
                     "f64": frozen_record(frozen_steps(head, arms64, stats64, runs64[0][1], loc_crop, weights64),
                                          logits64)}
    return rec, [v.tolist() for v in logits]


def weights64(head):
    return {**{j: (l.weight.double(), l.bias.double()) for j, l in enumerate(head.conv) if isinstance(l, nn.Conv2d)},
            "cls": (head.cls_logits.weight.double(), head.cls_logits.bias.double())}


# ------------------------------------------------------------------------------------------------ measure
def measure(model, coco, device, iid):
    src_rec = pilot.read_gz(rg.NATIVE / "shards" / f"image_{iid}.json.gz")
    saved = pilot.read_gz(ROUTE / "shards" / f"image_{iid}.json.gz")
    saved_rows = {(r["ann_id"], r["dx"], r["dy"], r["side"]): r for r in saved["rows"]}
    live = [p for p in src_rec["persons"] if p["eligible"]]
    checks = Counter()
    out = {"image_id": iid, "rows": [], "checks": checks}
    if not live:
        out["checks"] = dict(checks)
        return out
    head = model.head.classification_head
    w64 = weights64(head)
    _, image = fpn.image_input(coco, iid, device)
    base = rg.capture(model, image, checks)
    geo0 = ssg.Geometry(base["run"], None)
    small = {}
    for dx, dy in ssg.C4_SHIFTS:
        arm = (1.0, dx, dy)
        small[dx, dy] = base if geo0.identity(arm) else rg.capture(model, ssg.render(image, geo0, arm)[0], checks)
    seen = set()
    for p in live:
        aid = p["ann_id"]
        geo = ssg.Geometry(base["run"], tuple(p["center"]))
        members = [tuple(k) for k in p["members"]]
        for dx, dy in ssg.C4_SHIFTS:
            caps = {"small": small[dx, dy],
                    "large": rg.capture(model, ssg.render(image, geo, (ssg.SCALES[1], dx, dy))[0], checks)}
            keys_all = sorted({(l, y * geo.shapes[l][1] + x) for l, k in members
                               for y, x in [geo0.mapped((1.0, dx, dy), l, k)]})
            for side in rg.SIDES:
                srow = saved_rows.get((aid, dx, dy, side))
                if srow is None:
                    checks["rows_absent_in_route_gap"] += 1
                    continue
                seen.add((aid, dx, dy, side))
                recv, donor = caps[side], caps["large" if side == "small" else "small"]
                run = recv["run"]
                skeys = [tuple(k) for k in srow["keys"]]
                for level in rg.LEVELS:
                    lk = [k for k in keys_all if k[0] == level]
                    if not lk:
                        continue
                    g = fpn.geometry(run, run, lk, level, run.cls[level].device)
                    if g is None:
                        continue
                    y, x, _ = g
                    idx = [skeys.index(k) for k in lk]
                    if [skeys[i] for i in idx] != lk:
                        raise RuntimeError("Candidate keys differ from the saved route-gap row")
                    w = run.shapes[level][1]
                    loc = torch.tensor([k[1] for k in lk], device=y.device)
                    cells = torch.tensor([divmod(k[1], w) for k in lk], device=y.device)
                    f, d = recv["maps"][level], donor["maps"][level]
                    delta = rg.path_deltas(model.backbone.fpn, recv["body"], donor["body"], run.shapes, level)
                    clean, stats = gn.logits(head, f)
                    if not torch.equal(clean.flatten(), run.cls[level][:, PERSON]):
                        raise RuntimeError("Classification tower differs from native logits")
                    rec, logits = probe_level(head, f, delta, stats, y, x, loc, cells, w64)
                    exact = all(logits[a] == [srow["arms"][arm][i] for i in idx] for a, arm in enumerate(ARMS))
                    checks["levels"] += 1
                    checks["arms_exact"] += exact
                    if level == 1:
                        checks["p4_levels"] += 1
                        if not all(v["max_abs"] == 0 and v["max_abs64"] == 0 for v in rec["points"].values()) or \
                                any(rec["logit"]["interaction"]) or \
                                any(x for path in rec["frozen"].values() for step in path["steps"] for x in step):
                            raise RuntimeError("P4 contrast is not exactly zero")
                        checks["p4_exact_zero"] += 1
                    out["rows"].append({"ann_id": aid, "outcome": p["outcome"], "dx": dx, "dy": dy, "side": side,
                                        "level": f"P{level + 3}", "candidates": len(lk), "arms_exact": exact, **rec})
    checks["rows_saved_not_replayed"] = len(set(saved_rows) - seen)
    out["checks"] = dict(checks)
    return out


# ------------------------------------------------------------------------------------------------ score
def frozen_columns(row):
    """Per-candidate sums for the frozen-gate tables: full interaction I = L_4, increments D_s = L_s − L_{s−1}."""
    out = {}
    for path, sfx in (("f32", ""), ("f64", "64")):
        L = np.asarray(row["frozen"][path]["steps"], dtype=np.float64)
        I, D = L[-1], np.diff(L, axis=0)
        out[f"I2{sfx}"] = float(np.square(I).sum())
        out[f"L0I{sfx}"] = float((L[0] * I).sum())
        out[f"L02{sfx}"] = float(np.square(L[0]).sum())
        for s in RELUS:
            out[f"D2_{s}{sfx}"] = float(np.square(D[s - 1]).sum())
            out[f"DI_{s}{sfx}"] = float((D[s - 1] * I).sum())
    D32 = np.diff(np.asarray(row["frozen"]["f32"]["steps"]), axis=0)
    D64 = np.diff(np.asarray(row["frozen"]["f64"]["steps"]), axis=0)
    for s in RELUS:
        out[f"Ddiff2_{s}"] = float(np.square(D32[s - 1] - D64[s - 1]).sum())
    out["n"] = float(len(row["frozen"]["f32"]["steps"][0]))
    return out


FROZEN_STATS = {"rms_full": lambda t: np.sqrt(t["I2"] / t["n"]), "rms_all_frozen": lambda t: np.sqrt(t["L02"] / t["n"]),
                "alignment_all_frozen": lambda t: t["L0I"] / t["I2"],
                "rms_full64": lambda t: np.sqrt(t["I264"] / t["n"]),
                **{f"{m}_{s}": f for s in RELUS for m, f in (
                    ("rms", lambda t, s=s: np.sqrt(t[f"D2_{s}"] / t["n"])),
                    ("alignment", lambda t, s=s: t[f"DI_{s}"] / t["I2"]),
                    ("cosine", lambda t, s=s: t[f"DI_{s}"] / np.sqrt(t[f"D2_{s}"] * t["I2"])),
                    ("rms64", lambda t, s=s: np.sqrt(t[f"D2_{s}64"] / t["n"])),
                    ("alignment64", lambda t, s=s: t[f"DI_{s}64"] / t["I264"]),
                    ("rms_f32_minus_f64", lambda t, s=s: np.sqrt(t[f"Ddiff2_{s}"] / t["n"])))}}


def frozen_table(rows):
    """Candidate-pooled frozen-gate statistics with a 95% percentile image bootstrap."""
    if not rows:
        return None
    per = defaultdict(Counter)
    for r in rows:
        per[r["image_id"]].update(frozen_columns(r))
    images = sorted(per)
    names = sorted({k for c in per.values() for k in c})
    A = np.array([[per[i][k] for k in names] for i in images])
    total = dict(zip(names, A.sum(0)))
    idx = np.random.default_rng(fpn.SEED).integers(0, len(images), (ssg.BOOT, len(images)))
    draws = dict(zip(names, A[idx].sum(1).T))
    res = {"rows": len(rows), "candidates": int(total["n"]), "images": len(images),
           "people": len({(r["image_id"], r["ann_id"]) for r in rows})}
    with np.errstate(divide="ignore", invalid="ignore"):
        for k, f in FROZEN_STATS.items():
            d = np.asarray(f(draws))
            d = d[np.isfinite(d)]
            v = float(f(total))
            res[k] = {"value": v if np.isfinite(v) else None,
                      "ci": np.percentile(d, (2.5, 97.5)).tolist() if len(d) else None}
    return res


def pooled(rows):
    if not rows:
        return None
    P = {p: {k: sum(r["points"][p][k] for r in rows) for k in ("units", "ss", "ss_joint", "ss64", "ss_joint64")}
         for p in POINTS}
    R = {k: {c: {m: sum(r["relu"][str(k)][c][m] for r in rows) for m in ("units", "ss_in", "ss_out", "ss_change")}
             for c in CLASSES} for k in RELUS}
    G = {k: sum(r["relu"][str(k)]["gate_mismatch_f64"] for r in rows) for k in RELUS}
    L = np.concatenate([r["logit"]["interaction"] for r in rows])
    return {"points": P, "relu": R, "gate_mismatch_f64": G, "rows": len(rows), "candidates": int(len(L)),
            "logit_rms": float(np.sqrt(np.mean(np.square(L))))}


def write_report(out, records, man):
    rows = [{**r, "image_id": rec["image_id"]} for rec in records for r in rec["rows"]]
    checks = Counter()
    for rec in records:
        checks.update(rec["checks"])
    p3, p4 = [r for r in rows if r["level"] == "P3"], [r for r in rows if r["level"] == "P4"]
    mx = lambda key, sub, rs, pts=("input", "pre1"): max((r[sub][p][key] for r in rs for p in pts), default=0.0)
    summary = {
        "rows": len(rows), "p3_levels": len(p3), "p4_levels": len(p4),
        "arms_exact": f"{checks['arms_exact']}/{checks['levels']}",
        "p4_exact_zero": f"{checks['p4_exact_zero']}/{checks['p4_levels']}",
        "rows_absent_in_route_gap": checks["rows_absent_in_route_gap"],
        "rows_saved_not_replayed": checks["rows_saved_not_replayed"],
        "p3_zero64_max_abs": mx("max_abs64", "points", p3),
        "p3_zero32_max_abs": mx("max_abs", "points", p3),
        "p3_post1_32_max_abs": mx("max_abs", "points", p3, ("post1",)),
        "recon_max_err": max((r["logit"]["recon_max_err"] for r in rows), default=0.0),
        "recon64_identity_max_err": max((r["logit"]["recon64_identity_max_err"] for r in rows), default=0.0),
        "f64_vs_f32_interaction_max": max((r["logit"]["f64_vs_f32_interaction_max"] for r in rows), default=0.0),
        "f64_vs_f32_logit_max": max((r["logit"]["f64_vs_f32_logit_max"] for r in rows), default=0.0),
        "class_identities": all(r["relu"][str(k)][f] for r in rows for k in RELUS
                                for f in ("identity_on_exact", "identity_off_zero", "identity64_on_exact",
                                          "identity64_off_zero")),
        "frozen_released_exact": all(r["frozen"][p]["released_exact"] for r in rows for p in ("f32", "f64")),
        "frozen_c5_invariant": all(r["frozen"][p]["c5_invariant"] for r in rows for p in ("f32", "f64")),
        "frozen_zero32_max": max((r["frozen"]["f32"]["zero_max"] for r in p3), default=0.0),
        "frozen_zero64_max": max((r["frozen"]["f64"]["zero_max"] for r in p3), default=0.0),
        "frozen_sum_vs_saved_max": max((float(np.max(np.abs(np.diff(r["frozen"]["f32"]["steps"], axis=0).sum(0)
                                                          - np.asarray(r["logit"]["interaction"]))))
                                        for r in rows), default=0.0),
        "frozen_p4_exact_zero": f"{sum(all(not any(x for st in r['frozen'][p]['steps'] for x in st) for p in ('f32', 'f64')) for r in p4)}/{len(p4)}",
    }
    summary["pass"] = bool(checks["arms_exact"] == checks["levels"] and checks["p4_exact_zero"] == checks["p4_levels"]
                           and checks["rows_saved_not_replayed"] == 0 and summary["p3_zero64_max_abs"] <= TOL_ZERO64
                           and summary["recon_max_err"] <= TOL_RECON
                           and summary["recon64_identity_max_err"] <= TOL_IDENT64 and summary["class_identities"]
                           and summary["frozen_released_exact"] and summary["frozen_c5_invariant"]
                           and summary["frozen_zero32_max"] <= TOL_FROZEN and summary["frozen_zero64_max"] <= TOL_ZERO64
                           and summary["frozen_sum_vs_saved_max"] <= TOL_FROZEN
                           and summary["frozen_p4_exact_zero"] == f"{len(p4)}/{len(p4)}")
    groups = {"all P3": pooled(p3), **{f"{c} P3": pooled([r for r in p3 if r["outcome"] == c]) for c in ssg.COHORTS}}
    frozen = {"all P3": frozen_table(p3)}
    for c in ssg.COHORTS:
        frozen[f"{c} P3"] = frozen_table([r for r in p3 if r["outcome"] == c])
        for side in rg.SIDES:
            frozen[f"{c} P3, {DIRECTION[side]}"] = frozen_table([r for r in p3 if r["outcome"] == c
                                                                 and r["side"] == side])
    res = {"label": man["label"], "checks": summary, "pooled": groups, "frozen_gate": frozen}
    smoke = man["label"].startswith("Development smoke")
    L = [f"# FCOS tower localization of the C3 × C4 interaction{' (smoke)' if smoke else ''}", "",
         f"{man['label']}: {len(man['image_ids'])} images"
         + (f" ({', '.join(map(str, man['image_ids']))})" if smoke else "") + ". "
         + ("Numbers below verify the instrument and are not interpreted. " if smoke else "")
         + "Contrast C = (C5+C3+C4) − (C5+C3) − (C5+C4) + C5 "
         "with recipient GroupNorm moments frozen; sums of squares over each point's dependency region "
         "(candidate cells within 5, 4, 3, 2, 1 cells for the input and ReLUs 1–4).", "",
         f"## Checks: {'PASS' if summary['pass'] else 'FAIL'}", "",
         f"- Float32 arm logits equal the saved development route-gap arms bit for bit on {summary['arms_exact']} "
         f"level replays ({summary['rows']} level rows; {summary['rows_saved_not_replayed']} saved rows not replayed).",
         f"- P4 structural zero: contrast exactly 0 at every point and at the logits on {summary['p4_exact_zero']} "
         "P4 level replays, in float32 and float64.",
         f"- Expected zeros on P3 (input and pre-ReLU 1): float64 max |C| {summary['p3_zero64_max_abs']:.2e} "
         f"(tolerance {TOL_ZERO64:g}); float32 native-path floor {summary['p3_zero32_max_abs']:.2e}, versus "
         f"max |C| {summary['p3_post1_32_max_abs']:.3g} after ReLU 1.",
         f"- Logit reconstruction from the post-ReLU-4 contrast: float32 path max error "
         f"{summary['recon_max_err']:.2e} against the saved interaction (tolerance {TOL_RECON:g}); float64 identity "
         f"{summary['recon64_identity_max_err']:.2e}. Float64 versus native logits differ by at most "
         f"{summary['f64_vs_f32_logit_max']:.2e} (interaction {summary['f64_vs_f32_interaction_max']:.2e}).",
         f"- Gate-class identities (all-on units pass C unchanged, all-off units output 0): "
         f"{'hold' if summary['class_identities'] else 'FAIL'} in both paths.",
         f"- Frozen-gate replay: all-frozen P3 logit contrast max |L_0| {summary['frozen_zero64_max']:.2e} in float64 "
         f"(tolerance {TOL_ZERO64:g}) and {summary['frozen_zero32_max']:.2e} on the float32 path (tolerance "
         f"{TOL_FROZEN:g}). All-released arms equal the native arms bit for bit: "
         f"{'yes' if summary['frozen_released_exact'] else 'NO'}. The C5 arm is unchanged at every step: "
         f"{'yes' if summary['frozen_c5_invariant'] else 'NO'}. Increments sum to the saved interaction within "
         f"{summary['frozen_sum_vs_saved_max']:.2e}. P4 exactly zero at every step: {summary['frozen_p4_exact_zero']}.",
         ""]
    L += ["## Frozen-gate release (P3)", "",
          "Every ReLU gate starts fixed to the C5 arm's native pattern in all four arms; ReLUs 1–4 are then released "
          "in forward order with downstream activations recomputed. Increment s is the signed change in the four-arm "
          "logit contrast when ReLU s is released. Increments depend on this release order and are contributions "
          "under this intervention. Their RMS values do not add; the signed alignments Σ Δ_s · I / Σ I² do, to 1 "
          "minus the all-frozen alignment. Cosine is Σ Δ_s · I / √(Σ Δ_s² · Σ I²). Float64 columns repeat the "
          "replay on the crop with float64 gates; the last column is the RMS difference between the float32 and "
          "float64 increments. Intervals: 95% percentile bootstrap over images "
          f"({ssg.BOOT} draws, seed {fpn.SEED}); candidates are pooled within each resample.", ""]
    ci = lambda e, f: "—" if e["value"] is None else f.format(e["value"]) + (
        " [" + ", ".join(f.format(x) for x in e["ci"]) + "]" if e["ci"] else "")
    for name, t in frozen.items():
        if t is None:
            continue
        L += [f"### {name}: {t['candidates']} candidates, {t['rows']} level rows, {t['people']} people, "
              f"{t['images']} images", "",
              f"Full interaction RMS {ci(t['rms_full'], '{:.4f}')}; all-frozen RMS {ci(t['rms_all_frozen'], '{:.2e}')}.",
              "", "| Release | Increment RMS | Signed alignment | Cosine | Float64 RMS | Float64 alignment | "
              "RMS float32 − float64 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for s in RELUS:
            L.append(f"| ReLU {s} | {ci(t[f'rms_{s}'], '{:.4f}')} | {ci(t[f'alignment_{s}'], '{:+.3f}')} | "
                     f"{ci(t[f'cosine_{s}'], '{:+.3f}')} | {t[f'rms64_{s}']['value']:.4f} | "
                     f"{t[f'alignment64_{s}']['value']:+.3f} | {t[f'rms_f32_minus_f64_{s}']['value']:.2e} |")
        L.append("")
    L += ["## Instrument tables (P3)", ""]
    for name, g in groups.items():
        if g is None:
            continue
        L += [f"### {name}: {g['rows']} level rows, {g['candidates']} candidates, logit interaction RMS "
              f"{g['logit_rms']:.4f}", "",
              "| Point | Units | RMS C (float32) | RMS C (float64) | RMS joint effect | RMS C / RMS joint |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for p in POINTS:
            v = g["points"][p]
            rms = lambda k: np.sqrt(v[k] / max(1, v["units"]))
            ratio = np.sqrt(v["ss"] / v["ss_joint"]) if v["ss_joint"] > 0 else float("nan")
            L.append(f"| {p} | {v['units']} | {rms('ss'):.3e} | {rms('ss64'):.3e} | {rms('ss_joint'):.3e} | "
                     f"{ratio:.3e} |")
        L += ["", "| ReLU | Class | Units | Share of units | Inherited SS | Outgoing SS | Change SS |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for k in RELUS:
            tot = sum(g["relu"][k][c]["units"] for c in CLASSES)
            for c in CLASSES:
                v = g["relu"][k][c]
                L.append(f"| {k} | {c} | {v['units']} | {v['units'] / max(1, tot):.4f} | {v['ss_in']:.4e} | "
                         f"{v['ss_out']:.4e} | {v['ss_change']:.4e} |")
        L += ["", "Units whose gate in any arm differs between float32 and float64: " +
              ", ".join(f"ReLU {k}: {g['gate_mismatch_f64'][k]}" for k in RELUS) + ".", ""]
    (out / "report.md").write_text("\n".join(L))
    pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(out / "manifest.json"),
                                         "shards_sha256": digest_of_shards(out)})
    return summary


# ------------------------------------------------------------------------------------------------ test
def synthetic_checks():
    torch.manual_seed(0)
    res = {}
    # Hand-built ReLU: unit A inherits C = 2 and suppresses it (all gates off); unit B inherits 0 and creates 2
    # (gates switch). Inherited and outgoing RMS are equal, the class split is not.
    pre = [torch.tensor(v, dtype=torch.float32).view(1, 2, 1, 1) for v in ((-1., 4.), (-2., 2.), (-2., -2.), (-1., -4.))]
    post = [p.clamp_min(0) for p in pre]
    r, _ = relu_classes(pre, post, torch.ones(1, 1, dtype=torch.bool))
    res["hand_equal_rms"] = r["off"]["ss_in"] + r["switch"]["ss_in"] == r["off"]["ss_out"] + r["switch"]["ss_out"] == 4
    res["hand_suppressed"] = (r["off"]["units"], r["off"]["ss_in"], r["off"]["ss_out"]) == (1, 4.0, 0.0)
    res["hand_created"] = (r["switch"]["units"], r["switch"]["ss_in"], r["switch"]["ss_out"]) == (1, 0.0, 4.0)
    # Small tower with the FCOS layout on random maps.
    C, K = 8, 3
    conv = nn.Sequential(*[m for _ in RELUS for m in (nn.Conv2d(C, C, 3, padding=1), nn.GroupNorm(2, C), nn.ReLU())])
    head = nn.Module()
    head.conv, head.cls_logits = conv, nn.Conv2d(C, K, 3, padding=1)
    with torch.no_grad():
        for m in head.modules():
            if isinstance(m, nn.GroupNorm):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
    head.eval()
    f = torch.randn(1, C, 20, 24)
    cells = torch.tensor([[9, 11], [10, 12]])
    y, x = reach_mask((20, 24), cells, fpn.RADIUS, "cpu").nonzero(as_tuple=True)   # the patch: cells within 5
    loc = cells[:, 0] * 24 + cells[:, 1]
    w64 = weights64(head)
    with torch.no_grad():
        if True:
            _, stats = gn.logits(head, f)
            for name, keys in (("p3", ("c5", "c3", "c4")), ("p4", ("c5", "c4"))):
                delta = {k: 0.8 * torch.randn(1, C, 20, 24) for k in keys}
                rec, logits = probe_level(head, f, delta, stats, y, x, loc, cells, w64)
                pts = rec["points"]
                if name == "p3":
                    res["p3_zero64"] = max(pts["input"]["max_abs64"], pts["pre1"]["max_abs64"]) <= TOL_ZERO64
                    res["p3_zero32_small"] = max(pts["input"]["max_abs"], pts["pre1"]["max_abs"]) < 1e-4
                    res["p3_arises_at_relu1"] = pts["post1"]["max_abs64"] > 1e-3
                    res["p3_logit_nonzero"] = max(abs(v) for v in rec["logit"]["interaction"]) > 1e-4
                else:
                    res["p4_all_exact_zero"] = all(v["max_abs"] == 0 and v["max_abs64"] == 0 for v in pts.values()) \
                        and not any(rec["logit"]["interaction"])
                res[f"{name}_recon32"] = rec["logit"]["recon_max_err"] < 1e-5
                res[f"{name}_recon64_identity"] = rec["logit"]["recon64_identity_max_err"] < TOL_IDENT64
                res[f"{name}_f64_matches_f32"] = rec["logit"]["f64_vs_f32_logit_max"] < 1e-4
                res[f"{name}_class_identities"] = all(rec["relu"][k][i] for k in RELUS for i in
                                                      ("identity_on_exact", "identity_off_zero",
                                                       "identity64_on_exact", "identity64_off_zero"))
                res[f"{name}_class_sums"] = all(
                    abs(sum(rec["relu"][k][c][m] for c in CLASSES) - rec["points"][f"{p}{k}"]["ss"])
                    <= 1e-9 * (1 + rec["points"][f"{p}{k}"]["ss"]) for k in RELUS for m, p in
                    (("ss_in", "pre"), ("ss_out", "post")))
                fz = rec["frozen"]
                res[f"{name}_frozen_released_exact"] = fz["f32"]["released_exact"] and fz["f64"]["released_exact"]
                res[f"{name}_frozen_c5_invariant"] = fz["f32"]["c5_invariant"] and fz["f64"]["c5_invariant"]
                inc = np.diff(np.asarray(fz["f32"]["steps"]), axis=0)
                res[f"{name}_frozen_sum"] = bool(np.max(np.abs(inc.sum(0) - rec["logit"]["interaction"])) < 1e-5)
                if name == "p3":
                    res["p3_frozen_zero64"] = fz["f64"]["zero_max"] <= TOL_ZERO64
                    res["p3_frozen_zero32_small"] = fz["f32"]["zero_max"] < 1e-5
                    res["p3_frozen_increments_nonzero"] = bool(np.abs(inc).max(1).min() > 1e-6)
                    rows = [{**rec, "image_id": i, "ann_id": 1} for i in (1, 2)]
                    t = frozen_table(rows)
                    res["frozen_alignments_add"] = abs(sum(t[f"alignment_{k}"]["value"] for k in RELUS)
                                                       + t["alignment_all_frozen"]["value"] - 1) < 1e-9
                    res["frozen_rms_matches"] = abs(t["rms_full"]["value"] - float(np.sqrt(np.mean(
                        np.square(rec["logit"]["interaction"]))))) < 1e-12
                else:
                    res["p4_frozen_exact_zero"] = not any(x for path in fz.values() for st in path["steps"] for x in st)
                # The float32 path is the existing replay arithmetic.
                ref = [gn.logits(head, a, stats)[0].flatten()[loc].tolist() for a in arm_inputs(f, delta, y, x)]
                res[f"{name}_matches_gn_logits"] = ref == logits
    return res, all(res.values())


# ------------------------------------------------------------------------------------------------ main
def code_hashes():
    return {**rg.code_hashes(), pilot.rel(Path(rg.__file__)): pilot.sha(Path(rg.__file__)),
            pilot.rel(Path(__file__)): pilot.sha(Path(__file__))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "trace", "score"))
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ids", type=int, nargs="+", help="development image IDs (smoke); default all 93")
    args = ap.parse_args()
    if args.stage == "score":
        if not args.tag:
            raise SystemExit("--tag is required")
        out = OUT / args.tag
        man = json.loads((out / "manifest.json").read_text())
        if man["code_sha256"] != code_hashes():
            raise SystemExit("Code changed since this trace; retrace under a fresh tag")
        missing = [i for i in man["image_ids"] if not (out / "shards" / f"image_{i}.json.gz").exists()]
        if missing:
            raise SystemExit(f"{len(missing)} shards missing; finish the trace first")
        records = [pilot.read_gz(out / "shards" / f"image_{i}.json.gz") for i in man["image_ids"]]
        print(json.dumps(write_report(out, records, man), indent=1))
        print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)
        return
    res, passed = synthetic_checks()
    if args.stage == "test":
        print(json.dumps(res, indent=1))
        print("PASS" if passed else "FAIL")
        raise SystemExit(0 if passed else 1)
    if not passed:
        raise SystemExit(f"Synthetic checks failed: {res}")
    if not args.tag:
        raise SystemExit("--tag is required")
    out = OUT / args.tag
    route_man = json.loads((ROUTE / "manifest.json").read_text())
    if args.ids and set(args.ids) - set(route_man["image_ids"]):
        raise SystemExit("--ids must come from the development route-gap run")
    ids = [i for i in route_man["image_ids"] if not args.ids or i in set(args.ids)]
    smoke = len(ids) < len(route_man["image_ids"])
    _, _, pos, _ = pilot.coco_and_order()
    reserves = ssg.guard(ids, pos)
    device = torch.device(args.device)
    man = {"stage": "trace", "label": "Development smoke; not interpreted" if smoke else
           "Development replay on the 93-image split", "image_ids": ids, "device": str(device),
           "arms": list(ARMS), "sign": list(SIGN), "points": list(POINTS), "reach_cells": REACH,
           "patch_radius_cells": fpn.RADIUS, "groupnorm": "recipient moments frozen",
           "tolerances": {"zero64": TOL_ZERO64, "recon": TOL_RECON, "identity64": TOL_IDENT64,
                          "frozen32": TOL_FROZEN},
           "frozen_gate": {"initial": "every ReLU gate fixed to the C5 arm's native pattern in all four arms",
                           "release_order": list(RELUS), "bootstrap": {"samples": ssg.BOOT, "seed": fpn.SEED}},
           "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "reserves": reserves, "synthetic": res,
           "route_source": {"path": pilot.rel(ROUTE), "manifest_sha256": pilot.sha(ROUTE / "manifest.json"),
                            "score_sha256": pilot.sha(ROUTE / "score.json"), "shards_sha256": digest_of_shards(ROUTE)},
           "code_sha256": code_hashes(), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
           "torch": torch.__version__, "torchvision": torchvision.__version__}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        out.mkdir(parents=True, exist_ok=True)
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
        print(f"[{i}/{len(ids)}] {iid} {time.time() - start:.0f}s", flush=True)
    print(f"Traced {len(ids)} images; score with: score --tag {args.tag}", flush=True)


if __name__ == "__main__":
    main()
