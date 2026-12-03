"""Where in FCOS's classification tower does the route-gap C3 × C4 interaction first arise? (smoke-scale replay)

Development replay. For each saved row of the development route-gap run (`fcos_fpn_route_gap/v1`), the four arms
C5, C5+C3, C5+C4 and C5+C3+C4 are rebuilt exactly as in `fcos_fpn_route_gap.arm_logits` (same local patch, mapped
candidate cells, path deltas and recipient GroupNorm moments frozen) and run through the tower in lockstep. The
paired interaction

    I = joint(C5+C3+C4) − (C5+C3) − (C5+C4) + C5          joint effect E = joint − C5

is measured, in float64 from the float32 states, at the tower input, immediately before and after each of the four
ReLUs, and at the person logit. With frozen moments each block is conv → fixed affine GroupNorm → ReLU, so I is zero
up to float rounding at the input and before ReLU 1; it can first become nonzero where a ReLU gate differs among the
arms. At each point the region is the cells that reach a candidate: Chebyshev radius 5 at the input, 5 − j around
ReLU j (j = 1..4; the remaining tower convolutions plus the 3×3 classifier) and 0 at the logit. Units are channel ×
cell. P4 runs alongside as the structural-zero control: C3 does not feed P4, so every P4 arm must be bitwise equal to
its C3-free counterpart at every point.

Checks: live arm logits bitwise equal to the saved route-gap arms; candidate keys equal the saved keys; equal grids;
the bias-free person row of `cls_logits` applied (float64) to the post-ReLU-4 interaction reproduces the saved logit
interaction; P3 input and pre-ReLU-1 noise floor; P4 bitwise zero.

Stages:  test   CPU fixtures on the real head (no image opened)
         trace  per-image shards (resumable); `--ids` restricts to a smoke subset
         score  per-level, per-point tables and report
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_fixed_canvas_zoom as fcz
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_fpn_route_gap as rg
import fcos_mechanism as mech
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_tower_interaction"
ROUTE = rg.OUT / "v1"                       # saved development route-gap rows (arms, keys)
PERSON = pilot.PERSON
ARMS = ("c5", "c5+c3", "c5+c4", "c5+c3+c4")
POINTS = ("input",) + tuple(f"{p}{j}" for j in range(1, 5) for p in ("pre_relu", "post_relu")) + ("logit",)
REACH = {"input": 5, **{f"{p}{j}": 5 - j for j in range(1, 5) for p in ("pre_relu", "post_relu")}, "logit": 0}
NOISE_TOL = 1e-3       # P3 input and pre-ReLU-1: RMS interaction / RMS joint effect (zero in exact arithmetic)
CONV_TOL = 1e-4        # logits: cls_logits on the post-ReLU-4 interaction versus the saved logit interaction
LABEL = "Development smoke replay (93-image development split)"


# ------------------------------------------------------------------------------------------------ core
def arm_inputs(f, delta, y, x):
    """Patched tower inputs, built in the same order and arithmetic as fcos_fpn_route_gap.arm_logits."""
    out = {}
    for arm in ARMS:
        patched = f.clone()
        for s in rg.LOCAL[arm]:
            if s in delta:
                patched[0, :, y, x] += delta[s][0, :, y, x]
        out[arm] = patched
    return out


def reach_masks(shape, loc, device):
    h, w = shape
    seed = torch.zeros((h, w), device=device)
    seed.view(-1)[loc] = 1
    return {r: F.max_pool2d(seed[None, None], 2 * r + 1, stride=1, padding=r)[0, 0].bool() if r else seed.bool()
            for r in set(REACH.values())}


def terms(t, mask):
    """Interaction and joint effect over channel × cell units in `mask` (float64)."""
    c, a3, a4, j = (t[a][0][:, mask].double() for a in ARMS)
    i, e = j - a3 - a4 + c, j - c
    return {"n": i.numel(), "cells": int(mask.sum()), "I2": float(i.square().sum()), "E2": float(e.square().sum()),
            "I_max": float(i.abs().max()) if i.numel() else 0.0, "I_sum": float(i.sum())}


def tower(head, xs, stats, masks, structural_zero=False):
    """Run the four arms through the frozen-moment tower in lockstep. Returns per-point terms, per-arm logit maps,
    and the float64 person-row classifier applied to the full post-ReLU-4 interaction map."""
    rec, bitwise = {}, []

    def point(name, t):
        rec[name] = terms(t, masks[REACH[name]])
        if structural_zero:
            bitwise.append(torch.equal(t["c5+c3"], t["c5"]) and torch.equal(t["c5+c3+c4"], t["c5+c4"]))

    point("input", xs)
    k = j = 0
    for layer in head.conv:
        if isinstance(layer, nn.GroupNorm):
            xs = {a: gn.fixed_norm(v, stats[k]) for a, v in xs.items()}
            k += 1
        elif isinstance(layer, nn.ReLU):
            j += 1
            point(f"pre_relu{j}", xs)
            mask = masks[REACH[f"pre_relu{j}"]]
            g = torch.stack([xs[a][0][:, mask] > 0 for a in ARMS])
            rec[f"pre_relu{j}"]["gate_differ"] = int((g.any(0) & ~g.all(0)).sum())
            xs = {a: layer(v) for a, v in xs.items()}
            point(f"post_relu{j}", xs)
        else:
            xs = {a: layer(v) for a, v in xs.items()}
    if j != 4 or k != 4:
        raise RuntimeError("Unexpected classification tower")
    logits = {a: head.cls_logits(v)[0, PERSON].flatten() for a, v in xs.items()}
    full = xs["c5+c3+c4"].double() - xs["c5+c3"].double() - xs["c5+c4"].double() + xs["c5"].double()
    weight = head.cls_logits.weight[PERSON:PERSON + 1].double()
    conv_i = F.conv2d(full, weight, padding=1)[0, 0].flatten()
    return rec, logits, conv_i, bitwise


def logit_terms(arms):
    c, a3, a4, j = (np.asarray(arms[a], dtype=np.float64) for a in ARMS)
    i, e = j - a3 - a4 + c, j - c
    return i, {"n": int(i.size), "cells": int(i.size), "I2": float(np.square(i).sum()),
               "E2": float(np.square(e).sum()), "I_max": float(np.abs(i).max()) if i.size else 0.0,
               "I_sum": float(i.sum())}


def level_record(head, recv, donor, net, lk, level, saved_arms, checks):
    run = recv["run"]
    geo = fpn.geometry(run, run, lk, level, run.cls[level].device)
    if geo is None:
        raise RuntimeError("Saved keys on a level without patch geometry")
    y, x, _ = geo
    loc = torch.tensor([k[1] for k in lk], device=y.device)
    f = recv["maps"][level]
    delta = rg.path_deltas(net, recv["body"], donor["body"], run.shapes, level)
    if level == 1 and "c3" in delta:
        raise RuntimeError("P4 must have no C3 path")
    _, stats = gn.logits(head, f)
    masks = reach_masks(f.shape[-2:], loc, f.device)
    rec, logits, conv_i, bitwise = tower(head, arm_inputs(f, delta, y, x), stats, masks, structural_zero=level == 1)
    live = {a: logits[a][loc].tolist() for a in ARMS}
    if any(live[a] != saved_arms[a] for a in ARMS):
        raise RuntimeError("Arm logits differ from the saved route-gap run")
    checks["arm_logits_equal_saved"] += len(lk)
    i_saved, rec["logit"] = logit_terms(saved_arms)
    err = float(np.abs(conv_i[loc].cpu().numpy() - i_saved).max())
    checks["conv_vs_saved_max"] = max(checks["conv_vs_saved_max"], err)
    if err > CONV_TOL:
        raise RuntimeError(f"cls_logits on the post-ReLU-4 interaction misses the saved interaction by {err:g}")
    if level == 1:
        checks["p4_points_bitwise"] += sum(bitwise)
        checks["p4_points"] += len(bitwise)
        if not all(bitwise) or any(rec[p]["I2"] != 0 for p in rec):
            raise RuntimeError("P4 arms are not bitwise equal to their C3-free counterparts")
    patch = torch.zeros(f.shape[-2:], dtype=torch.bool, device=f.device)
    patch[y, x] = True
    return {"candidates": len(lk), "patch_cells": int(patch.sum()),
            "input_reach_outside_patch": int((masks[REACH["input"]] & ~patch).sum()),
            "conv_vs_saved_max": err, "points": rec}


# ------------------------------------------------------------------------------------------------ measure
def measure(model, coco, device, iid):
    route_rows = pilot.read_gz(ROUTE / "shards" / f"image_{iid}.json.gz")["rows"]
    saved = {(r["ann_id"], r["dx"], r["dy"], r["side"]): r for r in route_rows}
    checks = Counter({"rows": 0, "arm_logits_equal_saved": 0, "p4_points": 0, "p4_points_bitwise": 0,
                      "grid_checks": 0, "conv_vs_saved_max": 0.0})
    out = {"image_id": iid, "label": LABEL, "rows": []}
    if not route_rows:
        out["checks"] = dict(checks)
        return out
    live = [p for p in pilot.read_gz(rg.NATIVE / "shards" / f"image_{iid}.json.gz")["persons"] if p["eligible"]]
    _, image = fpn.image_input(coco, iid, device)
    head, net = model.head.classification_head, model.backbone.fpn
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
            for side in rg.SIDES:
                fcz.equal_grids(base["run"], caps[side]["run"])
                if caps[side]["run"].anchor_center_check != 0:
                    raise RuntimeError("Anchor centers moved")
                checks["grid_checks"] += 1
            keys_all = sorted({(l, yy * geo.shapes[l][1] + xx) for l, k in members
                               for yy, xx in [geo0.mapped((1.0, dx, dy), l, k)]})
            for side in rg.SIDES:
                row = saved.get((aid, dx, dy, side))
                if row is None:
                    continue
                seen.add((aid, dx, dy, side))
                recv, donor = caps[side], caps["large" if side == "small" else "small"]
                keys = [k for k in keys_all if k[0] in rg.LEVELS]
                levels = {}
                ordered = []
                for level in rg.LEVELS:
                    lk = [k for k in keys if k[0] == level]
                    if not lk or fpn.geometry(recv["run"], recv["run"], lk, level, device) is None:
                        continue
                    n0 = len(ordered)
                    ordered += lk
                    arms = {a: row["arms"][a][n0:n0 + len(lk)] for a in ARMS}
                    levels[f"P{level + 3}"] = level_record(head, recv, donor, net, lk, level, arms, checks)
                if [list(k) for k in ordered] != row["keys"]:
                    raise RuntimeError(f"Candidate keys differ from the saved route-gap row for {iid}/{aid}")
                checks["rows"] += 1
                out["rows"].append({"ann_id": aid, "outcome": row["outcome"], "dx": dx, "dy": dy, "side": side,
                                    "levels": levels})
    if seen != set(saved):
        raise RuntimeError(f"Saved route-gap rows not reproduced for image {iid}")
    out["checks"] = dict(checks)
    return out


# ------------------------------------------------------------------------------------------------ scoring
def pool(rows, level):
    acc = {p: Counter() for p in POINTS}
    for r in rows:
        lv = r["levels"].get(level)
        if lv is None:
            continue
        for p, t in lv["points"].items():
            for k in ("n", "cells", "I2", "E2", "I_sum", "gate_differ"):
                acc[p][k] += t.get(k, 0)
            acc[p]["I_max"] = max(acc[p]["I_max"], t["I_max"])
    out = {}
    for p, a in acc.items():
        if not a["n"]:
            continue
        out[p] = {"reach_radius": REACH[p], "units": a["n"], "cells": a["cells"],
                  "rms_interaction": float(np.sqrt(a["I2"] / a["n"])), "rms_joint_effect": float(np.sqrt(a["E2"] / a["n"])),
                  "ratio": float(np.sqrt(a["I2"] / a["E2"])) if a["E2"] else None,
                  "mean_interaction": a["I_sum"] / a["n"], "max_abs_interaction": a["I_max"]}
        if p.startswith("pre_relu"):
            out[p]["gate_differ_fraction"] = a["gate_differ"] / a["n"]
    return out


def score(records):
    rows = [dict(r, image_id=rec["image_id"]) for rec in records for r in rec["rows"]]
    res = {"label": LABEL, "groups": {}, "checks": {}, "noise_floor": {}}
    for cohort in ("all",) + tuple(rg.COHORTS):
        sub = [r for r in rows if cohort == "all" or r["outcome"] == cohort]
        for level in ("P3", "P4"):
            have = [r for r in sub if level in r["levels"]]
            if have:
                res["groups"][f"{cohort}|{level}"] = {
                    "rows": len(have), "images": len({r["image_id"] for r in have}),
                    "people": len({(r["image_id"], r["ann_id"]) for r in have}),
                    "candidates": sum(r["levels"][level]["candidates"] for r in have), "points": pool(have, level)}
    p3 = res["groups"].get("all|P3", {}).get("points", {})
    res["noise_floor"] = {p: {"ratio": p3[p]["ratio"], "max_abs": p3[p]["max_abs_interaction"],
                              "pass": p3[p]["ratio"] is not None and p3[p]["ratio"] <= NOISE_TOL}
                          for p in ("input", "pre_relu1") if p in p3}
    agg = Counter()
    for rec in records:
        for k, v in rec["checks"].items():
            agg[k] = max(agg[k], v) if k.endswith("_max") else agg[k] + v
    res["checks"] = dict(agg)
    return res


def write_report(out, res, man):
    L = [f"# FCOS classification tower: where the route-gap C3 × C4 interaction arises", "",
         f"**{LABEL}.** " + ("Smoke subset: numbers are checks, not results. " if man.get("subset") else "")
         + "Interaction I = joint(C5+C3+C4) − (C5+C3) − (C5+C4) + C5; joint effect E = joint − C5; both on raw "
         "tower states (channel × cell units) with recipient GroupNorm moments frozen, in the cells that reach a "
         "candidate (radius shown). The logit row uses the candidate person logits. Gate differs = the four arms do "
         "not all agree on the sign of that pre-ReLU unit. P4 is the structural-zero control (no C3 path).", ""]
    for key, g in res["groups"].items():
        cohort, level = key.split("|")
        L += [f"## {level}, {cohort} ({g['rows']} replay rows, {g['people']} people, {g['images']} images, "
              f"{g['candidates']} candidate logits)", "",
              "| Point | Radius | Units | RMS I | RMS E | RMS I / RMS E | Max abs I | Gate differs |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for p, x in g["points"].items():
            ratio = "—" if x["ratio"] is None else f"{x['ratio']:.4g}"
            gate = f"{x['gate_differ_fraction']:.4f}" if "gate_differ_fraction" in x else ""
            L.append(f"| {p} | {x['reach_radius']} | {x['units']} | {x['rms_interaction']:.4g} | "
                     f"{x['rms_joint_effect']:.4g} | {ratio} | {x['max_abs_interaction']:.4g} | {gate} |")
        L.append("")
    L += ["## Checks", "",
          f"P3 noise floor (RMS I / RMS E ≤ {NOISE_TOL:g} at the input and before ReLU 1): "
          f"`{json.dumps(res['noise_floor'])}`.", "",
          f"`{json.dumps(res['checks'])}`", "",
          f"Arm logits must equal the saved development route-gap run bit for bit; the bias-free person row of "
          f"`cls_logits` on the post-ReLU-4 interaction must match the saved logit interaction within {CONV_TOL:g}; "
          "every P4 arm must be bitwise equal to its C3-free counterpart at every point."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ tests
def fixtures():
    model = pilot.load_model(torch.device("cpu"), mech.FLOOR)
    head = model.head.classification_head
    g = torch.Generator().manual_seed(0)
    with torch.inference_mode():
        f = torch.randn(1, 256, 24, 32, generator=g)
        delta = {s: 0.5 * torch.randn(1, 256, 24, 32, generator=g) for s in ("c5", "c3", "c4")}
        yy, xx = torch.meshgrid(torch.arange(3, 16), torch.arange(4, 20), indexing="ij")
        y, x = yy.flatten(), xx.flatten()
        loc = torch.tensor([9 * 32 + 10, 8 * 32 + 12])
        masks = reach_masks((24, 32), loc, f.device)
        _, stats = gn.logits(head, f)
        xs = arm_inputs(f, delta, y, x)
        rec, logits, conv_i, _ = tower(head, xs, stats, masks)
        # Same arithmetic as the route-gap runner: logits equal gn.logits on each arm input bit for bit.
        for a in ARMS:
            assert torch.equal(logits[a], gn.logits(head, xs[a], stats)[0].flatten()), a
        arms = {a: logits[a][loc].tolist() for a in ARMS}
        i_saved, lt = logit_terms(arms)
        assert float(np.abs(conv_i[loc].numpy() - i_saved).max()) <= CONV_TOL
        for p in ("input", "pre_relu1"):
            assert np.sqrt(rec[p]["I2"] / rec[p]["E2"]) <= NOISE_TOL, (p, rec[p])
        assert rec["post_relu4"]["I2"] > 0 and lt["I2"] > 0, "fixture should produce a nonzero interaction"
        assert all(0 <= rec[f"pre_relu{j}"]["gate_differ"] <= rec[f"pre_relu{j}"]["n"] for j in range(1, 5))
        # P4 style: no C3 path, every point bitwise zero.
        no3 = {k: v for k, v in delta.items() if k != "c3"}
        rec4, _, conv4, bitwise = tower(head, arm_inputs(f, no3, y, x), stats, masks, structural_zero=True)
        assert all(bitwise) and len(bitwise) == 9 and all(t["I2"] == 0 for t in rec4.values())
        assert not conv4.any()
        # Reach masks: corner radius 1 covers four cells; radius 0 is the candidate cells.
        m = reach_masks((24, 32), torch.tensor([0]), f.device)
        assert int(m[1].sum()) == 4 and int(m[0].sum()) == 1 and int(m[5].sum()) == 36
    # Pooling: ratio = sqrt(ΣI² / ΣE²) across rows; gate fraction pooled over units.
    pt = lambda i2, e2, n, gd=None: {"n": n, "cells": 1, "I2": i2, "E2": e2, "I_max": 1.0, "I_sum": 0.0,
                                     **({"gate_differ": gd} if gd is not None else {})}
    rows = [{"levels": {"P3": {"points": {"input": pt(0.0, 1.0, 4), "pre_relu1": pt(1.0, 4.0, 4, 1)}}}},
            {"levels": {"P3": {"points": {"input": pt(0.0, 3.0, 4), "pre_relu1": pt(3.0, 12.0, 4, 3)}}}}]
    r = pool(rows, "P3")
    assert r["input"]["ratio"] == 0 and abs(r["pre_relu1"]["ratio"] - 0.5) < 1e-12
    assert abs(r["pre_relu1"]["gate_differ_fraction"] - 0.5) < 1e-12
    assert abs(r["pre_relu1"]["rms_interaction"] - np.sqrt(4 / 8)) < 1e-12
    return "pass"


# ------------------------------------------------------------------------------------------------ main
def code_hashes():
    return {**rg.code_hashes(), pilot.rel(Path(__file__)): pilot.sha(Path(__file__))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "trace", "score"))
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ids", type=int, nargs="+", help="smoke subset of the development split")
    args = ap.parse_args()
    if args.stage == "test":
        print(json.dumps({"fixtures": fixtures(), "points": POINTS, "reach": REACH}))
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
        pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path),
                                             "shards_sha256": digest_of_shards(out)})
        print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)
        return
    route_man = json.loads((ROUTE / "manifest.json").read_text())
    if any(pilot.sha(pilot.REPO / f) != h for f, h in route_man["code_sha256"].items()):
        raise SystemExit(f"Code changed since {pilot.rel(ROUTE)}")
    if route_man["device"] != args.device:
        raise SystemExit(f"Bitwise reproduction needs the route-gap device ({route_man['device']})")
    ids = route_man["image_ids"]
    if args.ids:
        if set(args.ids) - set(ids):
            raise SystemExit("--ids must come from the development route-gap run")
        ids = [i for i in ids if i in set(args.ids)]
    _, _, pos, _ = pilot.coco_and_order()
    reserves = ssg.guard(ids, pos)
    man = {"stage": "trace", "label": LABEL, "image_ids": ids, "subset": bool(args.ids), "device": args.device,
           "arms": list(ARMS), "points": list(POINTS), "reach_radius": REACH, "levels": ["P3", "P4"],
           "groupnorm": "recipient moments frozen", "patch_radius_cells": fpn.RADIUS, "shifts": [list(s) for s in ssg.C4_SHIFTS],
           "tolerances": {"noise_floor_ratio": NOISE_TOL, "conv_vs_saved": CONV_TOL}, "reserves": reserves,
           "route_gap_source": {"path": pilot.rel(ROUTE), "manifest_sha256": pilot.sha(ROUTE / "manifest.json"),
                                "score_sha256": pilot.sha(ROUTE / "score.json"), "shards_sha256": digest_of_shards(ROUTE)},
           "code_sha256": code_hashes(), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
           "torch": torch.__version__, "torchvision": torchvision.__version__}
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
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if not p.exists():
            with torch.inference_mode():
                pilot.write_gz(p, measure(model, coco, device, iid))
        print(f"[{i}/{len(ids)}] {iid} {time.time() - start:.0f}s", flush=True)
    print(f"Traced {len(ids)} images; score with: score --tag {args.tag}", flush=True)


if __name__ == "__main__":
    main()
