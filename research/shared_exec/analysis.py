"""Offline scorers. Each experiment scores its own contrasts from the stored raw forwards (no detector).

Conditions per unit (image, cell, surround setting): ctrl, C (centre only), S (surround only), CS (centre + surround).
  visual_surround   I_full  = R(CS) - R(S) - R(C) + R(ctrl)                       (full pixel edits)
                    I_route = R(CS|route) - R(S|route) - R(C|route) + R(ctrl)      (only that route's projection-input
                              window copied from each edit into the control; ctrl itself is unpatched)
  se_gain_surround  I, and per SE set B: I_clamp, G_f, G_r (definitions in research/se_gain_protocols/surround_se_gains.md)
  stage_trace       I at every readout and every tapped value
Aggregates are image-weighted means (units averaged within an image first). Intervals need >= 5 images.
"""
from collections import defaultdict

import numpy as np

from shared_exec.plan import CONTROL


def cid(params):
    from visual_runner.families import cid as _cid
    return _cid("surround", params)


def conds_for(a, s):
    return (CONTROL, cid({"arm": "center"}), cid({"arm": "surround", "surround_angle": a, "surround_contrast": s}),
            cid({"arm": "center+surround", "surround_angle": a, "surround_contrast": s}))


def settings_of(payloads):
    out = set()
    for p in payloads:
        for a in p["arms"].get("se_gain_surround", []) + p["arms"].get("stage_trace", []):
            out.add((a["unit"]["surround_angle"], a["unit"]["surround_contrast"]))
    return sorted(out)


def lookup(payload, exp):
    """(cell, label) -> readouts dict for one experiment's arms in one image."""
    out = {}
    for a in payload["arms"][exp]:
        out[(tuple(a["unit"]["cell"]), a["label"])] = payload["forwards"][a["fid"]]["readouts"]
    return out


def visual_units(payloads, routes, keys):
    units = []
    for p in payloads:
        if "visual_surround" not in p["arms"]:
            continue
        V = lookup(p, "visual_surround")
        cells = sorted({c for c, _ in V})
        for cell in cells:
            for a, s in settings_of([p]):
                ctrl, C, S, CS = conds_for(a, s)
                u = {"image_id": p["image_id"], "cell": list(cell), "setting": (a, s)}
                for k in keys:
                    u[f"full:{k}"] = V[(cell, CS)][k] - V[(cell, S)][k] - V[(cell, C)][k] + V[(cell, ctrl)][k]
                    for r in routes:
                        u[f"{r}:{k}"] = (V[(cell, f"{CS}|{r}")][k] - V[(cell, f"{S}|{r}")][k]
                                         - V[(cell, f"{C}|{r}")][k] + V[(cell, ctrl)][k])
                units.append(u)
    return units


def se_units(payloads, sets, keys):
    units = []
    for p in payloads:
        if "se_gain_surround" not in p["arms"]:
            continue
        V = lookup(p, "se_gain_surround")
        for cell in sorted({c for c, _ in V}):
            for a, s in settings_of([p]):
                ctrl, C, S, CS = conds_for(a, s)
                R = lambda img, B=None, d=None, k=None: V[(cell, img if B is None else f"{img} @ {B} <- {d}")][k]
                u = {"image_id": p["image_id"], "cell": list(cell), "setting": (a, s)}
                for k in keys:
                    u[f"I:{k}"] = R(CS, k=k) - R(S, k=k) - R(C, k=k) + R(ctrl, k=k)
                    u[f"dC:{k}"], u[f"d0:{k}"] = R(CS, k=k) - R(C, k=k), R(S, k=k) - R(ctrl, k=k)
                    u[f"identity:{k}"] = max(abs(R(x, "identity", x, k) - R(x, k=k)) for x in (ctrl, C, S, CS))
                    for B in sets:
                        u[f"{B}:Iclamp:{k}"] = R(CS, B, ctrl, k) - R(S, B, ctrl, k) - R(C, B, ctrl, k) + R(ctrl, k=k)
                        pf, pr = R(C, B, CS, k) - R(C, k=k), R(CS, k=k) - R(CS, B, C, k)
                        af, ar = R(ctrl, B, S, k) - R(ctrl, k=k), R(S, k=k) - R(S, B, ctrl, k)
                        u[f"{B}:Gf:{k}"], u[f"{B}:Gr:{k}"] = pf - af, pr - ar
                units.append(u)
    return units


def stage_units(payloads, vectors, keys, taps):
    units = []
    for p in payloads:
        if "stage_trace" not in p["arms"]:
            continue
        arms = {(tuple(a["unit"]["cell"]), a["label"]): a["fid"] for a in p["arms"]["stage_trace"]}
        vec = vectors[p["image_id"]]
        for cell in sorted({c for c, _ in arms}):
            for a, s in settings_of([p]):
                ctrl, C, S, CS = conds_for(a, s)
                f = {x: arms[(cell, x)] for x in (ctrl, C, S, CS)}
                u = {"image_id": p["image_id"], "cell": list(cell), "setting": (a, s)}
                for k in keys:
                    v = {x: p["forwards"][f[x]]["readouts"][k] for x in f}
                    u[f"I:{k}"] = v[CS] - v[S] - v[C] + v[ctrl]
                for t in taps:
                    v = {x: vec[f"{f[x]}|{t}"].astype(np.float64) for x in f}
                    u[f"I:{t}"] = (v[CS] - v[S] - v[C] + v[ctrl]).tolist()
                    u[f"tap_ctrl:{t}"] = v[ctrl].tolist()
                units.append(u)
    return units


def mean(units, field, setting=None):
    per = defaultdict(list)
    for u in units:
        if setting is None or tuple(u["setting"]) == tuple(setting):
            per[u["image_id"]].append(u[field])
    if not per:
        return None
    return float(np.mean([np.mean(v) for v in per.values()]))


def ratio(num, den):
    return None if num is None or den in (None, 0) or abs(den) < 1e-12 else num / den
