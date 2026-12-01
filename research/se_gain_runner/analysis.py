"""Image-weighted aggregation and the three-case reading.

Per unit (image, cell, surround setting) and readout:
  I        = R(CS) - R(S) - R(C) + R(ctrl)                       intact centre-by-surround interaction
  Iclamp_B = R(CS|ctrl@B) - R(S|ctrl@B) - R(C|ctrl@B) + R(ctrl)  same, all four conditions sharing the control's gains at B
  Gf_B     = [R(C|CS@B) - R(C)] - [R(ctrl|S@B) - R(ctrl)]        forward swap: surround's gains implanted into the no-surround images
  Gr_B     = [R(CS) - R(CS|C@B)] - [R(S) - R(S|ctrl@B)]          reverse swap: what the surround images lose when given the no-surround gains
Ratios are image-weighted means divided by the image-weighted mean of I (bootstrapped as ratios of resampled means):
  retained_B = Iclamp_B / I,   recreated_fwd_B = Gf_B / I,   recreated_rev_B = Gr_B / I
"""
from collections import defaultdict

import numpy as np

CASES = {
    "case1": "clamping reduces the interaction and the reciprocal swap recreates it in both directions: "
             "SE gains at this set carry the interaction",
    "case2": "clamping reduces the interaction but the swap does not recreate it in at least one direction: "
             "the gains are needed but act jointly with the pixel change (not sufficient on their own)",
    "case3": "clamping leaves the interaction largely intact: it travels mainly by the local spatial path, not these gains",
    "between": "between the bars: neither clearly reduced nor clearly intact, or recreation inconclusive",
    "no_interaction": "the intact interaction is not distinguishable from zero, so there is nothing to mediate",
}


def per_image(pairs):
    d = defaultdict(list)
    for iid, v in pairs:
        d[iid].append(v)
    ids = sorted(d)
    return ids, np.array([np.mean(d[i]) for i in ids])


def summarize(units, field, reps, seed, min_images=5):
    ids, a = per_image([(u["image_id"], u[field]) for u in units])
    res = {"mean": float(a.mean()), "ci95": None, "images": len(ids), "units": len(units)}
    if len(ids) >= min_images and reps:
        rng = np.random.default_rng(seed)
        b = a[rng.integers(0, len(ids), size=(reps, len(ids)))].mean(1)
        res["ci95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    return res


def ratio(units, num, den, reps, seed, min_images=5):
    ids, a = per_image([(u["image_id"], u[num]) for u in units])
    _, d = per_image([(u["image_id"], u[den]) for u in units])
    res = {"mean": float(a.mean() / d.mean()) if d.mean() != 0 else None, "ci95": None, "images": len(ids)}
    if len(ids) >= min_images and reps and d.mean() != 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(ids), size=(reps, len(ids)))
        den_b = d[idx].mean(1)
        ok = den_b != 0
        r = a[idx].mean(1)[ok] / den_b[ok]
        res["ci95"] = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    return res


def _lo(x):
    return None if x["mean"] is None else (x["ci95"][0] if x.get("ci95") else x["mean"])


def _hi(x):
    return None if x["mean"] is None else (x["ci95"][1] if x.get("ci95") else x["mean"])


def reading(I, retained, rec_f, rec_r, bars):
    """Three-case reading. With intervals, a bar must be cleared by the whole interval; without, by the point."""
    if I.get("ci95") and I["ci95"][0] <= 0 <= I["ci95"][1]:
        return "no_interaction"
    if retained["mean"] is None:
        return "no_interaction"
    if _lo(retained) >= bars["intact_min"]:
        return "case3"
    if _hi(retained) <= bars["reduced_max"]:
        ok = [r["mean"] is not None and _lo(r) >= bars["recreated_min"] for r in (rec_f, rec_r)]
        fail = [r["mean"] is None or _hi(r) < bars["recreated_min"] for r in (rec_f, rec_r)]
        if all(ok):
            return "case1"
        if any(fail):
            return "case2"
    return "between"


def score(units, readouts, sets, bars, reps, seed):
    """units: list of dicts with image_id and, per readout, the unit_values dict. Returns a nested table."""
    table = {}
    for k in readouts:
        rows = [dict(image_id=u["image_id"], **u["values"][k]) for u in units]
        t = {f: summarize(rows, f, reps, seed) for f in ("I", "dC", "d0", "identity_max_abs")}
        for B in sets:
            for f in ("Iclamp", "Gf", "Gr", "Pf", "Pr", "Af", "Ar"):
                t[f"{B}:{f}"] = summarize(rows, f"{B}:{f}", reps, seed)
            t[f"{B}:retained"] = ratio(rows, f"{B}:Iclamp", "I", reps, seed)
            t[f"{B}:recreated_fwd"] = ratio(rows, f"{B}:Gf", "I", reps, seed)
            t[f"{B}:recreated_rev"] = ratio(rows, f"{B}:Gr", "I", reps, seed)
            t[f"{B}:reading"] = reading(t["I"], t[f"{B}:retained"], t[f"{B}:recreated_fwd"], t[f"{B}:recreated_rev"], bars)
        table[k] = t
    return table
