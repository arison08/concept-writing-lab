"""Trace aggregation, the registered nomination rule, and patch scoring.

Trace (per tap, image-weighted: units are averaged within image first, then across images)
  rho_core   RMS(I) / (RMS(C - ctrl) + RMS(S - ctrl)) over all channels of the core footprint
  ring_cum_k fraction of the receptive field's interaction energy inside the core expanded by k rings
Nomination (protocol [nomination], fixed before the discovery trace)
  tap      the block boundary (b0..b12) with the largest image-weighted increase in rho_core over the preceding
           boundary (input -> b0 -> ... -> b12). With every SE gain fixed, each block is affine except its
           activations, so an interaction can only be created at ReLU/Hardswish; the jump marks the block where
           the centre-by-surround interaction grows most relative to the two main effects at the target footprint.
  window   the core expanded by the smallest k whose image-weighted ring_cum_k reaches window_energy
  channels as registered ("all")
Patch scores per readout and unit (T = clamped intact, rem/rec/off_* = patch batches, all under the clamp)
  I        T[CS] - T[S] - T[C] + T[ctrl]
  d_id     identity-patched interaction minus I (must be 0)
  d_rem    removal interaction (CS<-C, S<-ctrl) minus I;      removed  = -d_rem / I
  G_rec    [rec[C] - T[C]] - [rec[ctrl] - T[ctrl]];             recreated = G_rec / I;  d_rec = rec interaction - I
  off_*    the same at the off-centre window; spec_rem = d_rem - d_off_rem, spec_rec = G_rec - G_off_rec
Ratios are ratios of image-weighted means and are reported only when I is separated from zero: its 95% image
bootstrap interval excludes zero and |mean| >= separation x the interval half-width.
"""
from collections import defaultdict

import numpy as np

from se_gain_runner.analysis import per_image, ratio, summarize

ARMS = ("ctrl", "C", "S", "CS")


def inter(r):
    return r["CS"] - r["S"] - r["C"] + r["ctrl"]


def image_mean(units, fn):
    ids, a = per_image([(u["image_id"], fn(u)) for u in units if fn(u) is not None])
    return float(a.mean()) if len(ids) else None


# ------------------------------------------------------------------------------------------------ trace
def trace_table(units, taps):
    rows = []
    for t in taps:
        us = [u for u in units if t in u["trace"]]
        if not us:
            continue
        g = us[0]["geometry"][t]
        row = {"tap": t, "shape": g["shape"], "core_size": [g["core"][1] - g["core"][0] + 1, g["core"][3] - g["core"][2] + 1],
               "units": len(us), "images": len({u["image_id"] for u in us})}
        for f in ("rms_I_core", "rms_dC_core", "rms_dS_core", "rms_I_rf", "rho_core", "core_energy_fraction"):
            row[f] = image_mean(us, lambda u, f=f: u["trace"][t][f])
        kmax = max(len(u["trace"][t]["ring_energy"]) for u in us)

        def cum(u, k):
            e = np.array(u["trace"][t]["ring_energy"])
            tot = e.sum()
            return float(e[:k + 1].sum() / tot) if tot > 0 else None
        row["ring_cum"] = [image_mean(us, lambda u, k=k: cum(u, k)) for k in range(kmax)]
        rows.append(row)
    # block boundaries: change from the preceding boundary; fine taps inside block i: change from its input b(i-1)
    by_tap = {r["tap"]: r for r in rows}
    prev = None
    for row in rows:
        if "." in row["tap"]:
            i = int(row["tap"].split(".")[0][1:])
            ref = by_tap.get("input" if i == 0 else f"b{i - 1}")
        else:
            ref, prev = prev, row
        row["rho_jump"] = None if ref is None or row["rho_core"] is None or ref["rho_core"] is None \
            else row["rho_core"] - ref["rho_core"]
    return rows


def channel_ranking(units, arrays_by_image, tap, top=10):
    """Image-weighted mean signed core interaction per channel at a tap (informational)."""
    per = defaultdict(list)
    for u in units:
        key = f"r{u['cell'][0]}c{u['cell'][1]}|{tap}|I_core_mean"
        per[u["image_id"]].append(arrays_by_image[u["image_id"]][key])
    m = np.mean([np.mean(v, 0) for v in per.values()], 0)
    order = np.argsort(-np.abs(m))
    share = float(np.square(m[order[:top]]).sum() / np.square(m).sum()) if np.square(m).sum() > 0 else None
    return {"channels": [int(c) for c in order[:top]], "mean_I_core": [float(m[c]) for c in order[:top]],
            "share_of_squared_mean": share}


def nominate(rows, rule):
    blocks = [r for r in rows if r["tap"].startswith("b") and "." not in r["tap"] and r["rho_jump"] is not None]
    if rule["statistic"] != "rho_jump":
        raise SystemExit(f"nomination statistic {rule['statistic']!r} is not implemented")
    best = max(blocks, key=lambda r: r["rho_jump"])
    k = next((i for i, v in enumerate(best["ring_cum"]) if v is not None and v >= rule["window_energy"]),
             len(best["ring_cum"]) - 1)
    return {"tap": best["tap"], "channels": rule["channels"], "window": {"kind": "core", "rings": int(k)},
            "statistic": rule["statistic"], "rho_jump": best["rho_jump"], "rho_core": best["rho_core"],
            "ring_cum_at_window": best["ring_cum"][k], "window_energy_bar": rule["window_energy"],
            "ranking": sorted(([r["tap"], r["rho_jump"]] for r in blocks), key=lambda x: -x[1])}


# ------------------------------------------------------------------------------------------------ patches
def unit_values(u, key):
    T, P = u["clamped"], u.get("patch", {})
    v = lambda d: {a: d[a][key] for a in ARMS}
    t = v(T)
    out = {"I": inter(t), "I_natural": inter(v(u["natural"])), "dC": t["C"] - t["ctrl"], "dS": t["S"] - t["ctrl"]}
    if "identity" in P:
        out["d_id"] = inter(v(P["identity"])) - out["I"]
    for pre, rem, rec in (("", "removal", "recreation"), ("off_", "off_removal", "off_recreation")):
        if rem in P:
            r = v(P[rem])
            out[f"{pre}I_rem"] = inter(r)
            out[f"{pre}d_rem"] = inter(r) - out["I"]
        if rec in P:
            r = v(P[rec])
            out[f"{pre}G_rec"] = (r["C"] - t["C"]) - (r["ctrl"] - t["ctrl"])
            out[f"{pre}I_rec"] = inter(r)
            out[f"{pre}d_rec"] = inter(r) - out["I"]
        if f"{pre}d_rem" in out:
            out[f"{pre}neg_d_rem"] = -out[f"{pre}d_rem"]
    if "off_d_rem" in out:
        out["spec_rem"] = out["d_rem"] - out["off_d_rem"]
        out["spec_rec"] = out["G_rec"] - out["off_G_rec"]
    return out


def separated(I, sep):
    if I.get("ci95") is None:
        return False
    lo, hi = I["ci95"]
    if lo <= 0 <= hi:
        return False
    return abs(I["mean"]) >= sep * (hi - lo) / 2


def score(units, readouts, reps, seed, reading):
    table = {}
    for k in readouts:
        rows = [dict(image_id=u["image_id"], **unit_values(u, k)) for u in units]
        fields = list(dict.fromkeys(f for r in rows for f in r if f != "image_id"))
        has = lambda f: [r for r in rows if r.get(f) is not None]
        # off-centre fields cover only units whose geometry allows the control; their units/images are reported
        t = {f: summarize(has(f), f, reps, seed) for f in fields if has(f)}
        t["separated"] = separated(t["I"], reading["separation"])
        if t["separated"]:
            for name, num, den in (("removed", "neg_d_rem", "I"), ("recreated", "G_rec", "I"),
                                   ("off_removed", "off_neg_d_rem", "I"), ("off_recreated", "off_G_rec", "I"),
                                   ("clamped_vs_natural", "I", "I_natural")):
                if num in t:
                    t[name] = ratio(has(num), num, den, reps, seed)
        table[k] = t
    return table


def _lo(x):
    return x["ci95"][0] if x.get("ci95") else x["mean"]


def _hi(x):
    return x["ci95"][1] if x.get("ci95") else x["mean"]


def read_primary(t, bars):
    """The registered reading for the primary readout. Needs intervals."""
    if not t.get("separated"):
        return {"label": "no_separated_interaction", "text": "the clamped interaction is not separated from zero; "
                "patch ratios are not interpreted"}
    rem = t.get("removed")
    rec = t.get("recreated")
    carries = rem is not None and rem["mean"] is not None and _lo(rem) >= bars["removal_min"]
    recreates = rec is not None and rec["mean"] is not None and _lo(rec) >= bars["recreation_min"]
    label = {(True, True): "carries_and_recreates", (True, False): "necessary_not_sufficient",
             (False, True): "sufficient_not_necessary", (False, False): "neither"}[(carries, recreates)]
    sign = np.sign(t["I"]["mean"])
    spec = {}
    for name, f, want in (("removal", "spec_rem", -sign), ("recreation", "spec_rec", sign)):
        if f in t:
            lo, hi = _lo(t[f]), _hi(t[f])
            spec[name] = bool((lo > 0 or hi < 0) and np.sign(t[f]["mean"]) == want)
    return {"label": label, "removal_clears_bar": carries, "recreation_clears_bar": recreates,
            "off_centre_specific": spec}
