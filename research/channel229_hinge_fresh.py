"""Channel 229: do pre-ReLU6 gate changes from inputs 53 and 72 approximately add? Frozen single-swap test.

Protocol: research/channel229_causal_protocol.md. Its SHA-256 is recorded in the manifest before any single swap
is measured on the evaluation pairs. The fresh mode stops if the protocol or this script changed afterwards.

Swap (as research/upstream_swap.py): in the zero-padded projection input x (112 x 20 x 20, output of
features[0][:-1]) the 3 x 3 window of the listed input channels around the RECIPIENT cell is replaced by the
window around the DONOR cell of the same image. Configurations: 53, 72, 53+72 and the frozen controls 40, 74,
40+74. Directions: into_inactive (active donor -> inactive recipient), into_active (the reverse).

At the recipient cell, type-5 anchor (offset index 5*4 + j, j = 2 dw, 3 dh):
  g0            channel-229 pre-ReLU6 gate, unswapped
  d_gate[cfg]   swapped gate - g0
  route[cfg]    W_out[oi, 229] * (ReLU6(g0 + d_gate) - ReLU6(g0))         (channel 229's contribution)
  total[cfg]    real regression head change at oi                          (all 672 channels)

Rules for the joint route, from the baseline and the two single swaps only:
  combined-then-ReLU6  H = w * (ReLU6(g0 + a + b) - ReLU6(g0))      a = d_gate[53], b = d_gate[72]
  plain addition       A = route[53] + route[72]
Informative pair: |w * (R(g0+a+b) - R(g0+a) - R(g0+b) + R(g0))| > 1e-6. Selection is computed by
select_informative(g0, a, b, w), which receives nothing from the joint swap.

Primary (into_inactive:dw, informative pairs): D = MAE_H - MAE_A (image-weighted), Q = MAE_H / MAE_A.
  95% percentile image bootstrap, 5000 resamples, numpy default_rng(20261130), same draws for D and Q.
  D interval touches or straddles 0 -> inconclusive; entirely above 0 -> plain addition performed better;
  entirely below 0 -> combined-then-ReLU6 performed better, meets the bar if Q <= 0.15, else below the bar.
Gate tolerance (separate check): in both directions, |mean eps| <= 0.02 and <= 0.10 |mean joint gate change|,
  eps = d_gate[53+72] - d_gate[53] - d_gate[72], image-weighted over all pairs.
Secondary: eps (signed, absolute), sign rule, total-width interaction (mean signed and mean absolute, with the
exact ReLU6-hinge / pre-ReLU6-residual split over all 672 channels), the other conditions, controls 40/74.

Modes (one at a time; each tag is written once):
  --discovery-smoke   46 discovery images only. Replays upstream_swap_pilot.json (all six configurations, both
                      directions), reproduces the protocol's discovery numbers (478 informative pairs, both MAEs),
                      and checks that selection depends on the baseline and single swaps only.
  --write-manifest    Freezes the protocol: records the SHA-256 of the protocol, this script, the saved joint rows
                      and the passing smoke output. Reads no image and no model.
  --manifest FILE     Evaluation on the frozen [3000:3200] pairs (previously exposed for joint swaps). Verifies the
                      manifest, replays the saved joint outputs, then measures the single swaps and scores once.

[4000:5000] stays sealed: this script never computes the val2017 shuffle. Evaluation image IDs come from the saved
shortlist_fresh_v1 files and are checked against each other.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402
from shortlist_fresh_test import Circuit, load_coco, swap_window  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
AUDIT = Path(__file__).resolve().parent / "audit"
PROTOCOL = REPO / "research/channel229_causal_protocol.md"
UPSTREAM_PILOT = AUDIT / "upstream_swap_pilot.json"
BOUNDARY_PILOT = AUDIT / "boundary_preference_pilot.json"
FRESH_ROWS = AUDIT / "shortlist_fresh_v1.json"
FRESH_MANIFEST_V1 = AUDIT / "shortlist_fresh_manifest_v1.json"
OUT_PREFIX = "channel229_hinge_"

CHANNEL = 229
ANCHOR_TYPE = 5
OFFSETS = {"dw": 2, "dh": 3}
DIRECTIONS = ["into_inactive", "into_active"]
TARGET = ("53", "72", "53+72")
CONTROL = ("ctrl_40", "ctrl_74", "ctrl_40+74")
CONFIGS = {"53": [53], "72": [72], "53+72": [53, 72], "ctrl_40": [40], "ctrl_74": [74], "ctrl_40+74": [40, 74]}
PRIMARY = ("into_inactive", "dw", TARGET)
INFORMATIVE_EPS = 1e-6
Q_BAR = 0.15
EPS_ABS_TOL = 0.02
EPS_REL_TOL = 0.10
SIGN_ZERO = 0.05
BOOT_REPS = 5000
BOOT_SEED = 20261130
TOL = 1e-4
FRESH_SLICE = (3000, 3200)
EXPOSURE = ("COCO val2017 [3000:3200]: previously exposed for joint 53+72 swaps (scored in shortlist_fresh_v1 and, "
            "records only, in cancellation_frozen_v1). The 53-only, 72-only and control 40/74 swaps are new "
            "measurements, made only after this manifest freezes the protocol.")
SEALED = "[4000:5000] sealed: not read, and its IDs are never computed by this script."
# Discovery values stated in the protocol (records-only calculation); the smoke must reproduce them.
PROTOCOL_DISCOVERY = {"informative_pairs": 478, "informative_images": 46, "mae_combined": 0.0071,
                      "mae_plain": 0.1295, "D": -0.1223, "Q": 0.0552}
PROTOCOL_ROUNDING = 6e-5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relu6(x):
    return float(min(max(x, 0.0), 6.0))


# ---------------------------------------------------------------------------------------------
# selection and scoring (records only; shared by the smoke, the saved-row check and the evaluation)
# ---------------------------------------------------------------------------------------------
def predicted_interaction(g0, a, b, w):
    return w * (relu6(g0 + a + b) - relu6(g0 + a) - relu6(g0 + b) + relu6(g0))


def select_informative(g0, a, b, w):
    """Uses only the baseline gate and the two single-swap gate changes."""
    return abs(predicted_interaction(g0, a, b, w)) > INFORMATIVE_EPS


def predictor_view(rec, singles):
    """The only fields selection may read."""
    A, B = singles
    return rec["g0"], rec["cfg"][A]["d_gate"], rec["cfg"][B]["d_gate"]


def selected_keys(recs, direction, offset, triple, w):
    A, B, _ = triple
    return [rec["key"] for rec in recs if rec["direction"] == direction and
            select_informative(*predictor_view(rec, (A, B)), w[offset])]


def _per_image(values):
    by = {}
    for iid, v in values:
        by.setdefault(iid, []).append(v)
    return {i: float(np.mean(v)) for i, v in by.items()}


def _boot(per, ids, idx):
    vals = np.array([per[i] for i in ids])
    b = vals[idx].mean(axis=1)
    return {"mean": float(vals.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "images": len(ids)}


def _boot_simple(values):
    per = _per_image(values)
    if not per:
        return None
    ids = sorted(per)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(ids), size=(BOOT_REPS, len(ids)))
    out = _boot(per, ids, idx)
    out["pairs"] = len(values)
    return out


def verdict(D, Q):
    lo, hi = D["ci95"]
    if lo <= 0 <= hi:
        return "inconclusive: the D interval touches or straddles zero"
    if lo > 0:
        return "plain addition performed better (D interval entirely above zero)"
    if Q["mean"] <= Q_BAR:
        return f"combined-then-ReLU6 performed better; meets the proposed bar (Q = {Q['mean']:.3f} <= {Q_BAR})"
    return f"combined-then-ReLU6 performed better; below the proposed bar (Q = {Q['mean']:.3f} > {Q_BAR})"


def score_condition(recs, direction, offset, triple, w):
    A, B, J = triple
    rs = [r for r in recs if r["direction"] == direction]
    all_images = sorted({r["image_id"] for r in rs})
    keep = set(selected_keys(rs, direction, offset, triple, w))
    inf = [r for r in rs if r["key"] in keep]
    eH, eA, eps_inf = [], [], []
    for r in inf:
        g0, a, b = predictor_view(r, (A, B))
        H = w[offset] * (relu6(g0 + a + b) - relu6(g0))
        Aadd = r["cfg"][A][f"route_{offset}"] + r["cfg"][B][f"route_{offset}"]
        m = r["cfg"][J][f"route_{offset}"]
        eH.append((r["image_id"], abs(m - H)))
        eA.append((r["image_id"], abs(m - Aadd)))
        eps_inf.append((r["image_id"], r["cfg"][J]["d_gate"] - a - b))
    cell = {"direction": direction, "offset": offset, "configs": list(triple), "pairs": len(rs),
            "images": len(all_images), "informative_pairs": len(inf),
            "informative_images": len({r["image_id"] for r in inf})}
    cell["images_without_informative_pair"] = cell["images"] - cell["informative_images"]
    if not inf:
        cell["verdict"] = "no informative pairs"
        return cell
    pH, pA = _per_image(eH), _per_image(eA)
    ids = sorted(pH)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(ids), size=(BOOT_REPS, len(ids)))
    vH, vA = np.array([pH[i] for i in ids]), np.array([pA[i] for i in ids])
    cell["mae_combined_then_relu6"] = _boot(pH, ids, idx)
    cell["mae_plain_addition"] = _boot(pA, ids, idx)
    cell["D"] = _boot({i: pH[i] - pA[i] for i in ids}, ids, idx)
    q_boot = vH[idx].mean(1) / vA[idx].mean(1)
    cell["Q"] = {"mean": float(vH.mean() / vA.mean()),
                 "ci95": [float(np.percentile(q_boot, 2.5)), float(np.percentile(q_boot, 97.5))]}
    cell["eps_informative_signed"] = _boot_simple(eps_inf)
    cell["eps_informative_abs"] = _boot_simple([(i, abs(v)) for i, v in eps_inf])
    cell["verdict"] = verdict(cell["D"], cell["Q"])
    return cell


def gate_summary(recs, direction, triple):
    A, B, J = triple
    rs = [r for r in recs if r["direction"] == direction]
    eps = [(r["image_id"], r["cfg"][J]["d_gate"] - r["cfg"][A]["d_gate"] - r["cfg"][B]["d_gate"]) for r in rs]
    joint = [(r["image_id"], r["cfg"][J]["d_gate"]) for r in rs]
    big = [(i, float(abs(v) > 0.05)) for i, v in eps]
    out = {"eps_signed": _boot_simple(eps), "eps_abs": _boot_simple([(i, abs(v)) for i, v in eps]),
           "joint_gate_change": _boot_simple(joint), "fraction_abs_eps_above_0.05": _boot_simple(big)}
    m, j = out["eps_signed"]["mean"], out["joint_gate_change"]["mean"]
    out["tolerance"] = {"abs_mean_eps": abs(m), "abs_limit": EPS_ABS_TOL,
                        "ratio_to_abs_mean_joint": abs(m) / abs(j) if j else float("inf"),
                        "ratio_limit": EPS_REL_TOL,
                        "pass": bool(abs(m) <= EPS_ABS_TOL and abs(m) <= EPS_REL_TOL * abs(j))}
    return out


def sign_rule(recs, direction, offset, triple, w):
    A, B, J = triple
    rows, bins = [], {"<0.05": [0, 0], "0.05-0.2": [0, 0], ">=0.2": [0, 0]}
    for r in recs:
        if r["direction"] != direction:
            continue
        g0, a, b = predictor_view(r, (A, B))
        pI = predicted_interaction(g0, a, b, w[offset])
        if abs(pI) < SIGN_ZERO:
            continue
        mI = r["cfg"][J][f"route_{offset}"] - r["cfg"][A][f"route_{offset}"] - r["cfg"][B][f"route_{offset}"]
        ok = bool(np.sign(mI) == np.sign(pI))
        rows.append((r["image_id"], float(ok)))
        dist = abs(g0 + a + b)
        k = "<0.05" if dist < 0.05 else ("0.05-0.2" if dist < 0.2 else ">=0.2")
        bins[k][0] += 1
        bins[k][1] += int(not ok)
    return {"image_weighted_agreement": _boot_simple(rows), "pairs": len(rows),
            "failures": int(sum(1 for _, ok in rows if not ok)),
            "by_distance_to_hinge_|g0+a+b|": {k: {"pairs": v[0], "failures": v[1]} for k, v in bins.items()}}


def total_interaction(recs, direction, offset, triple):
    A, B, J = triple
    rs = [r for r in recs if r["direction"] == direction]
    I = [(r["image_id"], r["cfg"][J][f"total_{offset}"] - r["cfg"][A][f"total_{offset}"] - r["cfg"][B][f"total_{offset}"])
         for r in rs]
    out = {"I_signed": _boot_simple(I), "I_abs": _boot_simple([(i, abs(v)) for i, v in I]),
           "joint_signed": _boot_simple([(r["image_id"], r["cfg"][J][f"total_{offset}"]) for r in rs]),
           "joint_abs": _boot_simple([(r["image_id"], abs(r["cfg"][J][f"total_{offset}"])) for r in rs])}
    tag = "target" if triple == TARGET else "control"
    if rs and f"split_{tag}" in rs[0]:
        hinge = [(r["image_id"], r[f"split_{tag}"][offset]["hinge"]) for r in rs]
        resid = [(r["image_id"], r[f"split_{tag}"][offset]["residual"]) for r in rs]
        out["hinge_part_signed"] = _boot_simple(hinge)
        out["hinge_part_abs"] = _boot_simple([(i, abs(v)) for i, v in hinge])
        out["pre_relu6_residual_part_signed"] = _boot_simple(resid)
        out["pre_relu6_residual_part_abs"] = _boot_simple([(i, abs(v)) for i, v in resid])
    return out


def score_all(recs, w):
    out = {"primary_condition": f"{PRIMARY[0]}:{PRIMARY[1]}", "conditions": {}, "gate": {}, "sign_rule": {},
           "total_width": {}}
    for label, triple in [("target", TARGET), ("control", CONTROL)]:
        for d in DIRECTIONS:
            out["gate"][f"{label}:{d}"] = gate_summary(recs, d, triple)
            for off in OFFSETS:
                key = f"{label}:{d}:{off}"
                out["conditions"][key] = score_condition(recs, d, off, triple, w)
                out["sign_rule"][key] = sign_rule(recs, d, off, triple, w)
                out["total_width"][key] = total_interaction(recs, d, off, triple)
    out["primary"] = out["conditions"][f"target:{PRIMARY[0]}:{PRIMARY[1]}"]
    out["gate_tolerance_pass"] = bool(all(out["gate"][f"target:{d}"]["tolerance"]["pass"] for d in DIRECTIONS))
    return out


def selection_checks(recs, w):
    """Selection must not change when every joint-swap value is hidden or shuffled across pairs."""
    res = {}
    rng = np.random.default_rng(0)
    for label, triple in [("target", TARGET), ("control", CONTROL)]:
        J = triple[2]
        hidden, shuffled = [], []
        perm = rng.permutation(len(recs))
        for k, r in enumerate(recs):
            h = {**r, "cfg": {**r["cfg"], J: {f: float("nan") for f in r["cfg"][J]}}}
            hidden.append(h)
            s = {**r, "cfg": {**r["cfg"], J: recs[perm[k]]["cfg"][J]}}
            shuffled.append(s)
        for d in DIRECTIONS:
            for off in OFFSETS:
                base = selected_keys(recs, d, off, triple, w)
                res[f"{label}:{d}:{off}"] = {
                    "selected": len(base),
                    "identical_with_joint_hidden": base == selected_keys(hidden, d, off, triple, w),
                    "identical_with_joint_shuffled": base == selected_keys(shuffled, d, off, triple, w)}
    res["pass"] = all(v["identical_with_joint_hidden"] and v["identical_with_joint_shuffled"]
                      for k, v in res.items() if isinstance(v, dict))
    return res


# ---------------------------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------------------------
def readouts(circ):
    return {off: float(circ.W_out[ANCHOR_TYPE * 4 + j, CHANNEL]) for off, j in OFFSETS.items()}


def hinge_split(circ, base_h, base_post, h, post, triple, oi):
    """Exact split of the total-width interaction at offset oi into a per-channel ReLU6-hinge part (using the
    single-swap gate changes) and the part due to pre-ReLU6 non-additivity."""
    A, B, J = triple
    g0 = base_h.double()
    a, b = (h[A] - base_h).double(), (h[B] - base_h).double()
    r6 = lambda t: t.clamp(0, 6)
    hinge_c = r6(g0 + a + b) - r6(g0 + a) - r6(g0 + b) + r6(g0)
    exact_c = (post[J] - post[A] - post[B] + base_post).double()
    w = circ.W_out[oi].double()
    exact, hinge = float((w * exact_c).sum()), float((w * hinge_c).sum())
    return {"exact_from_posts": exact, "hinge": hinge, "residual": exact - hinge}


def measure_image(circ, coco, iid, pairs, checks):
    """pairs: list of (direction, recipient, donor). Returns one record per entry."""
    img = fb.image_tensor(circ.model, coco, iid)
    il, _ = circ.model.transform([img])
    x = circ.block[:-1](il.tensors)[0]
    feat_e, h_b, post_b, out_b = circ.explicit(x)
    feat_r, out_rb = circ.real(x)
    feat_full = circ.block(il.tensors)[0]
    checks["features0_explicit_vs_real"].append(float((feat_e - feat_full).abs().max()))
    checks["features0_last_layer_vs_full_block"].append(float((feat_r - feat_full).abs().max()))
    checks["baseline_head_explicit_vs_real"].append(float((out_b - out_rb).abs().max()))
    x_pad = F.pad(x, (1, 1, 1, 1))
    for cell in {tuple(p[1]) for p in pairs}:                     # identity: donor = recipient, every config
        for chans in CONFIGS.values():
            checks["identity_swap"].append(float((circ.real(swap_window(x_pad, cell, cell, chans))[1] - out_rb)
                                                 .abs().max()))
    recs = []
    for direction, rec, don in pairs:
        rr, cc = rec
        g0 = float(h_b[CHANNEL, rr, cc])
        r = {"image_id": iid, "direction": direction, "recipient": list(rec), "donor": list(don), "g0": g0, "cfg": {}}
        hs, posts = {}, {}
        for name, chans in CONFIGS.items():
            xs = swap_window(x_pad, rec, don, chans)
            _, h_s, post_s, out_s = circ.explicit(xs)
            _, out_rs = circ.real(xs)
            hs[name], posts[name] = h_s[:, rr, cc], post_s[:, rr, cc]
            c = {"d_gate": float(h_s[CHANNEL, rr, cc]) - g0}
            for off, j in OFFSETS.items():
                oi = ANCHOR_TYPE * 4 + j
                c[f"route_{off}"] = float((post_s[CHANNEL, rr, cc] - post_b[CHANNEL, rr, cc]) * circ.W_out[oi, CHANNEL])
                c[f"total_{off}"] = float(out_rs[oi, rr, cc] - out_rb[oi, rr, cc])
                checks["explicit_vs_real_head_change"].append(
                    abs(float(out_s[oi, rr, cc] - out_b[oi, rr, cc]) - c[f"total_{off}"]))
            r["cfg"][name] = c
        for label, triple in [("target", TARGET), ("control", CONTROL)]:
            r[f"split_{label}"] = {}
            for off, j in OFFSETS.items():
                sp = hinge_split(circ, h_b[:, rr, cc], post_b[:, rr, cc], hs, posts, triple, ANCHOR_TYPE * 4 + j)
                tot = (r["cfg"][triple[2]][f"total_{off}"] - r["cfg"][triple[0]][f"total_{off}"] -
                       r["cfg"][triple[1]][f"total_{off}"])
                checks["interaction_from_posts_vs_head"].append(abs(sp["exact_from_posts"] - tot))
                r[f"split_{label}"][off] = sp
        recs.append(r)
    return recs


def new_checks():
    return {k: [] for k in ["features0_explicit_vs_real", "features0_last_layer_vs_full_block",
                            "baseline_head_explicit_vs_real", "identity_swap", "explicit_vs_real_head_change",
                            "interaction_from_posts_vs_head"]}


def max_checks(checks):
    mx = {k: (max(v) if v else float("nan")) for k, v in checks.items()}
    bad = {k: v for k, v in mx.items() if not (math.isfinite(v) and v <= TOL)}
    return mx, bad


def keyed(recs):
    for k, r in enumerate(recs):
        r["key"] = k
    return recs


# ---------------------------------------------------------------------------------------------
# saved discovery rows -> records (records only)
# ---------------------------------------------------------------------------------------------
def saved_discovery_records():
    up = json.loads(UPSTREAM_PILOT.read_text())
    ctrl = {k: v["control"] for k, v in up["controls"].items()}
    if ctrl != {"53": 40, "72": 74}:
        raise SystemExit(f"frozen controls differ from 40/74: {ctrl}")
    pre = {(r["image_id"], tuple(r["cell"])): r["pre"] for r in json.loads(BOUNDARY_PILOT.read_text())["records"]}
    by, order = {}, []
    for r in up["rows"]:
        k = (r["image_id"], r["direction"], tuple(r["recipient"]), tuple(r["donor"]))
        if k not in by:
            by[k] = {}
            order.append(k)
        by[k][r["config"]] = r
    recs = []
    for k in order:
        c = by[k]
        if sorted(c) != sorted(CONFIGS):
            raise SystemExit(f"saved discovery pair {k} lacks configurations")
        recs.append({"image_id": k[0], "direction": k[1], "recipient": list(k[2]), "donor": list(k[3]),
                     "g0": pre[(k[0], k[2])],
                     "cfg": {n: {"d_gate": c[n]["d_gate"], "route_dw": c[n]["d_dw_channel229"],
                                 "route_dh": c[n]["d_dh_channel229"], "total_dw": c[n]["d_dw"],
                                 "total_dh": c[n]["d_dh"]} for n in CONFIGS}})
    return keyed(recs), up


# ---------------------------------------------------------------------------------------------
# output helpers
# ---------------------------------------------------------------------------------------------
def outputs(tag):
    jf, mf = AUDIT / f"{OUT_PREFIX}{tag}.json", AUDIT / f"{OUT_PREFIX}{tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit(f"Output tag '{tag}' already exists. Choose a fresh --tag.")
    return jf, mf


def ci(x, d=4):
    if x is None:
        return "n/a"
    return f"{x['mean']:+.{d}f} [{x['ci95'][0]:+.{d}f}, {x['ci95'][1]:+.{d}f}]"


def summary_lines(scores, checks_max, extra_header):
    p = scores["primary"]
    md = extra_header + ["", "## Primary: into_inactive:dw (active donor, inactive recipient), informative pairs", ""]
    if "D" in p:
        md += [f"- informative pairs {p['informative_pairs']} in {p['informative_images']} images "
               f"(of {p['pairs']} pairs in {p['images']} images; {p['images_without_informative_pair']} images "
               f"without an informative pair)",
               f"- MAE combined-then-ReLU6 {ci(p['mae_combined_then_relu6'])}",
               f"- MAE plain addition {ci(p['mae_plain_addition'])}",
               f"- D = MAE_combined_then_ReLU6 − MAE_plain_addition = **{ci(p['D'])}**",
               f"- Q = MAE ratio {ci(p['Q'], 3)}",
               f"- pre-ReLU6 interaction ε on informative pairs: signed {ci(p['eps_informative_signed'])}, "
               f"absolute {ci(p['eps_informative_abs'])}",
               f"- **Verdict: {p['verdict']}**"]
    else:
        md.append(f"- {p['verdict']}")
    md += ["", "## Gate tolerance (separate check)", "",
           "| configs | direction | mean ε | mean \\|ε\\| | mean joint gate change | \\|ε\\|/\\|joint\\| | share \\|ε\\|>0.05 | pass |",
           "|---|---|---|---|---|---:|---:|---|"]
    for k, g in scores["gate"].items():
        t = g["tolerance"]
        md.append(f"| {k.split(':')[0]} | {k.split(':')[1]} | {ci(g['eps_signed'])} | {ci(g['eps_abs'])} | "
                  f"{ci(g['joint_gate_change'], 3)} | {t['ratio_to_abs_mean_joint']:.3f} | "
                  f"{g['fraction_abs_eps_above_0.05']['mean']:.4f} | {'yes' if t['pass'] else 'no'} |")
    md += ["", f"Gate tolerance for 53/72 (both directions, |mean ε| ≤ {EPS_ABS_TOL} and ≤ {EPS_REL_TOL:.0%} of "
           f"|mean joint gate change|): **{'passed' if scores['gate_tolerance_pass'] else 'failed'}**.", "",
           "## All conditions", "",
           "| configs:direction:offset | informative pairs / images | MAE combined | MAE plain | D | Q | verdict |",
           "|---|---|---|---|---|---|---|"]
    for k, c in scores["conditions"].items():
        if "D" not in c:
            md.append(f"| {k} | 0 | n/a | n/a | n/a | n/a | {c['verdict']} |")
            continue
        md.append(f"| {k} | {c['informative_pairs']} / {c['informative_images']} | "
                  f"{c['mae_combined_then_relu6']['mean']:.4f} | {c['mae_plain_addition']['mean']:.4f} | {ci(c['D'])} | "
                  f"{c['Q']['mean']:.3f} | {c['verdict'].split(';')[0].split(':')[0]} |")
    md += ["", "## Total width interaction I = joint − 53-only − 72-only (all pairs)", "",
           "A small signed mean with a large absolute mean means effects that cancel across pairs.", "",
           "| configs:direction:offset | mean signed I | mean \\|I\\| | mean joint | mean \\|joint\\| | ReLU6-hinge part (signed) | pre-ReLU6 residual part (signed) |",
           "|---|---|---|---|---|---|---|"]
    for k, t in scores["total_width"].items():
        md.append(f"| {k} | {ci(t['I_signed'])} | {ci(t['I_abs'])} | {ci(t['joint_signed'], 3)} | "
                  f"{ci(t['joint_abs'], 3)} | {ci(t.get('hinge_part_signed'))} | "
                  f"{ci(t.get('pre_relu6_residual_part_signed'))} |")
    md += ["", f"## Sign rule (informative pairs with |predicted I| ≥ {SIGN_ZERO})", ""]
    for k, s in scores["sign_rule"].items():
        a = s["image_weighted_agreement"]
        agreement = "n/a" if a is None else f"{a['mean']:.4f}"
        md.append(f"- {k}: {s['pairs']} pairs, {s['failures']} failures, image-weighted agreement {agreement}; "
                  f"by |g0+a+b|: {s['by_distance_to_hinge_|g0+a+b|']}")
    if checks_max:
        md += ["", "## Checks (max abs)", ""] + [f"- {k}: {v:.2e}" for k, v in checks_max.items()]
    return md


def write(jf, mf, out, md):
    with jf.open("x") as f:
        json.dump(out, f, indent=1)
    with mf.open("x") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


# ---------------------------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------------------------
def mode_discovery_smoke(args):
    jf, mf = outputs(args.tag)
    saved, up = saved_discovery_records()
    coco = load_coco()
    circ = Circuit()
    w = readouts(circ)
    failures = []
    if abs(w["dw"] - 1.1646) > 1e-4 or abs(w["dh"] - 0.8630) > 1e-4:
        failures.append(f"readout weights differ from the protocol: {w}")
    by_img = {}
    for r in saved:
        by_img.setdefault(r["image_id"], []).append((r["direction"], tuple(r["recipient"]), tuple(r["donor"])))
    images = sorted(by_img)
    if args.limit:
        images = images[:args.limit]
    checks = new_checks()
    replay = []
    with torch.no_grad():
        for iid in images:
            replay += measure_image(circ, coco, iid, by_img[iid], checks)
            print(f"image {iid}: {len(by_img[iid])} pair-directions, {len(replay)} so far", flush=True)
    keyed(replay)
    saved_sub = keyed([dict(r) for r in saved if r["image_id"] in set(images)])
    diff = {"g0_max_abs": 0.0, "max_abs_by_field": {}, "pair_order_mismatch": 0}
    for a, b in zip(replay, saved_sub, strict=True):
        if (a["image_id"], a["direction"], a["recipient"], a["donor"]) != \
                (b["image_id"], b["direction"], b["recipient"], b["donor"]):
            diff["pair_order_mismatch"] += 1
            continue
        diff["g0_max_abs"] = max(diff["g0_max_abs"], abs(a["g0"] - b["g0"]))
        for n in CONFIGS:
            for f_ in a["cfg"][n]:
                v = abs(a["cfg"][n][f_] - b["cfg"][n][f_])
                diff["max_abs_by_field"][f_] = max(diff["max_abs_by_field"].get(f_, 0.0), v)
    if diff["pair_order_mismatch"] or diff["g0_max_abs"] > TOL or max(diff["max_abs_by_field"].values()) > TOL:
        failures.append("replayed rows differ from upstream_swap_pilot.json")
    mx, bad = max_checks(checks)
    failures += [f"check {k} = {v:.2e}" for k, v in bad.items()]
    scores = score_all(replay, w)
    saved_scores = score_all(saved_sub, w)
    sel = selection_checks(replay, w)
    if not sel["pass"]:
        failures.append("selection changed when joint-swap values were hidden or shuffled")
    sel_saved = selected_keys(saved_sub, *PRIMARY[:2], TARGET, w) == selected_keys(replay, *PRIMARY[:2], TARGET, w)
    if not sel_saved:
        failures.append("replayed informative set differs from the saved-row informative set")
    agree = {}
    for k, c in scores["conditions"].items():
        s = saved_scores["conditions"][k]
        if "D" in c and "D" in s:
            agree[k] = {"informative_pairs_equal": c["informative_pairs"] == s["informative_pairs"],
                        "max_abs_diff_mae_D_Q": max(abs(c[q]["mean"] - s[q]["mean"]) for q in
                                                    ["mae_combined_then_relu6", "mae_plain_addition", "D", "Q"])}
    if any(not v["informative_pairs_equal"] or v["max_abs_diff_mae_D_Q"] > TOL for v in agree.values()):
        failures.append("scores from replayed rows differ from scores from saved rows")
    p = scores["primary"]
    protocol_check = None
    if not args.limit:
        got = {"informative_pairs": p["informative_pairs"], "informative_images": p["informative_images"],
               "mae_combined": p["mae_combined_then_relu6"]["mean"], "mae_plain": p["mae_plain_addition"]["mean"],
               "D": p["D"]["mean"], "Q": p["Q"]["mean"]}
        protocol_check = {k: {"protocol": PROTOCOL_DISCOVERY[k], "replay": got[k],
                              "ok": (got[k] == PROTOCOL_DISCOVERY[k]) if isinstance(PROTOCOL_DISCOVERY[k], int)
                              else abs(got[k] - PROTOCOL_DISCOVERY[k]) <= PROTOCOL_ROUNDING} for k in got}
        if not all(v["ok"] for v in protocol_check.values()):
            failures.append("discovery replay does not reproduce the protocol's stated values")
    out = {"mode": "discovery smoke (46 discovery images; no evaluation image read)", "limit": args.limit,
           "protocol": str(PROTOCOL.relative_to(REPO)), "protocol_sha256_at_smoke": sha256(PROTOCOL),
           "script_sha256": sha256(__file__), "upstream_pilot_sha256": sha256(UPSTREAM_PILOT),
           "readouts": w, "images": len(images), "pair_directions": len(replay),
           "replay_vs_saved": diff, "checks_max": mx, "selection_checks": sel,
           "replayed_vs_saved_informative_set_identical": sel_saved, "replayed_vs_saved_scores": agree,
           "protocol_values_check": protocol_check, "failures": failures, "pass": not failures,
           "scores": scores, "rows": replay}
    header = [f"# Channel 229 combined-then-ReLU6 test: discovery smoke ({args.tag})", "",
              f"{len(images)} discovery images, {len(replay)} pair-directions; no evaluation image read.",
              f"Result: **{'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}**.", "",
              f"- replay vs `upstream_swap_pilot.json`: g0 max abs {diff['g0_max_abs']:.2e}; by field "
              + ", ".join(f"{k} {v:.2e}" for k, v in diff["max_abs_by_field"].items()),
              f"- selection uses only the baseline and single swaps: identical with joint values hidden and shuffled "
              f"in every condition: {sel['pass']}; replayed and saved informative sets identical: {sel_saved}",
              f"- protocol discovery values reproduced: "
              + ("skipped (--limit)" if protocol_check is None else
                 ", ".join(f"{k} {v['replay']:.4f}" if isinstance(v['replay'], float) else f"{k} {v['replay']}"
                           for k, v in protocol_check.items())),
              "", "These are discovery numbers. They check the code and the protocol's stated values, not generalization."]
    write(jf, mf, out, summary_lines(scores, mx, header))
    if failures:
        raise SystemExit("discovery smoke FAILED: " + "; ".join(failures))


def evaluation_pairs():
    """Frozen evaluation pairs and IDs from the saved shortlist_fresh_v1 files (no val2017 shuffle computed)."""
    fresh = json.loads(FRESH_ROWS.read_text())
    man = json.loads(FRESH_MANIFEST_V1.read_text())
    ids = man["split"]["image_ids"]
    if list(man["split"]["slice"]) != list(FRESH_SLICE) or fresh["fresh_images"] != ids or len(ids) != 200:
        raise SystemExit("saved fresh IDs disagree between shortlist_fresh_v1.json and its manifest")
    pairs = fresh["pairs"]
    if len(pairs) != 7669 or not {p["image_id"] for p in pairs} <= set(ids):
        raise SystemExit("saved fresh pairs are not the frozen 7,669 pairs inside [3000:3200]")
    joint = {}
    for r in fresh["rows"]:
        joint[(r["image_id"], r["direction"], tuple(r["recipient"]), tuple(r["donor"]), r["offset"])] = r
    return ids, pairs, joint


def mode_manifest(args):
    mpath = AUDIT / f"{OUT_PREFIX}manifest_{args.tag}.json"
    if mpath.exists():
        raise SystemExit(f"{mpath} already exists. Choose a fresh --tag.")
    smoke = json.loads(Path(args.smoke).read_text())
    if not smoke.get("pass") or smoke.get("limit"):
        raise SystemExit("the discovery smoke must be a full (no --limit) passing run")
    if smoke["script_sha256"] != sha256(__file__):
        raise SystemExit("script changed since the discovery smoke; rerun the smoke with a fresh tag")
    ids, pairs, _ = evaluation_pairs()
    disc = {r["image_id"] for r in json.loads(UPSTREAM_PILOT.read_text())["rows"]}
    if disc & set(ids):
        raise SystemExit("evaluation images overlap the discovery images")
    manifest = {
        "purpose": "Freeze the channel-229 combined-then-ReLU6 protocol before any single-swap measurement on the "
                   "evaluation pairs.",
        "protocol": {"path": str(PROTOCOL.relative_to(REPO)), "sha256": sha256(PROTOCOL)},
        "script": {"path": str(Path(__file__).resolve().relative_to(REPO)), "sha256": sha256(__file__)},
        "discovery_smoke": {"path": args.smoke, "sha256": sha256(args.smoke),
                            "protocol_sha256_at_smoke": smoke["protocol_sha256_at_smoke"]},
        "evaluation": {"dataset": "COCO val2017", "slice": list(FRESH_SLICE), "image_ids": ids,
                       "pairs": len(pairs), "pairs_source": {"path": str(FRESH_ROWS.relative_to(REPO)),
                                                             "sha256": sha256(FRESH_ROWS)},
                       "id_source": {"path": str(FRESH_MANIFEST_V1.relative_to(REPO)), "sha256": sha256(FRESH_MANIFEST_V1)},
                       "exposure": EXPOSURE},
        "sealed": SEALED,
        "intervention": {"site": "3x3 window of features[0][:-1] output (112 x 20 x 20, zero-padded) around the "
                                 "recipient, replaced by the donor's window", "configs": CONFIGS,
                         "directions": DIRECTIONS, "anchor": "source 0, recipient cell, type 5",
                         "output": "channel 229 route W_out[5*4+j, 229] * dReLU6(gate); total = real head change"},
        "primary": {"condition": "into_inactive:dw (active donor, inactive recipient)",
                    "selection": f"informative if |w (R(g0+a+b) - R(g0+a) - R(g0+b) + R(g0))| > {INFORMATIVE_EPS}, "
                                 "from the baseline and single-swap gate changes only",
                    "statistic": "D = MAE_combined_then_ReLU6 - MAE_plain_addition (image-weighted, informative "
                                 "pairs); Q = MAE ratio",
                    "interval": f"95% percentile image bootstrap, {BOOT_REPS} resamples, numpy default_rng({BOOT_SEED})",
                    "verdict": "D interval touches or straddles 0: inconclusive; entirely above 0: plain addition "
                               f"performed better; entirely below 0: meets the proposed bar if Q <= {Q_BAR}, "
                               "otherwise below the bar"},
        "gate_tolerance": f"separate check: both directions, |mean eps| <= {EPS_ABS_TOL} and <= {EPS_REL_TOL} x "
                          "|mean joint gate change|, image-weighted over all pairs",
        "secondary": "eps signed and absolute; sign rule (|pred I| >= 0.05); total-width interaction mean signed and "
                     "mean absolute with the exact ReLU6-hinge / pre-ReLU6-residual split; other conditions; "
                     "controls 40/74",
        "stop_rules": f"stop before scoring if any reconstruction, identity, or joint-replay check exceeds {TOL}; "
                      "stop if the protocol or script SHA-256 differs from this manifest",
    }
    with mpath.open("x") as f:
        json.dump(manifest, f, indent=2)
    print(f"protocol frozen: {manifest['protocol']['path']} sha256 {manifest['protocol']['sha256']}")
    print(f"evaluation: {len(ids)} images, {len(pairs)} frozen pairs (previously exposed for joint swaps)")
    print(f"saved: {mpath}")


def mode_evaluation(args):
    jf, mf = outputs(args.tag)
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest["protocol"]["sha256"] != sha256(PROTOCOL):
        raise SystemExit("protocol changed since the manifest froze it; stopping before any measurement")
    if manifest["script"]["sha256"] != sha256(__file__):
        raise SystemExit("script changed since the manifest was written; stopping before any measurement")
    if manifest["evaluation"]["pairs_source"]["sha256"] != sha256(FRESH_ROWS):
        raise SystemExit("saved joint rows changed since the manifest; stopping")
    ids, pairs, joint = evaluation_pairs()
    if ids != manifest["evaluation"]["image_ids"]:
        raise SystemExit("evaluation IDs differ from the manifest; stopping")
    print(f"manifest verified: protocol {manifest['protocol']['sha256'][:12]}, {len(pairs)} pairs", flush=True)
    coco = load_coco()
    circ = Circuit()
    w = readouts(circ)
    by_img = {}
    for p in pairs:
        by_img.setdefault(p["image_id"], [])
        by_img[p["image_id"]] += [("into_inactive", tuple(p["inactive"]), tuple(p["active"])),
                                  ("into_active", tuple(p["active"]), tuple(p["inactive"]))]
    checks = new_checks()
    replay = {"gate_base": [], "gate_swap": [], "contrib_229": [], "measured": []}
    recs = []
    with torch.no_grad():
        for iid in sorted(by_img):
            rs = measure_image(circ, coco, iid, by_img[iid], checks)
            for r in rs:                                  # joint replay against the saved fresh rows
                J = r["cfg"]["53+72"]
                for off in OFFSETS:
                    s = joint[(iid, r["direction"], tuple(r["recipient"]), tuple(r["donor"]), off)]
                    replay["gate_base"].append(abs(r["g0"] - s["gate_base"]))
                    replay["gate_swap"].append(abs(r["g0"] + J["d_gate"] - s["gate_swap"]))
                    replay["contrib_229"].append(abs(J[f"route_{off}"] - s["contrib_229"]))
                    replay["measured"].append(abs(J[f"total_{off}"] - s["measured"]))
            bad_replay = {k: max(v) for k, v in replay.items() if v and max(v) > TOL}
            if bad_replay:
                raise SystemExit(f"image {iid}: joint replay disagrees with the saved rows {bad_replay}; stopping "
                                 "before scoring")
            recs += rs
            print(f"image {iid}: {len(rs)} pair-directions, {len(recs)} so far", flush=True)
    keyed(recs)
    mx, bad = max_checks(checks)
    replay_max = {k: max(v) for k, v in replay.items()}
    if bad:
        with jf.open("x") as f:
            json.dump({"status": "stopped before scoring: check failed", "checks_max": mx,
                       "joint_replay_max": replay_max}, f, indent=1)
        raise SystemExit(f"check failed before scoring: {bad}")
    sel = selection_checks(recs, w)
    if not sel["pass"]:
        raise SystemExit("selection depends on joint-swap values; stopping before scoring")
    scores = score_all(recs, w)
    out = {"manifest": args.manifest, "manifest_sha256": sha256(args.manifest),
           "protocol_sha256": sha256(PROTOCOL), "exposure": EXPOSURE, "sealed": SEALED, "readouts": w,
           "images_with_pairs": len(by_img), "pair_directions": len(recs), "checks_max": mx,
           "joint_replay_max_abs": replay_max, "selection_checks": sel, "scores": scores, "rows": recs}
    header = [f"# Channel 229 combined-then-ReLU6 test: evaluation ({args.tag})", "",
              f"{EXPOSURE}", f"Protocol `{PROTOCOL.relative_to(REPO)}` frozen in `{args.manifest}` "
              f"(sha256 {manifest['protocol']['sha256'][:12]}). {SEALED}", "",
              f"{len(by_img)} images, {len(recs)} pair-directions. Joint replay vs saved rows (max abs): "
              + ", ".join(f"{k} {v:.2e}" for k, v in replay_max.items()) + ".",
              f"Selection unchanged with joint values hidden and shuffled: {sel['pass']}."]
    write(jf, mf, out, summary_lines(scores, mx, header))


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--discovery-smoke", action="store_true")
    g.add_argument("--write-manifest", action="store_true")
    g.add_argument("--manifest")
    p.add_argument("--tag", required=True)
    p.add_argument("--smoke", help="--write-manifest only: path of the passing discovery smoke JSON")
    p.add_argument("--limit", type=int, default=0, help="--discovery-smoke only: first N discovery images")
    args = p.parse_args()
    if args.limit and not args.discovery_smoke:
        p.error("--limit applies to --discovery-smoke only")
    if args.write_manifest and not args.smoke:
        p.error("--write-manifest needs --smoke")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    if args.discovery_smoke:
        mode_discovery_smoke(args)
    elif args.write_manifest:
        mode_manifest(args)
    else:
        mode_evaluation(args)


if __name__ == "__main__":
    main()
