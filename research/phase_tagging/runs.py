"""Read-only analysis of phase-engine runs: four-arm interaction and its phase DFT within what the grid supports.

For every unit (image, cell, pair, contrast) and readout:
  I(phi_A, phi_B) = R(A+B) - R(A) - R(B) + R(0)            measured, from the shard
  I_engine        = P_engine - R(A) - R(B) + R(0)           P_engine = the sealed tap:<primary> prediction of R(A+B)
  I_power         = P_power  - R(A) - R(B) + R(0)           phase-blind baseline (sealed)
  I_additive      = 0                                        by definition
A unit enters the DFT only when every grid point is present and no arm at any point clipped. Families whose bins the
grid cannot see, or sees only confounded with same- or lower-order harmonics, are not scored.

Files are opened for reading only. Each sealed prediction file is re-hashed against the hash in its shard. A run
measured under a frozen manifest is refused until its frozen score exists, unless a frozen phase_tag proposal for
that protocol is supplied (the analysis is then the proposal's frozen scoring).
"""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase_tagging import grid as G

TWO_PI = 2 * np.pi
READOUTS = ["z229_center", "f229_center", "f229_mean3", "g229_pre", "g229_post", "route229_dw", "x53", "x72",
            "L0t5:dw"]
ACTIVATION_PAIRS = [("Hardswish (projection filter 229)", "z229_center", "f229_center"),
                    ("ReLU6 (regression gate 229)", "g229_pre", "g229_post")]
SLOPES = {"f229_center": lambda z: 0.0 if z <= -3 else 1.0 if z >= 3 else (2 * z + 3) / 6,   # Hardswish'
          "g229_post": lambda z: 1.0 if 0 < z < 6 else 0.0}                                    # ReLU6'
PRE_OF = {post: pre for _, pre, post in ACTIVATION_PAIRS}
SOURCES = ("I", "I_engine", "I_power", "I_trans")
SCORED = ("resolved", "merged")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_gz(path):
    with gzip.open(path, "rt") as fh:
        return json.loads(fh.read())


def open_run(run_dir, proposal=None):
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    if man.get("frozen_sha256"):
        scored = [p for p in run_dir.glob("score__*.json")
                  if json.loads(p.read_text()).get("frozen_sha256") == man["frozen_sha256"]]
        own = proposal is not None and proposal["protocol_sha256"] == man["protocol_sha256"]
        if not scored and not own:
            raise SystemExit(f"{run_dir.name} was measured under a frozen manifest and has no frozen score yet; "
                             "score it first (or pass the frozen phase_tag proposal for this protocol)")
    images, problems = [], []
    for p in sorted((run_dir / "shards").glob("image_*.json.gz")):
        sh = read_gz(p)
        for cell in sh["cells"]:
            fp = run_dir / "predictions" / cell["predictions_file"]
            if sha256(fp) != cell["predictions_sha256"]:
                problems.append(f"{fp.name}: hash differs from the one recorded before the joint forward")
            cell["predictions"] = read_gz(fp)
        images.append(sh)
    return man, images, problems


def units(man, images, engine_tap=None):
    keys = man["readout_keys"]
    tap = engine_tap or man["primary_tap"]
    out = defaultdict(lambda: {"points": [], "clipped": False})
    for sh in images:
        for cell in sh["cells"]:
            iso = {r["key"]: r for r in cell["isolated"]}
            C = np.array(iso["control"]["r"])
            preds = {j["id"]: j for j in cell["predictions"]["joints"]}
            for r in cell["joint"]:
                a, b = iso[r["a_key"]], iso[r["b_key"]]
                key = (sh["image_id"], tuple(cell["cell"]), r["params"]["pair"], r["params"]["contrast"])
                u = out[key]
                A, B, J = np.array(a["r"]), np.array(b["r"]), np.array(r["r"])
                p = preds[r["id"]]["pred"]
                u["points"].append({
                    "phi": (TWO_PI * a["comp"]["phase8"] / 8, TWO_PI * b["comp"]["phase8"] / 8),
                    "I": J - A - B + C,
                    "I_engine": np.array(p[f"tap:{tap}"]) - A - B + C,
                    "I_power": np.array(p["power"]) - A - B + C,
                    "dJ": J - C, "C": C})
                u["clipped"] |= bool(r["clipped"])
    return keys, dict(out)


def analyze(man, images, readouts=READOUTS, reps=2000, seed=20261202):
    keys, us = units(man, images)
    readouts = [k for k in readouts if k in keys]
    by_group = defaultdict(list)
    excluded = {"clipped": 0, "incomplete": 0}
    grids = {}
    for key, u in us.items():
        g = G.grid_of([q["phi"] for q in u["points"]])
        gk = (key[2], key[3])
        grids.setdefault(gk, g)
        if u["clipped"]:
            excluded["clipped"] += 1
            continue
        if g["points"] != len(u["points"]) or g["points"] != grids[gk]["points"] or not g["dft_ok"]:
            excluded["incomplete"] += 1
            continue
        by_group[gk].append((key, u))
    result = {"excluded_units": excluded, "groups": {}}
    rng = np.random.default_rng(seed)
    for gk, members in sorted(by_group.items()):
        g = grids[gk]
        sup = G.support(g)
        fams = {n: v for n, v in sup["families"].items() if v["status"].startswith(SCORED)}
        grp = {"grid": G.describe(g), "units": len(members), "images": len({k[0] for k, _ in members}),
               "support": {n: v["status"] for n, v in sup["families"].items()}, "readouts": {}}
        for name in readouts:
            k = keys.index(name)
            kp = keys.index(PRE_OF[name]) if name in PRE_OF else None
            per_unit = []
            for key, u in members:
                pts = [q["phi"] for q in u["points"]]
                coef = {src: G.dft(pts, [q[src][k] for q in u["points"]]) for src in ("I", "I_engine", "I_power")}
                if kp is not None:       # upstream interaction transmitted through the activation's local slope
                    sl = SLOPES[name](float(u["points"][0]["C"][kp]))
                    coef["I_trans"] = G.dft(pts, [sl * q["I"][kp] for q in u["points"]])
                per_unit.append((key[0], coef, float(np.mean([abs(q["dJ"][k]) for q in u["points"]]))))
            res = {"mean_abs_joint_change": float(np.mean([x[2] for x in per_unit]))}
            for src in [x for x in SOURCES if x in per_unit[0][1]]:
                parts = [G.energy_split(g, c[src]) for _, c, _ in per_unit]
                res[f"energy_{src}"] = {f: float(np.mean([p[f] for p in parts])) for f in parts[0]}
            fam_res = {}
            for fam in fams:
                bins = G.family_bins(g, fam)
                img = defaultdict(lambda: np.zeros(COLS))
                for iid, c, _ in per_unit:
                    for r in bins:
                        m, e, pw = c["I"][r], c["I_engine"][r], c["I_power"][r]
                        tr = c["I_trans"][r] if "I_trans" in c else np.nan
                        img[iid] += [abs(m) ** 2, abs(m - e) ** 2, abs(m - pw) ** 2, abs(e) ** 2, abs(m - tr) ** 2, 1]
                fam_res[fam] = summarize({i: v.tolist() for i, v in img.items()}, name in PRE_OF, reps, rng)
            res["families"] = fam_res
            grp["readouts"][name] = res
        result["groups"][f"{gk[0]} | {gk[1]}"] = grp
    result["pooled"] = pooled(result, reps)
    result["amplitude_scaling"] = amplitude_ratio(result, reps)
    result["activation_taps"] = activation_taps(result)
    return result


COLS = 6      # per image: |m|^2, |m-engine|^2, |m-power|^2, |engine|^2, |m-transmission|^2, bin count


def _expl(X, j):
    return 1 - X[:, j].sum() / X[:, 0].sum() if X[:, 0].sum() > 0 else None


def summarize(per_image, transmission, reps, rng):
    """Pooled explained fractions and RMS from per-image sums; intervals resample images."""
    ids = sorted(per_image)
    M = np.array([per_image[i] for i in ids], dtype=np.float64)
    boot = []
    if len(ids) > 1:
        for _ in range(reps):
            X = M[rng.integers(0, len(ids), len(ids))]
            b = [_expl(X, 1), _expl(X, 2)]
            if transmission:
                b += [_expl(X, 4), _expl(X, 4) - _expl(X, 1)]
            boot.append(b)
    ci = (lambda j: [float(np.percentile([b[j] for b in boot], 2.5)),
                     float(np.percentile([b[j] for b in boot], 97.5))] if boot else None)
    n = M[:, 5].sum()
    out = {"images": len(ids), "rms_measured": float(np.sqrt(M[:, 0].sum() / n)),
           "rms_engine": float(np.sqrt(M[:, 3].sum() / n)),
           "explained_engine": _expl(M, 1), "explained_engine_ci95": ci(0),
           "explained_power": _expl(M, 2), "explained_power_ci95": ci(1), "per_image": per_image}
    if transmission:
        out.update({"explained_transmission": _expl(M, 4), "explained_transmission_ci95": ci(2),
                    "transmission_minus_engine": _expl(M, 4) - _expl(M, 1), "transmission_minus_engine_ci95": ci(3)})
    return out


def pooled(result, reps=2000, seed=20261203):
    """Each readout and family pooled over every group (pair x contrast) that scores it, summing per image."""
    rng = np.random.default_rng(seed)
    acc = defaultdict(lambda: defaultdict(lambda: np.zeros(COLS)))
    groups = defaultdict(list)
    for gname, grp in result["groups"].items():
        for ro, r in grp["readouts"].items():
            for fam, v in r["families"].items():
                groups[(ro, fam)].append(gname)
                for i, row in v["per_image"].items():
                    acc[(ro, fam)][i] += np.array(row)
    return {f"{ro} :: {fam}": {"groups": groups[(ro, fam)],
                               **summarize({i: v.tolist() for i, v in d.items()}, ro in PRE_OF, reps, rng)}
            for (ro, fam), d in acc.items()}


def amplitude_ratio(result, reps=2000, seed=20261204):
    """Per pair and readout: RMS of each mixed family at the lower contrast over the higher, with an image
    bootstrap. A second-order (product) term scales as (c_lo / c_hi)^2, a third-order term as the cube."""
    rng = np.random.default_rng(seed)
    by_pair = defaultdict(dict)
    for name, grp in result["groups"].items():
        pair, c = name.split(" | ")
        by_pair[pair][float(c)] = grp
    out = {}
    for pair, cs in by_pair.items():
        if len(cs) < 2:
            continue
        lo, hi = min(cs), max(cs)
        rows = {}
        for ro, r in cs[hi]["readouts"].items():
            for fam, v in r["families"].items():
                w = cs[lo]["readouts"][ro]["families"].get(fam)
                if not w or not fam.startswith("mixed"):
                    continue
                ids = sorted(set(v["per_image"]) & set(w["per_image"]))
                H = np.array([v["per_image"][i] for i in ids])
                L = np.array([w["per_image"][i] for i in ids])
                ratio = lambda h, l, j: (np.sqrt(l[:, j].sum() / l[:, 5].sum()) / np.sqrt(h[:, j].sum() / h[:, 5].sum())
                                         if h[:, j].sum() > 0 else None)
                b = [ratio(H[ix], L[ix], 0) for ix in (rng.integers(0, len(ids), len(ids)) for _ in range(reps))] \
                    if len(ids) > 1 else []
                b = [x for x in b if x is not None]
                rows.setdefault(ro, {})[fam] = {
                    "measured_ratio": ratio(H, L, 0), "measured_ratio_ci95":
                        [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if b else None,
                    "engine_ratio": ratio(H, L, 3), "second_order_expectation": (lo / hi) ** 2,
                    "third_order_expectation": (lo / hi) ** 3}
        out[pair] = {"contrasts": [lo, hi], "readouts": rows}
    return out


def activation_taps(result):
    """Mixed-harmonic RMS before and after each activation, measured and engine-predicted. The engine superposes at
    b12, so z229 (affine in b12) has zero predicted interaction: any measured mixed energy there arose upstream."""
    out = {}
    for name, grp in result["groups"].items():
        rows = {}
        for label, pre, post in ACTIVATION_PAIRS:
            if pre not in grp["readouts"] or post not in grp["readouts"]:
                continue
            fam = next((f for f in grp["readouts"][pre]["families"] if f.startswith("mixed (±1")), None)
            if fam is None:
                continue
            a, b = grp["readouts"][pre]["families"][fam], grp["readouts"][post]["families"][fam]
            rows[label] = {"family": fam, "pre": pre, "post": post,
                           "measured_rms_pre": a["rms_measured"], "measured_rms_post": b["rms_measured"],
                           "engine_rms_pre": a["rms_engine"], "engine_rms_post": b["rms_engine"]}
        out[name] = rows
    return out


def shard_checks(images, tol=1e-4):
    worst = defaultdict(float)
    hooks = 0
    for sh in images:
        hooks = max(hooks, sh["image_checks"]["hooks_left_at_end"])
        worst["sentinel"] = max(worst["sentinel"], sh["image_checks"]["sentinel_max_abs"])
        for c in sh["cells"]:
            k = c["checks"]
            for t, v in k["affine_additivity_max_abs"].items():
                if v is not None:
                    worst[f"affine_additivity_{t}"] = max(worst[f"affine_additivity_{t}"], v)
            if k["input_tap_vs_joint_max_abs"] is not None:
                worst["input_tap_propagation"] = max(worst["input_tap_propagation"], k["input_tap_vs_joint_max_abs"])
            worst["b12_vs_proj_bn"] = max(worst["b12_vs_proj_bn"], k["b12_vs_proj_bn_max_abs"])
            hooks = max(hooks, k["hooks_left_after_isolated"], k["hooks_left_after_identity"], k["hooks_left_after_joint"])
    out = dict(worst)
    out["hooks_left"] = hooks
    out["pass"] = hooks == 0 and out.get("sentinel", 0) == 0 and all(v <= tol for k, v in worst.items() if k != "sentinel")
    return out
