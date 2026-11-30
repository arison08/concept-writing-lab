"""Predictions, selection, decisions and teaching summaries over engine records."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))
import channel229_hinge_fresh as hinge  # noqa: E402  (frozen scoring code, imported read-only)

relu6 = hinge.relu6


# ------------------------------------------------------------------------------------------------ records
def attach_hinge_format(records, protocol, engine):
    """Add rec['hinge_cfg'] (fields d_gate, route_<k>, total_<k>) so frozen hinge scoring can be called unchanged."""
    keys = protocol["decision"].get("readout_keys", {})
    for rec in records:
        hc = {}
        for name, c in rec["configs"].items():
            f = {"d_gate": c["gate_change"]}
            for k, rname in keys.items():
                f[f"route_{k}"] = c["readouts"][rname]["traced"]
                f[f"total_{k}"] = c["readouts"][rname]["measured"]
            hc[name] = f
        rec["hinge_cfg"] = hc
    return records


def hinge_records(records, engine, with_split=True):
    out = []
    for rec in records:
        u = rec["unit"]
        r = {"image_id": u["image_id"], "direction": u["direction"], "recipient": list(u["recipient"]),
             "donor": list(u["donor"]), "g0": rec["g0"],
             "cfg": {k: v for k, v in rec["hinge_cfg"].items() if k in hinge.CONFIGS}}
        if with_split and hasattr(engine, "circ"):
            V = rec["vectors"]
            for label, triple in (("target", hinge.TARGET), ("control", hinge.CONTROL)):
                r[f"split_{label}"] = {off: hinge.hinge_split(engine.circ, V["h_base"], V["post_base"], V["h"], V["post"],
                                                              triple, hinge.ANCHOR_TYPE * 4 + j)
                                       for off, j in hinge.OFFSETS.items()}
        out.append(r)
    return hinge.keyed(out)


# ------------------------------------------------------------------------------------------------ predictions
def predict(rec, pred, engine):
    """Value of one declared prediction for one record."""
    rule, ro = pred["rule"], pred.get("readout")
    if rule == "zero":
        return 0.0
    if rule == "channel_set_sum":
        return rec["configs"][pred["config"]]["readouts"][ro]["sets"][pred["channel_set"]]
    A, B = pred["singles"]
    if rule == "sum_of_single_contributions":
        return rec["configs"][A]["readouts"][ro]["traced"] + rec["configs"][B]["readouts"][ro]["traced"]
    if rule == "gate_sum_then_relu6":
        w = engine.readout_weight(ro, engine.trace)
        g0, a, b = rec["g0"], rec["configs"][A]["gate_change"], rec["configs"][B]["gate_change"]
        return w * (relu6(g0 + a + b) - relu6(g0))
    raise ValueError(rule)


def target(rec, tgt):
    c = rec["configs"][tgt["config"]]["readouts"][tgt["readout"]]
    return c["traced"] if tgt["quantity"] == "traced_contribution" else c["measured"]


def informative(rec, singles, w):
    A, B = singles
    return hinge.select_informative(rec["g0"], rec["configs"][A]["gate_change"], rec["configs"][B]["gate_change"], w)


# ------------------------------------------------------------------------------------------------ decisions
def decide(records, protocol, engine):
    D = protocol["decision"]
    kind = D["kind"]
    if kind == "channel229_hinge_v1":
        recs = hinge_records(records, engine)
        keys = D["readout_keys"]
        w = {k: engine.readout_weight(v, engine.trace) for k, v in keys.items()}
        frozen_w = hinge.readouts(engine.circ)
        scores = hinge.score_all(recs, w)
        sel = hinge.selection_checks(recs, w)
        p = scores["primary"]
        return {"kind": kind, "readout_weights": w, "readout_weights_frozen_hinge": frozen_w, "scores": scores,
                "selection_checks": sel, "verdict": p["verdict"],
                "gate_tolerance": "passed" if scores["gate_tolerance_pass"] else "failed",
                "rule_supported": p["verdict"].startswith("combined-then-ReLU6 performed better; meets"),
                "primary": {"direction": D["primary"]["direction"], "readout": keys[D["primary"]["offset"]],
                            "singles": D["primary"]["singles"], "joint": D["primary"]["joint"],
                            "rule": "combined_then_relu6", "competitor": "plain_addition",
                            "rule_kind": "gate_sum_then_relu6"}}
    if kind == "paired_image_mae":
        preds = {p["name"]: p for p in protocol["prediction"]}
        out = {"kind": kind, "conditions": {}}
        for cond in D["conditions"]:
            rs = [r for r in records if r["unit"]["direction"] == cond]
            if D.get("selection") == "informative":
                sp = preds[D["prediction"]]
                w = engine.readout_weight(sp["readout"], engine.trace)
                rs = [r for r in rs if informative(r, sp["singles"], w)]
            ep = [(r["unit"]["image_id"], abs(target(r, D["target"]) - predict(r, preds[D["prediction"]], engine)))
                  for r in rs]
            eb = [(r["unit"]["image_id"], abs(target(r, D["target"]) - predict(r, preds[D["baseline"]], engine)))
                  for r in rs]
            if not rs:
                out["conditions"][cond] = {"units": 0, "verdict": "no units"}
                continue
            pp, pb = hinge._per_image(ep), hinge._per_image(eb)
            ids = sorted(pp)
            idx = np.random.default_rng(D.get("bootstrap_seed", hinge.BOOT_SEED)).integers(
                0, len(ids), size=(D.get("bootstrap_reps", hinge.BOOT_REPS), len(ids)))
            mp, mb = hinge._boot(pp, ids, idx), hinge._boot(pb, ids, idx)
            dd = hinge._boot({i: pp[i] - pb[i] for i in ids}, ids, idx)
            vp, vb = np.array([pp[i] for i in ids]), np.array([pb[i] for i in ids])
            q = vp[idx].mean(1) / np.maximum(vb[idx].mean(1), 1e-12)
            Q = {"mean": float(vp.mean() / max(vb.mean(), 1e-12)),
                 "ci95": [float(np.percentile(q, 2.5)), float(np.percentile(q, 97.5))]}
            lo, hi = dd["ci95"]
            v = ("inconclusive" if lo <= 0 <= hi else "baseline better" if lo > 0 else
                 "prediction better" + ("" if "q_bar" not in D else
                                        ("; meets the bar" if Q["mean"] <= D["q_bar"] else "; below the bar")))
            out["conditions"][cond] = {"units": len(rs), "images": len(ids), "mae_prediction": mp,
                                       "mae_baseline": mb, "D": dd, "Q": Q, "verdict": v}
        first = out["conditions"][D["conditions"][0]]
        out["verdict"] = first["verdict"]
        out["rule_supported"] = first["verdict"].startswith("prediction better") and "below" not in first["verdict"]
        out["primary"] = {"direction": D["conditions"][0], "readout": preds[D["prediction"]].get("readout"),
                          "rule": D["prediction"], "competitor": D["baseline"],
                          "rule_kind": preds[D["prediction"]]["rule"]}
        return out
    if kind == "gate_interpolation":
        return decide_interpolation(records, protocol, engine)
    if kind == "hardswish_interpolation":
        return decide_hardswish(records, protocol, engine)
    if kind == "patch_decomposition":
        return decide_patch(records, protocol, engine)
    if kind == "rank_inputs":
        return decide_rank(records, protocol, engine)
    if kind == "nested_set_reproduction":
        return decide_nested(records, protocol, engine)
    if kind == "set_size_curve":
        return decide_curve(records, protocol, engine)
    if kind == "expectations":
        rows = []
        rec = records[0]
        for e in protocol["expect"]:
            c = rec["configs"][e["config"]]
            q = e["quantity"]
            if q == "gate_change":
                got = c["gate_change"]
            elif q.startswith("per_channel:"):
                got = c["readouts"][e["readout"]]["per_channel"][int(q.split(":")[1])]
            elif q == "uncloned_hook_value":
                got = c["stages"]["uncloned_hook_value"]
            else:
                got = c["readouts"][e["readout"]][q]
            rows.append({**e, "got": got, "ok": abs(got - e["value"]) <= e.get("tol", 1e-12)})
        preds = {p["name"]: p for p in protocol["prediction"]}
        rules = {n: predict(rec, p, engine) for n, p in preds.items()}
        ok = all(r["ok"] for r in rows)
        return {"kind": kind, "expectations": rows, "predictions_for_first_unit": rules,
                "verdict": "all expectations met" if ok else "expectation failed",
                "rule_supported": ok, "primary": {"direction": "toy", "readout": protocol["readout"][0]["name"]}}
    raise ValueError(kind)


# ------------------------------------------------------------------------------------------------ teaching
def primary_triple(protocol):
    D = protocol["decision"]
    if D["kind"] == "channel229_hinge_v1":
        p = D["primary"]
        return p["direction"], p["singles"], p["joint"], D["readout_keys"][p["offset"]]
    for p in protocol["prediction"]:
        if p.get("singles"):
            joint = protocol.get("comparison", {}).get("joint")
            direction = D.get("conditions", ["toy"])[0]
            return direction, p["singles"], joint, p["readout"]
    return None


def stage_summary(records, protocol):
    """Image-weighted mean change per stage for single A, single B, joint, and the interaction J - A - B."""
    tri = primary_triple(protocol)
    if not tri or tri[2] is None:
        return None
    direction, (A, B), J, ro = tri
    rs = [r for r in records if r["unit"]["direction"] == direction]
    if not rs:
        return None
    keys = list(rs[0]["configs"][J]["stages"].keys()) + ["contribution", "head_output"]
    rows = []

    def val(r, cfg, k):
        c = r["configs"][cfg]
        if k == "contribution":
            return c["readouts"][ro]["traced"]
        if k == "head_output":
            return c["readouts"][ro]["measured"]
        return c["stages"].get(k, 0.0)
    for k in keys:
        if k in ("uncloned_hook_value", "cloned_pre_value"):
            continue
        m = {}
        for cfg in (A, B, J):
            m[cfg] = float(np.mean(list(hinge._per_image([(r["unit"]["image_id"], val(r, cfg, k)) for r in rs]).values())))
        inter = hinge._per_image([(r["unit"]["image_id"], abs(val(r, J, k) - val(r, A, k) - val(r, B, k))) for r in rs])
        rows.append({"stage": k, A: m[A], B: m[B], J: m[J], "mean_abs_interaction": float(np.mean(list(inter.values())))})
    return {"direction": direction, "singles": [A, B], "joint": J, "readout": ro, "units": len(rs), "rows": rows}


def pair_table(records, protocol, engine):
    """Per primary unit: H, A, joint traced, errors (informative units only)."""
    tri = primary_triple(protocol)
    if not tri or tri[2] is None:
        return []
    direction, (A, B), J, ro = tri
    w = engine.readout_weight(ro, engine.trace)
    out = []
    for r in records:
        if r["unit"]["direction"] != direction or not informative(r, (A, B), w):
            continue
        a, b = r["configs"][A]["gate_change"], r["configs"][B]["gate_change"]
        g0 = r["g0"]
        H = w * (relu6(g0 + a + b) - relu6(g0))
        Ad = r["configs"][A]["readouts"][ro]["traced"] + r["configs"][B]["readouts"][ro]["traced"]
        Jt = r["configs"][J]["readouts"][ro]["traced"]
        Jr = r["configs"][J]["readouts"][ro]
        out.append({"unit": r["unit"], "g0": g0, "a": a, "b": b, "joint_gate_change": r["configs"][J]["gate_change"],
                    "eps": r["configs"][J]["gate_change"] - a - b, "w": w, "H": H, "A": Ad, "joint_traced": Jt,
                    "e_H": abs(Jt - H), "e_A": abs(Jt - Ad), "joint_head": Jr["measured"],
                    "joint_contribution_sum": Jr["contribution_sum"], "single_traced": [
                        r["configs"][A]["readouts"][ro]["traced"], r["configs"][B]["readouts"][ro]["traced"]]})
    return out


def worked_and_counterexamples(table, k=5):
    if not table:
        return None, [], 0
    good = [t for t in table if t["e_H"] <= 0.01]
    pool = good or table
    worked = max(pool, key=lambda t: (abs(t["joint_traced"] - t["A"]), -t["unit"]["image_id"]))
    worst = sorted(table, key=lambda t: -t["e_H"])[:k]
    return worked, worst, sum(t["e_H"] > t["e_A"] for t in table)


def readout_summary(records, protocol):
    tri = primary_triple(protocol)
    direction = tri[0] if tri else None
    J = tri[2] if tri else None
    D = protocol["decision"]
    if D["kind"] in ("gate_interpolation", "hardswish_interpolation"):
        direction = D["primary"]["direction"]
        J = next(sr for sr in D["series"] if sr["name"] == D["primary"]["series"])["configs"][-1]
    rs = [r for r in records if r["unit"]["direction"] == direction] if direction else records
    out = {}
    names = list(records[0]["configs"][next(iter(records[0]["configs"]))]["readouts"].keys())
    for n in names:
        acc = max(c["readouts"][n]["accounting_error"] for r in records for c in r["configs"].values())
        m = (float(np.mean(list(hinge._per_image([(r["unit"]["image_id"], r["configs"][J]["readouts"][n]["measured"])
                                                    for r in rs]).values()))) if J and rs else None)
        t = (float(np.mean(list(hinge._per_image([(r["unit"]["image_id"], r["configs"][J]["readouts"][n]["traced"])
                                                    for r in rs]).values()))) if J and rs else None)
        out[n] = {"joint_mean_measured": m, "joint_mean_traced": t, "max_accounting_error": acc}
    return out


# ------------------------------------------------------------------------------------------------ reproduction
def reproduce(decision, protocol, split_name, source, engine, limit):
    """Compare with saved references (read only)."""
    ref = protocol["split"][split_name].get("reference")
    if decision["kind"] != "channel229_hinge_v1" or not ref:
        return None
    out = {"reference": ref}
    saved = json.loads((RESEARCH.parent / ref).read_text())
    rs, ss = decision["scores"]["conditions"], saved["scores"]["conditions"]
    diffs, pairs_equal = {}, True
    for k, c in rs.items():
        s = ss.get(k, {})
        if "D" in c and "D" in s:
            pairs_equal &= c["informative_pairs"] == s["informative_pairs"]
            diffs[k] = max(abs(c[q]["mean"] - s[q]["mean"]) for q in
                           ("mae_combined_then_relu6", "mae_plain_addition", "D", "Q"))
    out["vs_reference_scores"] = {"informative_pairs_equal_all_conditions": pairs_equal,
                                  "max_abs_diff_mae_D_Q": max(diffs.values()) if diffs else None,
                                  "reference_primary_verdict": saved["scores"]["primary"]["verdict"],
                                  "reference_gate_tolerance_pass": saved["scores"]["gate_tolerance_pass"]}
    ok = pairs_equal and diffs and max(diffs.values()) <= 1e-6 and \
        saved["scores"]["primary"]["verdict"] == decision["verdict"] and \
        saved["scores"]["gate_tolerance_pass"] == (decision["gate_tolerance"] == "passed")
    if source.name == "upstream_swap_pilot" and not limit:
        p = decision["scores"]["primary"]
        got = {"informative_pairs": p["informative_pairs"], "informative_images": p["informative_images"],
               "mae_combined": p["mae_combined_then_relu6"]["mean"], "mae_plain": p["mae_plain_addition"]["mean"],
               "D": p["D"]["mean"], "Q": p["Q"]["mean"]}
        pc = {k: {"protocol": hinge.PROTOCOL_DISCOVERY[k], "runner": got[k],
                  "ok": (got[k] == hinge.PROTOCOL_DISCOVERY[k]) if isinstance(hinge.PROTOCOL_DISCOVERY[k], int)
                  else abs(got[k] - hinge.PROTOCOL_DISCOVERY[k]) <= hinge.PROTOCOL_ROUNDING} for k in got}
        out["vs_protocol_stated_discovery_values"] = pc
        ok = ok and all(v["ok"] for v in pc.values())
        # records-only scoring of the saved pilot rows with the same frozen scorer
        w = decision["readout_weights"]
        saved_scores = hinge.score_all(source.saved, w)
        d2 = max(abs(decision["scores"]["conditions"][k][q]["mean"] - saved_scores["conditions"][k][q]["mean"])
                 for k in decision["scores"]["conditions"] if "D" in decision["scores"]["conditions"][k]
                 for q in ("mae_combined_then_relu6", "mae_plain_addition", "D", "Q"))
        out["vs_saved_rows_records_only_max_abs"] = d2
        ok = ok and d2 <= hinge.TOL
    out["reproduced"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------ interpolation
def _boot_values(values, reps, seed):
    """Image-weighted mean of (image_id, value) pairs with a percentile image bootstrap."""
    per = hinge._per_image(values)
    if not per:
        return None
    ids = sorted(per)
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(reps, len(ids)))
    out = hinge._boot(per, ids, idx)
    out["points"] = len(values)
    return out


def interpolation_units(records, protocol, engine, series, direction):
    D = protocol["decision"]
    cfgs = series["configs"]
    alphas = [float(protocol["intervention"]["configs"][c]["strength"]) for c in cfgs]
    thr = D.get("open_threshold", 0.0)
    ro = D.get("route_readout")
    w = engine.readout_weight(ro, engine.trace) if ro else None
    units = []
    for r in records:
        if r["unit"]["direction"] != direction:
            continue
        g0 = r["g0"]
        g1 = g0 + r["configs"][cfgs[-1]]["gate_change"]
        straddle = (g0 > thr) != (g1 > thr)
        cross = (thr - g0) / (g1 - g0) if straddle else None
        route1 = r["configs"][cfgs[-1]]["readouts"][ro]["traced"] if ro else None
        pts = []
        for c, a in zip(cfgs[1:-1], alphas[1:-1]):
            gm = g0 + r["configs"][c]["gate_change"]
            gp = g0 + a * (g1 - g0)
            pt = {"alpha": a, "g_pred": gp, "g_meas": gm, "err": gm - gp, "open_pred": gp > thr,
                  "open_meas": gm > thr}
            pt["state_changed"] = pt["open_pred"] != pt["open_meas"]
            if ro:
                pt["route_meas"] = r["configs"][c]["readouts"][ro]["traced"]
                pt["route_rule"] = w * (relu6(gp) - relu6(g0))
                pt["route_linear"] = a * route1
            pts.append(pt)
        units.append({"unit": r["unit"], "g0": g0, "g1": g1, "straddles": straddle, "alpha_cross_pred": cross,
                      "strength0_change": r["configs"][cfgs[0]]["gate_change"], "points": pts})
    return units, alphas


def decide_interpolation(records, protocol, engine):
    D = protocol["decision"]
    reps, seed = D["bootstrap_reps"], D["bootstrap_seed"]
    dirs = D.get("directions", ["into_inactive", "into_active"])
    out = {"kind": "gate_interpolation", "conditions": {}}
    for sr in D["series"]:
        for d in dirs:
            units, alphas = interpolation_units(records, protocol, engine, sr, d)
            if not units:
                continue
            pts = [(u["unit"]["image_id"], p, u["straddles"]) for u in units for p in u["points"]]
            strad = [(i, p) for i, p, s in pts if s]
            c = {"series": sr["name"], "direction": d, "alphas": alphas, "units": len(units),
                 "images": len({u["unit"]["image_id"] for u in units}),
                 "straddling_units": sum(u["straddles"] for u in units),
                 "intermediate_points": len(pts), "straddling_points": len(strad),
                 "strength0_max_abs_gate_change": max(abs(u["strength0_change"]) for u in units),
                 "gate_abs_error": _boot_values([(i, abs(p["err"])) for i, p, _ in pts], reps, seed),
                 "gate_signed_error": _boot_values([(i, p["err"]) for i, p, _ in pts], reps, seed),
                 "gate_max_abs_error": max(abs(p["err"]) for _, p, _ in pts),
                 "signed_error_by_alpha": {str(a): float(np.mean([p["err"] for _, p, _ in pts if p["alpha"] == a]))
                                           for a in alphas[1:-1]},
                 "state_changes_all_points": sum(p["state_changed"] for _, p, _ in pts),
                 "state_changes_straddling_points": sum(p["state_changed"] for _, p in strad),
                 "state_change_fraction_straddling": _boot_values([(i, float(p["state_changed"])) for i, p in strad],
                                                                  reps, seed),
                 "state_changes_by_alpha": {str(a): sum(p["state_changed"] for _, p, _ in pts if p["alpha"] == a)
                                            for a in alphas[1:-1]}}
            if D.get("route_readout"):
                er = [(i, abs(p["route_meas"] - p["route_rule"])) for i, p, _ in pts]
                el = [(i, abs(p["route_meas"] - p["route_linear"])) for i, p, _ in pts]
                c["route_mae_interpolate_gate_then_relu6"] = _boot_values(er, reps, seed)
                c["route_mae_linear_in_strength"] = _boot_values(el, reps, seed)
                c["route_D"] = _boot_values([(a[0], a[1] - b[1]) for a, b in zip(er, el)], reps, seed)
            out["conditions"][f"{sr['name']}:{d}"] = c
    P = D["primary"]
    key = f"{P['series']}:{P['direction']}"
    pc = out["conditions"].get(key)
    bar = D["state_bar"]
    if not pc or not pc["state_change_fraction_straddling"]:
        verdict = "no straddling units: the crossing could not be tested"
    else:
        lo, hi = pc["state_change_fraction_straddling"]["ci95"]
        frac = pc["state_change_fraction_straddling"]["mean"]
        verdict = (f"linear gate interpolation predicts the open/closed state (changed-state fraction {frac:.4f}, "
                   f"upper bound {hi:.4f} <= {bar})" if hi <= bar else
                   f"linear gate interpolation fails to predict the state (lower bound {lo:.4f} > {bar})" if lo > bar
                   else f"inconclusive (changed-state fraction {frac:.4f} [{lo:.4f}, {hi:.4f}] straddles {bar})")
    out.update({"verdict": verdict, "rule_supported": verdict.startswith("linear gate interpolation predicts"),
                "primary": {"series": P["series"], "direction": P["direction"], "rule": "linear_gate_interpolation",
                            "rule_kind": "linear_gate_interpolation", "readout": D.get("route_readout")}})
    # teaching material for the primary condition
    sr = next(s for s in D["series"] if s["name"] == P["series"])
    units, alphas = interpolation_units(records, protocol, engine, sr, P["direction"])
    out["strength_summary"] = strength_summary(records, protocol, sr, P["direction"], alphas)
    strad = [u for u in units if u["straddles"]]
    out["worked_unit"] = min(strad, key=lambda u: (abs(u["alpha_cross_pred"] - 0.5), u["unit"]["image_id"])) \
        if strad else None
    flat = [{"unit": u["unit"], "g0": u["g0"], "g1": u["g1"], "alpha_cross_pred": u["alpha_cross_pred"], **p}
            for u in units for p in u["points"]]
    out["largest_errors"] = sorted(flat, key=lambda t: -abs(t["err"]))[:5]
    out["state_changes"] = [t for t in flat if t["state_changed"]][:10]
    return out


def strength_summary(records, protocol, series, direction, alphas):
    """Image-weighted mean stage change at each strength, and the mean deviation from linear in strength."""
    cfgs = series["configs"]
    rs = [r for r in records if r["unit"]["direction"] == direction]
    ro = protocol["decision"].get("route_readout")
    keys = [k for k in rs[0]["configs"][cfgs[-1]]["stages"]] + (["contribution", "head_output"] if ro else [])

    def val(r, c, k):
        x = r["configs"][c]
        if k == "contribution":
            return x["readouts"][ro]["traced"]
        if k == "head_output":
            return x["readouts"][ro]["measured"]
        return x["stages"][k]
    rows = []
    for k in keys:
        means = [float(np.mean(list(hinge._per_image([(r["unit"]["image_id"], val(r, c, k)) for r in rs]).values())))
                 for c in cfgs]
        dev = hinge._per_image([(r["unit"]["image_id"],
                                 float(np.mean([abs(val(r, c, k) - a * val(r, cfgs[-1], k))
                                                for c, a in zip(cfgs[1:-1], alphas[1:-1])]))) for r in rs])
        rows.append({"stage": k, "means": means, "mean_abs_deviation_from_linear": float(np.mean(list(dev.values())))})
    return {"series": series["name"], "direction": direction, "alphas": alphas, "units": len(rs), "readout": ro,
            "rows": rows}


# ------------------------------------------------------------------------------------------------ hardswish rule
BREAKPOINTS = (-3.0, 3.0)        # Hardswish: 0 below -3, x(x+3)/6 between (curvature 1/3), x above +3


def hswish(x):
    return x * np.clip(x + 3.0, 0.0, 6.0) / 6.0


def _key(u):
    return (u["image_id"], u["direction"], tuple(u["recipient"]), tuple(u["donor"]))


def predictor_view(rec, cfgs):
    """The only replay fields the Hardswish rule may read: the two endpoint projection windows and the mask."""
    return {"mask": rec["mask"], "z0": rec["configs"][cfgs[0]]["z_window"], "z1": rec["configs"][cfgs[-1]]["z_window"]}


def hardswish_rule(view, alpha, params):
    """g(alpha) = s * sum_k w_k * mask_k * hardswish(z_k(0) + alpha (z_k(1) - z_k(0))) + b. Frozen weights only."""
    z0, z1, m = np.array(view["z0"]), np.array(view["z1"]), np.array(view["mask"])
    zp = z0 + alpha * (z1 - z0)
    return float((hswish(zp) * m * np.array(params["kernel"])).sum() * params["scale"] + params["bias"])


def load_saved_run(ref_dir):
    import gzip
    saved = {}
    with gzip.open(RESEARCH.parent / ref_dir / "records.jsonl.gz", "rt") as fh:
        for line in fh:
            r = json.loads(line)
            saved[_key(r["unit"])] = r
    return saved


def breakpoint_positions(view, alpha=None):
    """Mask-included window positions whose interpolation segment [z(0), z(1)] contains a Hardswish breakpoint."""
    out = []
    for k in range(9):
        if not view["mask"][k]:
            continue
        lo, hi = sorted((view["z0"][k], view["z1"][k]))
        for bp in BREAKPOINTS:
            if lo < bp < hi:
                out.append({"position": [k // 3, k % 3], "breakpoint": bp, "z0": view["z0"][k], "z1": view["z1"][k]})
    return out


def hardswish_points(records, saved, protocol, engine, series, direction, params):
    """Score both rules against the SAVED crossing values. Replay supplies only the endpoint windows."""
    D = protocol["decision"]
    thr = D.get("open_threshold", 0.0)
    cfgs = series["configs"]
    alphas = [float(protocol["intervention"]["configs"][c]["strength"]) for c in cfgs]
    ro = D.get("route_readout")
    w = engine.readout_weight(ro, engine.trace) if ro else None
    pts = []
    chk = {"z_linear_max_abs": 0.0, "endpoint_composition_max_abs": 0.0, "endpoint_composition_border_max_abs": 0.0,
           "endpoint_composition_unmasked_border_max_abs": 0.0, "replay_vs_saved_endpoint_gate_max_abs": 0.0,
           "replay_vs_saved_intermediate_gate_max_abs": 0.0, "units_missing_in_saved": 0}
    for r in records:
        if r["unit"]["direction"] != direction:
            continue
        s = saved.get(_key(r["unit"]))
        if s is None:
            chk["units_missing_in_saved"] += 1
            continue
        view = predictor_view(r, cfgs)
        border = min(view["mask"]) == 0
        g0 = s["g0"]                                                   # saved endpoint gates
        g1 = g0 + s["configs"][cfgs[-1]]["gate_change"]
        # stage-model checks (not used for prediction)
        for a_end, gg, rg in ((0.0, g0, r["g0"]), (1.0, g1, r["g0"] + r["configs"][cfgs[-1]]["gate_change"])):
            e = abs(hardswish_rule(view, a_end, params) - gg)
            chk["endpoint_composition_max_abs"] = max(chk["endpoint_composition_max_abs"], e)
            chk["replay_vs_saved_endpoint_gate_max_abs"] = max(chk["replay_vs_saved_endpoint_gate_max_abs"], abs(rg - gg))
            if border:
                chk["endpoint_composition_border_max_abs"] = max(chk["endpoint_composition_border_max_abs"], e)
                nomask = {**view, "mask": [1.0] * 9}
                chk["endpoint_composition_unmasked_border_max_abs"] = max(
                    chk["endpoint_composition_unmasked_border_max_abs"], abs(hardswish_rule(nomask, a_end, params) - gg))
        straddle = (g0 > thr) != (g1 > thr)
        bps = breakpoint_positions(view)
        for c, a in zip(cfgs[1:-1], alphas[1:-1]):
            zp = np.array(view["z0"]) + a * (np.array(view["z1"]) - np.array(view["z0"]))
            chk["z_linear_max_abs"] = max(chk["z_linear_max_abs"], float(
                np.abs((np.array(r["configs"][c]["z_window"]) - zp) * np.array(view["mask"])).max()))
            gm = s["g0"] + s["configs"][c]["gate_change"]               # saved intermediate gate
            chk["replay_vs_saved_intermediate_gate_max_abs"] = max(
                chk["replay_vs_saved_intermediate_gate_max_abs"], abs(r["g0"] + r["configs"][c]["gate_change"] - gm))
            g_hs = hardswish_rule(view, a, params)
            g_lin = g0 + a * (g1 - g0)
            m = np.array(view["mask"])
            curved = int(sum(1 for k in range(9) if m[k] and BREAKPOINTS[0] < zp[k] < BREAKPOINTS[1]))
            pt = {"unit": r["unit"], "alpha": a, "g0": g0, "g1": g1, "straddles": straddle, "border": border,
                  "g_meas": gm, "g_lin": g_lin, "g_hs": g_hs, "e_lin": gm - g_lin, "e_hs": gm - g_hs,
                  "correction_pred": g_hs - g_lin, "correction_meas": gm - g_lin,
                  "open_meas": gm > thr, "open_lin": g_lin > thr, "open_hs": g_hs > thr,
                  "breakpoint_segments": bps, "positions_in_curved_region_at_alpha": curved,
                  "z0": view["z0"], "z1": view["z1"], "mask": view["mask"]}
            if ro:
                pt["route_meas"] = s["configs"][c]["readouts"][ro]["traced"]
                pt["route_lin"] = w * (relu6(g_lin) - relu6(g0))
                pt["route_hs"] = w * (relu6(g_hs) - relu6(g0))
            pts.append(pt)
    return pts, chk


def leakage_check(records, protocol, series_list, params):
    """Predictions must not change when every intermediate-strength replay field is replaced by NaN."""
    import copy
    worst, finite = 0.0, True
    for sr in series_list:
        cfgs = sr["configs"]
        alphas = [float(protocol["intervention"]["configs"][c]["strength"]) for c in cfgs]
        for r in records[:400]:
            poisoned = copy.deepcopy({k: v for k, v in r.items() if k != "vectors"})
            for c in cfgs[1:-1]:
                x = poisoned["configs"][c]
                x["z_window"] = [float("nan")] * 9
                x["f_window"] = [float("nan")] * 9
                x["gate_change"] = float("nan")
            for a in alphas[1:-1]:
                p1 = hardswish_rule(predictor_view(r, cfgs), a, params)
                p2 = hardswish_rule(predictor_view(poisoned, cfgs), a, params)
                finite = finite and np.isfinite(p2)
                worst = max(worst, abs(p1 - p2) if np.isfinite(p2) else float("inf"))
    return {"units_checked_per_series": min(400, len(records)), "max_abs_change": worst, "all_finite": bool(finite),
            "pass": bool(finite and worst == 0.0)}


def correction_match(pts):
    cp = np.array([p["correction_pred"] for p in pts])
    cm = np.array([p["correction_meas"] for p in pts])
    r = float(np.corrcoef(cp, cm)[0, 1]) if cp.std() > 0 and cm.std() > 0 else None
    slope = float((cp @ cm) / (cp @ cp)) if (cp @ cp) > 0 else None
    return {"pearson_r": r, "slope_through_origin": slope, "mean_signed_residual": float((cm - cp).mean()),
            "max_abs_residual": float(np.abs(cm - cp).max()), "mean_abs_measured_error": float(np.abs(cm).mean())}


def decide_hardswish(records, protocol, engine):
    D = protocol["decision"]
    reps, seed = D["bootstrap_reps"], D["bootstrap_seed"]
    params = engine.trace_params()
    saved = load_saved_run(D["reference_run"])
    ref_result = json.loads((RESEARCH.parent / D["reference_run"] / "result.json").read_text())
    out = {"kind": "hardswish_interpolation", "conditions": {}, "checks": {}, "trace_params": params,
           "scored_against": f"{D['reference_run']}/records.jsonl.gz (saved gates; read only)",
           "leakage_check": leakage_check(records, protocol, D["series"], params)}
    for sr in D["series"]:
        for d in D.get("directions", ["into_inactive", "into_active"]):
            pts, chk = hardswish_points(records, saved, protocol, engine, sr, d, params)
            if not pts:
                continue
            for k, v in chk.items():
                out["checks"][k] = max(out["checks"].get(k, 0), v)
            iid = lambda p: p["unit"]["image_id"]
            lin_miss = [p for p in pts if p["open_lin"] != p["open_meas"]]
            hs_miss = [p for p in pts if p["open_hs"] != p["open_meas"]]
            border = [p for p in pts if p["border"]]
            c = {"series": sr["name"], "direction": d, "points": len(pts), "images": len({iid(p) for p in pts}),
                 "straddling_points": sum(p["straddles"] for p in pts), "border_points": len(border),
                 "mae_line": _boot_values([(iid(p), abs(p["e_lin"])) for p in pts], reps, seed),
                 "mae_hardswish": _boot_values([(iid(p), abs(p["e_hs"])) for p in pts], reps, seed),
                 "D_hardswish_minus_line": _boot_values([(iid(p), abs(p["e_hs"]) - abs(p["e_lin"])) for p in pts],
                                                        reps, seed),
                 "max_abs_line": max(abs(p["e_lin"]) for p in pts),
                 "max_abs_hardswish": max(abs(p["e_hs"]) for p in pts),
                 "max_abs_hardswish_border": max((abs(p["e_hs"]) for p in border), default=None),
                 "max_abs_hardswish_interior": max((abs(p["e_hs"]) for p in pts if not p["border"]), default=None),
                 "correction_match": correction_match(pts),
                 "state_misses_line": len(lin_miss), "state_misses_hardswish": len(hs_miss),
                 "line_misses_fixed_by_hardswish": sum(p["open_hs"] == p["open_meas"] for p in lin_miss),
                 "new_misses_from_hardswish": sum(p["open_lin"] == p["open_meas"] for p in hs_miss),
                 "line_misses_with_breakpoint_crossing": sum(bool(p["breakpoint_segments"]) for p in lin_miss),
                 "points_with_breakpoint_crossing": sum(bool(p["breakpoint_segments"]) for p in pts),
                 "reference_line_state_misses": ref_result["decision"]["conditions"].get(f"{sr['name']}:{d}", {})
                 .get("state_changes_all_points")}
            bp = [p for p in pts if p["breakpoint_segments"]]
            nb = [p for p in pts if not p["breakpoint_segments"]]
            c["mean_abs_line_error_with_breakpoint"] = float(np.mean([abs(p["e_lin"]) for p in bp])) if bp else None
            c["mean_abs_line_error_without_breakpoint"] = float(np.mean([abs(p["e_lin"]) for p in nb])) if nb else None
            if D.get("route_readout"):
                c["route_mae_line"] = _boot_values([(iid(p), abs(p["route_meas"] - p["route_lin"])) for p in pts],
                                                   reps, seed)
                c["route_mae_hardswish"] = _boot_values([(iid(p), abs(p["route_meas"] - p["route_hs"])) for p in pts],
                                                        reps, seed)
            out["conditions"][f"{sr['name']}:{d}"] = c
            if sr["name"] == D["primary"]["series"] and d == D["primary"]["direction"]:
                out["line_misses_primary"] = lin_miss
                out["hardswish_misses_primary"] = hs_miss
                out["largest_line_errors_primary"] = sorted(pts, key=lambda p: -abs(p["e_lin"]))[:10]
                out["worked_point"] = sorted(lin_miss or pts, key=lambda p: -abs(p["e_lin"]))[0]
    P = D["primary"]
    pc = out["conditions"][f"{P['series']}:{P['direction']}"]
    bar = D["mae_bar"]
    hi = pc["mae_hardswish"]["ci95"][1]
    if hi <= bar and pc["state_misses_hardswish"] == 0:
        verdict = (f"the Hardswish composition accounts for the straight line's errors: gate MAE upper bound {hi:.1e} "
                   f"<= {bar:g}, {pc['line_misses_fixed_by_hardswish']} of {pc['state_misses_line']} wrong states "
                   f"fixed, {pc['new_misses_from_hardswish']} new")
    elif pc["D_hardswish_minus_line"]["ci95"][1] < 0:
        verdict = (f"the Hardswish composition improves on the line but leaves error (MAE upper bound {hi:.1e}, "
                   f"{pc['state_misses_hardswish']} wrong states)")
    else:
        verdict = "the Hardswish composition does not improve on the straight line"
    out.update({"verdict": verdict, "rule_supported": verdict.startswith("the Hardswish composition accounts"),
                "primary": {"series": P["series"], "direction": P["direction"], "rule": "hardswish_composition",
                            "competitor": "linear_gate_interpolation", "rule_kind": "hardswish_composition",
                            "readout": D.get("route_readout")}})
    sr = next(x for x in D["series"] if x["name"] == P["series"])
    alphas = [float(protocol["intervention"]["configs"][c]["strength"]) for c in sr["configs"]]
    out["strength_summary"] = strength_summary(records, protocol, sr, P["direction"], alphas)
    return out


# ------------------------------------------------------------------------------------------------ image-edit patches
def contrast_value(rec, contrast, setname, getter):
    return sum(coef * getter(rec["configs"][f"{arm}|{setname}"]) for arm, coef in contrast.items())


def decide_patch(records, protocol, engine):
    D = protocol["decision"]
    C = protocol["contrast"][D["contrast"]]
    reps, seed = D["bootstrap_reps"], D["bootstrap_seed"]
    roles = D["sets"]
    allsets = list(protocol["intervention"]["patch_sets"])
    ids = sorted({r["unit"]["image_id"] for r in records})
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(reps, len(ids)))

    def per_image(vals):
        per = hinge._per_image(vals)
        return np.array([per[i] for i in ids]), per

    def boot(arr):
        b = arr[idx].mean(1)
        return {"mean": float(arr.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                "images": len(ids)}

    def ratio(num, den):
        b = num[idx].mean(1) / den[idx].mean(1)
        return {"mean": float(num.mean() / den.mean()),
                "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    out = {"kind": "patch_decomposition", "contrast": D["contrast"], "contrast_coefficients": C, "readouts": {},
           "units": len(records), "images": len(ids)}
    verdicts = []
    for ro in D["readouts"]:
        meas = {s: per_image([(r["unit"]["image_id"], contrast_value(
            r, C, s, lambda c: c["readouts"][ro]["measured"])) for r in records])[0] for s in allsets}
        traced = {s: per_image([(r["unit"]["image_id"], contrast_value(
            r, C, s, lambda c: c["readouts"][ro]["traced"])) for r in records])[0] for s in allsets}
        F, Sl, Cp = meas[roles["full"]], meas[roles["selected"]], meas[roles["complement"]]
        inter_unit = [(r["unit"]["image_id"],
                       contrast_value(r, C, roles["full"], lambda c: c["readouts"][ro]["measured"])
                       - contrast_value(r, C, roles["selected"], lambda c: c["readouts"][ro]["measured"])
                       - contrast_value(r, C, roles["complement"], lambda c: c["readouts"][ro]["measured"]))
                      for r in records]
        I = per_image(inter_unit)[0]
        Iabs = per_image([(i, abs(v)) for i, v in inter_unit])[0]
        Fabs = per_image([(r["unit"]["image_id"], abs(contrast_value(
            r, C, roles["full"], lambda c: c["readouts"][ro]["measured"]))) for r in records])[0]
        res = {"sets": {s: {"contrast": boot(meas[s]), "traced_channel_contrast": boot(traced[s]),
                            "share_of_full": ratio(meas[s], F)} for s in allsets},
               "interaction_full_minus_selected_minus_complement": boot(I),
               "interaction_mean_abs": boot(Iabs), "full_mean_abs": boot(Fabs),
               "interaction_relative_mean_abs": float(Iabs.mean() / max(Fabs.mean(), 1e-300))}
        lo, hi = res["sets"][roles["full"]]["contrast"]["ci95"]
        bar = D["majority_share"]
        ssh = res["sets"][roles["selected"]]["share_of_full"]
        csh = res["sets"][roles["complement"]]["share_of_full"]
        if lo <= 0 <= hi:
            v = "no measurable full-edit contrast"
        elif ssh["ci95"][0] >= bar:
            v = f"the selected windows carry most of the effect (share {ssh['mean']:.3f}, lower bound {ssh['ci95'][0]:.3f} >= {bar})"
        elif csh["ci95"][0] >= bar:
            v = f"the complement carries most of the effect (selected share {ssh['mean']:.3f} [{ssh['ci95'][0]:.3f}, {ssh['ci95'][1]:.3f}])"
        else:
            v = f"split or inconclusive (selected share {ssh['mean']:.3f} [{ssh['ci95'][0]:.3f}, {ssh['ci95'][1]:.3f}])"
        res["verdict"] = v
        out["readouts"][ro] = res
        verdicts.append(f"{ro}: {v}")
    out["verdict"] = "; ".join(verdicts)
    out["rule_supported"] = all(r["verdict"].startswith("the selected windows carry") for r in out["readouts"].values())
    out["primary"] = {"rule": "selected windows carry the edit", "rule_kind": "patch_decomposition",
                      "readout": D["readouts"][0], "direction": "edit"}
    # teaching: stage table (contrast of every stage under every set) and examples
    stage_keys = [k for k in records[0]["configs"][f"{next(iter(C))}|{roles['full']}"]["stages"]]
    rows = []
    for k in stage_keys:
        means = {s: float(np.mean(list(hinge._per_image([(r["unit"]["image_id"], contrast_value(
            r, C, s, lambda c: c["stages"][k])) for r in records]).values()))) for s in allsets}
        inter = hinge._per_image([(r["unit"]["image_id"], abs(
            contrast_value(r, C, roles["full"], lambda c: c["stages"][k])
            - contrast_value(r, C, roles["selected"], lambda c: c["stages"][k])
            - contrast_value(r, C, roles["complement"], lambda c: c["stages"][k]))) for r in records])
        rows.append({"stage": k, "means": means, "mean_abs_interaction": float(np.mean(list(inter.values())))})
    for ro in D["readouts"]:
        for lab, getter in ((f"contribution[{ro}]", lambda c, ro=ro: c["readouts"][ro]["traced"]),
                            (f"head_output[{ro}]", lambda c, ro=ro: c["readouts"][ro]["measured"])):
            means = {s: float(np.mean(list(hinge._per_image([(r["unit"]["image_id"], contrast_value(r, C, s, getter))
                                                              for r in records]).values()))) for s in allsets}
            inter = hinge._per_image([(r["unit"]["image_id"], abs(
                contrast_value(r, C, roles["full"], getter) - contrast_value(r, C, roles["selected"], getter)
                - contrast_value(r, C, roles["complement"], getter))) for r in records])
            rows.append({"stage": lab, "means": means, "mean_abs_interaction": float(np.mean(list(inter.values())))})
    out["stage_table"] = {"sets": allsets, "roles": roles, "rows": rows}
    ro0 = D["readouts"][0]
    per_unit = []
    for r in records:
        e = {"unit": r["unit"], "rms": (r.get("edit_info") or {}).get("rms")}
        for ro in D["readouts"]:
            for s in allsets:
                e[f"{ro}|{s}"] = contrast_value(r, C, s, lambda c, ro=ro: c["readouts"][ro]["measured"])
            e[f"{ro}|interaction"] = e[f"{ro}|{roles['full']}"] - e[f"{ro}|{roles['selected']}"] - \
                e[f"{ro}|{roles['complement']}"]
        e["arms_full"] = {arm: {ro: r["configs"][f"{arm}|{roles['full']}"]["readouts"][ro]["measured"]
                                for ro in D["readouts"]} for arm in C}
        per_unit.append(e)
    out["worked_unit"] = max(per_unit, key=lambda e: (abs(e[f"{ro0}|{roles['full']}"]), -e["unit"]["image_id"]))
    out["largest_interactions"] = sorted(per_unit, key=lambda e: -abs(e[f"{ro0}|interaction"]))[:5]
    return out


# ------------------------------------------------------------------------------------------------ input ranking
def _cell_contrasts(records, C, setname, ro):
    return [(r["unit"]["image_id"], contrast_value(r, C, setname, lambda c: c["readouts"][ro]["measured"]))
            for r in records]


def decide_rank(records, protocol, engine):
    D = protocol["decision"]
    C = protocol["contrast"][D["contrast"]]
    ro, full = D["readout"], D["target_set"]
    reps, seed = D["bootstrap_reps"], D["bootstrap_seed"]
    ids = sorted({r["unit"]["image_id"] for r in records})
    n_in = len([k for k in protocol["intervention"]["patch_sets"] if k.startswith("in")])
    t = np.array([v for _, v in _cell_contrasts(records, C, full, ro)])
    singles = np.array([[v for _, v in _cell_contrasts(records, C, f"in{j}", ro)] for j in range(n_in)])  # (112, cells)
    img = np.array([r["unit"]["image_id"] for r in records])
    score, signed, consist = [], [], []
    for j in range(n_in):
        per_abs = [np.abs(singles[j][img == i]).mean() for i in ids]
        per_sig = [singles[j][img == i].mean() for i in ids]
        score.append(float(np.mean(per_abs)))
        signed.append(float(np.mean(per_sig)))
        consist.append(float(np.mean(np.sign(per_sig) == np.sign(np.mean(per_sig)))))
    order = sorted(range(n_in), key=lambda j: (-score[j], j))
    resid = np.abs(t - singles.sum(0))
    cum = []
    for k in (1, 2, 4, 8, 16, 32):
        p = singles[order[:k]].sum(0)
        sse, sst = float(((p - t) ** 2).sum()), float(((t - t.mean()) ** 2).sum())
        cum.append({"k": k, "sum_of_singles_mae": float(np.abs(p - t).mean()), "sum_of_singles_r2": 1 - sse / sst})
    out = {"kind": "rank_inputs", "readout": ro, "contrast": D["contrast"], "units": len(records), "images": len(ids),
           "ranking": {"order": order, "score_mean_abs_contrast": {str(j): score[j] for j in range(n_in)},
                       "signed_mean_contrast": {str(j): signed[j] for j in range(n_in)},
                       "sign_consistency_across_images": {str(j): consist[j] for j in range(n_in)},
                       "top16": order[:16]},
           "full_contrast": _boot_values(_cell_contrasts(records, C, full, ro), reps, seed),
           "full_mean_abs": _boot_values([(i, abs(v)) for i, v in _cell_contrasts(records, C, full, ro)], reps, seed),
           "additivity_mean_abs_full_minus_sum_of_all_singles": float(resid.mean()),
           "additivity_relative": float(resid.mean() / max(np.abs(t).mean(), 1e-300)),
           "in_sample_sum_of_singles": cum}
    out["verdict"] = (f"ranking frozen on {len(ids)} rank-group images (in-sample; not a test). Top 16 by mean "
                      f"|{ro} contrast|: {order[:16]}")
    out["rule_supported"] = True
    out["primary"] = {"rule": "rank inputs", "rule_kind": "rank_inputs", "readout": ro, "direction": "edit"}
    return out


def _r2(p, t):
    sst = float(((t - t.mean()) ** 2).sum())
    return 1 - float(((p - t) ** 2).sum()) / sst if sst > 0 else None


def _within(x, img):
    out = x.copy()
    for i in np.unique(img):
        out[img == i] -= x[img == i].mean()
    return out


def decide_nested(records, protocol, engine):
    D = protocol["decision"]
    C = protocol["contrast"][D["contrast"]]
    ro, full = D["readout"], D["target_set"]
    reps, seed = D["bootstrap_reps"], D["bootstrap_seed"]
    gen = protocol["intervention"]["generate"]["nested_from_ranking"]
    sizes, nctrl = gen["sizes"], gen["controls"]
    ids = sorted({r["unit"]["image_id"] for r in records})
    img = np.array([r["unit"]["image_id"] for r in records])
    pos = {i: np.where(img == i)[0] for i in ids}
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(reps, len(ids)))
    t = np.array([v for _, v in _cell_contrasts(records, C, full, ro)])
    tw = _within(t, img)

    def pred(name):
        return np.array([v for _, v in _cell_contrasts(records, C, name, ro)])

    def per_img_mae(p):
        return np.array([np.abs(p[pos[i]] - t[pos[i]]).mean() for i in ids])

    def point(p):
        pw = _within(p, img)
        r = float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else None
        return {"mae": float(per_img_mae(p).mean()), "r2": _r2(p, t), "r2_within_image": _r2(pw, tw), "pearson_r": r}

    def boot_r2(p, within=False):
        vals = []
        for row in idx:
            sel = np.concatenate([pos[ids[k]] for k in row])
            pp, tt = p[sel], t[sel]
            if within:
                # demean within each resampled image copy
                ii = np.concatenate([np.full(len(pos[ids[k]]), n) for n, k in enumerate(row)])
                pp, tt = _within(pp, ii), _within(tt, ii)
            v = _r2(pp, tt)
            if v is not None:
                vals.append(v)
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None

    def bmean(arr):
        b = arr[idx].mean(1)
        return {"mean": float(arr.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
    zero_mae = bmean(np.array([np.abs(t[pos[i]]).mean() for i in ids]))
    sizes_out = {}
    verdict_k = None
    for k in sizes:
        p = pred(f"top{k}")
        m = point(p)
        m["mae_ci95"] = bmean(per_img_mae(p))["ci95"]
        m["r2_ci95"] = boot_r2(p)
        m["r2_within_image_ci95"] = boot_r2(p, within=True)
        ctrl = [point(pred(f"ctrl{k}_{d:02d}")) for d in range(nctrl)]
        cm = np.mean([per_img_mae(pred(f"ctrl{k}_{d:02d}")) for d in range(nctrl)], axis=0)
        dd = bmean(per_img_mae(p) - cm)
        cr2 = [c["r2"] for c in ctrl if c["r2"] is not None]
        sizes_out[str(k)] = {"ranked": m, "ranked_set": protocol["intervention"]["patch_sets"][f"top{k}"],
                             "controls": {"mae_mean": float(np.mean([c["mae"] for c in ctrl])),
                                          "r2_mean": float(np.mean(cr2)) if cr2 else None,
                                          "r2_max": float(np.max(cr2)) if cr2 else None,
                                          "r2_within_mean": float(np.mean([c["r2_within_image"] for c in ctrl
                                                                           if c["r2_within_image"] is not None])),
                                          "fraction_controls_r2_at_least_ranked": float(np.mean(
                                              [c >= m["r2"] for c in cr2])) if cr2 and m["r2"] is not None else None},
                             "mae_ranked_minus_control_mean": dd}
        lo = (m["r2_ci95"] or [None])[0]
        if verdict_k is None and lo is not None and lo >= D["r2_bar"] and dd["ci95"][1] < 0:
            verdict_k = k
    if verdict_k is not None:
        v = (f"a {verdict_k}-input upstream set reproduces the per-cell {ro} contrasts (R² lower bound >= "
             f"{D['r2_bar']}) and beats same-size controls")
    elif any(s["mae_ranked_minus_control_mean"]["ci95"][1] < 0 for s in sizes_out.values()):
        best = max(sizes_out.items(), key=lambda kv: kv[1]["ranked"]["r2"] or -1e9)
        v = (f"ranked sets beat same-size controls but none reaches R² >= {D['r2_bar']} with confidence "
             f"(best: top{best[0]}, R² {best[1]['ranked']['r2']:.3f})")
    else:
        v = "the ranked sets do not beat same-size controls"
    pk = {k: pred(f"top{k}") for k in sizes}
    per_cell = [{"unit": r["unit"], "full": float(t[n]), **{f"top{k}": float(pk[k][n]) for k in sizes}}
                for n, r in enumerate(records)]
    rank_imgs = set(protocol.get("_ranking", {}).get("group_images") or [])
    groups_disjoint = not (rank_imgs & set(ids))
    out = {"kind": "nested_set_reproduction", "readout": ro, "contrast": D["contrast"], "units": len(records),
           "images": len(ids), "ranking_run": protocol.get("_ranking", {}).get("run"),
           "ranking_and_test_images_disjoint": groups_disjoint,
           "ranking_group_images": protocol.get("_ranking", {}).get("group_images"),
           "target_full_contrast": bmean(np.array([t[pos[i]].mean() for i in ids])),
           "target_mean_abs": bmean(np.array([np.abs(t[pos[i]]).mean() for i in ids])),
           "zero_predictor_mae": zero_mae, "sizes": sizes_out, "verdict": v,
           "rule_supported": verdict_k is not None and groups_disjoint,
           "primary": {"rule": "frozen nested upstream sets", "rule_kind": "nested_set_reproduction", "readout": ro,
                       "direction": "edit"},
           "worst_cells_top_largest": sorted(per_cell, key=lambda e: -abs(e["full"] - e[f"top{sizes[-1]}"]))[:5]}
    return out


# ------------------------------------------------------------------------------------------------ set-size curve
def decide_curve(records, protocol, engine):
    """Ranked set S_k, its complement C_k and their interaction I_k = F - S_k - C_k against the full edit F."""
    D = protocol["decision"]
    C = protocol["contrast"][D["contrast"]]
    ro, full = D["readout"], D["target_set"]
    reps, seed = D["bootstrap_reps"], D["bootstrap_seed"]
    gen = protocol["intervention"]["generate"]["nested_from_ranking"]
    sizes, nctrl = gen["sizes"], gen["controls"]
    ids = sorted({r["unit"]["image_id"] for r in records})
    img = np.array([r["unit"]["image_id"] for r in records])
    pos = {i: np.where(img == i)[0] for i in ids}
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(reps, len(ids)))
    sel = [np.concatenate([pos[ids[k]] for k in row]) for row in idx]
    copy_ids = [np.concatenate([np.full(len(pos[ids[k]]), n) for n, k in enumerate(row)]) for row in idx]

    def pred(name):
        return np.array([v for _, v in _cell_contrasts(records, C, name, ro)])
    F = pred(full)
    Fw = _within(F, img)

    def r2s(p):
        return _r2(p, F), _r2(_within(p, img), Fw)

    def boot_r2(p, within=False):
        vals = []
        for s_, c_ in zip(sel, copy_ids):
            pp, tt = p[s_], F[s_]
            if within:
                pp, tt = _within(pp, c_), _within(tt, c_)
            v = _r2(pp, tt)
            if v is not None:
                vals.append(v)
        return np.array(vals)

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def img_mean(x):
        return np.array([x[pos[i]].mean() for i in ids])

    def bmean(arr):
        b = arr[idx].mean(1)
        return {"mean": float(arr.mean()), "ci95": ci(b)}
    absF = img_mean(np.abs(F))
    out_sizes, boots = {}, {}
    for k in sizes:
        S, Cp = pred(f"top{k}"), pred(f"comp{k}")
        I = F - S - Cp
        bS, bSw = boot_r2(S), boot_r2(S, True)
        boots[k] = (bS, bSw)
        absI = img_mean(np.abs(I))
        rel_b = absI[idx].mean(1) / absF[idx].mean(1)
        ctrl = [r2s(pred(f"ctrl{k}_{d:02d}")) for d in range(nctrl) if f"ctrl{k}_{d:02d}" in
                protocol["intervention"]["patch_sets"]]
        cr = [c[0] for c in ctrl if c[0] is not None]
        crw = [c[1] for c in ctrl if c[1] is not None]
        rS, rSw = r2s(S)
        out_sizes[str(k)] = {
            "set": protocol["intervention"]["patch_sets"][f"top{k}"] if k <= 16 else f"top {k} of the frozen order",
            "ranked_r2": rS, "ranked_r2_ci95": ci(bS), "ranked_r2_within": rSw, "ranked_r2_within_ci95": ci(bSw),
            "ranked_mae": bmean(img_mean(np.abs(F - S))),
            "complement_r2": r2s(Cp)[0], "complement_r2_within": r2s(Cp)[1],
            "additive_S_plus_C_r2": r2s(S + Cp)[0], "additive_S_plus_C_r2_within": r2s(S + Cp)[1],
            "interaction_signed": bmean(img_mean(I)), "interaction_mean_abs": bmean(absI),
            "interaction_relative": {"mean": float(absI.mean() / absF.mean()), "ci95": ci(rel_b)},
            "interaction_variance_share": float(I.var() / F.var()) if F.var() > 0 else None,
            "controls": {"n": len(cr), "r2_mean": float(np.mean(cr)) if cr else None,
                         "r2_max": float(np.max(cr)) if cr else None,
                         "r2_within_mean": float(np.mean(crw)) if crw else None,
                         "fraction_at_least_ranked": float(np.mean([c >= rS for c in cr])) if cr else None}}
    a, b = D["gain_from"], D["gain_to"]
    n = min(len(boots[a][0]), len(boots[b][0]))
    gain = boots[b][0][:n] - boots[a][0][:n]
    gain_w = boots[b][1][:n] - boots[a][1][:n]
    pts = [out_sizes[str(k)]["ranked_r2"] for k in sizes if k >= 8]
    monotone = all(y >= x for x, y in zip(pts, pts[1:]))
    gain_ci = ci(gain)
    steady = monotone and gain_ci[0] > 0
    big = [k for k in sizes if out_sizes[str(k)]["interaction_relative"]["ci95"][0] >= D["interaction_large"]]
    small = all(out_sizes[str(k)]["interaction_relative"]["ci95"][1] <= D["interaction_small"] for k in sizes)
    ctrl_close = {str(k): out_sizes[str(k)]["controls"]["fraction_at_least_ranked"] for k in sizes}
    parts = [("steady gain with set size" if steady else "no steady gain with set size")
             + f" (R² top{b} − top{a} {float(np.mean(gain)):+.3f} [{gain_ci[0]:+.3f}, {gain_ci[1]:+.3f}], "
               f"monotone from k = 8: {monotone})",
             ("large interaction at k = " + ", ".join(map(str, big))) if big else
             ("small interaction at every size" if small else "interaction neither large nor small by the frozen bounds")]
    out = {"kind": "set_size_curve", "readout": ro, "contrast": D["contrast"], "units": len(records),
           "images": len(ids), "ranking_run": protocol.get("_ranking", {}).get("run"),
           "ranking_and_test_images_disjoint": not (set(protocol.get("_ranking", {}).get("group_images") or [])
                                                    & set(ids)),
           "full_contrast": bmean(img_mean(F)), "full_mean_abs": bmean(absF), "sizes": out_sizes,
           "gain": {"from": a, "to": b, "pooled": {"mean": float(np.mean(gain)), "ci95": gain_ci},
                    "within": {"mean": float(np.mean(gain_w)), "ci95": ci(gain_w)}, "monotone_from_8": monotone},
           "steady_gain": steady, "interaction_large_sizes": big, "interaction_small_everywhere": small,
           "fraction_controls_at_least_ranked": ctrl_close, "verdict": "; ".join(parts),
           "rule_supported": True,
           "primary": {"rule": "set-size curve with complements", "rule_kind": "set_size_curve", "readout": ro,
                       "direction": "edit"}}
    return out
