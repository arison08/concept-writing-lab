"""Score a phase run from its shards and sealed predictions only (no model, no images).

Errors are prediction minus measured joint arm. Because C, A and B are measured, the error on the joint equals the
error on the interaction J - A - B + C, so the additive predictor's absolute error is the interaction magnitude.
Image-weighted means average joint arms within an image first. Intervals resample whole images.
R² variants, all on the same errors:
  pooled          1 - SS(err) / SS(dJ about its mean), dJ = J - C
  within-image    image means removed from both err and dJ
  phase profile   means of each (image, cell, pair, contrast, phase_a) group removed: how well the prediction tracks
                  how the joint response varies with relative phase alone
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase_engine import store
from phase_engine.engine import check_failures


def assemble(images):
    recs = []
    for sh in images:
        for c in sh["cells"]:
            iso = {r["key"]: np.array(r["r"]) for r in c["isolated"]}
            preds = {j["id"]: j for j in c["predictions"]["joints"]}
            for r in c["joint"]:
                p = preds[r["id"]]
                recs.append({"image": sh["image_id"], "cell": tuple(c["cell"]), "params": r["params"],
                             "clipped": r["clipped"], "informative": p["gate_informative"], "J": np.array(r["r"]),
                             "C": iso["control"], "A": iso[r["a_key"]], "B": iso[r["b_key"]],
                             "pred": {k: np.array(v) for k, v in p["pred"].items()}, "pixel": r["pixel"],
                             "resid": r["tap_residual"], "power_scale": p["power_scale"]})
    return recs


def group(r):
    p = r["params"]
    return (r["image"], r["cell"], p["pair"], p["contrast"], p["phase_a8"])


def per_image(values, recs):
    d = defaultdict(list)
    for v, r in zip(values, recs):
        d[r["image"]].append(v)
    ids = sorted(d)
    return ids, np.array([np.mean(d[i]) for i in ids])


def boot(a, reps, seed):
    if len(a) < 2:
        return None
    rng = np.random.default_rng(seed)
    b = a[rng.integers(0, len(a), size=(reps, len(a)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def r2(err, ref):
    ss = float((ref ** 2).sum())
    return 1 - float((err ** 2).sum()) / ss if ss > 0 else None


def center(v, recs, key):
    d = defaultdict(list)
    for i, r in enumerate(recs):
        d[key(r)].append(i)
    out = v.copy()
    keep = np.zeros(len(v), bool)
    for idx in d.values():
        out[idx] = v[idx] - v[idx].mean()
        keep[idx] = len(idx) > 1
    return out, keep


def metrics(recs, k, pred, reps, seed):
    if not recs:
        return None
    J = np.array([r["J"][k] for r in recs])
    C = np.array([r["C"][k] for r in recs])
    P = np.array([r["pred"][pred][k] for r in recs])
    err, dJ = P - J, J - C
    _, mae = per_image(np.abs(err), recs)
    e_img, _ = center(err, recs, lambda r: r["image"])
    d_img, _ = center(dJ, recs, lambda r: r["image"])
    e_g, keep = center(err, recs, group)
    j_g, _ = center(J, recs, group)
    per_img_profile = []
    for i in sorted({r["image"] for r in recs}):
        m = np.array([r["image"] == i for r in recs]) & keep
        v = r2(e_g[m], j_g[m]) if m.any() else None
        if v is not None:
            per_img_profile.append(v)
    return {"joints": len(recs), "images": len(mae), "mae": float(mae.mean()), "mae_ci95": boot(mae, reps, seed),
            "r2_pooled": r2(err, dJ - dJ.mean()), "r2_within_image": r2(e_img, d_img),
            "r2_phase_profile": r2(e_g[keep], j_g[keep]),
            "r2_phase_profile_image_median": float(np.median(per_img_profile)) if per_img_profile else None,
            "phase_profile_sd": float(j_g[keep].std()) if keep.any() else None}


def paired(recs, k, a, b, reps, seed):
    if not recs:
        return None
    ea = [abs(r["pred"][a][k] - r["J"][k]) for r in recs]
    eb = [abs(r["pred"][b][k] - r["J"][k]) for r in recs]
    _, da = per_image(ea, recs)
    _, db = per_image(eb, recs)
    d = da - db
    return {"mean": float(d.mean()), "ci95": boot(d, reps, seed), "images": len(d),
            "images_favoring_first": int((d < 0).sum())}


def subset(recs, name):
    base = [r for r in recs if not r["clipped"]]
    if name == "all":
        return base
    if name == "gate_informative":
        return [r for r in base if r["informative"]]
    raise ValueError(name)


def pixel_summary(recs):
    out = {}
    by = defaultdict(list)
    for r in recs:
        by[(r["params"]["pair"], r["params"]["contrast"])].append(r)
    q = lambda v: [float(np.min(v)), float(np.median(v)), float(np.max(v))] if len(v) else None
    for (pair, c), rs in sorted(by.items()):
        mm = [r["pixel"]["mismatch"] for r in rs]
        out[f"{pair}, {c}"] = {
            "joints": len(rs), "clipped_joints": sum(r["clipped"] for r in rs),
            "joint_clipped_fraction_max": max(r["pixel"]["clipped_fraction"] for r in rs),
            "joint_power": q([r["pixel"]["power"] for r in rs]),
            "joint_rms_aperture": q([r["pixel"]["rms_aperture"] for r in rs]),
            "power_mismatch_fraction": q([m["power_mismatch_fraction"] for m in mm]),
            "taper_cross_fraction": q([m["taper_cross_fraction"] for m in mm]),
            "clip_component_max_abs": max(abs(m["clip_component"]) for m in mm),
            "isolated_power_ratio_b_over_a": q([m["isolated_power_ratio_b_over_a"] for m in mm]),
            "power_scale": q([r["power_scale"] for r in rs])}
    return out


def phase_table(recs, keys, readouts, predictors):
    rows = defaultdict(lambda: defaultdict(list))
    for r in recs:
        p = r["params"]
        g = (p["pair"], p["contrast"], p["phase_a8"], p["rel8"])
        for name in readouts:
            k = keys.index(name)
            rows[g][(name, "measured")].append((r["image"], r["J"][k] - r["C"][k]))
            for pr in predictors:
                rows[g][(name, pr)].append((r["image"], r["pred"][pr][k] - r["C"][k]))
    out = []
    for g in sorted(rows):
        entry = {"pair": g[0], "contrast": g[1], "phase_a8": g[2], "rel8": g[3]}
        for (name, src), vals in rows[g].items():
            d = defaultdict(list)
            for i, v in vals:
                d[i].append(v)
            entry[f"{name}|{src}"] = float(np.mean([np.mean(v) for v in d.values()]))
        out.append(entry)
    return out


def score(proto, run_dir, label, frozen=None):
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    man, images = store.read_run(run_dir, expected_ids=man["image_ids"])
    keys = man["readout_keys"]
    eng = proto["engine"]
    ev = proto["evaluation"]
    reps = proto["smoke"]["bootstrap_reps"] if man["smoke"] else ev["bootstrap_reps"]
    seed = ev["bootstrap_seed"]
    if frozen and man.get("frozen_sha256") != store.sha256(frozen):
        raise SystemExit("this run was not measured under the given frozen manifest")
    if frozen and man["phase_set"] != "unseen":
        raise SystemExit("frozen endpoints apply only to the unseen phase set")
    out_json, out_md = run_dir / f"score__{label}.json", run_dir / f"report__{label}.md"
    if out_json.exists() or out_md.exists():
        raise SystemExit(f"{store.rel(out_json)} exists; choose a fresh --label")
    tol = proto["checks"]["tolerance"]
    failures = {sh["image_id"]: check_failures(sh, tol) for sh in images}
    valid = not any(failures.values())
    cks = [c["checks"] for sh in images for c in sh["cells"]]
    worst = lambda vals: max((v for v in vals if v is not None), default=None)
    additivity = {kind: {t: worst(k[field][t] for k in cks) for t in ("input", "stem_bn")}
                  for kind, field in (("unclipped", "affine_additivity_max_abs"),
                                      ("clipped", "affine_additivity_clipped_max_abs"))}
    additivity["input_tap_propagation_vs_joint"] = worst(k["input_tap_vs_joint_max_abs"] for k in cks)
    additivity["b12_vs_proj_bn"] = worst(k["b12_vs_proj_bn_max_abs"] for k in cks)
    additivity["identity_worst"] = worst(v for k in cks for v in k["identity_max_abs"].values())
    additivity["hooks_left_worst"] = max(max(k["hooks_left_after_isolated"], k["hooks_left_after_identity"],
                                             k["hooks_left_after_joint"]) for k in cks)
    additivity["sentinel_worst"] = max(sh["image_checks"]["sentinel_max_abs"] for sh in images)
    recs = assemble(images)
    engine = f"tap:{eng['primary_tap']}"
    predictors = [engine, "additive", "power"]
    readouts = eng["primary_readouts"] + eng["secondary_readouts"]
    smoke_ids = set(man["image_ids"]) if man["smoke"] else set(ev.get("smoke_image_ids", []))

    def block(rs):
        res = {}
        for name in readouts:
            k = keys.index(name)
            res[name] = {p: metrics(rs, k, p, reps, seed) for p in predictors}
            res[name]["engine_minus_power"] = paired(rs, k, engine, "power", reps, seed)
            res[name]["engine_minus_additive"] = paired(rs, k, engine, "additive", reps, seed)
        return res

    sets = {"all_unclipped": subset(recs, "all"), "gate_informative": subset(recs, "gate_informative")}
    results = {s: block(rs) for s, rs in sets.items()}
    by_pair = {}
    for pair in sorted({r["params"]["pair"] for r in recs}):
        rs = [r for r in sets["all_unclipped"] if r["params"]["pair"] == pair]
        by_pair[pair] = {name: {p: metrics(rs, keys.index(name), p, reps, seed) for p in predictors}
                         for name in eng["primary_readouts"]}
    clipped = [r for r in recs if r["clipped"]]
    clipped_res = {name: {p: metrics(clipped, keys.index(name), p, reps, seed) for p in predictors}
                   for name in eng["primary_readouts"]} if clipped else None
    taps = man["taps"]
    sweep = {}
    for t in taps:
        rs = sets["all_unclipped"]
        sweep[t] = {name: metrics(rs, keys.index(name), f"tap:{t}", reps, seed)["mae"]
                    for name in eng["primary_readouts"] + ["x53", "g229_pre"]} if rs else {}
        rel = [r["resid"][t][1] for r in rs if r["resid"][t][1] is not None]
        sweep[t]["median_relative_residual_at_tap"] = float(np.median(rel)) if rel else None
        sweep[t]["max_abs_residual_at_tap"] = max((r["resid"][t][0] for r in rs), default=None)
    interaction = {}
    for name in readouts:
        k = keys.index(name)
        rs = sets["all_unclipped"]
        _, a = per_image([abs(r["J"][k] - r["A"][k] - r["B"][k] + r["C"][k]) for r in rs], rs)
        _, dj = per_image([abs(r["J"][k] - r["C"][k]) for r in rs], rs)
        interaction[name] = {"mean_abs_interaction": float(a.mean()), "mean_abs_joint_change": float(dj.mean())}
    sensitivity = None
    if smoke_ids and not man["smoke"]:
        rs = [r for r in sets["gate_informative"] if r["image"] not in smoke_ids]
        sensitivity = {name: paired(rs, keys.index(name), engine, "power", reps, seed) for name in eng["primary_readouts"]}
    replay_of = json.loads(Path(frozen).read_text()).get("replay_of") if frozen else None
    verdict = apply_bars(ev, results, engine) if frozen else None
    doc = {"run": store.rel(run_dir), "label": label, "valid": valid, "check_failures": failures,
           "shards_digest": store.digest_of_shards(run_dir), "verification": additivity, "protocol_sha256": man["protocol_sha256"],
           "smoke": man["smoke"], "phase_set": man["phase_set"], "phases": man["phases"],
           "images": len(images), "joints": len(recs), "clipped_joints": len(clipped), "engine": engine,
           "bootstrap_reps": reps, "results": results, "by_pair": by_pair, "clipped": clipped_res,
           "tap_sweep": sweep, "interaction": interaction, "pixel": pixel_summary(recs),
           "phase_table": phase_table(sets["all_unclipped"], keys, eng["primary_readouts"], predictors),
           "sensitivity_excluding_smoke_images": sensitivity, "frozen": store.rel(frozen) if frozen else None,
           "frozen_sha256": store.sha256(frozen) if frozen else None, "verdict": verdict,
           "execution": man.get("execution", {"device": "cpu"}), "replay_of": replay_of}
    out_json.write_text(json.dumps(doc, indent=1) + "\n")
    out_md.write_text(report(doc, eng, man))
    return out_md, doc


def apply_bars(ev, results, engine):
    v = {}
    for e in ev["endpoints"]:
        d = results[e["subset"] if e["subset"] != "all" else "all_unclipped"][e["readout"]]["engine_minus_power"]
        ok = d is not None and d["ci95"] is not None and d["ci95"][1] < 0
        v[e["name"]] = {"readout": e["readout"], "subset": e["subset"], "difference": d, "pass": ok,
                        "rule": "95% image-bootstrap upper bound of MAE(engine) - MAE(power) below zero"}
    pp = results["all_unclipped"][ev["phase_profile_readout"]][engine]
    val = pp["r2_phase_profile"] if pp else None
    v["phase_profile"] = {"readout": ev["phase_profile_readout"], "r2_phase_profile": val,
                          "r2_within_image": pp["r2_within_image"] if pp else None,
                          "r2_pooled": pp["r2_pooled"] if pp else None, "bar": ev["phase_profile_bar"],
                          "pass": val is not None and val >= ev["phase_profile_bar"]}
    return v


def _f(x, d=4):
    return "–" if x is None else f"{x:+.{d}f}"


def _ci(m):
    if m is None:
        return "–"
    s = f"{m['mean']:+.4f}"
    return s + (f" [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]" if m.get("ci95") else "")


def report(doc, eng, man):
    engine = doc["engine"]
    L = [f"# Two-grating phase engine: {doc['phase_set']} phases, `{doc['label']}`", "",
         f"Run `{doc['run']}`. {doc['images']} images, {doc['joints']} joint arms ({doc['clipped_joints']} with "
         f"clipping in any of their arms). Relative phases (eighths) {doc['phases']['rel8']}, A phases "
         f"{doc['phases']['phase_a8']}. Engine = superposition at `{eng['primary_tap']}` propagated through the saved "
         f"detector. Errors are prediction minus the measured joint arm; image-weighted, image-bootstrap intervals "
         f"({doc['bootstrap_reps']} reps).", ""]
    L += [f"Execution backend `{doc['execution']['device']}`.", ""]
    if doc["replay_of"]:
        L += [f"Backend replay of `{doc['replay_of']['path']}`. The grid and endpoints follow the original freeze, "
              "and the run manifest records earlier exposure to this grid.", ""]
    if doc["smoke"]:
        L += ["**Smoke run: plumbing and checks only.** Two images give no usable intervals; nothing here selects or "
              "tunes the frozen evaluation.", ""]
    v = doc["verification"]
    e = lambda x: "–" if x is None else f"{x:.2e}"
    L += [f"**Checks:** {'all passed' if doc['valid'] else 'FAILED'}. Pixel-affine additivity |J − (A + B − C)| on "
          f"unclipped arms: input {e(v['unclipped']['input'])}, stem_bn {e(v['unclipped']['stem_bn'])}; on clipped "
          f"arms (expected to fail): input {e(v['clipped']['input'])}, stem_bn {e(v['clipped']['stem_bn'])}. "
          f"Input-tap propagation versus the real joint forward {e(v['input_tap_propagation_vs_joint'])}; b12 versus "
          f"proj_bn {e(v['b12_vs_proj_bn'])}; worst identity propagation {e(v['identity_worst'])}; hooks left "
          f"{v['hooks_left_worst']}; sentinel drift {e(v['sentinel_worst'])}."]
    for iid, f in doc["check_failures"].items():
        if f:
            L.append(f"- image {iid}: " + "; ".join(f[:6]))
    L.append("")
    if doc["verdict"]:
        L += ["## Frozen endpoints", "", "| endpoint | readout | subset | engine − power MAE | pass |", "|---|---|---|---|---|"]
        for name, v in doc["verdict"].items():
            if name == "phase_profile":
                continue
            L.append(f"| {name} | {v['readout']} | {v['subset']} | {_ci(v['difference'])} | {'yes' if v['pass'] else 'no'} |")
        pp = doc["verdict"]["phase_profile"]
        L += ["", f"Phase-profile R² for `{pp['readout']}`: {_f(pp['r2_phase_profile'], 3)} (bar {pp['bar']}; "
              f"within-image {_f(pp['r2_within_image'], 3)}, pooled {_f(pp['r2_pooled'], 3)}): "
              f"{'pass' if pp['pass'] else 'not met'}.", ""]
    for sname, title in (("gate_informative", "Gate-informative joint arms"), ("all_unclipped", "All unclipped joint arms")):
        res = doc["results"][sname]
        L += [f"## {title}", "", "| readout | predictor | n | MAE | R² pooled | R² within image | R² phase profile |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for name, by in res.items():
            for p in (engine, "power", "additive"):
                m = by[p]
                if m is None:
                    continue
                L.append(f"| {name} | {p} | {m['joints']} | {m['mae']:.4f} | {_f(m['r2_pooled'], 3)} | "
                         f"{_f(m['r2_within_image'], 3)} | {_f(m['r2_phase_profile'], 3)} |")
        L += ["", "| readout | engine − power MAE | engine − additive MAE |", "|---|---|---|"]
        for name, by in res.items():
            L.append(f"| {name} | {_ci(by['engine_minus_power'])} | {_ci(by['engine_minus_additive'])} |")
        L.append("")
    L += ["## Interaction size (all unclipped)", "", "| readout | mean abs interaction J − A − B + C | mean abs joint change J − C |",
          "|---|---:|---:|"]
    for name, v in doc["interaction"].items():
        L.append(f"| {name} | {v['mean_abs_interaction']:.4f} | {v['mean_abs_joint_change']:.4f} |")
    L += ["", "## By pair (all unclipped, MAE)", "", "| pair | readout | engine | power | additive |", "|---|---|---:|---:|---:|"]
    for pair, by in doc["by_pair"].items():
        for name, m in by.items():
            if m[engine]:
                L.append(f"| {pair} | {name} | {m[engine]['mae']:.4f} | {m['power']['mae']:.4f} | {m['additive']['mae']:.4f} |")
    L += ["", "## Phase profiles (image means of change from control)", ""]
    prim = eng["primary_readouts"]
    hdr = "| pair | contrast | A phase | rel | " + " | ".join(f"{n} meas / eng / pow" for n in prim) + " |"
    L += [hdr, "|---|---:|---:|---:|" + "---|" * len(prim)]
    for e in doc["phase_table"]:
        cells = [f"{e[f'{n}|measured']:+.3f} / {e[f'{n}|{engine}']:+.3f} / {e[f'{n}|power']:+.3f}" for n in prim]
        L.append(f"| {e['pair']} | {e['contrast']} | {e['phase_a8']:g} | {e['rel8']:g} | " + " | ".join(cells) + " |")
    L += ["", "## Superposition tap sweep (descriptive; all unclipped)", "",
          "| tap | " + " | ".join(f"MAE {n}" for n in prim + ["x53", "g229_pre"]) + " | median rel. residual at tap | max abs residual |",
          "|---|" + "---:|" * (len(prim) + 4)]
    for t, v in doc["tap_sweep"].items():
        L.append(f"| {t} | " + " | ".join(f"{v[n]:.4f}" for n in prim + ["x53", "g229_pre"])
                 + f" | {_f(v['median_relative_residual_at_tap'], 4)} | {v['max_abs_residual_at_tap']:.2e} |")
    L += ["", "Taps `input` and `stem_bn` are affine in pixels, so their residuals measure float rounding unless an arm "
          "clipped. `proj_bn` is affine in `b12`, so their predictions agree.", "",
          "## Pixel accounting (final fed image; min / median / max)", "",
          "| pair, contrast | joints | clipped | power mismatch fraction | taper cross fraction | P(B)/P(A) isolated | power-baseline scale |",
          "|---|---:|---:|---|---|---|---|"]
    q = lambda v, d=4: "–" if v is None else " / ".join(f"{x:+.{d}f}" for x in v)
    for g, v in doc["pixel"].items():
        L.append(f"| {g} | {v['joints']} | {v['clipped_joints']} | {q(v['power_mismatch_fraction'])} | "
                 f"{q(v['taper_cross_fraction'])} | {q(v['isolated_power_ratio_b_over_a'], 3)} | {q(v['power_scale'], 3)} |")
    if doc["clipped"]:
        L += ["", "## Clipped joint arms (excluded above)", "", "| readout | predictor | n | MAE |", "|---|---|---:|---:|"]
        for name, by in doc["clipped"].items():
            for p, m in by.items():
                if m:
                    L.append(f"| {name} | {p} | {m['joints']} | {m['mae']:.4f} |")
    if doc["sensitivity_excluding_smoke_images"]:
        L += ["", "## Sensitivity: excluding the smoke images (gate-informative)", ""]
        for name, d in doc["sensitivity_excluding_smoke_images"].items():
            L.append(f"- {name}: engine − power {_ci(d)}")
    L += ["", f"Shard digest `{doc['shards_digest'][:16]}`. Predictions were sealed per cell before its joint forward; "
          "every prediction file's hash was re-verified when scoring.", ""]
    return "\n".join(L)
