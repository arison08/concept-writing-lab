"""Fixed-anchor channel-229 width route from saved 24/48 px replay records (CPU only, records only).

Route: the level-0 type-5 anchor's encoded width (dw) receives w * ReLU6(g) from channel 229, where g is the
pre-ReLU6 gate at the cell and w = W_out[5 * 4 + 2, 229] of the first regression head, read from the checkpoint
and checked against the frozen protocol value 1.1646 (channel229_hinge_fresh.py). The response is relative to the
measured control arm of the same image and cell: d = w * (ReLU6(g_arm) - ReLU6(g_control)).

Source: phase_combined_replay__v1 (46 reused boundary-validation images, 4 cells, 50 arms per cell). Measured = the
joint arm's saved gate. Compact = stem [1, 3, 14, 15] with block 1 [3, 15] recomputed (the saved `combined`). The
references are both sites additive, the partial stem with block 1 additive, the partial stem with native block 1,
and full stem restoration.

Gate state: open means g > 0 (ReLU6 passes it); saturated means g >= 6.

Full-head audit: searches every saved record that names the 24/48 px pair for box offsets. The sister 32/16 px
records on the same images, cells, contrasts and phase grid (phase_block2_image_transfer__validation__unseen_v1)
save the full-head fixed-anchor dw. They are summarized separately as a different stimulus pair, never substituted.
No model forward is run and the GPU is not used.
"""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import phase_early_channels as early
from phase_engine import score, store

COMBINED = store.RUNS / "phase_combined_replay__v1"
SISTER = store.RUNS / "phase_block2_image_transfer__validation__unseen_v1"
SISTER_TARGETS = store.RUNS / "phase_early_channels__validation__prior_v1"
CHECKPOINT = Path.home() / ".cache/torch/hub/checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
FROZEN_DW, FROZEN_TOL = 1.1646, 1e-4          # channel229_hinge_fresh.py readout check
TYPE, DW, CHANNEL = 5, 2, 229
CONDITIONS = {"additive": "block1:", "stem_only": "stem_only", "compact": "combined",
              "native": "stem:1,3,14,15", "full": "stem:0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"}
AUDIT_ROOTS = ("research", "detector", "comparison", "tracking", "harness", "notes")
WIDTH_NEEDLES = (b"readout_keys", b"L0t5:dw", b"route229", b"bbox", b'"reg"', b'dw"')


def coefficient():
    sd = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    w = float(sd["head.regression_head.module_list.0.1.weight"][TYPE * 4 + DW, CHANNEL, 0, 0])
    if abs(w - FROZEN_DW) > FROZEN_TOL:
        raise SystemExit(f"Type-5 width coefficient {w} differs from the frozen {FROZEN_DW}")
    return w


def relu6(x):
    return np.clip(x, 0.0, 6.0)


# ------------------------------------------------------------------------------------------------ 24/48 px route
def load_rows():
    man = json.loads((COMBINED / "manifest.json").read_text())
    rows = []
    for iid in man["image_ids"]:
        sh = store.read_json_gz(COMBINED / "shards" / f"image_{iid}.json.gz")
        for c in sh["cells"]:
            for a in c["arms"]:
                rows.append({"image": iid, "cell": tuple(c["cell"]), "params": a["params"], "g_target": a["target"],
                             "g_control": c["iso"]["control"],
                             "g": {name: a["pred"][key] for name, key in CONDITIONS.items()}})
    if len(rows) != len(man["image_ids"]) * len(man["cells"]) * 50:
        raise SystemExit("Combined replay records are incomplete")
    return man, rows


def route_analysis(rows, w, reps, seed, level):
    g_t = np.array([r["g_target"] for r in rows])
    g_c = np.array([r["g_control"] for r in rows])
    g = {name: np.array([r["g"][name] for r in rows]) for name in CONDITIONS}
    d_meas = w * (relu6(g_t) - relu6(g_c))
    d = {name: w * (relu6(v) - relu6(g_c)) for name, v in g.items()}
    scored = [{"image": r["image"], "cell": r["cell"], "params": r["params"], "target": float(t),
               "pred": {name: float(d[name][i]) for name in CONDITIONS}} for i, (r, t) in enumerate(zip(rows, d_meas))]
    scorer = early.Scorer(scored, reps, seed, level)

    def img(values):
        return score.per_image(np.asarray(values, dtype=np.float64), rows)[1]

    def est(values):
        mean, ci = scorer.mean_ci(img(values))
        return {"mean": mean, "ci": ci}

    def ratio(num, den):
        n, dn = img(num), img(den)
        boot = n[scorer.B].mean(1) / dn[scorer.B].mean(1)
        return {"mean": float(n.mean() / dn.mean()), "ci": scorer.ci(boot)}

    mae = {name: est(np.abs(d[name] - d_meas)) for name in CONDITIONS}
    centered = {name: scorer.mse(name) for name in CONDITIONS}
    open_t, open_c = g_t > 0, g_c > 0
    states = {}
    for name in CONDITIONS:
        open_p = g[name] > 0
        cross_t, cross_p = open_t != open_c, open_p != open_c
        states[name] = {
            "agreement": est(open_p == open_t),
            "confusion_pred_by_measured": {"open_open": int((open_p & open_t).sum()),
                                           "open_closed": int((open_p & ~open_t).sum()),
                                           "closed_open": int((~open_p & open_t).sum()),
                                           "closed_closed": int((~open_p & ~open_t).sum())},
            "crossing_arms_measured": int(cross_t.sum()),
            "crossing_detected": int((cross_t & cross_p).sum()),
            "crossing_false_alarms": int((~cross_t & cross_p).sum()),
            "saturated_pred": int((g[name] >= 6).sum()),
        }
    err = d["compact"] - d_meas
    open_p = g["compact"] > 0
    cats = {"both_closed": ~open_p & ~open_t, "both_open": open_p & open_t, "state_disagrees": open_p != open_t}
    sq = err ** 2
    error_share = {k: {"arms": int(m.sum()), "squared_error_share": float(sq[m].sum() / sq.sum()) if sq.sum() else None}
                   for k, m in cats.items()}
    profile = defaultdict(list)
    for i, r in enumerate(rows):
        profile[(r["params"]["contrast"], r["params"]["rel8"])].append(i)
    centered_err = {name: score.center(np.array([s["pred"][name] for s in scored]), scored, score.group)[0]
                    - scorer.ref for name in ("additive", "compact", "native")}
    table = []
    for (contrast, rel), idx in sorted(profile.items()):
        sub = [rows[i] for i in idx]
        mean = lambda v: float(score.per_image(np.asarray(v, dtype=np.float64), sub)[1].mean())
        table.append({"contrast": contrast, "rel8": rel, "arms": len(idx),
                      "open_measured": mean(open_t[idx]), "open_compact": mean(open_p[idx]),
                      "response_measured": mean(d_meas[idx]), "response_compact": mean(d["compact"][idx]),
                      **{f"centered_sq_{n}": mean(centered_err[n][idx] ** 2) for n in centered_err}})
    return {
        "arms": len(rows), "images": len(scorer.ids), "interval": level,
        "coefficient_dw": w, "gate_open_measured": est(open_t), "gate_open_control": est(open_c),
        "gate_saturated_measured": int((g_t >= 6).sum()),
        "response_measured": est(d_meas), "response": {name: est(d[name]) for name in CONDITIONS},
        "response_bias": {name: est(d[name] - d_meas) for name in CONDITIONS},
        "mae": mae,
        "mae_compact_minus": {name: est(np.abs(d["compact"] - d_meas) - np.abs(d[name] - d_meas))
                              for name in ("additive", "stem_only", "native")},
        "centered_mse": {name: scorer.stats(centered[name], centered["additive"], centered["full"])
                         for name in CONDITIONS},
        "centered_mse_compact_minus_native": dict(zip(("mean", "ci"),
                                                      scorer.mean_ci(centered["compact"] - centered["native"]))),
        "mae_fraction_of_full_gain": ratio(np.abs(d["additive"] - d_meas) - np.abs(d["compact"] - d_meas),
                                           np.abs(d["additive"] - d_meas) - np.abs(d["full"] - d_meas)),
        "gate_state": states, "compact_error_by_state": error_share,
        "full_vs_measured_gate_max_abs": float(np.abs(g["full"] - g_t).max()),
        "phase_profile": table,
    }


# ------------------------------------------------------------------------------------------------ audit
def audit_full_head(image_ids):
    """Every saved text or gzip record naming the 24/48 px pair ("sf48"), and whether it carries box offsets."""
    files, with_width = 0, defaultdict(list)
    for root in map(lambda p: store.REPO / p, AUDIT_ROOTS):
        for f in root.rglob("*"):
            if not f.is_file() or f.suffix not in (".gz", ".json", ".jsonl", ".csv", ".txt", ".log", ".md"):
                continue
            try:
                data = gzip.open(f).read() if f.suffix == ".gz" else f.read_bytes()
            except (OSError, EOFError):
                continue
            if b"sf48" not in data:
                continue
            files += 1
            for needle in WIDTH_NEEDLES:
                if needle in data:
                    with_width[needle.decode()].append(store.rel(f))
    sister = json.loads((SISTER / "manifest.json").read_text())
    positive = gzip.open(next((SISTER / "shards").glob("*.json.gz"))).read()
    return {"records_naming_24_48_pair": files, "with_box_offset_fields": dict(with_width),
            "positive_control": {"record": store.rel(SISTER), "pair": sister["stimulus"]["pairs"],
                                 "detects_fields": [n.decode() for n in WIDTH_NEEDLES if n in positive]},
            "same_images_as_sister": sister["image_ids"] == image_ids}


def sister_route(w, image_ids, reps, seed, level):
    """32/16 px sister arms: channel 229's measured route against the saved full-head fixed-anchor dw."""
    targets = {}
    for iid in image_ids:
        for c in store.read_json_gz(SISTER_TARGETS / "shards" / f"image_{iid}.json.gz")["cells"]:
            for a in c["arms"]:
                targets[(iid, tuple(c["cell"]), a["id"])] = a["target"]
    rows, route, full, gate = [], [], [], []
    route_mismatch = gate_mismatch = 0.0
    for iid in image_ids:
        sh = store.read_json_gz(SISTER / "shards" / f"image_{iid}.json.gz")
        k = {name: i for i, name in enumerate(sh["readout_keys"])}
        for c in sh["cells"]:
            ctrl = next(x["r"] for x in c["isolated"] if x["arm"] == "control")
            for j in c["joint"]:
                r = j["r"]
                route_mismatch = max(route_mismatch, abs(r[k["route229_dw"]] - w * relu6(r[k["g229_pre"]])))
                gate_mismatch = max(gate_mismatch, abs(r[k["g229_pre"]] - targets[(iid, tuple(c["cell"]), j["id"])]))
                rows.append({"image": iid, "cell": tuple(c["cell"]), "params": j["params"]})
                route.append(w * (relu6(r[k["g229_pre"]]) - relu6(ctrl[k["g229_pre"]])))
                full.append(r[k["L0t5:dw"]] - ctrl[k["L0t5:dw"]])
                gate.append(r[k["g229_pre"]])
    route, full = np.array(route), np.array(full)
    scorer_rows = [{**r, "target": float(f), "pred": {"route": float(x)}} for r, f, x in zip(rows, full, route)]
    scorer = early.Scorer(scorer_rows, reps, seed, level)

    def est(values):
        mean, ci = scorer.mean_ci(score.per_image(np.asarray(values, dtype=np.float64), rows)[1])
        return {"mean": mean, "ci": ci}

    route_c = score.center(route, rows, score.group)[0]
    full_c = scorer.ref
    other_c = full_c - route_c
    raw_share = float(1 - ((full - route - (full - route).mean()) ** 2).sum() / ((full - full.mean()) ** 2).sum())
    return {
        "pair": "32/16 px (a different stimulus pair on the same images, cells, contrasts and phase grid)",
        "arms": len(rows), "images": len(scorer.ids), "interval": level,
        "route_check_max_abs": route_mismatch, "gate_vs_prior_targets_max_abs": gate_mismatch,
        "full_head_response": est(full), "route_response": est(route), "other_channels_response": est(full - route),
        "route_share_of_raw_variance": raw_share,
        "phase_centered": {"full_head_rms": float(np.sqrt(np.mean(full_c ** 2))),
                           "route_rms": float(np.sqrt(np.mean(route_c ** 2))),
                           "other_channels_rms": float(np.sqrt(np.mean(other_c ** 2))),
                           "route_explains": dict(zip(("point", "ci"), scorer.r2(scorer.mse("route"))))},
        "correlation_centered": float(np.corrcoef(route_c, full_c)[0, 1]),
        "gate_open_fraction": est(np.array(gate) > 0),
    }


# ------------------------------------------------------------------------------------------------ report
def report(result):
    fmt, fci = (lambda x, n=4: "—" if x is None else f"{x:.{n}g}"), (lambda c: f"[{c[0]:.4g}, {c[1]:.4g}]")
    r, s, a = result["route_24_48"], result["sister_32_16"], result["full_head_audit"]
    pct = round(r["interval"] * 100)
    lines = ["# Channel-229 fixed-anchor width route on the saved 24/48 px replay", "",
             f"{r['images']} images, {r['arms']} arms, records only (CPU). Width route = {r['coefficient_dw']:.6f} × "
             "ReLU6(gate) at the level-0 type-5 anchor, as a response to the measured control arm. "
             f"{pct}% paired image bootstraps. Open means pre-ReLU6 gate > 0.", "",
             f"Measured gate open in {fmt(r['gate_open_measured']['mean'])} {fci(r['gate_open_measured']['ci'])} of "
             f"arms (control {fmt(r['gate_open_control']['mean'])}); saturated arms {r['gate_saturated_measured']}. "
             f"Full stem vs measured gate max abs {fmt(r['full_vs_measured_gate_max_abs'])}.", "",
             "## Width response", "",
             "| condition | mean response | bias vs measured | MAE | phase-centered MSE | fraction of full gain |",
             "|---|---|---|---|---|---|",
             f"| measured | {fmt(r['response_measured']['mean'])} {fci(r['response_measured']['ci'])} | | | | |"]
    for n in CONDITIONS:
        c = r["centered_mse"][n]
        lines.append(f"| {n} | {fmt(r['response'][n]['mean'])} | {fmt(r['response_bias'][n]['mean'])} "
                     f"{fci(r['response_bias'][n]['ci'])} | {fmt(r['mae'][n]['mean'])} {fci(r['mae'][n]['ci'])} | "
                     f"{fmt(c['mse'])} | {fmt(c['fraction'])} {fci(c['fraction_ci']) if c['fraction_ci'] else ''} |")
    lines += ["", "Paired MAE differences (compact minus reference): " + "; ".join(
        f"{n} {fmt(v['mean'])} {fci(v['ci'])}" for n, v in r["mae_compact_minus"].items()) + ". "
        f"Compact MAE recovers {fmt(r['mae_fraction_of_full_gain']['mean'])} "
        f"{fci(r['mae_fraction_of_full_gain']['ci'])} of the additive-to-full MAE gain. Phase-centered MSE, compact "
        f"minus native: {fmt(r['centered_mse_compact_minus_native']['mean'])} "
        f"{fci(r['centered_mse_compact_minus_native']['ci'])}.", "",
        "## Gate open/closed agreement with the measured joint gate", "",
        "| condition | agreement | open/open | open/closed | closed/open | closed/closed | crossings detected | "
        "false crossings |", "|---|---|---|---|---|---|---|---|"]
    for n, st in r["gate_state"].items():
        m = st["confusion_pred_by_measured"]
        lines.append(f"| {n} | {fmt(st['agreement']['mean'])} {fci(st['agreement']['ci'])} | {m['open_open']} | "
                     f"{m['open_closed']} | {m['closed_open']} | {m['closed_closed']} | "
                     f"{st['crossing_detected']} / {st['crossing_arms_measured']} | {st['crossing_false_alarms']} |")
    lines += ["", "Rows are predicted state by measured state. A crossing is an arm whose measured state differs from "
              "its control.", "", "Compact width error by gate state: " + "; ".join(
                  f"{k} {v['arms']} arms, {fmt(v['squared_error_share'])} of squared error"
                  for k, v in r["compact_error_by_state"].items()) + ".", "",
              "## Phase profile (pooled over phase A and cells)", "",
              "| contrast | rel8 | open measured | open compact | response measured | response compact | centered sq "
              "additive | compact | native |", "|---|---|---|---|---|---|---|---|---|"]
    for b in r["phase_profile"]:
        lines.append(f"| {b['contrast']} | {b['rel8']} | {fmt(b['open_measured'], 3)} | {fmt(b['open_compact'], 3)} | "
                     f"{fmt(b['response_measured'], 3)} | {fmt(b['response_compact'], 3)} | "
                     f"{fmt(b['centered_sq_additive'], 3)} | {fmt(b['centered_sq_compact'], 3)} | "
                     f"{fmt(b['centered_sq_native'], 3)} |")
    lines += ["", "## Full-head encoded width audit", "",
              f"{a['records_naming_24_48_pair']} saved records name the 24/48 px pair; box-offset fields found in: "
              f"{a['with_box_offset_fields'] or 'none'}. The same search finds {a['positive_control']['detects_fields']} "
              f"in the 32/16 px record `{a['positive_control']['record']}`. Full-head width for these 24/48 px arms "
              "is not saved.", "",
              "## Sister arms: 32/16 px, same images, cells, contrasts and phase grid (not the 24/48 px arms)", "",
              f"{s['arms']} arms. Saved route reproduces w × ReLU6(gate) within {fmt(s['route_check_max_abs'])}; joint "
              f"gates match the saved 32/16 px targets within {fmt(s['gate_vs_prior_targets_max_abs'])}.", "",
              f"- Full-head type-5 dw response {fmt(s['full_head_response']['mean'])} "
              f"{fci(s['full_head_response']['ci'])}; channel-229 route {fmt(s['route_response']['mean'])} "
              f"{fci(s['route_response']['ci'])}; other 671 channels {fmt(s['other_channels_response']['mean'])} "
              f"{fci(s['other_channels_response']['ci'])}.",
              f"- Raw variance of the full-head response accounted for by the route: "
              f"{fmt(s['route_share_of_raw_variance'])}.",
              f"- Phase-centered RMS: full head {fmt(s['phase_centered']['full_head_rms'])}, route "
              f"{fmt(s['phase_centered']['route_rms'])}, other channels {fmt(s['phase_centered']['other_channels_rms'])};"
              f" route R² for the full-head phase profile {fmt(s['phase_centered']['route_explains']['point'])} "
              f"{fci(s['phase_centered']['route_explains']['ci'])}, correlation "
              f"{fmt(s['correlation_centered'])}.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--interval", type=float, default=0.95)
    args = parser.parse_args()
    out = store.RUNS / f"phase_width_route__{args.tag}"
    if out.exists():
        parser.error(f"{store.rel(out)} exists; choose a fresh tag")
    torch.set_num_threads(2)
    proto = early.load()
    reps, seed = proto["score"]["bootstrap_reps"], proto["score"]["bootstrap_seed"]
    w = coefficient()
    man, rows = load_rows()
    result = {
        "source": store.rel(COMBINED), "source_digest": store.digest_of_shards(COMBINED),
        "script_sha256": store.sha256(Path(__file__)), "checkpoint_sha256": store.sha256(CHECKPOINT),
        "device": "cpu (records only; no forward)", "bootstrap": {"reps": reps, "seed": seed},
        "route_24_48": route_analysis(rows, w, reps, seed, args.interval),
        "full_head_audit": audit_full_head(man["image_ids"]),
        "sister_32_16": sister_route(w, man["image_ids"], reps, seed, args.interval),
    }
    out.mkdir(parents=True)
    (out / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "report.md").write_text(report(result))
    print(report(result))
    print(f"Saved {store.rel(out / 'score.json')} and report.md")


if __name__ == "__main__":
    main()
