"""Commands: validate, smoke, trace, nominate, freeze, evaluate, score.
See research/spatial_trace_protocols/input53_surround_trace.md."""
import argparse
import json
import time
from pathlib import Path

import torch

from spatial_trace_runner import analysis, geometry, report, store


def rid(proto):
    return proto["protocol"]["id"]


def validate(proto):
    errs = []
    for sec in ("protocol", "source", "stimulus", "clamp", "units", "trace", "nomination", "split", "measure",
                "readouts", "reading", "smoke", "score"):
        if sec not in proto:
            errs.append(f"missing [{sec}]")
    if errs:
        return errs
    try:
        store.check_pins(proto)
        se = store.se_protocol(proto)
        if proto["clamp"]["blocks"] != se["se"]["paths"]:
            errs.append("clamp.blocks must equal the SE protocol's five paths")
        if proto["units"]["cells"] != se["units"]["cells"]:
            errs.append("units.cells must equal the SE run's cells")
        se_code_unchanged(proto)
    except SystemExit as e:
        errs.append(str(e))
    if set(proto["split"]) != {"discovery", "evaluation"}:
        errs.append("splits must be exactly discovery and evaluation")
    elif proto["split"]["discovery"]["group"] == proto["split"]["evaluation"]["group"]:
        errs.append("discovery and evaluation must be different groups")
    if proto["readouts"]["primary"] != "x53":
        errs.append("readouts.primary must be x53")
    if len(proto["smoke"]["images"]) > 2:
        errs.append("smoke.images: at most two")
    if proto["trace"]["taps"] != geometry.block_taps():
        errs.append(f"trace.taps must be the block boundaries {geometry.block_taps()}")
    return errs


def se_code_unchanged(proto):
    """The frozen SE runner's files must still hash to the values its discovery manifest recorded."""
    man = json.loads((store.REPO / proto["source"]["se_run"] / "manifest.json").read_text())
    bad = [p for p, h in man["code_sha256"].items() if store.sha256(store.REPO / p) != h]
    if bad:
        raise SystemExit(f"SE runner files changed since surround_se_gains__discovery__v1: {bad}")
    return {"files": len(man["code_sha256"]), "unchanged": True}


def load(proto):
    from se_gain_runner.cli import load_detector
    se = store.se_protocol(proto)
    se["measure"]["threads"] = proto["measure"]["threads"]
    det, mods = load_detector(se)
    return det, mods, se


def make_ctx(proto, det, mods, taps):
    from spatial_trace_runner.measure import Ctx
    return Ctx(det, mods, store.family(proto), proto["stimulus"]["primary"], taps, proto["measure"]["tolerance"])


def taps_for(proto, det, fine_blocks):
    taps = list(proto["trace"]["taps"])
    for b in fine_blocks or []:
        for t in geometry.fine_taps(det.model.backbone.features[0], b):
            if t not in taps:
                taps.append(t)
    return taps


def manifest(proto, split, ids, prov, taps, stage, extra=None):
    return {"protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
            "protocol_version": proto["protocol"]["version"], "stage": stage, "split": split,
            "split_provenance": prov, "image_ids": ids, "cells": proto["units"]["cells"] if split != "smoke"
            else proto["smoke"]["cells"], "primary": proto["stimulus"]["primary"], "clamp": proto["clamp"],
            "taps": taps, "pins": store.check_pins(proto), "code_sha256": store.code_hashes(), "sealed": store.SEALED,
            **(extra or {})}


def run_measure(proto, ctx, st, man, candidate=None, smoke_checks=False, hours=0.0, images=0):
    from spatial_trace_runner.measure import measure_image
    deadline = time.monotonic() + hours * 3600 if hours else None
    order = man["image_ids"][:images] if images else man["image_ids"]
    for k, iid in enumerate(order, 1):
        if st.done(iid):
            continue
        if deadline and time.monotonic() >= deadline:
            print("time budget reached; rerun the same command to resume", flush=True)
            return False
        t0 = time.monotonic()
        units, arrays = measure_image(ctx, iid, man["cells"], candidate, smoke_checks, proto["protocol"]["seed"])
        st.write(iid, {"image_id": iid, "units": units}, arrays)
        bad = [u["cell"] for u in units if not u["checks"]["pass"]]
        print(f"[{k}/{len(order)}] image {iid}: {len(units)} units in {time.monotonic() - t0:.1f}s"
              + (f"; CHECKS FAILED at {bad}" if bad else "; checks pass"), flush=True)
    return all(st.done(i) for i in order)


def keys_of(proto):
    return [proto["readouts"]["primary"]] + proto["readouts"]["secondary"]


def replay_keys(proto):
    return ["x53", "x53_center", "x72", "g229_pre", "g229_post", "route229_dw", "L0t5:dw", "L0t5:person_margin"]


# ------------------------------------------------------------------------------------------------ commands
def cmd_trace(proto, split, tag, fine_blocks, hours, images):
    if split != "discovery":
        raise SystemExit("trace runs on discovery only; the evaluation split is measured by `evaluate` after freeze")
    det, mods, _ = load(proto)
    taps = taps_for(proto, det, fine_blocks)
    ids, prov = store.split_ids(proto, split)
    man = manifest(proto, split, ids, prov, taps, "trace", {"fine_blocks": fine_blocks or []})
    st = store.RunStore(store.RUNS / f"{rid(proto)}__trace_{split}__{tag}")
    st.open(man)
    ctx = make_ctx(proto, det, mods, taps)
    done = run_measure(proto, ctx, st, man, hours=hours, images=images)
    st.close()
    print(f"trace in {store.rel(st.dir)}" + ("" if done else " (incomplete)"))


def nomination_from(proto, run_dir, complete=True):
    man, payloads, arrays = store.read_run(run_dir, arrays=True)
    if complete and len(payloads) != len(man["image_ids"]):
        raise SystemExit(f"{len(payloads)}/{len(man['image_ids'])} images traced; finish the trace first")
    units = [u for p in payloads for u in p["units"]]
    failed = [(u["image_id"], u["cell"]) for u in units if not u["checks"]["pass"]]
    rows = analysis.trace_table(units, man["taps"])
    nom = analysis.nominate(rows, proto["nomination"])
    nom["channel_ranking"] = analysis.channel_ranking(units, arrays, nom["tap"])
    return man, units, arrays, rows, nom, failed


def cmd_nominate(proto, trace_dir, tag):
    out = store.RUNS / f"{rid(proto)}__nomination__{tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    man, units, arrays, rows, nom, failed = nomination_from(proto, trace_dir)
    if failed:
        raise SystemExit(f"trace checks failed at {failed[:5]}; do not nominate")
    rep = store.replay_vs_se(proto, units, arrays, replay_keys(proto))
    pil = store.replay_vs_pilot(proto, "discovery", units, replay_keys(proto))
    if not (rep["pass"] and pil["pass"]):
        raise SystemExit(f"replay failed: SE {rep['pass']}, pilot {pil['pass']}")
    rec = {"protocol_sha256": store.sha256(proto["_path"]), "trace_run": store.rel(trace_dir),
           "trace_manifest_sha256": store.sha256(Path(trace_dir) / "manifest.json"),
           "trace_shards_sha256": store.shard_hashes(trace_dir), "rule": proto["nomination"], "nomination": nom,
           "trace_table": rows, "replay_se": rep, "replay_pilot": pil, "units": len(units),
           "images": len({u["image_id"] for u in units})}
    store.write_json(out, rec)
    md = report.trace_report(proto, man, units, rows, nom, rep, pil, title="Discovery trace and nomination")
    out.with_suffix(".md").write_text(md)
    print(json.dumps({k: nom[k] for k in ("tap", "window", "channels", "rho_jump")}, indent=1))
    print(f"nomination: {store.rel(out)}")


def cmd_freeze(proto, nomination, tag, tap=None, rings=None, channels=None, reason=None):
    out = store.RUNS / f"{rid(proto)}__frozen__{tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    nom = json.loads(Path(nomination).read_text())
    trace_dir = store.REPO / nom["trace_run"]
    if store.shard_hashes(trace_dir) != nom["trace_shards_sha256"]:
        raise SystemExit("trace shards changed since nomination")
    cand = {"tap": nom["nomination"]["tap"], "channels": nom["nomination"]["channels"],
            "window": nom["nomination"]["window"]}
    override = None
    if tap or rings is not None or channels:
        if not reason:
            raise SystemExit("an override of the registered nomination needs --reason")
        override = {"from": dict(cand), "reason": reason}
        if tap:
            cand["tap"] = tap
        if rings is not None:
            cand["window"] = {"kind": "core", "rings": int(rings)}
        if channels:
            cand["channels"] = "all" if channels == "all" else [int(c) for c in channels.split(",")]
        override["to"] = dict(cand)
    det, mods, _ = load(proto)
    taps = taps_for(proto, det, [])
    if cand["tap"] not in taps:
        geometry.tap_module(det.model.backbone.features[0], cand["tap"])     # must exist
    ids, prov = store.split_ids(proto, "evaluation")
    disc, _ = store.split_ids(proto, "discovery")
    if set(ids) & set(disc):
        raise SystemExit("evaluation overlaps discovery")
    rec = {"protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
           "nomination": store.rel(nomination), "nomination_sha256": store.sha256(nomination),
           "candidate": cand, "override": override, "reading": proto["reading"], "readouts": proto["readouts"],
           "scoring": {"primary": "x53 interaction under the all-five clamp; removed = -d_rem / I, recreated = "
                                  "G_rec / I; image-weighted, 95% image bootstrap",
                       "bootstrap_reps": proto["score"]["bootstrap_reps"], "seed": proto["score"]["bootstrap_seed"]},
           "split": "evaluation", "image_ids": ids, "split_provenance": prov,
           "exposure": proto["split"]["evaluation"]["exposure"], "discovery_ids": disc,
           "pins": store.check_pins(proto), "code_sha256": store.code_hashes(), "sealed": store.SEALED,
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    store.write_json(out, rec)
    print(json.dumps(cand, indent=1))
    print(f"frozen: {store.rel(out)}")


def cmd_evaluate(proto, frozen, tag, hours):
    fr = json.loads(Path(frozen).read_text())
    if fr["protocol_sha256"] != store.sha256(proto["_path"]):
        raise SystemExit("protocol changed since freeze")
    changed = [p for p, h in fr["code_sha256"].items() if store.sha256(store.REPO / p) != h]
    if changed:
        raise SystemExit(f"code changed since freeze: {changed}")
    det, mods, _ = load(proto)
    taps = taps_for(proto, det, [])
    ids, prov = store.split_ids(proto, "evaluation")
    if ids != fr["image_ids"]:
        raise SystemExit("evaluation ids differ from the frozen manifest")
    man = manifest(proto, "evaluation", ids, prov, taps, "patch",
                   {"frozen": store.rel(frozen), "frozen_sha256": store.sha256(frozen), "candidate": fr["candidate"]})
    st = store.RunStore(store.RUNS / f"{rid(proto)}__patch_evaluation__{tag}")
    st.open(man)
    ctx = make_ctx(proto, det, mods, taps)
    done = run_measure(proto, ctx, st, man, candidate=fr["candidate"], hours=hours)
    st.close()
    if done:
        cmd_score(proto, st.dir)
    else:
        print(f"measurement in {store.rel(st.dir)} (incomplete; rerun the same command to resume)")


def cmd_score(proto, run_dir):
    man, payloads, _ = store.read_run(run_dir)
    if len(payloads) != len(man["image_ids"]):
        raise SystemExit(f"{len(payloads)}/{len(man['image_ids'])} images measured; finish the measurement first")
    fr = json.loads((store.REPO / man["frozen"]).read_text())
    if store.sha256(store.REPO / man["frozen"]) != man["frozen_sha256"]:
        raise SystemExit("frozen manifest changed since the evaluation started")
    units = [u for p in payloads for u in p["units"]]
    pil = store.replay_vs_pilot(proto, "evaluation", units, replay_keys(proto))
    table = analysis.score(units, keys_of(proto), fr["scoring"]["bootstrap_reps"], fr["scoring"]["seed"],
                           fr["reading"])
    reading = analysis.read_primary(table["x53"], fr["reading"])
    rows = analysis.trace_table(units, man["taps"])
    out = Path(run_dir)
    store.write_json(out / "score.json", {"table": table, "reading": reading, "replay_pilot": pil,
                                          "trace_table": rows, "checks": [u["checks"] for u in units]})
    (out / "report.md").write_text(report.eval_report(proto, man, fr, units, table, reading, pil, rows))
    print(f"reading: {reading['label']}\nreport: {store.rel(out / 'report.md')}")


def cmd_smoke(proto, tag):
    from se_gain_runner.detector import verify_se
    root = store.RUNS / f"{rid(proto)}__smoke__{tag}"
    if root.exists():
        raise SystemExit(f"{store.rel(root)} exists; use a fresh --tag")
    stages = []
    t0 = time.monotonic()
    stages.append({"stage": "protocol, pins, SE code", "pass": True,
                   "detail": f"{len(proto['source']['pins'])} pinned files match; SE runner code matches its "
                             f"discovery manifest ({se_code_unchanged(proto)['files']} files)"})
    det, mods, se = load(proto)
    ids = proto["smoke"]["images"]
    disc, prov = store.split_ids(proto, "discovery")
    if any(i not in disc for i in ids):
        raise SystemExit("smoke images must be discovery images")
    ver = verify_se(det, se["se"]["paths"], det.hinge.fb.image_tensor(det.model, det.coco, ids[0]))
    stages.append({"stage": "SE module verification (frozen se_gain_runner.detector.verify_se)", "pass": ver["pass"],
                   "detail": f"paths {[s['path'] for s in ver['upstream_se']]}; downstream gain->1 moves x by "
                             f"{ver['downstream_gain_to_one']['x_max_abs']:.1e}; hooks left {ver['hooks_left']}"})
    # stage A: trace at block boundaries
    taps = taps_for(proto, det, [])
    prov = dict(prov, role="engineering smoke (discovery images)")
    manA = manifest(proto, "smoke", ids, prov, taps, "trace")
    stA = store.RunStore(root / "trace")
    stA.open(manA, fresh_only=True)
    ctx = make_ctx(proto, det, mods, taps)
    run_measure(proto, ctx, stA, manA)
    stA.close()
    _, payA, arrA = store.read_run(stA.dir, arrays=True)
    unitsA = [u for p in payA for u in p["units"]]
    rep = store.replay_vs_se(proto, unitsA, arrA, replay_keys(proto))
    pil = store.replay_vs_pilot(proto, "discovery", unitsA, replay_keys(proto))
    # provisional nomination from the smoke trace (same rule; descriptive)
    rows = analysis.trace_table(unitsA, taps)
    nom = analysis.nominate(rows, proto["nomination"])
    nom["channel_ranking"] = analysis.channel_ranking(unitsA, arrA, nom["tap"])
    store.write_json(root / "nomination_provisional.json", {"note": "provisional smoke candidate from two images; "
                     "not a nomination", "nomination": nom, "trace_table": rows})
    cand = {"tap": nom["tap"], "channels": nom["channels"], "window": nom["window"]}
    # stage B: patches on the provisional candidate, fine taps around its block, geometry and identity checks
    b = int(cand["tap"][1:].split(".")[0])
    fine = [b] if hasattr(det.model.backbone.features[0][b], "block") else []
    tapsB = taps_for(proto, det, fine)
    manB = manifest(proto, "smoke", ids, prov, tapsB, "patch", {"candidate": cand, "fine_blocks": fine,
                                                               "provisional": True})
    stB = store.RunStore(root / "patch")
    stB.open(manB, fresh_only=True)
    ctxB = make_ctx(proto, det, mods, tapsB)
    run_measure(proto, ctxB, stB, manB, candidate=cand, smoke_checks=True)
    stB.close()
    _, payB, arrB = store.read_run(stB.dir, arrays=True)
    unitsB = [u for p in payB for u in p["units"]]
    # determinism: stage B recomputed the same clamped forwards; block-tap traces and readouts must match stage A
    det_dev = 0.0
    for ua, ub in zip(unitsA, unitsB):
        for a in ("ctrl", "C", "S", "CS"):
            det_dev = max(det_dev, max(abs(ua["clamped"][a][k] - ub["clamped"][a][k]) for k in ua["clamped"][a]))
        for t in taps:
            for f in ("rms_I_core", "rms_I_rf"):
                det_dev = max(det_dev, abs(ua["trace"][t][f] - ub["trace"][t][f]))
    table = analysis.score(unitsB, keys_of(proto), 0, proto["score"]["bootstrap_seed"], proto["reading"])
    smoke = {"stages": stages, "verify_se": ver, "replay_se": rep, "replay_pilot": pil,
             "determinism_max_abs": det_dev, "candidate": cand, "fine_blocks": fine, "table": table,
             "checks_trace": [u["checks"] for u in unitsA], "checks_patch": [u["checks"] for u in unitsB],
             "seconds": time.monotonic() - t0}
    md, ok = report.smoke_report(proto, manB, smoke, unitsA, unitsB, rows, nom)
    smoke["pass"] = ok
    store.write_json(root / "smoke.json", smoke)
    (root / "report.md").write_text(md)
    print(f"smoke {'PASS' if ok else 'FAIL'}: {store.rel(root / 'report.md')}")
    raise SystemExit(0 if ok else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spatial_trace_test.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "smoke", "trace", "nominate", "freeze", "evaluate", "score"):
        p = sub.add_parser(name)
        p.add_argument("protocol")
        if name in ("smoke", "trace", "nominate", "freeze", "evaluate"):
            p.add_argument("--tag", required=True)
        if name == "trace":
            p.add_argument("--split", default="discovery")
            p.add_argument("--fine-block", type=int, action="append", default=[])
            p.add_argument("--images", type=int, default=0)
        if name in ("trace", "evaluate"):
            p.add_argument("--hours", type=float, default=0.0)
        if name == "nominate":
            p.add_argument("--trace", required=True)
        if name == "freeze":
            p.add_argument("--nomination", required=True)
            p.add_argument("--tap")
            p.add_argument("--rings", type=int)
            p.add_argument("--channels")
            p.add_argument("--reason")
        if name == "evaluate":
            p.add_argument("--frozen", required=True)
        if name == "score":
            p.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    proto = store.load_protocol(a.protocol)
    errs = validate(proto)
    if errs:
        raise SystemExit("protocol invalid:\n  " + "\n  ".join(errs))
    torch.set_grad_enabled(False)
    if a.cmd == "validate":
        print("protocol valid; pins match; SE runner code unchanged")
    elif a.cmd == "smoke":
        cmd_smoke(proto, a.tag)
    elif a.cmd == "trace":
        cmd_trace(proto, a.split, a.tag, a.fine_block, a.hours, a.images)
    elif a.cmd == "nominate":
        cmd_nominate(proto, a.trace, a.tag)
    elif a.cmd == "freeze":
        cmd_freeze(proto, a.nomination, a.tag, a.tap, a.rings, a.channels, a.reason)
    elif a.cmd == "evaluate":
        cmd_evaluate(proto, a.frozen, a.tag, a.hours)
    elif a.cmd == "score":
        cmd_score(proto, a.run)
