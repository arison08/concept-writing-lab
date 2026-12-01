"""Commands: validate, toy, verify, smoke, measure, score. See research/se_gain_protocols/surround_se_gains.md."""
import argparse
import gzip
import json
import time
from pathlib import Path

import torch

from se_gain_runner import analysis, detector, report, store, toy
from se_gain_runner.gains import se_modules

SEALED = ("[4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split "
          "(far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read")


def validate(proto):
    errs = []
    for sec in ("protocol", "stimulus", "se", "units", "split", "measure", "readouts", "reading", "decision", "smoke",
                "score"):
        if sec not in proto:
            errs.append(f"missing [{sec}]")
    if errs:
        return errs
    paths = proto["se"]["paths"]
    for name, blocks in proto["se"]["sets"].items():
        if not blocks or any(b not in paths for b in blocks):
            errs.append(f"se.sets.{name}: blocks must be a non-empty subset of se.paths")
    if proto["se"].get("clamp_reference") != "control":
        errs.append("se.clamp_reference: only 'control' is implemented")
    if list(proto["split"]) != ["discovery"] or proto["split"]["discovery"].get("group") != "discovery_images":
        errs.append("only split.discovery (group discovery_images) is registered for this runner")
    try:
        store.surround_config(proto)
    except SystemExit as e:
        errs.append(str(e))
    if proto["readouts"]["primary"] != "x53":
        errs.append("readouts.primary must be x53")
    if proto["smoke"]["images"] > 2:
        errs.append("smoke.images must be at most 2")
    for c in proto["units"]["cells"] + proto["units"]["smoke_cells"]:
        if not (5 <= c[0] <= 14 and 5 <= c[1] <= 14):
            errs.append(f"cell {c}: the radius-64 surround must fit inside the image (rows/cols 5..14)")
    return errs


def family(proto, smoke):
    from visual_runner.families import Surround
    cfg, seed, _ = store.surround_config(proto)
    if smoke:
        cfg = dict(cfg, **proto["smoke"]["surround"])
    return Surround(cfg, seed)


def split_ids(proto, split, smoke):
    from visual_runner import store as vstore
    ids, prov = vstore.split_ids(proto, split)
    prov["sealed"] = SEALED
    return (ids[:proto["smoke"]["images"]] if smoke else ids), prov


def manifest(proto, split, smoke):
    ids, prov = split_ids(proto, split, smoke)
    fam = family(proto, smoke)
    _, settings = detector.condition_ids(fam)
    return {"protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
            "protocol_version": proto["protocol"]["version"],
            "stimulus_source": proto["stimulus"]["source_protocol"], "stimulus_sha256": proto["stimulus"]["source_sha256"],
            "surround_cfg": fam.cfg, "code_sha256": store.code_hashes(), "split": split, "split_provenance": prov,
            "image_ids": ids, "smoke": smoke, "sealed": SEALED,
            "cells": proto["units"]["smoke_cells" if smoke else "cells"],
            "settings": [[s["surround_angle"], s["surround_contrast"]] for s in settings],
            "se_paths": proto["se"]["paths"], "se_sets": proto["se"]["sets"], "clamp_reference": "control",
            "decision": proto["decision"], "batch": proto["measure"]["batch"], "threads": proto["measure"]["threads"]}


def load_detector(proto):
    from visual_runner.measure import Detector
    det = Detector(proto["measure"]["threads"])
    mods = se_modules(det.circ.block[:-1])
    if [n for n, _ in mods] != proto["se"]["paths"]:
        raise SystemExit(f"upstream SE modules {[n for n, _ in mods]} differ from se.paths {proto['se']['paths']}")
    return det, mods


def run_measure(proto, split, tag, images=0, hours=0.0, smoke=False, det=None, mods=None):
    if not smoke and store.decision_pending(proto):
        raise SystemExit("full measurement is pending: set [decision] primary_contrast and pilot_evidence after the "
                         "pilot's surround result, bump protocol.version, and use a fresh tag")
    man = manifest(proto, split, smoke)
    st = store.RunStore(proto, "smoke" if smoke else split, tag)
    st.open(man, fresh_only=smoke)
    if det is None:
        det, mods = load_detector(proto)
    fam = family(proto, smoke)
    sets = store.sets(proto)
    order = man["image_ids"][:images] if images else man["image_ids"]
    deadline = time.monotonic() + hours * 3600 if hours else None
    tol = proto["measure"]["tolerance"]
    for k, iid in enumerate(order, 1):
        if st.done(iid):
            continue
        if deadline and time.monotonic() >= deadline:
            print("time budget reached; rerun the same command to resume", flush=True)
            break
        t0 = time.monotonic()
        rows, units, gains, checks = detector.measure_image(det, mods, fam, iid, man["cells"], sets,
                                                            proto["measure"]["batch"], tol)
        st.write(iid, {"image_id": iid, "rows": rows, "units": units, "checks": checks}, gains)
        bad = [c["cell"] for c in checks if not c["pass"]]
        print(f"[{k}/{len(order)}] image {iid}: {len(rows)} arms, {len(units)} units in {time.monotonic() - t0:.1f}s"
              + (f"; CHECKS FAILED at {bad}" if bad else "; checks pass"), flush=True)
    return st.dir, det, mods


def replay_vs_pilot(proto, payloads):
    """Natural arms versus the pilot's saved surround rows for the same images and cells (read-only)."""
    run = store.REPO / proto["stimulus"]["pilot_discovery_run"]
    keys = json.loads((run / "manifest.json").read_text())["readout_keys"]
    tol = proto["stimulus"]["replay_tolerance"]
    worst, wpix, n, nk = 0.0, 0.0, 0, 0
    for p in payloads:
        shard = run / "shards" / f"image_{p['image_id']}.jsonl.gz"
        saved = {}
        with gzip.open(shard, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if r["family"] == "surround" and r["route"] == "full":
                    saved[(tuple(r["cell"]), r["condition"])] = (dict(zip(keys, r["r"])), r.get("pixel"))
        for row in p["rows"]:
            if row["set"] is not None:
                continue
            ref = saved.get((tuple(row["cell"]), row["image"]))
            if ref is None:
                raise SystemExit(f"pilot row missing for image {p['image_id']} {row['cell']} {row['image']}")
            common = [k for k in row["readouts"] if k in ref[0]]
            nk = len(common)
            worst = max(worst, max(abs(row["readouts"][k] - ref[0][k]) for k in common))
            if ref[1] and row.get("pixel"):
                for k, v in ref[1].items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(row["pixel"].get(k), (int, float)):
                        wpix = max(wpix, abs(row["pixel"][k] - v))
            n += 1
    return {"run": store.rel(run), "rows": n, "keys": nk, "max_abs": worst, "pixel_max_abs": wpix,
            "tolerance": tol, "pass": n > 0 and worst <= tol and wpix <= tol}


def score_run(proto, run_dir, smoke, toy_res=None, verify_res=None, replay_res=None):
    man, payloads = store.read_run(run_dir)
    if not smoke:
        if store.decision_pending(proto):
            raise SystemExit("full scoring is pending until [decision] is filled in after the pilot's surround result")
        if len(payloads) != len(man["image_ids"]):
            raise SystemExit(f"{len(payloads)}/{len(man['image_ids'])} images measured; finish the measurement first")
    units = [u for p in payloads for u in p["units"]]
    checks = [c for p in payloads for c in p["checks"]]
    reps = 0 if smoke else proto["score"]["bootstrap_reps"]
    seed = proto["score"]["bootstrap_seed"]
    readouts = [proto["readouts"]["primary"]] + proto["readouts"]["secondary"]
    names = [s for s, _ in store.sets(proto)]
    bars = proto["reading"]
    if not smoke:
        pc = proto["decision"]["primary_contrast"]
        units = [u for u in units if u["surround_angle"] == pc["surround_angle"]
                 and u["surround_contrast"] == pc["surround_contrast"]]
    table = analysis.score(units, readouts, names, bars, reps, seed)
    out = Path(run_dir)
    (out / "score.json").write_text(json.dumps({"table": table, "toy": toy_res, "verify": verify_res,
                                                "replay": replay_res, "checks": checks}, indent=1) + "\n")
    title = "SE-gain mediation of the centre-by-surround interaction" + (" — smoke" if smoke else "")
    path = report.write(out / "report.md", title=title, man=man, toy=toy_res, verify=verify_res, replay=replay_res,
                        checks=checks, table=table, units=units, sets=store.sets(proto), bars=bars, smoke=smoke,
                        pending=store.decision_pending(proto))
    return path, table, checks


def main(argv=None):
    ap = argparse.ArgumentParser(prog="se_gain_test.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "toy", "verify", "smoke", "measure", "score"):
        p = sub.add_parser(name)
        p.add_argument("protocol")
        if name in ("smoke", "measure"):
            p.add_argument("--tag", required=True)
        if name == "measure":
            p.add_argument("--split", default="discovery")
            p.add_argument("--images", type=int, default=0)
            p.add_argument("--hours", type=float, default=0.0)
        if name == "score":
            p.add_argument("--run", required=True)
    a = ap.parse_args(argv)
    proto = store.load_protocol(a.protocol)
    errs = validate(proto)
    if errs:
        raise SystemExit("protocol invalid:\n  " + "\n  ".join(errs))
    if a.cmd == "validate":
        print("protocol valid" + ("; full run pending the pilot's surround result" if store.decision_pending(proto) else ""))
        return
    torch.set_grad_enabled(False)
    if a.cmd == "toy":
        res = toy.run(proto["reading"])
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["pass"] else 1)
    if a.cmd == "verify":
        det, _ = load_detector(proto)
        ids, _ = split_ids(proto, "discovery", True)
        res = detector.verify_se(det, proto["se"]["paths"], det.hinge.fb.image_tensor(det.model, det.coco, ids[0]))
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["pass"] else 1)
    if a.cmd == "smoke":
        toy_res = toy.run(proto["reading"])
        print(f"toy: {'pass' if toy_res['pass'] else 'FAIL'}", flush=True)
        det, mods = load_detector(proto)
        ids, _ = split_ids(proto, "discovery", True)
        ver = detector.verify_se(det, proto["se"]["paths"], det.hinge.fb.image_tensor(det.model, det.coco, ids[0]))
        print(f"SE verification: {'pass' if ver['pass'] else 'FAIL'}", flush=True)
        run_dir, det, mods = run_measure(proto, "discovery", a.tag, smoke=True, det=det, mods=mods)
        _, payloads = store.read_run(run_dir)
        rep = replay_vs_pilot(proto, payloads)
        print(f"stimulus replay vs pilot: {'pass' if rep['pass'] else 'FAIL'} (max abs {rep['max_abs']:.2e})", flush=True)
        path, table, checks = score_run(proto, run_dir, True, toy_res, ver, rep)
        ok = toy_res["pass"] and ver["pass"] and rep["pass"] and all(c["pass"] for c in checks)
        print(f"smoke {'PASS' if ok else 'FAIL'}: {store.rel(path)}")
        raise SystemExit(0 if ok else 1)
    if a.cmd == "measure":
        run_dir, _, _ = run_measure(proto, a.split, a.tag, a.images, a.hours)
        print(f"measurement in {store.rel(run_dir)}")
        return
    if a.cmd == "score":
        path, _, _ = score_run(proto, a.run, False)
        print(f"report: {store.rel(path)}")
