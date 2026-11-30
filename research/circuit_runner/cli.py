"""Detector circuit test runner: validate -> smoke -> freeze -> run.

  validate PROTOCOL                         check the protocol file against the format (no model, no data)
  smoke PROTOCOL --split S --tag T          toy self-test + a limited replay compared with saved records
  freeze PROTOCOL --split S --tag T --smoke-dir DIR
                                            write a manifest (hashes, provenance, seeds); reads no image
  run --manifest FILE --tag T               verify the manifest, replay every unit, decide, report
  chain PROTOCOL --split S --tag T          validate, smoke, freeze and run in one go (toy and discovery only;
                                            reserved splits need an explicit freeze and run)
Outputs: research/audit/circuit_runs/<protocol>__<split>__<step>__<tag>/ (result.json, records.jsonl.gz, report.md)
and research/audit/circuit_runs/<protocol>__<split>__manifest__<tag>.json. Existing tags are never overwritten.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from circuit_runner import analysis, engines, protocol as proto_mod, report, sources  # noqa: E402
from circuit_runner.sources import AUDIT, REPO, rel, sha256  # noqa: E402

RUNS = AUDIT / "circuit_runs"
TOL = 1e-4
SEALED = "[4000:5000] sealed: no source computes the val2017 shuffle, so its IDs are never formed or read."
CODE_FILES = sorted((RESEARCH / "circuit_runner").glob("*.py")) + [
    RESEARCH / "circuit_test.py", RESEARCH / "channel229_hinge_fresh.py", RESEARCH / "shortlist_fresh_test.py",
    RESEARCH / "far_background_cues.py", RESEARCH / "boundary_preference.py", RESEARCH / "toy_regression_head.py"]


def code_hashes():
    return {rel(p): sha256(p) for p in CODE_FILES}


def run_dir(protocol, split, step, tag):
    d = RUNS / f"{protocol['protocol']['id']}__{split}__{step}__{tag}"
    if d.exists():
        raise SystemExit(f"{rel(d)} exists. Existing tags are read-only; choose a fresh --tag.")
    return d


def load_valid(path):
    p = proto_mod.load(path)
    errs = proto_mod.validate(p)
    if errs:
        raise SystemExit("protocol invalid:\n  - " + "\n  - ".join(errs))
    return p


# ------------------------------------------------------------------------------------------------ toy self-test
def toy_selftest():
    """Sign reversal, exact accounting, in-place ReLU6 hook, and an exact hinge interaction on the toy head."""
    P = {"trace": {"channel": 0}, "intervention": {"configs": {
        "pos": {"0": 1.5}, "neg": {"1": 1.5}, "both": {"0": 1.5, "1": 1.5}, "weak": {"0": 0.25},
        "A": {"0": 0.3}, "B": {"0": 0.3}, "A+B": {"0": 0.6}, "identity": "identity"}},
         "readout": [{"name": "width", "kind": "toy_output", "role": "primary"}]}
    eng = engines.ToyTwoChannelHead(P)
    chk = engines.new_checks()
    rec = eng.measure_unit(eng.image_state(0), sources.ToyCases().units()[0][0], chk)
    c = rec["configs"]
    w = c["both"]["readouts"]["width"]
    H = analysis.predict(rec, {"rule": "gate_sum_then_relu6", "singles": ["A", "B"], "readout": "width"}, eng)
    A = analysis.predict(rec, {"rule": "sum_of_single_contributions", "singles": ["A", "B"], "readout": "width"}, eng)
    J = c["A+B"]["readouts"]["width"]["traced"]
    res = {
        "positive_path_alone": c["pos"]["readouts"]["width"]["measured"],
        "both_paths_per_channel": w["per_channel"], "both_paths_total": w["measured"],
        "sign_reversal": c["pos"]["readouts"]["width"]["traced"] > 0 > w["measured"],
        "off_path_pre_cloned": c["weak"]["stages"]["cloned_pre_value"],
        "off_path_uncloned_hook": c["weak"]["stages"]["uncloned_hook_value"],
        "hinge_joint": J, "hinge_rule_H": H, "plain_addition_A": A,
        "accounting_max_abs": max(chk["accounting_max_abs"]),
        "identity_max_abs": max(chk["identity_max_abs"])}
    res["pass"] = bool(abs(res["positive_path_alone"] - 1) < 1e-12 and abs(res["both_paths_total"] + 2) < 1e-12
                       and abs(w["per_channel"][0] - 1) < 1e-12 and abs(w["per_channel"][1] + 3) < 1e-12
                       and res["sign_reversal"] and res["off_path_pre_cloned"] < 0 and res["off_path_uncloned_hook"] == 0
                       and abs(J - 0.1) < 1e-9 and abs(H - J) < 1e-9 and A == 0 and res["accounting_max_abs"] <= 1e-12
                       and res["identity_max_abs"] == 0)
    return res


# ------------------------------------------------------------------------------------------------ measurement
def make_source(protocol, split):
    src = sources.SOURCES[protocol["split"][split]["source"]]()
    if hasattr(src, "configure"):
        src.configure(protocol["split"][split])
    return src


def dependency_hashes(protocol):
    return {d: sha256(REPO / d) for d in protocol.get("depends_on", [])}


def measure(protocol, split, limit, smoke=False):
    src = make_source(protocol, split)
    eng = engines.ENGINES[protocol["protocol"]["model"]](protocol)
    units = src.units(limit)
    checks = engines.new_checks()
    records, extra = [], {}
    t0 = time.time()
    for n, (iid, us) in enumerate(units.items(), 1):
        st = eng.image_state(iid)
        recs, sts = [], []
        for u in us:
            if u.get("skip"):
                eng.skip_unit(st, u)
                continue
            su = eng.prepare_unit(st, u) if hasattr(eng, "prepare_unit") else st
            recs.append(eng.measure_unit(su, u, checks))
            sts.append(su)
        us = [u for u in us if not u.get("skip")]
        if not recs:
            continue
        if smoke and getattr(eng, "edit", None) is not None:
            u0, s0 = us[0], sts[0]
            worst = 0.0
            for name, val in eng.configs.items():
                if isinstance(val, dict) and val.get("set") == "full":
                    full_reg, full_cls = eng.full_map_edit_center(s0, tuple(u0["recipient"]), val["arm"])
                    xw, _ = eng.config_window(s0, tuple(u0["recipient"]), tuple(u0["donor"]), val)
                    q = eng.real(xw, eng._mask(tuple(u0["recipient"])))
                    worst = max(worst, float((full_reg - q["out"]).abs().max()),
                                float((full_cls - q["out_cls"]).abs().max()))
            extra["full_window_patch_vs_full_map_edit"] = max(extra.get("full_window_patch_vs_full_map_edit", 0.0), worst)
        elif smoke and hasattr(eng, "circ"):
            u0 = us[0]
            worst = 0.0
            for name, chans in eng.configs.items():
                cl, strength = engines.config_spec(chans)
                full_reg, full_cls = eng.full_map_center(st, u0["recipient"], u0["donor"], cl, strength)
                xw = eng._window(st, tuple(u0["recipient"]), tuple(u0["donor"]), cl, strength)
                q = eng.real(xw, eng._mask(tuple(u0["recipient"])))
                worst = max(worst, float((full_reg - q["out"]).abs().max()), float((full_cls - q["out_cls"]).abs().max()))
            extra["full_map_vs_local"] = max(extra.get("full_map_vs_local", 0.0), worst)
            if n == 1 and protocol["decision"]["kind"] == "channel229_hinge_v1":
                hk = eng.hinge.new_checks()
                frozen = eng.hinge.measure_image(eng.circ, eng.coco, iid, [(u["direction"], tuple(u["recipient"]),
                                                                            tuple(u["donor"])) for u in us], hk)
                analysis.attach_hinge_format(recs, protocol, eng)
                d = 0.0
                for a, b in zip(recs, frozen, strict=True):
                    d = max(d, abs(a["g0"] - b["g0"]))
                    for name in eng.hinge.CONFIGS:
                        for fld, v in b["cfg"][name].items():
                            d = max(d, abs(a["hinge_cfg"][name][fld] - v))
                extra["agreement_with_frozen_measure_image"] = d
        records += recs
        if n % 10 == 0 or n == len(units):
            print(f"[{n}/{len(units)} images] {len(records)} units, {time.time() - t0:.0f}s", flush=True)
    analysis.attach_hinge_format(records, protocol, eng)
    return src, eng, records, checks, units, extra


def evaluate(protocol, split, tag, step, limit, smoke):
    src, eng, records, checks, units, extra = measure(protocol, split, limit, smoke)
    if not records:
        raise SystemExit(f"no measured units in split {split!r} (limit {limit}); nothing to score")
    cmp, _ = src.compare_saved(records)
    decision = analysis.decide(records, protocol, eng)
    table = analysis.pair_table(records, protocol, eng)
    wp, worst, n_worse = analysis.worked_and_counterexamples(table)
    repro = None if (limit or smoke) else analysis.reproduce(decision, protocol, split, src, eng, limit)
    cm = engines.max_checks(checks)
    num_ok = all(v is None or v <= TOL for v in cm.values())
    cmp_ok = all((v == 0) if k.startswith("unmatched") else (not isinstance(v, float) or v <= TOL)
                 for k, v in cmp.items())
    res = {"step": step, "split": split, "tag": tag, "protocol_path": rel(protocol["_path"]),
           "protocol_sha256": sha256(protocol["_path"]), "code_sha256": code_hashes(),
           "provenance": src.provenance(), "units": len(records),
           "images": len({r["unit"]["image_id"] for r in records}), "limit": limit,
           "depends_on": dependency_hashes(protocol),
           "seeds": {"bootstrap_seed": protocol["decision"].get("bootstrap_seed"),
                     "bootstrap_reps": protocol["decision"].get("bootstrap_reps")},
           "sealed": SEALED, "tolerance": TOL, "checks_max": cm, "saved_record_comparison": cmp,
           **extra, "decision": decision, "stage_summary": analysis.stage_summary(records, protocol),
           "worked_pair": wp, "counterexamples": worst, "rule_worse_than_competitor": n_worse,
           "informative_units": len(table), "readout_summary": analysis.readout_summary(records, protocol),
           "reproduction": repro}
    ok = num_ok and cmp_ok and extra.get("full_map_vs_local", 0.0) <= TOL and \
        extra.get("agreement_with_frozen_measure_image", 0.0) <= 1e-5 and (repro is None or repro["reproduced"]) and \
        extra.get("full_window_patch_vs_full_map_edit", 0.0) <= TOL
    if decision["kind"] == "expectations":
        ok = ok and decision["rule_supported"]
    if decision["kind"] in ("nested_set_reproduction", "set_size_curve"):
        ok = ok and decision["ranking_and_test_images_disjoint"]
    if decision["kind"] == "hardswish_interpolation":
        ch = decision["checks"]
        ok = ok and decision["leakage_check"]["pass"] and ch["units_missing_in_saved"] == 0
        ok = ok and all(ch[k] <= TOL for k in ("z_linear_max_abs", "endpoint_composition_max_abs",
                                               "replay_vs_saved_endpoint_gate_max_abs",
                                               "replay_vs_saved_intermediate_gate_max_abs"))
        if not smoke:     # the straight line scored on the saved gates must reproduce the saved crossing counts
            ok = ok and all(c["state_misses_line"] == c["reference_line_state_misses"]
                            for c in decision["conditions"].values())
    res["pass"] = bool(ok)
    return res, records


def write_outputs(d, res, records, protocol):
    d.mkdir(parents=True)
    with gzip.open(d / "records.jsonl.gz", "wt") as fh:
        for r in records:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "vectors"}) + "\n")
    (d / "result.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    report.write_report(d / "report.md", res, protocol)
    print(f"wrote {rel(d)}/ (report.md, result.json, records.jsonl.gz); pass = {res['pass']}")


# ------------------------------------------------------------------------------------------------ steps
def step_validate(path):
    p = load_valid(path)
    print(f"valid: {p['protocol']['id']} v{p['protocol']['version']} model {p['protocol']['model']}; splits "
          f"{ {k: v['source'] for k, v in p['split'].items()} }; readouts "
          f"{[r['name'] for r in p['readout']]}; decision {p['decision']['kind']}")
    return p


def step_smoke(path, split, tag, limit):
    p = load_valid(path)
    if split not in p["split"]:
        raise SystemExit(f"split {split!r} not in protocol")
    d = run_dir(p, split, "smoke", tag)
    selftest = toy_selftest()
    print(f"toy self-test: {selftest}")
    is_toy = p["protocol"]["model"] == "toy_two_channel_head"
    res, records = evaluate(p, split, tag, "smoke", 0 if is_toy else limit, smoke=True)
    res["toy_selftest"] = selftest
    res["pass"] = bool(res["pass"] and selftest["pass"])
    write_outputs(d, res, records, p)
    if not res["pass"]:
        raise SystemExit("smoke FAILED")
    return d


def step_freeze(path, split, tag, smoke_dir):
    p = load_valid(path)
    sm = json.loads((Path(smoke_dir) / "result.json").read_text())
    if not sm["pass"] or sm["split"] != split:
        raise SystemExit("freeze needs a passing smoke run on the same split")
    if sm["protocol_sha256"] != sha256(p["_path"]) or sm["code_sha256"] != code_hashes():
        raise SystemExit("protocol or code changed since the smoke run; rerun smoke with a fresh tag")
    src = make_source(p, split)
    units = src.units(0)
    mpath = RUNS / f"{p['protocol']['id']}__{split}__manifest__{tag}.json"
    if mpath.exists():
        raise SystemExit(f"{rel(mpath)} exists; choose a fresh --tag")
    man = {"purpose": "freeze protocol, code and split before the run", "protocol_path": rel(p["_path"]),
           "protocol_sha256": sha256(p["_path"]), "code_sha256": code_hashes(), "split": split,
           "provenance": src.provenance(), "image_ids": sorted(units),
           "units": sum(1 for v in units.values() for u in v if not u.get("skip")),
           "depends_on": dependency_hashes(p),
           "seeds": {"bootstrap_seed": p["decision"].get("bootstrap_seed"),
                     "bootstrap_reps": p["decision"].get("bootstrap_reps")},
           "decision": p["decision"], "smoke": {"dir": rel(smoke_dir), "result_sha256": sha256(Path(smoke_dir) / "result.json")},
           "sealed": SEALED}
    RUNS.mkdir(parents=True, exist_ok=True)
    with mpath.open("x") as fh:
        json.dump(man, fh, indent=1)
    print(f"frozen: {rel(mpath)} ({len(units)} images, {man['units']} units; reserved {src.reserved})")
    return mpath


def step_run(manifest, tag):
    man = json.loads(Path(manifest).read_text())
    path = REPO / man["protocol_path"]
    if sha256(path) != man["protocol_sha256"]:
        raise SystemExit("protocol changed since the manifest; stopping before any measurement")
    if code_hashes() != man["code_sha256"]:
        raise SystemExit("code changed since the manifest; stopping before any measurement")
    for a, h in man["provenance"]["artifacts"].items():
        if sha256(REPO / a) != h:
            raise SystemExit(f"source artifact {a} changed since the manifest")
    for d, h in man.get("depends_on", {}).items():
        if sha256(REPO / d) != h:
            raise SystemExit(f"dependency {d} changed since the manifest; stopping before any measurement")
    p = load_valid(path)
    split = man["split"]
    src_units = make_source(p, split).units(0)
    if sorted(src_units) != man["image_ids"]:
        raise SystemExit("split image IDs differ from the manifest")
    d = run_dir(p, split, "run", tag)
    res, records = evaluate(p, split, tag, "run", 0, smoke=False)
    res["manifest"] = {"path": rel(manifest), "sha256": sha256(manifest)}
    write_outputs(d, res, records, p)
    if not res["pass"]:
        raise SystemExit("run FAILED a check or did not reproduce the saved reference")
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    v = sub.add_parser("validate")
    v.add_argument("protocol")
    for name in ("smoke", "chain"):
        s = sub.add_parser(name)
        s.add_argument("protocol")
        s.add_argument("--split", required=True)
        s.add_argument("--tag", required=True)
        s.add_argument("--limit", type=int, default=2, help="smoke: number of images (ignored for the toy)")
    f = sub.add_parser("freeze")
    f.add_argument("protocol")
    f.add_argument("--split", required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--smoke-dir", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.step == "validate":
        step_validate(a.protocol)
    elif a.step == "smoke":
        step_smoke(a.protocol, a.split, a.tag, a.limit)
    elif a.step == "freeze":
        step_freeze(a.protocol, a.split, a.tag, a.smoke_dir)
    elif a.step == "run":
        step_run(a.manifest, a.tag)
    else:
        p = step_validate(a.protocol)
        if p["split"][a.split].get("reserved"):
            raise SystemExit("chain refuses reserved splits: run smoke, freeze and run --manifest explicitly")
        sd = step_smoke(a.protocol, a.split, a.tag, a.limit)
        mp = step_freeze(a.protocol, a.split, a.tag, sd)
        step_run(mp, a.tag)


if __name__ == "__main__":
    main()
