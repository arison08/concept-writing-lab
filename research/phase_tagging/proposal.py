"""Freeze the follow-up's mixed-harmonic predictions before any detector measurement of its grid, and apply them.

Written predictions (the engine additionally seals per-cell numeric predictions before each joint forward):
  P0  validity: every engine check passes, no unit excluded (no clipping, complete grids), exact image coverage
  P1  gate after ReLU6, mixed (±1, ±1): the sealed b12 superposition explains a positive share of the measured
      energy (95% image-bootstrap lower bound > 0) but not a compact account (point estimate < 0.8)
  P2  filter 229 after Hardswish, mixed (±1, ±1): the measured interaction already present before the activation,
      times the Hardswish slope at the control, explains >= 0.8, and more than the engine (difference lower bound > 0),
      i.e. the filter's mixed harmonics arise upstream of b12 rather than in its own activation
  P3  pre-Hardswish z229, mixed (±1, ±1): the engine predicts none (z is affine in b12): RMS engine <= 1e-3 RMS measured
  P4  amplitude: halving both contrasts scales the measured mixed (±1, ±1) RMS of z229 and f229 by 0.15-0.40 for each
      pair (second-order product expectation 0.25)
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from phase_tagging import grid as G
from phase_tagging import protocol as P
from phase_tagging import toys as T
from phase_tagging.runs import sha256

RESEARCH = Path(__file__).resolve().parent.parent
REPO = RESEARCH.parent
OUT = RESEARCH / "audit" / "phase_tagging"
RUNS = RESEARCH / "audit" / "phase_runs"
CODE = sorted((RESEARCH / "phase_tagging").glob("*.py")) + [RESEARCH / "phase_tag.py", RESEARCH / "phase_engine/stimuli.py",
                                                           RESEARCH / "visual_runner/families.py"]
MIXED = "mixed (±1, ±1): second order"
PREDICTIONS = {
    "P0": "every engine check passes; no unit excluded; shards cover exactly the frozen images",
    "P1": f"g229_post :: {MIXED}: engine explained share has 95% lower bound > 0 and point estimate < 0.8",
    "P2": f"f229_center :: {MIXED}: transmission explains >= 0.8 and transmission - engine has 95% lower bound > 0",
    "P3": f"z229_center :: {MIXED}: engine RMS <= 1e-3 x measured RMS",
    "P4": f"z229_center and f229_center :: {MIXED}: measured RMS ratio (0.06 / 0.12) within [0.15, 0.40] for each pair",
}


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def code_hashes():
    return {rel(p): sha256(p) for p in CODE}


def freeze(protocol_path, tag, device="cuda", gpu_evidence=None):
    proto = P.load_toml(protocol_path)
    pid = proto["protocol"]["id"]
    out = OUT / f"{pid}__proposal__{tag}.json"
    if out.exists():
        raise SystemExit(f"{rel(out)} exists; choose a fresh --tag")
    stim, phases = P.stimulus_and_phases(proto, "unseen", False)
    grids = P.grids(stim, phases)
    a_phases = {round(float(x), 9) for x in phases["phase_a8"]}
    exposure, clash = [], []
    for m in sorted(RUNS.glob("*/manifest.json")):
        man = json.loads(m.read_text())
        src = man
        if "phases" not in man and man.get("source"):        # derived runs re-measure their source run's stimuli
            src = json.loads((REPO / man["source"] / "manifest.json").read_text())
        if "phases" not in src:
            raise SystemExit(f"{rel(m.parent)}: cannot determine which phases it measured")
        seen = {round(float(x), 9) for x in src["phases"]["phase_a8"]}
        exposure.append({"run": rel(m.parent), "phase_a8": sorted(seen), "rel8": src["phases"]["rel8"],
                         "via_source": man.get("source")})
        if m.parent.name.startswith(f"{pid}__") and man.get("phase_set") == "unseen":
            clash.append(f"{m.parent.name} already measured this grid")
        if seen & a_phases:
            clash.append(f"{m.parent.name} measured A phases {sorted(seen & a_phases)}")
    if clash:
        raise SystemExit("not a prediction before measurement: " + "; ".join(clash))
    import sys
    sys.path.insert(0, str(RESEARCH))
    from visual_runner import store as vstore
    proto["_path"] = str(Path(protocol_path).resolve())
    ids, prov = vstore.split_ids(proto, proto["evaluation"]["split"])
    per_grid = {}
    for (pair, c), pts in grids.items():
        g = G.grid_of(pts)
        if not g["dft_ok"]:
            raise SystemExit(f"{pair} | {c}: not a uniform Cartesian grid")
        per_grid[f"{pair} | {c}"] = {"grid": G.describe(g), "support": G.support(g), "toys": T.grid_toys(pts)}
    fz = {"protocol_path": rel(protocol_path), "protocol_sha256": sha256(protocol_path), "protocol_id": pid,
          "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "analyzer_code_sha256": code_hashes(),
          "required_execution_device": device, "split": proto["evaluation"]["split"], "split_provenance": prov,
          "image_ids": ids, "cells": proto["units"]["cells"], "contrasts": stim["contrasts"],
          "pairs": stim["pairs"], "phases": phases,
          "expected_units_per_group": len(ids) * len(proto["units"]["cells"]),
          "grids": per_grid, "predictions": PREDICTIONS, "bootstrap": {"reps": 5000, "seed": 20261202},
          "prior_exposure": exposure, "note_checks": T.note_checks()["pass"],
          "gpu_evidence": ({"path": rel(gpu_evidence), "sha256": sha256(gpu_evidence)} if gpu_evidence else None),
          "disclosure": "Written after the analyzer was run on the two-image CPU smoke of two_grating_phase "
                        "(1 x 4 grid: mean and B-harmonic families only, no mixed harmonic observable). There the "
                        "filter's interaction was >= 99.8% transmitted from z229 and the engine explained under 4%. "
                        "P2 and P1 use that observation; the mixed harmonics themselves were never observed. A CUDA replay "
                        "of the 2 x 4 unseen evaluation (two_grating_phase__discovery__unseen_cuda_v1) had been scored "
                        "by then; its results were not read before this freeze."}
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(fz, indent=1) + "\n")
    return out


def verify_run(fz, man, images):
    """Everything that must hold before the frozen predictions are applied to a run."""
    errs = []
    if code_hashes() != fz["analyzer_code_sha256"]:
        errs.append("analyzer code changed since the proposal was frozen")
    if man["protocol_sha256"] != fz["protocol_sha256"]:
        errs.append("run protocol differs from the proposal's")
    if man["phase_set"] != "unseen" or not man.get("frozen_sha256"):
        errs.append("run is not the frozen unseen-grid measurement")
    if man.get("execution", {"device": "cpu"}).get("device") != fz["required_execution_device"]:
        errs.append(f"run executed on {man.get('execution', {'device': 'cpu'}).get('device')}, "
                    f"proposal requires {fz['required_execution_device']}")
    if sorted(sh["image_id"] for sh in images) != sorted(fz["image_ids"]):
        errs.append("shards do not cover exactly the frozen images")
    return errs


def apply(fz, res):
    pooled, amp = res["pooled"], res["amplitude_scaling"]
    v = {}
    n_units = {g: x["units"] for g, x in res["groups"].items()}
    ok0 = (res["checks"]["pass"] and not any(res["excluded_units"].values()) and not res["hash_problems"]
           and all(n == fz["expected_units_per_group"] for n in n_units.values()) and len(n_units) == len(fz["grids"]))
    v["P0"] = {"prediction": PREDICTIONS["P0"], "observed": f"checks {res['checks']['pass']}, excluded "
               f"{res['excluded_units']}, units {n_units}", "held": ok0}
    g = pooled.get(f"g229_post :: {MIXED}", {})
    lo = (g.get("explained_engine_ci95") or [None])[0]
    v["P1"] = {"prediction": PREDICTIONS["P1"], "observed": f"{g.get('explained_engine')} {g.get('explained_engine_ci95')}",
               "held": lo is not None and lo > 0 and g["explained_engine"] < 0.8}
    f = pooled.get(f"f229_center :: {MIXED}", {})
    lo = (f.get("transmission_minus_engine_ci95") or [None])[0]
    v["P2"] = {"prediction": PREDICTIONS["P2"],
               "observed": f"transmission {f.get('explained_transmission')}, minus engine "
                           f"{f.get('transmission_minus_engine')} {f.get('transmission_minus_engine_ci95')}",
               "held": f.get("explained_transmission") is not None and f["explained_transmission"] >= 0.8
               and lo is not None and lo > 0}
    z = pooled.get(f"z229_center :: {MIXED}", {})
    v["P3"] = {"prediction": PREDICTIONS["P3"], "observed": f"engine {z.get('rms_engine')} vs measured {z.get('rms_measured')}",
               "held": bool(z) and z["rms_measured"] > 0 and z["rms_engine"] <= 1e-3 * z["rms_measured"]}
    ratios = {(pair, ro): x["readouts"].get(ro, {}).get(MIXED, {}).get("measured_ratio")
              for pair, x in amp.items() for ro in ("z229_center", "f229_center")}
    v["P4"] = {"prediction": PREDICTIONS["P4"], "observed": {f"{p} {r}": x for (p, r), x in ratios.items()},
               "held": len(ratios) == 2 * len(fz["pairs"]) and all(x is not None and 0.15 <= x <= 0.40
                                                                   for x in ratios.values())}
    return v
