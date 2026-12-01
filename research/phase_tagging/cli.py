"""Frequency-tagging analyzer for the two-grating phase study (read-only on phase-engine runs).

  toys --tag T [--run DIR ...] [--protocol P:PHASES ...]
        scalar toys (affine, Hardswish, ReLU), exact alias bookkeeping, and what each grid supports
  support (--run DIR | --protocol P --phases S [--smoke])
        print the support table of a run's or protocol's phase grid (reads the manifest or protocol only)
  stimulus PROTOCOL --phases S --tag T [--images N] [--smoke]
        spatial FFT of rendered inputs, clipping, four-arm identity after preprocessing, stride lattice
  analyze --run DIR --tag T [--proposal F] [--reps N]
        four-arm interaction and its phase DFT; with --proposal, verifies the run and applies the frozen predictions
  freeze-proposal PROTOCOL --tag T [--device cuda] [--gpu-evidence F]
        freeze the mixed-harmonic predictions for a grid no run has measured
Outputs: research/audit/phase_tagging/. Phase-run directories are never written.
"""
import argparse
import json
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from phase_tagging import grid as G  # noqa: E402
from phase_tagging import protocol as P  # noqa: E402
from phase_tagging import report  # noqa: E402
from phase_tagging.proposal import OUT, rel  # noqa: E402

DEFAULT_RUNS = ["research/audit/phase_runs/two_grating_phase__discovery__discovery_v1",
                "research/audit/phase_runs/two_grating_phase__discovery__unseen_v1"]
DEFAULT_PROTOCOLS = ["research/phase_protocols/two_grating_phase_grid.toml:unseen"]


def fresh(path):
    if Path(path).exists():
        raise SystemExit(f"{rel(path)} exists; choose a fresh --tag")
    OUT.mkdir(parents=True, exist_ok=True)
    return Path(path)


def cmd_toys(a):
    from phase_tagging import toys as T
    grids = {}
    for run in a.run or DEFAULT_RUNS:
        _, gr = P.from_run(run)                     # manifest only
        for (pair, c), pts in gr.items():
            grids.setdefault(f"{Path(run).name} — {pair}", pts)       # phases do not depend on contrast
    for spec in a.protocol or DEFAULT_PROTOCOLS:
        path, ps = spec.rsplit(":", 1)
        proto, _, _, gr = P.from_protocol(path, ps)
        for (pair, c), pts in gr.items():
            grids.setdefault(f"{proto['protocol']['id']} ({ps}, proposed) — {pair}", pts)
    res = T.run_all(grids)
    base = OUT / f"toys__{a.tag}"
    fresh(base.with_suffix(".json")).write_text(json.dumps(res, indent=1, default=str) + "\n")
    base.with_suffix(".md").write_text(report.toys_md(res))
    print(f"wrote {rel(base.with_suffix('.md'))}; {'pass' if res['pass'] else 'FAIL'}")
    if not res["pass"]:
        raise SystemExit(1)


def cmd_support(a):
    if a.run:
        _, gr = P.from_run(a.run)
    else:
        _, _, _, gr = P.from_protocol(a.protocol, a.phases, a.smoke)
    for (pair, c), pts in gr.items():
        g = G.grid_of(pts)
        print(f"{pair} | {c}: {G.describe(g)}")
        for fam, v in G.support(g).get("families", {}).items():
            print(f"   {fam:42s} {v['status']}")


def cmd_stimulus(a):
    from phase_tagging import stimulus as S
    from visual_runner import store as vstore
    proto, stim, phases, gr = P.from_protocol(a.protocol, a.phases, a.smoke)
    proto["_path"] = str(Path(a.protocol).resolve())
    cells = proto["units"]["smoke_cells"] if a.smoke else proto["units"]["cells"]
    res = {"protocol_id": proto["protocol"]["id"], "protocol_sha256": vstore.sha256(a.protocol),
           "phase_set": a.phases, "smoke": a.smoke, "fields": S.field_checks(stim, phases)}
    from visual_runner.measure import Detector
    det = Detector(2)                               # transforms and photo loading only; no detector forward
    res["stride"] = S.stride_table(det.circ.block, stim, {k[0]: v for k, v in gr.items()}, cells)
    if a.images:
        ids, _ = vstore.split_ids(proto, "discovery")
        rows = S.photo_checks(det, stim, phases, ids[:a.images], cells)
        un = [r for r in rows if not r["any_clipped"]]
        cl = [r for r in rows if r["any_clipped"]]
        mx = lambda rs, f: max((f(r) for r in rs), default=None)
        res["photos"] = {
            "images": a.images, "cells": len(cells), "arms": len(rows), "unclipped": len(un), "clipped": len(cl),
            "max_clipped_fraction": mx(rows, lambda r: max(r["clipped_fraction"])),
            "pixel_unclipped": mx(un, lambda r: r["pixel_four_arm_max"]),
            "pixel_clipped": mx(cl, lambda r: r["pixel_four_arm_max"]),
            "pre_unclipped": mx(un, lambda r: r["preprocessed_four_arm_max"]),
            "pre_clipped": mx(cl, lambda r: r["preprocessed_four_arm_max"]),
            "intermod_unclipped": mx(un, lambda r: max(r["residual_intermod_relative_to_carrier_A"].values())),
            "intermod_clipped": mx(cl, lambda r: max(r["residual_intermod_relative_to_carrier_A"].values())),
            "transform_affine_max": mx(rows, lambda r: r["transform_affine_max"])}
    f = res["fields"]
    ok = all(v["pixel_four_arm_max"] <= 1e-6 and max(v["phase_err_A_alone"], v["phase_err_B_alone"]) <= 1e-2
             and v["joint_power_relative_range"] <= 1e-2 for v in f.values())
    ok &= all(v["offset_same_for_all_cells"] for v in res["stride"]["taps"].values())
    if "photos" in res:
        ph = res["photos"]
        ok &= (ph["pre_unclipped"] or 0) <= 1e-5 and (ph["pixel_unclipped"] or 0) <= 1e-6 \
            and ph["transform_affine_max"] <= 1e-6
    res["pass"] = bool(ok)
    base = OUT / f"stimulus__{proto['protocol']['id']}__{a.phases}__{a.tag}"
    fresh(base.with_suffix(".json")).write_text(json.dumps(res, indent=1, default=float) + "\n")
    base.with_suffix(".md").write_text(report.stimulus_md(res))
    print(f"wrote {rel(base.with_suffix('.md'))}; {'pass' if res['pass'] else 'FAIL'}")


def cmd_analyze(a):
    from phase_tagging import proposal as PR
    from phase_tagging import runs as R
    fz = json.loads(Path(a.proposal).read_text()) if a.proposal else None
    man, images, problems = R.open_run(a.run, fz)
    out_dir = fresh(OUT / f"{Path(a.run).name}__analysis__{a.tag}")
    verdict = None
    if fz:
        errs = PR.verify_run(fz, man, images)
        if errs:
            raise SystemExit("proposal does not apply:\n  - " + "\n  - ".join(errs))
    res = R.analyze(man, images, reps=fz["bootstrap"]["reps"] if fz else a.reps,
                    seed=fz["bootstrap"]["seed"] if fz else 20261202)
    res.update({"run": rel(a.run), "checks": R.shard_checks(images), "hash_problems": problems,
                "images": len(images), "proposal": rel(a.proposal) if a.proposal else None,
                "proposal_sha256": R.sha256(a.proposal) if a.proposal else None})
    if fz:
        verdict = PR.apply(fz, res)
        res["verdict"] = verdict
    out_dir.mkdir(parents=True)
    (out_dir / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    (out_dir / "report.md").write_text(report.analysis_md(res, man, verdict))
    print(f"wrote {rel(out_dir / 'report.md')}")


def cmd_freeze(a):
    from phase_tagging import proposal as PR
    print(f"wrote {rel(PR.freeze(a.protocol, a.tag, a.device, a.gpu_evidence))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("toys")
    t.add_argument("--tag", required=True)
    t.add_argument("--run", action="append")
    t.add_argument("--protocol", action="append")
    s = sub.add_parser("support")
    s.add_argument("--run")
    s.add_argument("--protocol")
    s.add_argument("--phases", default="unseen")
    s.add_argument("--smoke", action="store_true")
    st = sub.add_parser("stimulus")
    st.add_argument("protocol")
    st.add_argument("--phases", required=True)
    st.add_argument("--tag", required=True)
    st.add_argument("--images", type=int, default=0)
    st.add_argument("--smoke", action="store_true")
    an = sub.add_parser("analyze")
    an.add_argument("--run", required=True)
    an.add_argument("--tag", required=True)
    an.add_argument("--proposal")
    an.add_argument("--reps", type=int, default=2000)
    fr = sub.add_parser("freeze-proposal")
    fr.add_argument("protocol")
    fr.add_argument("--tag", required=True)
    fr.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    fr.add_argument("--gpu-evidence")
    a = ap.parse_args()
    {"toys": cmd_toys, "support": cmd_support, "stimulus": cmd_stimulus, "analyze": cmd_analyze,
     "freeze-proposal": cmd_freeze}[a.cmd](a)


if __name__ == "__main__":
    main()
