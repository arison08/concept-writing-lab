"""Commands: validate, plan, run, score, independent, bench. Reference: research/shared_exec/README.md."""
import argparse
import json
from pathlib import Path

from shared_exec import plan as P
from shared_exec import store


def main(argv=None):
    ap = argparse.ArgumentParser(prog="shared_exec_test.py", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "plan", "run", "score", "independent", "bench"):
        p = sub.add_parser(name)
        p.add_argument("spec")
        if name in ("plan", "run", "independent"):
            p.add_argument("--cells", choices=["bench", "full"], default="bench")
            p.add_argument("--images", type=int, default=0)
        if name in ("run", "bench"):
            p.add_argument("--tag", required=True)
        if name == "run":
            p.add_argument("--hours", type=float, default=0.0)
            p.add_argument("--run-name", default=None, help=argparse.SUPPRESS)
            p.add_argument("--die", default=None, help=argparse.SUPPRESS)      # test only: "<image index>:<batches>"
        if name == "score":
            p.add_argument("--run", required=True)
        if name == "independent":
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    spec = store.load_spec(a.spec)
    errs = store.validate(spec)
    if errs:
        raise SystemExit("spec invalid:\n  " + "\n  ".join(errs))
    if a.cmd == "validate":
        print("spec valid")
        return
    if a.cmd == "plan":
        from shared_exec.runner import cells_and_images
        _, _, planner, fam = store.setup(spec, need_detector=False)
        cells, ids, _ = cells_and_images(spec, a.cells, a.images)
        plans = [planner.image_plan(i, cells, fam) for i in ids]
        s = P.summarize(plans)
        print(f"dry run: {len(ids)} images {ids[:4]}{' ...' if len(ids) > 4 else ''}, cells {cells}")
        print(f"{'experiment':<20} {'requested':>10} {'unique within':>14}")
        for k, v in s["requested_by_experiment"].items():
            print(f"{k:<20} {v:>10} {s['unique_within_experiment'][k]:>14}")
        print(f"{'total':<20} {s['requested_total']:>10} {s['independent_total']:>14}")
        print(f"unique across experiments: {s['unique_total']} ({s['unique_full_forwards']} full, "
              f"{s['unique_partial_forwards']} partial); by kind {s['unique_by_kind']}")
        print(f"forwards requested by more than one experiment: {s['forwards_shared_across_experiments']}; "
              f"readout values stored: {s['readout_values_stored']}")
        return
    if a.cmd == "run":
        from shared_exec.runner import run_shared
        die = tuple(int(x) for x in a.die.split(":")) if a.die else None
        run_dir, m = run_shared(spec, a.tag, a.cells, a.images, a.hours, die, run_name=a.run_name)
        print(json.dumps({k: m[k] for k in ("run_dir", "images_complete", "images_total", "full_forwards",
                                             "partial_forwards", "measure_s", "wall_s", "peak_rss_mb", "storage_bytes")}))
        return
    if a.cmd == "independent":
        from shared_exec.runner import run_independent
        out, m = run_independent(spec, a.out, a.cells, a.images)
        print(json.dumps({k: m[k] for k in ("out_dir", "full_forwards", "partial_forwards", "measure_s", "wall_s",
                                             "peak_rss_mb", "storage_bytes")}))
        return
    if a.cmd == "score":
        from shared_exec import report
        path, headline = report.write(spec, Path(a.run))
        print(f"report: {store.rel(path)}")
        print(json.dumps(headline))
        return
    if a.cmd == "bench":
        from shared_exec import bench
        bench.run(spec, Path(a.spec).resolve(), a.tag)
