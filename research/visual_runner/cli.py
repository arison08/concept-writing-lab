"""Visual-hypothesis runner for the trained SSDLite.

  validate PROTOCOL                          protocol checks + feature-bank self-test (no model, no images)
  replay PROTOCOL --tag T                    reproduce saved gratings, natural signed edits and the context-sweep smoke
  measure PROTOCOL --split S --tag T [--images N] [--hours H]
                                             resumable measurement; rerun the same command to continue
  heads RUN_DIR                              upstream / route / head outcome tables from raw rows
  fit PROTOCOL --run DISCOVERY_RUN --tag T   ridge for A/B/C on discovery; writes a frozen model file
  evaluate PROTOCOL --frozen FILE --run HELD_OUT_RUN --tag T
  smoke PROTOCOL --tag T                     replay + validate + small measure on both splits + fit + evaluate + heads
"""
import argparse
import json
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from visual_runner import store  # noqa: E402


def load(path):
    p = store.load_protocol(path)
    errs = store.validate(p)
    if errs:
        raise SystemExit("protocol invalid:\n  - " + "\n  - ".join(errs))
    return p


def cmd_validate(path):
    p = load(path)
    from visual_runner.features import FeatureBank, self_test
    from visual_runner.runner import families_for
    st = self_test(FeatureBank(p["features"]))
    fams = families_for(p, False)
    n = {f.name: len(f.conditions()) for f in fams}
    print(f"valid: {p['protocol']['id']} v{p['protocol']['version']}; conditions per cell {n}; anchors "
          f"{len(store.anchors(p))}; feature self-test {st}")
    if not all(v for k, v in st.items() if k.endswith("_ok")):
        raise SystemExit("feature self-test failed")
    return p


def cmd_replay(path, tag):
    p = load(path)
    from visual_runner.runner import replay
    out_dir = store.RUNS / f"{p['protocol']['id']}__replay__{tag}"
    if out_dir.exists():
        raise SystemExit(f"{store.rel(out_dir)} exists; choose a fresh --tag")
    res = replay(p)
    res.update({"protocol_sha256": store.sha256(p["_path"]), "code_sha256": store.code_hashes()})
    out_dir.mkdir(parents=True)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "code_sha256"}, indent=1))
    if not res["pass"]:
        raise SystemExit("replay FAILED")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("protocol")
    r = sub.add_parser("replay")
    r.add_argument("protocol")
    r.add_argument("--tag", required=True)
    m = sub.add_parser("measure")
    m.add_argument("protocol")
    m.add_argument("--split", required=True)
    m.add_argument("--tag", required=True)
    m.add_argument("--images", type=int, default=0)
    m.add_argument("--hours", type=float, default=0.0)
    h = sub.add_parser("heads")
    h.add_argument("run_dir")
    fi = sub.add_parser("fit")
    fi.add_argument("protocol")
    fi.add_argument("--run", required=True)
    fi.add_argument("--tag", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("protocol")
    e.add_argument("--frozen", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--tag", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("protocol")
    s.add_argument("--tag", required=True)
    a = ap.parse_args()
    if a.cmd == "validate":
        cmd_validate(a.protocol)
    elif a.cmd == "replay":
        cmd_replay(a.protocol, a.tag)
    elif a.cmd == "measure":
        from visual_runner.runner import run_measure
        p = load(a.protocol)
        d, complete = run_measure(p, a.split, a.tag, a.images, a.hours)
        if complete:
            from visual_runner.heads import write
            print(f"wrote {store.rel(write(d, p['evaluate']['bootstrap_reps'], p['evaluate']['bootstrap_seed']))}")
    elif a.cmd == "heads":
        from visual_runner.heads import write
        print(f"wrote {store.rel(write(a.run_dir, 2000, 20261130))}")
    elif a.cmd == "fit":
        from visual_runner.evaluate import fit
        fit(load(a.protocol), a.run, a.tag)
    elif a.cmd == "evaluate":
        from visual_runner.evaluate import evaluate
        evaluate(load(a.protocol), a.frozen, a.run, a.tag)
    else:
        from visual_runner.evaluate import evaluate, fit
        from visual_runner.heads import write
        from visual_runner.runner import run_measure
        p = cmd_validate(a.protocol)
        cmd_replay(a.protocol, a.tag)
        sm = p["smoke"]
        dd, _ = run_measure(p, "discovery", f"{a.tag}_smoke", sm["images_discovery"], 0, True)
        dv, _ = run_measure(p, "validation", f"{a.tag}_smoke", sm["images_validation"], 0, True)
        for d in (dd, dv):
            write(d, sm["bootstrap_reps"], p["evaluate"]["bootstrap_seed"])
        fz = fit(p, dd, f"{a.tag}_smoke", smoke=True)
        evaluate(p, fz, dv, f"{a.tag}_smoke", smoke=True)


if __name__ == "__main__":
    main()
