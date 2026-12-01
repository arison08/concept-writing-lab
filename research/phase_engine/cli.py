"""Two-grating relative-phase engine for the trained SSDLite.

  validate PROTOCOL                         protocol checks and the clip bound of every contrast (no model)
  replay PROTOCOL --tag T                   single-component arms must reproduce the visual pilot's saved discovery rows
  measure PROTOCOL --split S --phases discovery|unseen --tag T [--images N] [--hours H] [--frozen F]
                                            resumable; predictions are sealed per cell before its joint forward
  score PROTOCOL --run DIR --label L [--frozen F]
                                            tables and (with --frozen) the frozen endpoint verdicts
  freeze PROTOCOL --tag T                   freeze the unseen-phase evaluation (refuses phases already measured)
  smoke PROTOCOL --tag T                    validate + replay + two-image discovery measurement + score
"""
import argparse
import json
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

from phase_engine import store  # noqa: E402


def load(path):
    from phase_engine.runner import validate
    p = store.load_protocol(path)
    errs = validate(p)
    if errs:
        raise SystemExit("protocol invalid:\n  - " + "\n  - ".join(errs))
    return p


def cmd_validate(path):
    from phase_engine.runner import clip_bound, phase_set, stimulus
    from phase_engine.stimuli import conditions
    p = load(path)
    for smoke in (False, True):
        n = len(conditions(stimulus(p, smoke), phase_set(p, "discovery", smoke)))
        print(f"{'smoke' if smoke else 'full '}: {n} joint conditions per cell; clip bound {json.dumps(clip_bound(p, smoke))}")
    print(f"valid: {p['protocol']['id']} v{p['protocol']['version']}")
    return p


def cmd_replay(path, tag):
    from phase_engine.replay import replay
    p = load(path)
    out = store.RUNS / f"{p['protocol']['id']}__replay__{tag}"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; choose a fresh --tag")
    res = replay(p)
    res.update({"protocol_sha256": store.sha256(p["_path"]), "code_sha256": store.code_hashes()})
    out.mkdir(parents=True)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "code_sha256"}, indent=1))
    if not res["pass"]:
        raise SystemExit("replay FAILED")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate").add_argument("protocol")
    r = sub.add_parser("replay")
    r.add_argument("protocol")
    r.add_argument("--tag", required=True)
    m = sub.add_parser("measure")
    m.add_argument("protocol")
    m.add_argument("--split", required=True)
    m.add_argument("--phases", required=True, choices=("discovery", "unseen"))
    m.add_argument("--tag", required=True)
    m.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    m.add_argument("--images", type=int, default=0)
    m.add_argument("--hours", type=float, default=0.0)
    m.add_argument("--frozen")
    s = sub.add_parser("score")
    s.add_argument("protocol")
    s.add_argument("--run", required=True)
    s.add_argument("--label", required=True)
    s.add_argument("--frozen")
    f = sub.add_parser("freeze")
    f.add_argument("protocol")
    f.add_argument("--tag", required=True)
    f.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    f.add_argument("--replay-of", help="preserve a prior freeze's grid and endpoints for a backend replay")
    k = sub.add_parser("smoke")
    k.add_argument("protocol")
    k.add_argument("--tag", required=True)
    k.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = ap.parse_args()
    if a.cmd == "validate":
        cmd_validate(a.protocol)
    elif a.cmd == "replay":
        cmd_replay(a.protocol, a.tag)
    elif a.cmd == "measure":
        from phase_engine.runner import run_measure
        d, complete = run_measure(load(a.protocol), a.split, a.tag, a.phases, a.images, a.hours, frozen=a.frozen, device=a.device)
        print(f"{store.rel(d)}: {'complete' if complete else 'incomplete; rerun to resume'}")
    elif a.cmd == "score":
        from phase_engine.score import score
        md, doc = score(load(a.protocol), a.run, a.label, a.frozen)
        print(f"wrote {store.rel(md)}; checks {'passed' if doc['valid'] else 'FAILED'}")
    elif a.cmd == "freeze":
        from phase_engine.runner import freeze
        print(f"wrote {store.rel(freeze(load(a.protocol), a.tag, device=a.device, replay_of=a.replay_of))}")
    else:
        from phase_engine.runner import run_measure
        from phase_engine.score import score
        p = cmd_validate(a.protocol)
        cmd_replay(a.protocol, a.tag)
        d, complete = run_measure(p, "discovery", a.tag, "discovery", smoke=True, device=a.device)
        if not complete:
            raise SystemExit("smoke measurement incomplete")
        md, doc = score(p, d, a.tag)
        print(f"wrote {store.rel(md)}; checks {'passed' if doc['valid'] else 'FAILED'}")
        if not doc["valid"]:
            raise SystemExit("smoke checks FAILED")


if __name__ == "__main__":
    main()
