"""Detector microscope for SSDLite: explain one head cell, traced back to pixels.

Tooling for milestones M2-M3 (notes/FOCUS.md). It makes no claims and scores nothing. Reads only COCO val2017
tuning [0:500] or uploaded files; sealed slices are refused in code (microscope/images.py). Outputs go to
~/vct-runs/microscope/ and never into the repository.

Commands (from the repository root)
  report  (--coco-id N | --tuning-index I | --upload PATH) --level L --cell R C --anchor A [--out DIR]
          one static HTML report: output at the fixed anchor, exact head decomposition, occlusion maps
  check   --tag T    v0 acceptance tests on the 4 smoke images, randomization, and the channel-229 worked example
"""
import argparse
import sys
from pathlib import Path

import torch

from microscope import checks, report
from microscope.explain import explain
from microscope.forward import load_model, pick_device
from microscope.images import RefusedImage, from_coco, from_upload, load_coco

RUNS = Path.home() / "vct-runs" / "microscope"


def main() -> None:
    """Parse the command line and run a command."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="write one static HTML report")
    src = rep.add_mutually_exclusive_group(required=True)
    src.add_argument("--coco-id", type=int)
    src.add_argument("--tuning-index", type=int)
    src.add_argument("--upload", type=Path)
    rep.add_argument("--level", type=int, required=True)
    rep.add_argument("--cell", type=int, nargs=2, metavar=("ROW", "COL"), required=True)
    rep.add_argument("--anchor", type=int, required=True)
    rep.add_argument("--patch", type=int, default=16)
    rep.add_argument("--stride", type=int, default=8)
    rep.add_argument("--sigma", type=float, default=4.0)
    rep.add_argument("--no-occlusion", action="store_true")
    rep.add_argument("--out", type=Path, help="output folder (default under ~/vct-runs/microscope/reports/)")
    chk = sub.add_parser("check", help="run the v0 acceptance tests")
    chk.add_argument("--tag", required=True)
    for p in (rep, chk):
        p.add_argument("--device", default="auto")
        p.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    coco = load_coco()
    try:
        if args.command == "report":
            if args.upload is not None:
                source = from_upload(args.upload, coco)
            elif coco is None:
                raise RefusedImage("COCO annotations not found; use --upload")
            else:
                source = from_coco(coco, image_id=args.coco_id, tuning_index=args.tuning_index)
        elif coco is None:
            raise RefusedImage("COCO annotations not found; check needs the tuning images")
    except RefusedImage as err:
        sys.exit(f"refused: {err}")

    model, preprocess = load_model(device)
    if args.command == "report":
        r, c = args.cell
        data = explain(model, preprocess, device, source, args.level, r, c, args.anchor, patch=args.patch,
                       stride=args.stride, sigma=args.sigma, occlude=not args.no_occlusion)
        out = args.out or RUNS / "reports" / f"{source.slug}__L{args.level}_r{r}_c{c}_a{args.anchor}"
        path = report.save(data, out)
        print(f"{'all checks pass' if data['pass'] else 'CHECK FAILED'}: {path}")
        sys.exit(0 if data["pass"] else 1)

    out = RUNS / "checks" / args.tag
    if out.exists():
        sys.exit(f"{out} exists; use a new tag")
    out.mkdir(parents=True)
    res = checks.run_checks(model, preprocess, device, coco, out)
    for k in res["checks"]:
        tol = "" if k["tol"] is None else f" (<= {k['tol']:.0e})"
        print(f"{'PASS' if k['pass'] else 'FAIL'}  {k['value']:.3e}{tol}  {k['name']}")
    print(f"{'ALL PASS' if res['pass'] else 'FAILED'}: {out / 'checks.json'} · worked example: "
          f"{out / 'worked_example' / 'report.html'}")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
