"""Compare two frozen input orders using paired errors from saved patch replays."""

import argparse
import gzip
import json

import numpy as np

import channel229_hinge_fresh as hinge
from circuit_runner.analysis import contrast_value
from margin_residual_ranking import ARMS, READOUT


SIZES = (8, 16, 32, 64, 96)
ROOT = hinge.AUDIT / "circuit_runs"


def read(path):
    result = json.loads((path / "result.json").read_text())
    if not result["pass"] or result["split"] != "test" or result["units"] != 99:
        raise ValueError(f"Unexpected result {path}")
    with gzip.open(path / "records.jsonl.gz", "rt") as stream:
        return {(u["unit"]["image_id"], tuple(u["unit"]["recipient"])): u
                for u in map(json.loads, stream)}


def measured(row, name):
    return contrast_value(row, ARMS, name, lambda c: c["readouts"][READOUT]["measured"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    dest = ROOT / f"margin_ranking_comparison_{args.tag}.md"
    first, second = [read(ROOT / f"margin_{order}_size_curve__test__run__v1")
                     for order in ("input", "residual")]
    if len(first) != 99 or first.keys() != second.keys():
        raise ValueError("Window keys disagree")
    ids = sorted({iid for iid, _ in first})
    draws = np.random.default_rng(hinge.BOOT_SEED).integers(0, len(ids), (hinge.BOOT_REPS, len(ids)))
    lines = ["# Paired comparison of upstream input rankings", "",
             "Ninety-nine previously scored windows on 19 test images. Negative difference favors residual ranking.",
             "", "| Set size | Magnitude ranking MAE | Residual ranking MAE | Residual − magnitude (95% image CI) |",
             "|---:|---:|---:|---:|"]
    for size in SIZES:
        magnitudes, residuals, differences = [], [], []
        for (iid, cell), a in first.items():
            b = second[iid, cell]
            full = measured(a, "full")
            if abs(full - measured(b, "full")) > hinge.TOL:
                raise ValueError(f"Targets disagree for {(iid, cell)}")
            ae = abs(full - measured(a, f"top{size}"))
            be = abs(full - measured(b, f"top{size}"))
            magnitudes.append((iid, ae))
            residuals.append((iid, be))
            differences.append((iid, be - ae))
        vals = [hinge._boot(hinge._per_image(values), ids, draws)
                for values in (magnitudes, residuals, differences)]
        lines.append(f"| {size} | " + " | ".join(hinge.ci(v) for v in vals) + " |")
    with dest.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
