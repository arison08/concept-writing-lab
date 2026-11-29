"""Compare the structured edit search with the random-search baseline, on tuning results.

Reads:
  detector/results/edit_search_partial.json   (structured search; keys "channel:factor" or "group:channel:factor")
  detector/results/random_search_partial.json (random search;     keys "channel:factor")

Prints, for each search: number of candidates, mean, max and median tuning delta, and the share of
candidates with delta above 0. A structured search is only useful if its best candidate and its
upper tail beat the random search's, at the same budget.

Usage:
  .venv/bin/python research/compare_searches.py
"""
import json
from pathlib import Path

import numpy as np

DET = Path(__file__).parent.parent / "detector/results"


def deltas(path, structured):
    d = json.loads(path.read_text())
    base = d["base_tune"]
    vals = []
    for key, ap in d["results"].items():
        vals.append(ap - base)
    return np.array(vals), structured


def report(name, vals):
    if len(vals) == 0:
        print(f"{name:<12} no results yet")
        return
    print(f"{name:<12} n={len(vals):<4} mean {vals.mean():+.5f}  median {np.median(vals):+.5f}  "
          f"max {vals.max():+.5f}  share>0 {np.mean(vals > 0):.2f}")


def main():
    s_path = DET / "edit_search_partial.json"
    r_path = DET / "random_search_partial.json"
    if s_path.exists():
        s_vals, _ = deltas(s_path, True)
        report("structured", s_vals)
    else:
        print("structured: no partial file")
    if r_path.exists():
        r_vals, _ = deltas(r_path, False)
        report("random", r_vals)
    else:
        print("random: no partial file yet (run detector/random_search_baseline.py)")
    if s_path.exists() and r_path.exists():
        print("\nreading: the structured search earns its budget only if its max and upper quantiles beat")
        print("random at the same n. Noise level is about +/-0.001 AP on 500 images (see skill rules).")


if __name__ == "__main__":
    main()
