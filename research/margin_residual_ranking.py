"""Rank upstream inputs by greedy residual reduction on saved rank-group singles."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from circuit_runner.analysis import contrast_value
from channel229_hinge_fresh import AUDIT, sha256


SOURCE = AUDIT / "circuit_runs" / "margin_input_ranking__rank__run__v1"
ARMS = {"aligned_v+": 0.5, "aligned_v-": 0.5, "shuffled_v+": -0.5, "shuffled_v-": -0.5}
READOUT = "person_margin_t5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    dest = AUDIT / "circuit_runs" / f"margin_residual_ranking__rank__run__{args.tag}"
    result_file, records_file = SOURCE / "result.json", SOURCE / "records.jsonl.gz"
    source = json.loads(result_file.read_text())
    if (not source["pass"] or source["split"] != "rank"
            or source["decision"]["readout"] != READOUT or source["decision"]["contrast"] != "vertical_phase"):
        raise ValueError("Unexpected ranking source")
    with gzip.open(records_file, "rt") as f:
        rows = [json.loads(line) for line in f]
    ids = [r["unit"]["image_id"] for r in rows]
    counts = Counter(ids)
    if len(rows) != 85 or set(counts) != set(source["provenance"]["group_images"]):
        raise ValueError("Records do not match the rank-group provenance")

    def value(row, name):
        return contrast_value(row, ARMS, name, lambda c: c["readouts"][READOUT]["measured"])

    y = np.array([value(r, "full") for r in rows])
    x = np.array([[value(r, f"in{j}") for j in range(112)] for r in rows])
    weights = np.array([1 / counts[i] for i in ids])
    residual = y.copy()
    order = []
    path = []
    # Fixed coefficient 1 reflects actual patch contributions, without a fitted gain.
    for _ in range(x.shape[1]):
        loss = weights @ (residual[:, None] - x)**2
        loss[order] = np.inf
        chosen = int(loss.argmin())
        order.append(chosen)
        residual -= x[:, chosen]
        path.append(float(np.sqrt(weights @ residual**2 / weights.sum())))

    dest.mkdir()
    result = {
        "pass": True, "split": "rank",
        "provenance": {"group_images": sorted(counts), "source": str(SOURCE.relative_to(AUDIT.parent.parent))},
        "source_hashes": {p.name: sha256(p) for p in (result_file, records_file)},
        "decision": {"kind": "rank_inputs", "readout": READOUT, "contrast": "vertical_phase",
                     "ranking": {"order": order, "method": "greedy fixed-coefficient residual reduction"}},
        "rank_group_rmse_by_size": path,
    }
    with (dest / "result.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(f"Ranked {len(order)} inputs on {len(rows)} saved rank cells. First 16: {order[:16]}")
    print(f"Saved {dest / 'result.json'}")


if __name__ == "__main__":
    main()
