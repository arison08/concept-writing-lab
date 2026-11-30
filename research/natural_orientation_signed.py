"""Compare signed texture doses on the windows from the completed attenuation sweep."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from natural_orientation_attenuation import ARM_NAMES, METRICS, run


SOURCE = hinge.AUDIT / "natural_orientation_dose_v1.json"
DOSES = (0.5, 1.0, 2.0)


def key(row):
    return row["image_id"], tuple(row["cell"])


def score_symmetry(added, removed, ids):
    draws = np.random.default_rng(hinge.BOOT_SEED).integers(0, len(ids), (hinge.BOOT_REPS, len(ids)))
    scores = {}
    for index, metric in enumerate(METRICS):
        groups = defaultdict(list)
        for plus in added:
            minus = removed[key(plus)]
            for arm in ARM_NAMES:
                a, b = [row["arms"][arm]["values"][index] for row in (plus, minus)]
                for term, val in (("add", a), ("remove", b), ("odd", (a-b)/2), ("even", (a+b)/2)):
                    groups[f"{arm}:{term}"].append((plus["image_id"], val))
            for term in ("add", "remove", "odd", "even"):
                h = groups[f"horizontal:{term}"][-1][1]
                v = groups[f"vertical:{term}"][-1][1]
                groups[f"horizontal_minus_vertical:{term}"].append((plus["image_id"], h-v))
        scores[metric] = {name: hinge._boot(hinge._per_image(values), ids, draws)
                          for name, values in groups.items()}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    stem = hinge.AUDIT / f"natural_orientation_signed_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    source = json.loads(SOURCE.read_text())
    ids = sorted(source["image_ids"])
    cells = defaultdict(list)
    for row in source["doses"]["1.0"]["rows"]:
        iid, cell = key(row)
        cells[iid].append(cell)
    if len(ids) != 38 or sum(map(len, cells.values())) != 184 or set(cells) != set(ids):
        raise ValueError("Unexpected saved dose population")

    torch.set_num_threads(2)
    data = {}
    for dose in DOSES:
        print(f"Adding {dose:g}×", flush=True)
        rows, checks = run(ids, cells_by_image=cells, dose=-dose)
        removed = {key(row): row for row in source["doses"][str(dose)]["rows"]}
        if len(rows) != len(removed) or {key(r) for r in rows} != removed.keys():
            raise ValueError("Added and removed doses cover different windows")
        checks["add_remove_rms_mismatch"] = max(
            abs(r["arms"][arm]["rms"] - removed[key(r)]["arms"][arm]["rms"])
            for r in rows for arm in ARM_NAMES
        )
        if checks["add_remove_rms_mismatch"] > 1e-7:
            raise ValueError("Added and removed doses were not matched")
        data[str(dose)] = {"checks": checks, "scores": score_symmetry(rows, removed, ids), "addition_rows": rows,
                           "mean_target_energy_increase": {
                               arm: float(np.mean([r["arms"][arm]["relative_band_energy_change"][i] for r in rows]))
                               for i, arm in enumerate(ARM_NAMES)}}
    lines = [
        f"# Signed natural orientation dose sweep ({args.tag})", "",
        "184 texture-rich windows on 38 previously evaluated images. Removal results are reused from the saved run.",
        "Adds the exact signed opposite of the removal perturbation, with the same per-pair RMS and RGB headroom.",
        "Odd = (add − remove)/2, the symmetric directional component. Even = (add + remove)/2, the deviation from symmetry.",
        "Intervals are paired image bootstraps. [4000:5000] stayed sealed.",
        "", "| Dose | Input-53 readout | Addition | Removal | Odd | Even |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dose, result in data.items():
        for arm in (*ARM_NAMES, "horizontal_minus_vertical"):
            metrics = [hinge.ci(result["scores"]["input53"][f"{arm}:{term}"])
                       for term in ("add", "remove", "odd", "even")]
            lines.append("| " + " | ".join([dose, arm, *metrics]) + " |")
    for metric in ("width_via229", "head_width_via53", "head_width_direct"):
        s = data["2.0"]["scores"][metric]
        lines.append(f"\n2× {metric}, horizontal minus vertical, addition "
                     f"{hinge.ci(s['horizontal_minus_vertical:add'])}, removal "
                     f"{hinge.ci(s['horizontal_minus_vertical:remove'])}.")
    lines.append("\nMean target-band energy increases by arm and dose " +
                 str({dose: result["mean_target_energy_increase"] for dose, result in data.items()}) + ".")
    with jf.open("x") as f:
        json.dump({"source_sha256": hinge.sha256(SOURCE), "image_ids": ids, "doses": data}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
