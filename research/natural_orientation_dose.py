"""Evaluate a fixed dose series on the top quartile of matched natural texture strength."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch

from natural_orientation_attenuation import ARM_NAMES, run, score
from channel229_hinge_fresh import AUDIT, ci, sha256


SOURCE = AUDIT / "natural_orientation_attenuation_v1.json"
DOSES = (0.5, 1.0, 2.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    stem = AUDIT / f"natural_orientation_dose_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    source = json.loads(SOURCE.read_text())
    if len(source["rows"]) != 736 or len(source["image_ids"]) != 46:
        raise ValueError("Unexpected source population")
    # Rank only by the pixel-edit strength recorded before measuring detector responses.
    selected = sorted(source["rows"], key=lambda r: (-r["arms"]["horizontal"]["rms"], r["image_id"], r["cell"]))
    selected = selected[:len(selected) // 4]
    cells = defaultdict(list)
    old = {}
    for row in selected:
        cell = tuple(row["cell"])
        cells[row["image_id"]].append(cell)
        old[row["image_id"], cell] = row
    ids = sorted(cells)
    torch.set_num_threads(2)
    all_doses = {}
    previous = None
    for dose in DOSES:
        print(f"Starting {dose:g}×", flush=True)
        rows, checks = run(ids, cells_by_image=cells, dose=dose)
        assert len(rows) == len(selected)
        if dose == 1.0:
            checks["saved_1x_response_max_abs"] = max(
                abs(a - b)
                for row in rows for arm in ARM_NAMES
                for a, b in zip(row["arms"][arm]["values"], old[row["image_id"], tuple(row["cell"])]["arms"][arm]["values"])
            )
            if checks["saved_1x_response_max_abs"] > 1e-4:
                raise ValueError("1× does not reproduce the original run")
        amplitude = np.array([r["arms"]["horizontal"]["rms"] for r in rows])
        if previous is not None and np.any(amplitude + 1e-8 < previous):
            raise ValueError("Dose ordering violated")
        previous = amplitude
        energy = [float(np.mean([r["arms"][arm]["relative_band_energy_change"][i] for r in rows]))
                  for i, arm in enumerate(ARM_NAMES)]
        all_doses[str(dose)] = {"mean_rms": float(amplitude.mean()), "retained_dose_fraction": float(np.mean(
            [r["arms"]["horizontal"]["rms"] / (dose * old[r["image_id"], tuple(r["cell"])]["arms"]["horizontal"]["rms"])
             for r in rows])),
            "target_energy_change": energy, "checks": checks, "scores": score(rows, ids), "rows": rows}
    lines = [
        f"# Matched natural orientation dose sweep ({args.tag})", "",
        f"{len(selected)} top-quartile cells from {len(ids)} previously evaluated images.",
        "Cell selection used only the available matched pixel RMS. This is a follow-up on the same image records.",
        "Each edit arm has matched RMS. The 2× dose is capped at the shared no-clipping limit.",
        "Primary contrast is horizontal minus vertical input-53 activation. Negative favors the orientation-removal hypothesis.",
        "[4000:5000] stayed sealed.", "",
        "| Dose | Mean RMS | Horizontal / vertical target energy change | Input 53 | Width via 229 | Full width, direct |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dose, out in all_doses.items():
        energy = " / ".join(f"{v:+.1%}" for v in out["target_energy_change"])
        metrics = [ci(out["scores"][m]["horizontal_minus_vertical"])
                   for m in ("input53", "width_via229", "head_width_direct")]
        lines.append("| " + " | ".join([dose, f"{out['mean_rms']:.5f}", energy, *metrics]) + " |")
    lines += ["", "Intervals use paired bootstrap resampling by image.",
              f"Saved 1× response check {all_doses['1.0']['checks']['saved_1x_response_max_abs']:.2e} maximum absolute error.",
              f"Mean achieved fraction of the nominal 2× edit {all_doses['2.0']['retained_dose_fraction']:.1%}."]
    with jf.open("x") as f:
        json.dump({"source_sha256": sha256(SOURCE), "image_ids": ids, "doses": all_doses}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
