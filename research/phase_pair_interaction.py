"""Measure the block 1 channel 3 × 15 interaction from saved gate predictions."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import phase_early_channels as early
from phase_engine import score, store


def analyze(source):
    manifest, shards = early.load_measured(source)
    if manifest["smoke"] or manifest["stage"] not in {"measure_prior", "measure_new"}:
        raise SystemExit(f"{source}: expected a full early-channel validation run")
    frozen_path = store.REPO / manifest["frozen"]
    if store.sha256(frozen_path) != manifest["frozen_sha256"]:
        raise SystemExit(f"{source}: freeze hash mismatch")
    proto = early.load()
    frozen = early.load_frozen(frozen_path, proto)
    rows = early.rows_of(shards)
    pair, = manifest["stimulus"]["pairs"]
    grid = early.grid_for(manifest["stimulus"], manifest["phases"], pair)["grid"]
    if len(rows) != len(manifest["image_ids"]) * len(manifest["cells"]) * len(grid):
        raise SystemExit(f"{source}: incomplete arm grid")

    keys = {name: early.setkey("block1", channels) for name, channels in
            (("empty", []), ("only_3", [3]), ("only_15", [15]), ("pair", [3, 15]))}
    gate = {name: np.array([row["pred"][key] for row in rows]) for name, key in keys.items()}
    additive = gate["only_3"] + gate["only_15"] - gate["empty"]
    interaction = gate["pair"] - additive
    cfg = proto["score"]
    level = frozen["rule"]["interval"]
    scorer = early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], level)
    centered, _ = score.center(interaction, rows, score.group)
    centered_additive, _ = score.center(additive, rows, score.group)
    additive_error = centered_additive - scorer.ref
    _, additive_mse = score.per_image(additive_error ** 2, rows)

    def estimate(values):
        return dict(zip(("mean", "ci"), scorer.mean_ci(values)))

    def rms(values):
        _, energy = score.per_image(values ** 2, rows)
        mean, interval = scorer.mean_ci(energy)
        return {"rms": float(np.sqrt(mean)), "ci": np.sqrt(interval).tolist()}

    profiles = defaultdict(list)
    for row, raw, phase_centered in zip(rows, interaction, centered, strict=True):
        p = row["params"]
        key = (p["contrast"], p["phase_a8"], p["rel8"])
        profiles[key].append((raw, phase_centered))
    bins = []
    for (contrast, phase_a, relative_phase), values in sorted(profiles.items()):
        raw, phase_centered = np.asarray(values).T
        bins.append({"contrast": contrast, "phase_a8": phase_a, "rel8": relative_phase,
                     "arms": len(values), "mean_interaction": float(raw.mean()),
                     "mean_centered_interaction": float(phase_centered.mean()),
                     "centered_interaction_rms": float(np.sqrt(np.mean(phase_centered ** 2)))})

    centered_pair_change, _ = score.center(gate["pair"] - gate["empty"], rows, score.group)
    pair_mse = scorer.mse(keys["pair"])
    periods = [pair[arm]["period"] for arm in ("a", "b")]
    return {
        "source": store.rel(source), "periods_px": periods, "images": len(scorer.ids),
        "arms": len(rows), "interval": level, "interaction": rms(interaction),
        "phase_centered_interaction": rms(centered),
        "phase_centered_pair_change": rms(centered_pair_change),
        "phase_mse": {**{name: estimate(scorer.mse(key)) for name, key in keys.items()},
                      "additive_singletons": estimate(additive_mse)},
        "mse_reduction_from_interaction": estimate(additive_mse - pair_mse),
        "phase_profile": bins,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} exists. Choose a fresh output path.")
    results = [analyze(source.resolve()) for source in args.source]
    args.out.mkdir(parents=True)
    (args.out / "score.json").write_text(json.dumps(results, indent=2) + "\n")
    profile = [{"periods_px": "/".join(map(str, result["periods_px"])), **row}
               for result in results for row in result["phase_profile"]]
    with (args.out / "phase_profile.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(profile[0]))
        writer.writeheader()
        writer.writerows(profile)
    for result in results:
        gain = result["mse_reduction_from_interaction"]
        print(f'{result["periods_px"]} px: centered interaction RMS '
              f'{result["phase_centered_interaction"]["rms"]:.6g}, '
              f'paired phase MSE reduction {gain["mean"]:.6g} '
              f'[{gain["ci"][0]:.6g}, {gain["ci"][1]:.6g}]')
    print(f"Saved {args.out / 'score.json'} and {args.out / 'phase_profile.csv'}")


if __name__ == "__main__":
    main()
