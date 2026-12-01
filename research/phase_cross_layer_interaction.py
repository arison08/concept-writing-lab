"""Score the stem × block 1 factorial contrast from saved combined replay shards."""
import argparse
import json
from pathlib import Path

import numpy as np

import phase_early_channels as early
from phase_engine import score, store


def analyze(source):
    manifest = json.loads((source / "manifest.json").read_text())
    saved = json.loads((source / "score.json").read_text())
    shards = [store.read_json_gz(source / "shards" / f"image_{iid}.json.gz")
              for iid in manifest["image_ids"]]
    for iid, shard in zip(manifest["image_ids"], shards, strict=True):
        if shard["image_id"] != iid or [cell["cell"] for cell in shard["cells"]] != manifest["cells"]:
            raise SystemExit("Shard image or cells differ from the manifest")
    rows = early.rows_of(shards)
    if len(rows) != saved["arms"]:
        raise SystemExit("Saved arm count differs from the replay score")
    config = early.load()["score"]
    scorer = early.Scorer(rows, config["bootstrap_reps"], config["bootstrap_seed"], saved["interval"])
    keys = {
        "additive": early.setkey("block1", []),
        "stem_only": "stem_only",
        "block1_only": early.setkey("block1", manifest["block1"]),
        "combined": "combined",
    }
    gates = {}
    for name, key in keys.items():
        if not np.isclose(scorer.mse(key).mean(), saved["conditions"][name]["mse"], rtol=1e-10, atol=1e-14):
            raise SystemExit(f"{name}: could not reproduce the saved MSE")
        gates[name] = np.array([row["pred"][key] for row in rows])

    additive_prediction = gates["stem_only"] + gates["block1_only"] - gates["additive"]
    interaction = gates["combined"] - additive_prediction
    centered_additive, _ = score.center(additive_prediction, rows, score.group)
    centered_interaction, _ = score.center(interaction, rows, score.group)
    _, additive_mse = score.per_image((centered_additive - scorer.ref) ** 2, rows)
    _, interaction_energy = score.per_image(centered_interaction ** 2, rows)
    combined_mse = scorer.mse(keys["combined"])

    def estimate(values):
        return dict(zip(("mean", "ci"), scorer.mean_ci(values)))

    energy, limits = scorer.mean_ci(interaction_energy)
    return {
        "source": store.rel(source), "source_digest": store.digest_of_shards(source),
        "images": len(scorer.ids), "arms": len(rows), "interval": saved["interval"],
        "stem_channels": manifest["stem"], "block1_channels": manifest["block1"],
        "separate_effects_mse": estimate(additive_mse),
        "combined_mse": estimate(combined_mse),
        "mse_reduction_from_interaction": estimate(additive_mse - combined_mse),
        "phase_centered_interaction_rms": {"value": float(np.sqrt(energy)), "ci": np.sqrt(limits).tolist()},
        "mse_fraction_removed": float(1 - combined_mse.mean() / additive_mse.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.source.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    early.write_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
