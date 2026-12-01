"""Exploratory two-site channel restoration on saved 24/48 px targets."""
import argparse
import json
from pathlib import Path

import torch

import phase_early_channels as early
from phase_circuit_search import attach_targets
from phase_engine import store
from phase_engine.device import backend, make_detector


STEM = [1, 3, 14, 15]
BLOCK1 = [3, 15]


def partial_gate(sites, state, channels, cell):
    stem = sites.state(state, "stem", STEM)
    results = []
    for h, additive in zip(stem.split(sites.chunk), state["base_dw"].split(sites.chunk), strict=True):
        dw = additive
        if channels:
            exact = sites.dw(h)
            dw = additive.clone()
            dw[:, channels] = exact[:, channels]
        results.append(sites.from_b1(sites.proj(dw) + h, cell))
    return torch.cat(results)


@torch.inference_mode()
def run(args):
    source = args.source.resolve()
    proto = early.load()
    man, refs = early.load_measured(source)
    if man["stage"] != "measure_new" or man["smoke"]:
        raise SystemExit("Expected the completed 24/48 px validation measurement")
    frozen_path = store.REPO / man["frozen"]
    if store.sha256(frozen_path) != man["frozen_sha256"]:
        raise SystemExit("Frozen manifest changed")
    frozen = early.load_frozen(frozen_path, proto)
    pair, = man["stimulus"]["pairs"]
    grid = early.grid_for(man["stimulus"], man["phases"], pair)
    labels = {
        "additive": early.setkey("block1", []),
        "stem_only": "stem_only",
        "stem_with_native_block1": early.setkey("stem", STEM),
        "block1_only": early.setkey("block1", BLOCK1),
        "combined": "combined",
        "full": early.setkey("stem", range(proto["sites"]["channels"])),
    }
    replay = {labels["stem_with_native_block1"]: ("stem", STEM),
              labels["full"]: ("stem", list(range(proto["sites"]["channels"])))}
    manifest = {
        "source": store.rel(source), "source_digest": store.digest_of_shards(source),
        "source_manifest_sha256": store.sha256(source / "manifest.json"),
        "script_sha256": store.sha256(Path(__file__)), **early.identity(proto),
        "execution": backend(args.device), "stem": STEM, "block1": BLOCK1,
        "image_ids": man["image_ids"], "cells": man["cells"],
    }
    output = early.open_run(store.RUNS / f"phase_combined_replay__{args.tag}", manifest)
    if not all(output.done(iid) for iid in man["image_ids"]):
        det = make_detector(proto["measure"]["threads"], args.device)
        sites = early.Sites(det, 10)
        tol = proto["measure"]["tolerance"]
        for index, (iid, ref) in enumerate(zip(man["image_ids"], refs, strict=True), 1):
            if output.done(iid):
                continue
            if ref["image_id"] != iid or [c["cell"] for c in ref["cells"]] != man["cells"]:
                raise SystemExit("Reference image or cells differ from manifest")
            ctx = {"image_id": iid, "raw": det.hinge.fb.image_tensor(det.model, det.coco, iid), "cache": {}}
            cells = []
            for saved in ref["cells"]:
                pc, (_, _, state) = early.predict_cell(det, sites, grid, ctx, saved["cell"], replay, 8)
                for label, channels in (("stem_only", []), ("combined", BLOCK1)):
                    values = partial_gate(sites, state, channels, tuple(saved["cell"])).tolist()
                    for arm, value in zip(pc["arms"], values, strict=True):
                        arm["pred"][label] = store.f32(value)
                del state
                attach_targets(pc, saved, dict.fromkeys(labels.values()), tol)
                for arm in pc["arms"]:
                    arm["pred"] = {key: arm["pred"][key] for key in labels.values()}
                cells.append(pc)
            output.write_shard(iid, {"image_id": iid, "cells": cells})
            print(f"[{index}/{len(refs)}] {iid}", flush=True)

    rows = early.rows_of([store.read_json_gz(output.shards / f"image_{iid}.json.gz") for iid in man["image_ids"]])
    if len(rows) != len(refs) * len(man["cells"]) * len(grid["grid"]):
        raise SystemExit("Incomplete replay grid")
    cfg = proto["score"]
    level = frozen["rule"]["interval"]
    scorer = early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], level)
    mse = {name: scorer.mse(key) for name, key in labels.items()}
    stats = {name: scorer.stats(values, mse["additive"], mse["full"]) for name, values in mse.items()}
    gain = scorer.stats(mse["combined"], mse["stem_only"], mse["full"])
    result = {"images": len(refs), "arms": len(rows), "interval": level,
              "conditions": stats, "combined_vs_stem_only": gain,
              "combined_vs_stem_with_native_block1": scorer.stats(
                  mse["combined"], mse["stem_with_native_block1"], mse["full"])}
    (output.dir / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Saved {store.rel(output.dir / 'score.json')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
