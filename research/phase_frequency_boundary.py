"""Probe whether the fixed early-channel replay predicts a left/right frequency boundary."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import phase_early_channels as early
from phase_combined_replay import STEM, BLOCK1, partial_gate
from phase_engine import score, store
from phase_engine.device import backend, make_detector


LAYOUTS = ((48, 24), (24, 48), (48, 48), (24, 24))
SEAM_PX = 8


def boundary_grid(stimulus, phases, periods):
    name = f"boundary_{periods[0]}_{periods[1]}"
    pair = {"name": name, "a": {"angle": 90, "period": 48}, "b": {"angle": 90, "period": 24}}
    # Share the left and right carrier phases across all four layouts.
    grid = early.grid_for(stimulus, phases, pair)
    x = torch.arange(2 * stimulus["radius"]) - stimulus["radius"] + 0.5
    right = (1 - torch.cos(math.pi * (x / SEAM_PX + 0.5).clamp(0, 1))) / 2
    fields = {}
    for cond in grid["grid"]:
        for arm, mask, period in zip(("a", "b"), (1 - right, right), periods, strict=True):
            key = f"{arm}:{cond[f'{arm}_key']}"
            cond[f"{arm}_key"] = key
            if key not in fields:
                fields[key] = grid["fam"].field({**cond[arm], "period": period}) * mask
    grid["fields"] = fields
    grid["keys"] = sorted(fields)
    indices = {key: i for i, key in enumerate(grid["keys"], 1)}
    grid["ia"] = [indices[c["a_key"]] for c in grid["grid"]]
    grid["ib"] = [indices[c["b_key"]] for c in grid["grid"]]
    if early.clip_bound(grid) > 0.5:
        raise SystemExit(f"{name}: insufficient pixel headroom")
    return grid


def predict(det, sites, run, image, cell, grid, ctx, batch):
    full = early.setkey("stem", range(16))
    variants = {full: ("stem", list(range(16)))}
    pc, (control, _, state) = early.predict_cell(det, sites, grid, ctx, cell, variants, batch)
    compact = partial_gate(sites, state, BLOCK1, tuple(cell)).tolist()
    del state
    for arm, value in zip(pc["arms"], compact, strict=True):
        arm["pred"]["compact"] = store.f32(value)
    filename, digest = run.seal_predictions(image, cell, {
        "image_id": image, "cell": cell,
        "arms": [{"id": arm["id"], "pred": arm["pred"]} for arm in pc["arms"]],
    })
    images = [early.unclipped(grid["fam"].compose(control, tuple(cell),
              [grid["fields"][cond["a_key"]], grid["fields"][cond["b_key"]]])) for cond in grid["grid"]]
    gate = det.forward(images, batch)["gate"][:, cell[0], cell[1]].tolist()
    for arm, target in zip(pc["arms"], gate, strict=True):
        arm["target"] = store.f32(target)
    error = max(abs(arm["pred"][full] - arm["target"]) for arm in pc["arms"])
    return {"arms": pc["arms"], "full_error": error, "predictions_file": filename, "predictions_sha256": digest}


def summarize(shards, config, interval):
    rows, observed, predicted, controls = [], [], [], []
    for shard in shards:
        for cell in shard["cells"]:
            for cf, fc, cc, ff in zip(*[item["arms"] for item in cell["layouts"]], strict=True):
                params = {k: v for k, v in cf["params"].items() if k != "pair"}
                if any({k: v for k, v in arm["params"].items() if k != "pair"} != params for arm in (fc, cc, ff)):
                    raise SystemExit("Layout phases do not match")
                rows.append({"image": shard["image_id"]})
                observed.append(cf["target"] - fc["target"])
                predicted.append(cf["pred"]["compact"] - fc["pred"]["compact"])
                controls.append((cf["target"] + fc["target"] - cc["target"] - ff["target"]) / 2)
    observed, predicted, controls = (np.asarray(values) for values in (observed, predicted, controls))
    ids, null = score.per_image(observed ** 2, rows)
    _, mse = score.per_image((predicted - observed) ** 2, rows)
    _, signed_order = score.per_image(observed, rows)
    _, mixed_control = score.per_image(controls, rows)
    boot = np.random.default_rng(config["bootstrap_seed"]).integers(
        len(ids), size=(config["bootstrap_reps"], len(ids)))
    quantiles = [(1 - interval) * 50, (1 + interval) * 50]

    def estimate(values):
        return {"mean": float(values.mean()),
                "ci": np.percentile(values[boot].mean(axis=1), quantiles).tolist()}

    return {"images": len(ids), "matched_conditions": len(rows), "interval": interval,
            "signed_order_effect": estimate(signed_order), "order_energy": estimate(null),
            "order_mse_compact": estimate(mse), "order_mse_gain_over_zero": estimate(null - mse),
            "mixed_minus_same_frequency": estimate(mixed_control),
            "max_full_stem_error": max(layout["full_error"] for shard in shards
                                       for cell in shard["cells"] for layout in cell["layouts"])}


@torch.inference_mode()
def run(args):
    proto = early.load()
    path = args.frozen.resolve()
    frozen = early.load_frozen(path, proto)
    stimulus = frozen["stimulus"]
    grids = [boundary_grid(stimulus, frozen["phases"], periods) for periods in LAYOUTS]
    if args.check_geometry:
        print(f"Checked headroom for {len(grids)} layouts × {len(grids[0]['grid'])} matched conditions")
        return
    ids = frozen["image_ids"]
    cells = frozen["cells"]
    if args.smoke:
        ids, cells = ids[:1], cells[:1]
    manifest = {**early.identity(proto), "script_sha256": store.sha256(Path(__file__)),
                "partial_replay_sha256": store.sha256(Path(__file__).with_name("phase_combined_replay.py")),
                "frozen_sha256": store.sha256(path), "execution": backend(args.device),
                "stem": STEM, "block1": BLOCK1, "layouts": [list(x) for x in LAYOUTS],
                "seam_px": SEAM_PX, "image_ids": ids, "cells": cells, "smoke": args.smoke}
    output = early.open_run(store.RUNS / f"phase_frequency_boundary__{args.tag}", manifest)
    # Keep predictions for each layout separate even when image and cell coordinates match.
    prediction_runs = [early.open_run(output.dir / f"layout_{left}_{right}", manifest)
                       for left, right in LAYOUTS]
    det = make_detector(proto["measure"]["threads"], args.device)
    sites = early.Sites(det, 10)
    for index, iid in enumerate(ids, 1):
        if output.done(iid):
            continue
        ctx = {"raw": det.hinge.fb.image_tensor(det.model, det.coco, iid)}
        measured = []
        for cell in cells:
            layouts = [predict(det, sites, replay, iid, cell, grid, ctx, 8)
                       for replay, grid in zip(prediction_runs, grids, strict=True)]
            if max(item["full_error"] for item in layouts) > proto["measure"]["tolerance"]:
                raise SystemExit(f"Full restoration did not reproduce joint gates at {iid}, {cell}")
            measured.append({"cell": cell, "layouts": layouts})
        output.write_shard(iid, {"image_id": iid, "cells": measured})
        print(f"[{index}/{len(ids)}] {iid}", flush=True)
    shards = [store.read_json_gz(output.shards / f"image_{iid}.json.gz") for iid in ids]
    result = summarize(shards, proto["score"], frozen["rule"]["interval"])
    early.write_json(output.dir / "score.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=store.RUNS / "phase_early_channels__frozen__v1.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--tag", required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--check-geometry", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
