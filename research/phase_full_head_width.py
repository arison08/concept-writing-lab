"""Replay the saved 24/48 px grid and measure level-0 type-5 box offsets."""
import argparse
from pathlib import Path

import numpy as np
import torch

import phase_early_channels as early
from phase_engine import score, store
from phase_engine.device import make_detector


SOURCE = store.RUNS / "phase_early_channels__validation__new_v1"
COMPACT = store.RUNS / "phase_combined_replay__v1"


def measure(det, grid, ref, compact, tolerance, batch):
    iid = ref["image_id"]
    if compact["image_id"] != iid:
        raise SystemExit("Compact replay image mismatch")
    ctx = {"raw": det.hinge.fb.image_tensor(det.model, det.coco, iid)}
    cells = []
    for saved, predicted in zip(ref["cells"], compact["cells"], strict=True):
        cell = tuple(saved["cell"])
        if saved["cell"] != predicted["cell"]:
            raise SystemExit("Compact replay cell mismatch")
        family = grid["fam"]
        control = family.control_image(ctx, cell, None)
        images = [control]
        for condition in grid["grid"]:
            fields = [grid["fields"][condition[key]] for key in ("a_key", "b_key")]
            images.append(early.unclipped(family.compose(control, cell, fields)))
        offsets, gates = [], []
        for start in range(0, len(images), batch):
            out = det.forward(images[start:start + batch], batch)
            idx, mapped = det.anchor_index(0, cell, 5)
            if mapped != cell:
                raise SystemExit("Anchor moved from the saved gate cell")
            offsets.extend(out["reg"][:, idx].tolist())
            gates.extend(out["gate"][:, cell[0], cell[1]].tolist())
        error = abs(gates[0] - saved["iso"]["control"])
        arms = []
        for cond, arm, pred, box, gate in zip(grid["grid"], saved["arms"], predicted["arms"],
                                             offsets[1:], gates[1:], strict=True):
            if cond["id"] != arm["id"] or cond["id"] != pred["id"] or arm["target"] != pred["target"]:
                raise SystemExit("Joint arm identity mismatch")
            error = max(error, abs(gate - arm["target"]))
            arms.append({"id": arm["id"], "params": arm["params"], "offsets": box,
                         "gate": gate, "compact_gate": pred["pred"]["combined"]})
        if not np.isfinite(error) or error > tolerance:
            raise SystemExit(f"Gate replay mismatch at {iid}, {cell}: {error:.3g}")
        cells.append({"cell": list(cell), "control_offsets": offsets[0], "control_gate": gates[0],
                      "gate_error": error, "arms": arms})
    return {"image_id": iid, "cells": cells}


def summarize(shards, coefficient, cfg):
    rows = []
    for shard in shards:
        for cell in shard["cells"]:
            base = np.clip(cell["control_gate"], 0, 6)
            for arm in cell["arms"]:
                full = arm["offsets"][2] - cell["control_offsets"][2]
                measured = coefficient * (np.clip(arm["gate"], 0, 6) - base)
                compact = coefficient * (np.clip(arm["compact_gate"], 0, 6) - base)
                rows.append({"image": shard["image_id"], "cell": tuple(cell["cell"]), "params": arm["params"],
                             "target": full, "pred": {"measured": measured, "compact": compact}})
    scorer = early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], 0.95)
    results = {}
    for key in ("measured", "compact"):
        pred = np.array([row["pred"][key] for row in rows])
        centered, _ = score.center(pred, rows, score.group)
        results[key] = {"phase_mse": dict(zip(("mean", "ci"), scorer.mean_ci(scorer.mse(key)))),
                        "phase_r2": dict(zip(("estimate", "ci"), scorer.r2(scorer.mse(key)))),
                        "phase_rms": float(np.sqrt(np.mean(centered ** 2))),
                        "phase_correlation": float(np.corrcoef(centered, scorer.ref)[0, 1])}
    return {"images": len(shards), "arms": len(rows), "interval": 0.95, "type5_dw_coefficient": coefficient,
            "full_head_phase_rms": float(np.sqrt(np.mean(scorer.ref ** 2))), "routes": results,
            "gate_error_max": max(c["gate_error"] for sh in shards for c in sh["cells"])}


@torch.inference_mode()
def run(args):
    proto = early.load()
    man, refs = early.load_measured(SOURCE)
    pair, = man["stimulus"]["pairs"]
    grid = early.grid_for(man["stimulus"], man["phases"], pair)
    if args.smoke:
        refs = refs[:1]
    ids = man["image_ids"][:len(refs)]
    manifest = {**early.identity(proto), "script_sha256": store.sha256(Path(__file__)),
                "source_digest": store.digest_of_shards(SOURCE), "compact_digest": store.digest_of_shards(COMPACT),
                "image_ids": ids, "cells": man["cells"], "device": "cpu", "smoke": args.smoke}
    target = early.open_run(store.RUNS / f"phase_full_head_width__{args.tag}", manifest)
    det = make_detector(proto["measure"]["threads"], "cpu")
    for i, (iid, ref) in enumerate(zip(ids, refs, strict=True), 1):
        if target.done(iid):
            continue
        if ref["image_id"] != iid or [c["cell"] for c in ref["cells"]] != man["cells"]:
            raise SystemExit("Source image or cells mismatch")
        compact = store.read_json_gz(COMPACT / "shards" / f"image_{iid}.json.gz")
        shard = measure(det, grid, ref, compact, proto["measure"]["tolerance"], 8)
        target.write_shard(iid, shard)
        print(f"[{i}/{len(ids)}] {iid}: max gate error {max(c['gate_error'] for c in shard['cells']):.3g}", flush=True)
    shards = [store.read_json_gz(target.shards / f"image_{iid}.json.gz") for iid in ids]
    coefficient = float(det.route_w[2])
    result = summarize(shards, coefficient, proto["score"])
    early.write_json(target.dir / "score.json", result)
    print(f"Saved {store.rel(target.dir / 'score.json')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke != args.tag.startswith("smoke"):
        parser.error("Use a smoke-prefixed tag only for smoke runs")
    run(args)


if __name__ == "__main__":
    main()
