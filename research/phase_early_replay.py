"""Trace the phase error before block 2 using isolated grating responses."""
import argparse
import json
from pathlib import Path

import numpy as np

from phase_block2 import superpose
from phase_engine import score, store
from phase_engine.device import backend, make_detector
from phase_engine.engine import check_failures
from phase_engine.stimuli import TwoGrating, conditions
from phase_engine.taps import Capture, downstream


def measure(det, protocol, manifest, images):
    stim = manifest["stimulus"]
    grid = conditions(stim, manifest["phases"])
    specs = {c[f"{arm}_key"]: c[arm] for c in grid for arm in ("a", "b")}
    keys = sorted(specs)
    index = {key: i + 1 for i, key in enumerate(keys)}
    a, b = ([index[c[f"{arm}_key"]] for c in grid] for arm in ("a", "b"))
    family = TwoGrating(stim)
    fields = {key: family.field(specs[key]) for key in keys}
    block = det.circ.block
    batch = protocol["measure"]["batch"]
    col = manifest["readout_keys"].index("g229_pre")
    rows = []
    checks = {"isolated_gates": 0.0, "b1_prediction": 0.0, "stem_prediction": 0.0}
    for i, im in enumerate(images, 1):
        iid = im["image_id"]
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        ctx = {"image_id": iid, "raw": raw, "cache": {}}
        for cell_record in im["cells"]:
            cell = tuple(cell_record["cell"])
            r, c = cell
            ctrl = family.control_image(ctx, cell, None)
            singles = [ctrl] + [family.compose(ctrl, cell, [fields[key]]).clamp(0, 1) for key in keys]
            with Capture(block, ("stem_bn", "b0", "b1")) as capture:
                out = det.forward(singles, batch)
            maps = capture.stacked()
            del capture
            saved_isolated = {row["key"]: row["r"][col] for row in cell_record["isolated"]}
            for name, gate in zip(["control"] + keys, out["gate"][:, r, c].tolist(), strict=True):
                checks["isolated_gates"] = max(checks["isolated_gates"], abs(gate - saved_isolated[name]))
            predicted = {p["id"]: p["pred"] for p in cell_record["predictions"]["joints"]}
            targets = {p["id"]: p for p in cell_record["joint"]}
            for start in range(0, len(grid), batch):
                sl = slice(start, start + batch)
                ia, ib = a[sl], b[sl]
                variants = {
                    "additive_b1": superpose(maps["b1"], ia, ib),
                    "exact_block1": block[1](superpose(maps["b0"], ia, ib)),
                    "exact_stem_and_block1": block[1](block[0][2](superpose(maps["stem_bn"], ia, ib))),
                }
                gates = {name: downstream(det, "b1", state, batch=batch)["gate"][:, r, c].tolist()
                         for name, state in variants.items()}
                for j, cond in enumerate(grid[sl]):
                    cid = cond["id"]
                    saved = predicted[cid]
                    target = targets[cid]
                    for check, name, tap in (("b1_prediction", "additive_b1", "b1"),
                                             ("stem_prediction", "exact_stem_and_block1", "stem_bn")):
                        checks[check] = max(checks[check], abs(gates[name][j] - saved[f"tap:{tap}"][col]))
                    if target["clipped"]:
                        raise SystemExit("Unexpected clipping in the frozen grid")
                    rows.append({"image": iid, "cell": cell, "params": cond["params"], "target": target["r"][col],
                                 **{name: values[j] for name, values in gates.items()}})
        if max(checks.values()) > protocol["checks"]["tolerance"]:
            raise SystemExit(f"Saved predictions failed replay checks: {checks}")
        print(f"[{i}/{len(images)}] image {iid}, {len(rows)} arms", flush=True)
    return rows, checks


def summarize(rows):
    ref, keep = score.center(np.array([row["target"] for row in rows]), rows, score.group)
    if not keep.all():
        raise SystemExit("Incomplete phase profiles")
    result = {}
    previous = None
    for name in ("additive_b1", "exact_block1", "exact_stem_and_block1"):
        prediction = np.array([r[name] for r in rows])
        error, _ = score.center(prediction, rows, score.group)
        error -= ref
        _, mse = score.per_image(error ** 2, rows)
        item = {"r2": score.r2(error, ref), "mse": float(mse.mean())}
        if previous is not None:
            delta = mse - previous
            item.update(delta=float(delta.mean()), ci95=score.boot(delta, 5000, 20261201))
        previous = mse
        result[name] = item
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    man = json.loads((args.source / "manifest.json").read_text())
    protocol = store.load_protocol(man["protocol_path"])
    if store.sha256(protocol["_path"]) != man["protocol_sha256"]:
        raise SystemExit("Source protocol changed")
    if (man["split"] != "validation" or not man["frozen_sha256"]
            or not {"stem_bn", "b1"} <= set(man["taps"])
            or man["image_ids"] != store.vstore.split_ids(protocol, "validation")[0]):
        raise SystemExit("Expected the frozen validation grid with stem and b1 predictions")
    _, images = store.read_run(args.source, expected_ids=man["image_ids"])
    if any(check_failures(image, protocol["checks"]["tolerance"]) for image in images):
        raise SystemExit("Source checks failed")
    out = store.RUNS / f"phase_early_replay__{args.tag}"
    execution = backend("cuda")
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({
        "source": store.rel(args.source), "source_digest": store.digest_of_shards(args.source),
        "source_manifest_sha256": store.sha256(args.source / "manifest.json"),
        "image_ids": man["image_ids"], "execution": execution,
        "code_sha256": store.code_hashes(),
        "script_sha256": store.sha256(Path(__file__)),
        "superpose_sha256": store.sha256(Path(__file__).with_name("phase_block2.py")),
    }, indent=2) + "\n")
    det = make_detector(protocol["measure"]["threads"], "cuda")
    rows, checks = measure(det, protocol, man, images)
    if len(rows) != len(images) * len(man["cells"]) * man["conditions_per_cell"]:
        raise SystemExit("Incomplete grid")
    results = summarize(rows)
    by_contrast = {str(c): summarize([r for r in rows if r["params"]["contrast"] == c])
                   for c in man["stimulus"]["contrasts"]}
    store.write_json_gz(out / "rows.json.gz", rows)
    result = {"arms": len(rows), "checks": checks, "results": results, "by_contrast": by_contrast}
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
