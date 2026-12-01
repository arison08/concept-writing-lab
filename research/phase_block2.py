"""Replay saved gratings and isolate where block 2 adds phase dependence."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from phase_engine import score, store
from phase_engine.device import backend, make_detector
from phase_engine.engine import check_failures
from phase_engine.stimuli import TwoGrating, conditions
from phase_engine.taps import Capture, downstream


def superpose(tensor, a, b):
    return tensor[a] + tensor[b] - tensor[:1]


def replay(det, manifest, protocol, images):
    """Predict using isolated arms, then verify with a joint replay."""
    batch = protocol["measure"]["batch"]
    stim = manifest["stimulus"]
    grid = conditions(stim, manifest["phases"])
    specs = {c[f"{arm}_key"]: c[arm] for c in grid for arm in ("a", "b")}
    keys = sorted(specs)
    index = {key: i + 1 for i, key in enumerate(keys)}
    a, b = ([index[c[f"{arm}_key"]] for c in grid] for arm in ("a", "b"))
    family = TwoGrating(stim)
    fields = {key: family.field(specs[key]) for key in keys}
    feature_block = det.circ.block
    block = feature_block[2]
    expand, spatial, project = block.block
    if block.use_res_connect or not all(isinstance(layer[-1], torch.nn.ReLU) for layer in (expand, spatial)):
        raise SystemExit("Unexpected block 2 architecture")
    gate_col = manifest["readout_keys"].index("g229_pre")
    rows = []
    checks = {"isolated": 0.0, "joint": 0.0, "projection": 0.0, "joint_b1": 0.0}
    saved_taps = {name: f"tap:{tap}" for name, tap in (("b2_additive", "b2"), ("both_relus", "b1"))
                  if tap in manifest["taps"]}
    checks.update(dict.fromkeys(saved_taps, 0.0))
    for i, image in enumerate(images, 1):
        iid = image["image_id"]
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        ctx = {"image_id": iid, "raw": raw, "cache": {}}
        for cell_record in image["cells"]:
            cell = tuple(cell_record["cell"])
            r, c = cell
            ctrl = family.control_image(ctx, cell, None)
            singles = [ctrl] + [family.compose(ctrl, cell, [fields[key]]).clamp(0, 1) for key in keys]
            with Capture(feature_block, ("b1", "b2")) as capture:
                out = det.forward(singles, batch)
            maps = capture.stacked()
            del capture
            x = maps["b1"]
            expanded = torch.cat([expand(part) for part in x.split(batch)])
            spatial_out = torch.cat([spatial(part) for part in expanded.split(batch)])
            baseline = superpose(maps["b2"], a, b)
            values = {"b2_additive": [], "depthwise_relu": [], "both_relus": []}
            for offset in range(0, len(grid), batch):
                sl = slice(offset, offset + batch)
                ia, ib = a[sl], b[sl]
                projection_check = project(superpose(spatial_out, ia, ib))
                checks["projection"] = max(checks["projection"],
                                           float((projection_check - baseline[sl]).abs().max()))
                variants = {
                    "b2_additive": baseline[sl],
                    "depthwise_relu": project(spatial(superpose(expanded, ia, ib))),
                    "both_relus": block(superpose(x, ia, ib)),
                }
                for name, value in variants.items():
                    values[name].extend(downstream(det, "b2", value, batch=batch)["gate"][:, r, c].tolist())
            del maps, x, expanded, spatial_out, baseline, variants
            isolated = {row["key"]: row["r"][gate_col] for row in cell_record["isolated"]}
            checks["isolated"] = max(checks["isolated"], max(
                abs(now - isolated[key]) for key, now in zip(["control"] + keys, out["gate"][:, r, c].tolist())))
            saved = {p["id"]: p["pred"] for p in cell_record["predictions"]["joints"]}
            targets = {p["id"]: p for p in cell_record["joint"]}
            joint_images = [family.compose(ctrl, cell, [fields[cond["a_key"]], fields[cond["b_key"]]]).clamp(0, 1)
                            for cond in grid]
            with Capture(feature_block, ("b1",)) as joint_capture:
                joint_gates = det.forward(joint_images, batch)["gate"][:, r, c].tolist()
            joint_b1 = joint_capture.stacked()["b1"]
            del joint_capture
            joint_replay = downstream(det, "b1", joint_b1, batch=batch)["gate"][:, r, c].tolist()
            checks["joint_b1"] = max(checks["joint_b1"], max(
                abs(replayed - measured) for replayed, measured in zip(joint_replay, joint_gates, strict=True)))
            for j, cond in enumerate(grid):
                cid = cond["id"]
                target = targets[cid]
                gate = target["r"][gate_col]
                checks["joint"] = max(checks["joint"], abs(joint_gates[j] - gate))
                for name, tap in saved_taps.items():
                    checks[name] = max(checks[name], abs(values[name][j] - saved[cid][tap][gate_col]))
                if not target["clipped"]:
                    rows.append({"image": iid, "cell": cell, "params": cond["params"], "target": gate,
                                 "joint_b1": joint_replay[j],
                                 **{name: values[name][j] for name in values}})
        if max(checks.values()) > protocol["checks"]["tolerance"]:
            raise SystemExit(f"Replay check failed after image {iid}: {checks}")
        print(f"[{i}/{len(images)}] image {iid}, {len(rows)} arms, max error {max(checks.values()):.2e}", flush=True)
    return rows, checks


def summarize(rows):
    target = np.array([row["target"] for row in rows])
    reference, keep = score.center(target, rows, score.group)
    if not keep.all():
        raise SystemExit("Incomplete relative-phase profiles")
    results = {}
    previous = None
    for name in ("b2_additive", "depthwise_relu", "both_relus", "joint_b1"):
        pred = np.array([row[name] for row in rows])
        centered, _ = score.center(pred, rows, score.group)
        squared = (centered - reference) ** 2
        _, mse = score.per_image(squared, rows)
        result = {"r2": score.r2(centered - reference, reference), "mse": float(mse.mean())}
        if previous is not None:
            change = mse - previous
            result.update(delta=float(change.mean()), ci95=score.boot(change, 5000, 20261201))
        results[name] = result
        previous = mse
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--frozen", type=Path, help="Required for validation image transfer")
    args = parser.parse_args()
    man = json.loads((args.source / "manifest.json").read_text())
    protocol = store.load_protocol(man["protocol_path"])
    if (man["phase_set"], man.get("execution", {}).get("device")) != ("unseen", "cuda"):
        raise SystemExit("Expected a CUDA run of the frozen phase grid")
    if man["split"] != "discovery":
        if man["split"] != "validation" or args.smoke or args.frozen is None or "transfer" not in protocol:
            raise SystemExit("Validation requires the full frozen transfer protocol")
        frozen = json.loads(args.frozen.read_text())
        if (man["frozen_sha256"] != store.sha256(args.frozen)
                or frozen["image_ids"] != man["image_ids"]
                or protocol["transfer"]["script_sha256"] != store.sha256(Path(__file__))):
            raise SystemExit("Transfer freeze mismatch")
    if store.sha256(protocol["_path"]) != man["protocol_sha256"]:
        raise SystemExit("Source protocol hash mismatch")
    if man["image_ids"] != store.vstore.split_ids(protocol, man["split"])[0]:
        raise SystemExit("Source images differ from the declared cohort")
    _, images = store.read_run(args.source, expected_ids=man["image_ids"])
    if any(check_failures(image, protocol["checks"]["tolerance"]) for image in images):
        raise SystemExit("Saved numerical checks failed")
    by_id = {image["image_id"]: image for image in images}
    selected_ids = man["image_ids"][:2] if args.smoke else man["image_ids"]
    selected = [by_id[iid] for iid in selected_ids]
    out = store.RUNS / f"phase_block2__{args.tag}"
    out.mkdir()
    device = backend("cuda")
    (out / "manifest.json").write_text(json.dumps({
        "source": store.rel(args.source), "source_manifest": store.sha256(args.source / "manifest.json"),
        "source_digest": store.digest_of_shards(args.source), "script": store.sha256(Path(__file__)),
        "code_sha256": store.code_hashes(), "backend": device, "smoke": args.smoke,
        "image_ids": selected_ids,
    }, indent=2) + "\n")
    det = make_detector(protocol["measure"]["threads"], "cuda")
    rows, checks = replay(det, man, protocol, selected)
    result = summarize(rows)
    by_pair = {name: summarize([row for row in rows if row["params"]["pair"] == name])
               for name in sorted({row["params"]["pair"] for row in rows})}
    verdict = None
    if man["split"] == "validation":
        expected = len(man["image_ids"]) * len(man["cells"]) * man["conditions_per_cell"]
        if len(rows) != expected:
            raise SystemExit(f"Expected {expected} unclipped arms, got {len(rows)}")
        bar = protocol["transfer"]["phase_profile_r2_bar"]
        verdict = {
            "depthwise_improves": result["depthwise_relu"]["ci95"][1] < 0,
            "expansion_adds_improvement": result["both_relus"]["ci95"][1] < 0,
            "phase_profile_meets_bar": result["both_relus"]["r2"] >= bar,
        }
        verdict["passed"] = all(verdict.values())
    store.write_json_gz(out / "rows.json.gz", rows)
    (out / "result.json").write_text(json.dumps({"arms": len(rows), "checks": checks, "results": result, "by_pair": by_pair, "verdict": verdict}, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
