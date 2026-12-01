"""Evaluate the frozen shared-headroom natural surround and shuffle comparison."""

import argparse
import json
from pathlib import Path

import torch

import block89_transfer as transfer
import natural_surround_controls as controls
from natural_surround_headroom_gate import assess, manifest as pixel_manifest
from se_gain_runner.analysis import summarize
from spatial_trace_runner import measure, store

PIXELS = controls.OUT / "headroom_gate__v1"
KEYS = ("x53", "L0t5:dw", "route229_dw", "L0t5:person_margin", "x72")
EXPOSURE = ("The original unscaled natural arm was measured and reported on these images. "
            "The redesigned shuffle and shared-headroom pair are evaluated here under a fixed pixel gate.")


def plan():
    frozen = json.loads((PIXELS / "manifest.json").read_text())
    result = json.loads((PIXELS / "result.json").read_text())
    if frozen != pixel_manifest() or result["manifest_sha256"] != store.sha256(PIXELS / "manifest.json"):
        raise SystemExit("Pixel manifest differs from the current implementation or result")
    ids, cells = frozen["image_ids"], frozen["cells"]
    rows = result["rows"]
    expected = {(iid, tuple(c)) for iid in ids for c in cells}
    if len(rows) != len(expected) or {(r["image_id"], tuple(r["cell"])) for r in rows} != expected:
        raise SystemExit("Incomplete or duplicate pixel coverage")
    picked = [r for r in rows if r["accepted"] is not None]
    if len(picked) / len(rows) < frozen["config"]["bars"]["min_pass_fraction"]:
        raise SystemExit("The pixel gate failed")
    hashes = transfer.code_hashes() | frozen["hashes"]
    hashes[store.rel(Path(__file__))] = store.sha256(__file__)
    return dict(image_ids=ids, cells=cells, accepted_cells=len(picked),
                pixel_result_sha256=store.sha256(PIXELS / "result.json"), code_sha256=hashes,
                exposure=EXPOSURE, primary="natural minus shuffled intact clamped x53 interaction",
                secondary="intact full type-5 width, route, person margin and x72; reset contrast separately",
                bootstrap=dict(reps=5000, seed=20261201, unit="image")), rows


def cell_test(ctx, grid, image, cell, row, keys, seed):
    att = row["attempts"][row["accepted"]]
    w, native = grid.texture(image, cell, "nat", controls.CONFIG["contrast"], seed)
    _, mask = grid.masks()
    shuffled = controls.annulus_matched(grid, image, cell, att["seed"], w)
    perturbations = {"nat": att["scale"] * (mask * w),
                     "shuf": att["scale"] * ((mask * shuffled) * att["shuffled_rms_scale"])}
    arms = {n: {a: controls.render(grid, image, cell, a, p) for a in ("S", "CS")}
            for n, p in perturbations.items()}
    stats = controls.pair_stats(grid, cell, arms, native)
    if json.loads(json.dumps(stats)) != att["stats"]:
        raise RuntimeError(f"Pixel replay mismatch on image {image['image_id']} cell {cell}")
    ctrl = grid.control_image(image, cell, None)
    center = controls.render_center(grid, image, cell)[0].clamp(0, 1)
    batches = {n: [ctrl, center, *[arms[n][a][0].clamp(0, 1) for a in ("S", "CS")]]
               for n in arms}
    capture, gn, _ = measure.forward(ctx, batches["nat"], [{} for _ in range(4)])
    if measure.full_diff(capture, ctx.det.forward(batches["nat"], batch=4)) != 0:
        raise RuntimeError("Unmodified gain capture changed detector outputs")
    gains = {n: gn.computed[n][0].clone() for n in ctx.names}
    classes = ctx.det.fixed_classes(capture, 0, cell, measure.ANCHORS)
    results = {}
    for name, imgs in batches.items():
        tests, _ = transfer.four_arm(ctx, imgs, [gains] * 4, cell, classes, keys, 1e-5)
        if not tests["checks"]["pass"]:
            raise RuntimeError(f"Failed detector checks on {image['image_id']} {cell} {name}")
        results[name] = tests
    for stage in ("intact", "baseline", "b8", "b9", "b12"):
        assert results["nat"]["readouts"][stage][:2] == results["shuf"]["readouts"][stage][:2]
    return dict(image_id=image["image_id"], cell=cell, seed=att["seed"], scale=att["scale"],
                classes=classes, conditions=results)


def score(rows):
    results = {}
    for stage in ("intact", "D"):
        for key in KEYS:
            pairs = [dict(image_id=r["image_id"], **{n: r["conditions"][n]["interactions"][stage][key]
                                                    for n in ("nat", "shuf")}) for r in rows]
            for p in pairs:
                p["delta"] = p["nat"] - p["shuf"]
            results[f"{stage}:{key}"] = {n: summarize(pairs, n, 5000, 20261201)
                                          for n in ("nat", "shuf", "delta")}
    return results


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("smoke", "freeze", "run"))
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    frozen, pixels = plan()
    root = controls.OUT / f"headroom_detector__{args.tag}"
    manifest = root / "frozen.json"
    if args.step == "freeze":
        root.mkdir()
        store.write_json(manifest, frozen)
        print(f"Frozen {manifest}")
        return
    smoke = args.step == "smoke"
    if not smoke and json.loads(manifest.read_text()) != frozen:
        raise SystemExit("Detector manifest differs from current inputs")
    proto, trace, ctx, grid, keys = transfer.setup(2)
    ids = store.split_ids(trace, "discovery")[0][:2] if smoke else frozen["image_ids"]
    run = store.RunStore(root / "measurement")
    run.open(frozen | dict(image_ids=ids, smoke=smoke), fresh_only=smoke)
    selection = {(r["image_id"], tuple(r["cell"])): r for r in pixels}
    seed = proto["protocol"]["seed"]
    try:
        for index, iid in enumerate(ids, 1):
            if run.done(iid):
                continue
            raw = ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid)
            image = dict(image_id=iid, raw=raw, cache={})
            units = []
            for cell in map(tuple, frozen["cells"]):
                row = assess(dict(grid=grid, b89=proto), image, cell) if smoke else selection[iid, cell]
                if row["accepted"] is not None:
                    # Match JSON types used in the persisted pixel gate.
                    row = json.loads(json.dumps(row))
                    units.append(cell_test(ctx, grid, image, cell, row, keys, seed))
            run.write(iid, dict(image_id=iid, units=units), {})
            print(f"[{index}/{len(ids)}] {iid}, {len(units)} checked cells", flush=True)
        _, payloads, _ = store.read_run(run.dir)
        rows = [r for p in payloads for r in p["units"]]
        if len(payloads) != len(ids) or not rows or (not smoke and len(rows) != frozen["accepted_cells"]):
            raise RuntimeError("Measured coverage differs from plan")
        result = score(rows)
        out = root / "score.json"
        if not out.exists():
            store.write_json(out, dict(smoke=smoke, cells=len(rows), images_measured=len(ids), score=result))
        print(json.dumps({n: result[n] for n in ("intact:x53", "intact:L0t5:dw", "D:x53")}, indent=1))
    finally:
        run.close()


if __name__ == "__main__":
    main()
