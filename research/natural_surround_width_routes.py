"""Reciprocal projection-input patches on saved natural and shuffled surrounds."""

import argparse
import json

import torch

import block89_transfer as transfer
import natural_surround_controls as controls
import natural_surround_headroom_detector as parent
from block3_activation_interaction import interaction
from block4_relu_interaction import replay
from natural_surround_headroom_gate import assess
from se_gain_runner.analysis import summarize
from spatial_trace_runner import measure, store

SITE = "b12"
KEYS = ("x53", "x72", "g229_pre", "route229_dw", "L0t5:dw", "L0t5:person_margin")
GROUPS = ("53", "72", "53+72", "other111", "other110", "all")


def patch(m, channels, win):
    y0, y1, x0, x1 = win
    return dict(channels=channels, win=win, values=m[channels, y0:y1 + 1, x0:x1 + 1])


def measure_cell(ctx, grid, image, cell, row, ref, seed):
    att = row["attempts"][row["accepted"]]
    w, native = grid.texture(image, cell, "nat", controls.CONFIG["contrast"], seed)
    _, mask = grid.masks()
    sw = controls.annulus_matched(grid, image, cell, att["seed"], w)
    p = {"nat": att["scale"] * (mask * w),
         "shuf": att["scale"] * ((mask * sw) * att["shuffled_rms_scale"])}
    arms = {n: {a: controls.render(grid, image, cell, a, v) for a in ("S", "CS")} for n, v in p.items()}
    if json.loads(json.dumps(controls.pair_stats(grid, cell, arms, native))) != att["stats"]:
        raise RuntimeError("Pixel replay did not match the frozen gate")
    ctrl = grid.control_image(image, cell, None)
    center = controls.render_center(grid, image, cell)[0].clamp(0, 1)
    imgs = {n: [ctrl, center, *[a[0].clamp(0, 1) for a in arms[n].values()]] for n in arms}
    natural, gains, _ = measure.forward(ctx, imgs["nat"], [{} for _ in range(4)])
    clamp = [{n: gains.computed[n][0].clone() for n in ctx.names}] * 4
    classes = ctx.det.fixed_classes(natural, 0, cell, measure.ANCHORS)
    if ref:
        assert classes == ref["classes"]
    outputs, maps, readouts = {}, {}, {}
    baseline_error = 0.0
    for n in imgs:
        outputs[n], taps = replay(ctx, imgs[n], clamp, capture=[SITE])
        maps[n] = taps[SITE]
        readouts[n] = {"base": measure.readouts(ctx, outputs[n], cell, classes)}
        if ref:
            baseline_error = max(baseline_error, *(abs(a[k] - b[k])
                                 for a, b in zip(readouts[n]["base"], ref["conditions"][n]["readouts"]["intact"], strict=True)
                                 for k in KEYS))
    assert baseline_error < 1e-5
    assert measure.full_diff(outputs["nat"], outputs["shuf"], slice(0, 2), slice(0, 2)) == 0
    win = ctx.geom.window(SITE, cell)["core"]
    all_channels = list(range(maps["nat"].shape[1]))
    assert len(all_channels) == 112 and win[1] - win[0] == win[3] - win[2] == 2
    channels = {"53": [53], "72": [72], "53+72": [53, 72],
                "other111": [c for c in all_channels if c != 53],
                "other110": [c for c in all_channels if c not in (53, 72)], "all": all_channels}
    for recipient, donor in (("nat", "shuf"), ("shuf", "nat")):
        identity = [None, None, *[patch(maps[recipient][i], all_channels, win) for i in (2, 3)]]
        same, _ = replay(ctx, imgs[recipient], clamp, {SITE: identity})
        assert measure.full_diff(same, outputs[recipient]) == 0
        for group, ch in channels.items():
            specs = [None, None, *[patch(maps[donor][i], ch, win) for i in (2, 3)]]
            out, _ = replay(ctx, imgs[recipient], clamp, {SITE: specs})
            assert measure.full_diff(out, outputs[recipient], slice(0, 2), slice(0, 2)) == 0
            r = measure.readouts(ctx, out, cell, classes)
            if group == "all":
                assert max(abs(a[k] - b[k]) for a, b in zip(r, readouts[donor]["base"], strict=True)
                           for k in KEYS) < 1e-5
            readouts[recipient][group] = r
    interactions = {n: {g: {k: interaction(r, k) for k in KEYS} for g, r in values.items()}
                    for n, values in readouts.items()}
    return dict(image_id=image["image_id"], cell=cell, window=win, replay_error=baseline_error,
                readouts=readouts, interactions=interactions)


def score(rows):
    result = {}
    for k in KEYS:
        units = []
        for r in rows:
            n, s = (r["interactions"][a] for a in ("nat", "shuf"))
            delta = n["base"][k] - s["base"][k]
            u = dict(image_id=r["image_id"], natural_minus_shuffle=delta)
            for g in GROUPS:
                u[f"into_shuffle:{g}"] = s[g][k] - s["base"][k]
                u[f"into_natural:{g}"] = n["base"][k] - n[g][k]
                u[f"reciprocal_mean:{g}"] = (u[f"into_shuffle:{g}"] + u[f"into_natural:{g}"]) / 2
            for a in ("into_shuffle", "into_natural", "reciprocal_mean"):
                for short, rest in (("53", "other111"), ("53+72", "other110")):
                    u[f"{a}:interaction:{short}"] = u[f"{a}:all"] - u[f"{a}:{short}"] - u[f"{a}:{rest}"]
            units.append(u)
        result[k] = {n: summarize(units, n, 5000, 20261201) for n in units[0] if n != "image_id"}
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    pixel_plan, pixels = parent.plan()
    _, trace, ctx, grid, _ = transfer.setup(2)
    ids = store.split_ids(trace, "discovery")[0][:2] if args.smoke else pixel_plan["image_ids"]
    source = controls.OUT / "headroom_detector__v1" / "measurement"
    _, payloads, _ = store.read_run(source)
    refs = {(r["image_id"], tuple(r["cell"])): r for p in payloads for r in p["units"]}
    chosen = {(r["image_id"], tuple(r["cell"])): r for r in pixels if r["accepted"] is not None}
    if set(refs) != set(chosen):
        raise SystemExit("Parent measurements must cover precisely the eligible cells")
    root = controls.OUT / f"headroom_width_routes__{args.tag}"
    run = store.RunStore(root)
    seed = transfer.load_protocol()["protocol"]["seed"]
    env = dict(b89=transfer.load_protocol(), grid=grid)
    manifest = dict(image_ids=ids, smoke=args.smoke, groups=list(GROUPS), site=SITE,
                    parent_shards=store.shard_hashes(source), pixel_plan=pixel_plan,
                    exposure="post hoc attribution on the scored headroom cells",
                    script_sha256=store.sha256(__file__))
    run.open(manifest, fresh_only=args.smoke)
    try:
        for index, iid in enumerate(ids, 1):
            if run.done(iid):
                continue
            raw = ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid)
            image = dict(image_id=iid, raw=raw, cache={})
            units = []
            for cell in map(tuple, pixel_plan["cells"]):
                row = assess(env, image, cell) if args.smoke else chosen.get((iid, cell))
                if row and row["accepted"] is not None:
                    units.append(measure_cell(ctx, grid, image, cell, json.loads(json.dumps(row)),
                                              refs.get((iid, cell)), seed))
            run.write(iid, dict(image_id=iid, units=units), {})
            print(f"[{index}/{len(ids)}] {iid}, {len(units)} cells passed", flush=True)
        _, payloads, _ = store.read_run(root)
        rows = [r for p in payloads for r in p["units"]]
        if len(payloads) != len(ids) or not rows or (not args.smoke and len(rows) != len(chosen)):
            raise RuntimeError("Incomplete measured coverage")
        if not (root / "score.json").exists():
            store.write_json(root / "score.json", dict(cells=len(rows), score=score(rows)))
        print(root)
    finally:
        run.close()


if __name__ == "__main__":
    main()
