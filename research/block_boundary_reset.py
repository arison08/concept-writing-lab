"""Reset the four-arm interaction at successive backbone boundaries on discovery."""

import argparse
import json

import numpy as np
import torch

from block3_activation_interaction import interaction
from block3_downstream_regeneration import patch
from block4_relu_interaction import replay
from se_gain_runner.analysis import ratio, summarize
from spatial_trace_runner import cli, measure, store

TAPS = tuple(f"b{i}" for i in range(4, 13))


def reset_cell(ctx, imgs, clamp, unit, reference, keys):
    cell = tuple(unit["cell"])
    classes = unit["classes"]
    _, maps = replay(ctx, imgs, clamp, capture=["b3"])
    ctrl, center, surround, _ = maps["b3"]
    rf = ctx.geom.window("b3", cell)["rf"]
    start = {"b3": [None, patch(center, rf), patch(surround, rf),
                    patch(center + surround - ctrl, rf)]}
    common = [imgs[0]] * 4
    base, maps = replay(ctx, common, clamp, start, capture=TAPS)
    baseline = measure.readouts(ctx, base, cell, classes)
    error = max(abs(a[k] - b[k]) for a, b in zip(baseline, reference, strict=True) for k in keys)
    assert error < 1e-5
    readouts, windows = {"baseline": baseline}, {}
    for tap in TAPS:
        ctrl, center, surround, joint = maps[tap]
        rf = ctx.geom.window(tap, cell)["rf"]
        windows[tap] = rf
        additive = center + surround - ctrl
        if tap in ("b4", "b12"):
            same, _ = replay(ctx, common, clamp, start | {tap: [None, None, None, patch(joint, rf)]})
            assert measure.full_diff(same, base) == 0
        out, _ = replay(ctx, common, clamp, start | {tap: [None, None, None, patch(additive, rf)]})
        assert measure.full_diff(out, base, slice(0, 3), slice(0, 3)) == 0
        readouts[tap] = measure.readouts(ctx, out, cell, classes)
    values = {name: {k: interaction(arms, k) for k in keys} for name, arms in readouts.items()}
    assert abs(values["b12"]["x53"]) < 1e-5
    return dict(image_id=unit["image_id"], cell=cell, replay_error=error, windows=windows,
                readouts=readouts, interactions=values)


def score(rows, keys):
    result = {}
    for k in keys:
        units = [dict(image_id=r["image_id"], **{n: v[k] for n, v in r["interactions"].items()}) for r in rows]
        baseline = summarize(units, "baseline", 5000, 20261201)
        stats = {}
        for tap in TAPS:
            for u in units:
                u["change"] = u[tap] - u["baseline"]
            stats[tap] = dict(interaction=summarize(units, tap, 5000, 20261201),
                              change=summarize(units, "change", 5000, 20261201))
            if (ci := baseline["ci95"]) and not ci[0] <= 0 <= ci[1]:
                stats[tap]["retained"] = ratio(units, tap, "baseline", 5000, 20261201)
        result[k] = dict(baseline=baseline, boundaries=stats)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    proto = store.load_protocol("research/spatial_trace_protocols/input53_surround_trace.toml")
    if errors := cli.validate(proto):
        raise SystemExit("\n".join(errors))
    source = store.RUNS / "input53_surround_trace__trace_discovery__fine3_v1"
    manifest, payloads, _ = store.read_run(source, arrays=False)
    ids, _ = store.split_ids(proto, "discovery")
    if manifest["split"] != "discovery" or [p["units"][0]["image_id"] for p in payloads] != ids:
        raise SystemExit("Expected complete discovery coverage")
    reference = store.RUNS / "block3_downstream_regeneration__trace_discovery_v1.json"
    refs = {(r["image_id"], tuple(r["cell"])): r["readouts"]["rf_additive"]
            for r in json.loads(reference.read_text())["rows"]}
    output = store.RUNS / f"block_boundary_reset__{args.tag}.json"
    if output.exists():
        raise SystemExit(f"{output} exists")
    det, mods, _ = cli.load(proto)
    ctx = cli.make_ctx(proto, det, mods, [])
    keys = cli.keys_of(proto)
    selected = payloads[:2] if args.smoke else payloads
    rows = []
    for index, payload in enumerate(selected, 1):
        iid = payload["units"][0]["image_id"]
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        image_ctx = dict(image_id=iid, raw=raw, cache={})
        with np.load(source / "shards" / f"image_{iid}.npz") as gains:
            for unit in payload["units"]:
                r, c = unit["cell"]
                images, _ = measure.render(ctx, image_ctx, (r, c))
                imgs = [images[a] for a in measure.ARMS]
                clamp = {n: torch.from_numpy(gains[f"r{r}c{c}|gain|ctrl|{n}"]) for n in ctx.names}
                rows.append(reset_cell(ctx, imgs, [clamp] * 4, unit, refs[iid, (r, c)], keys))
        print(f"[{index}/{len(selected)}] {iid}, checks pass", flush=True)
    summary = score(rows, keys)
    with output.open("x") as f:
        json.dump(dict(smoke=args.smoke, source=store.rel(source), reference=store.rel(reference),
                       rows=rows, summary=summary), f, indent=1, allow_nan=False)
    print(output)


if __name__ == "__main__":
    main()
