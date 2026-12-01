"""Subtract block 4 ReLU-generated interactions during additive block 3 replay."""

import argparse
import json

import numpy as np
import torch

from block3_activation_interaction import donor_values, interaction
from block3_downstream_regeneration import patch
from se_gain_runner.analysis import ratio, summarize
from spatial_trace_runner import cli, geometry, measure, store

EXPANSION = ("b4.expand_pre", "b4.expand")
DEPTHWISE = ("b4.dw_pre", "b4.dw_post")
MODES = ("expansion", "depthwise", "both")


def replay(ctx, imgs, clamp, patches=None, capture=()):
    out, gains, taps = measure.forward(ctx, imgs, clamp, patches=patches, capture=capture)
    assert all(torch.equal(gains.applied[n][i], clamp[i][n]) for n in ctx.names for i in range(4))
    expected = {(t, i): list(p["win"]) for t, specs in (patches or {}).items()
                for i, p in enumerate(specs) if p is not None}
    assert {(a["tap"], a["b"]): a["win"] for a in taps.audit} == expected
    assert all(a["inside_vs_donor_max_abs"] == a["outside_vs_original_max_abs"] == 0
               for a in taps.audit)
    return out, taps.maps


def relu_patch(maps, names, rf, identity=False):
    pre, post = (maps[n] for n in names)
    assert torch.equal(pre.relu(), post)
    donors = donor_values(pre, post)
    value = donors["identity" if identity else "remove_generated"]
    return [None, None, None, patch(value, rf)]


def cell_test(ctx, imgs, clamp, unit, ref, keys):
    cell = tuple(unit["cell"])
    classes = unit["classes"]
    _, maps = replay(ctx, imgs, clamp, capture=["b3"])
    ctrl, center, surround, _ = maps["b3"]
    rf3 = ctx.geom.window("b3", cell)["rf"]
    rf4 = {names[1]: ctx.geom.window(names[1], cell)["rf"] for names in (EXPANSION, DEPTHWISE)}
    additive = center + surround - ctrl
    start = {"b3": [None, patch(center, rf3), patch(surround, rf3), patch(additive, rf3)]}
    common = [imgs[0]] * 4
    base, maps = replay(ctx, common, clamp, start, capture=EXPANSION + DEPTHWISE)
    reads = measure.readouts(ctx, base, cell, classes)
    err = max(abs(r[k] - b[k]) for r, b in zip(reads, ref["readouts"]["rf_additive"]) for k in keys)
    assert err < 1e-5
    identity = {names[1]: relu_patch(maps, names, rf4[names[1]], identity=True)
                for names in (EXPANSION, DEPTHWISE)}
    same, _ = replay(ctx, common, clamp, start | identity)
    assert measure.full_diff(same, base) == 0
    exp = start | {EXPANSION[1]: relu_patch(maps, EXPANSION, rf4[EXPANSION[1]])}
    depth = start | {DEPTHWISE[1]: relu_patch(maps, DEPTHWISE, rf4[DEPTHWISE[1]])}
    eo, em = replay(ctx, common, clamp, exp, capture=DEPTHWISE)
    do, _ = replay(ctx, common, clamp, depth)
    both = exp | {DEPTHWISE[1]: relu_patch(em, DEPTHWISE, rf4[DEPTHWISE[1]])}
    bo, _ = replay(ctx, common, clamp, both)
    output = {"baseline": reads}
    for name, out in zip(MODES, (eo, do, bo)):
        assert measure.full_diff(out, base, slice(0, 3), slice(0, 3)) == 0
        output[name] = measure.readouts(ctx, out, cell, classes)
    return dict(image_id=unit["image_id"], cell=cell, replay_error=err, windows=rf4,
                readouts=output,
                interactions={n: {k: interaction(r, k) for k in keys} for n, r in output.items()})


def score(rows, keys):
    result = {}
    for k in keys:
        units = [dict(image_id=r["image_id"], **{n: v[k] for n, v in r["interactions"].items()}) for r in rows]
        for u in units:
            for n in MODES:
                u[n + "_change"] = u[n] - u["baseline"]
        stats = {n: summarize(units, n, 5000, 20261201) for n in units[0] if n != "image_id"}
        if (ci := stats["baseline"]["ci95"]) and not ci[0] <= 0 <= ci[1]:
            stats["fraction_retained"] = {n: ratio(units, n, "baseline", 5000, 20261201) for n in MODES}
        result[k] = stats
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
    refs = {(r["image_id"], tuple(r["cell"])): r for r in json.loads(reference.read_text())["rows"]}
    output = store.RUNS / f"block4_relu_interaction__{args.tag}.json"
    if output.exists():
        raise SystemExit(f"{output} exists")
    det, mods, _ = cli.load(proto)
    ctx = cli.make_ctx(proto, det, mods, [])
    for _, post in (EXPANSION, DEPTHWISE):
        block, _ = geometry.tap_module(ctx.f0, post)
        if not isinstance(block[-1], torch.nn.ReLU):
            raise SystemExit(f"Expected ReLU at {post}")
    keys = cli.keys_of(proto)
    rows = []
    selected = payloads[:2] if args.smoke else payloads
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
                rows.append(cell_test(ctx, imgs, [clamp] * 4, unit, refs[iid, (r, c)], keys))
        print(f"[{index}/{len(selected)}] {iid}, checks pass", flush=True)
    summary = score(rows, keys)
    with output.open("x") as f:
        json.dump(dict(smoke=args.smoke, source=store.rel(source), reference=store.rel(reference),
                       rows=rows, summary=summary), f, indent=1, allow_nan=False)
    print(json.dumps(summary["x53"], indent=1))


if __name__ == "__main__":
    main()
