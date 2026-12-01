"""Test downstream interaction from additive block 3 outputs on discovery images."""

import argparse
import json

import numpy as np
import torch

from block3_activation_interaction import interaction
from se_gain_runner.analysis import ratio, summarize
from spatial_trace_runner import cli, geometry, measure, store

TAP = "b3"
ARMS = ("intact", "local_zero", "local_additive", "local_natural", "rf_additive")


def patch(value, win):
    y0, y1, x0, x1 = win
    return dict(channels=None, win=win, values=value[:, y0:y1 + 1, x0:x1 + 1])


def forward(ctx, imgs, clamp, patches=None, capture=()):
    out, gains, taps = measure.forward(ctx, imgs, clamp, capture=capture, patches=patches)
    assert all(torch.equal(gains.applied[n][b], clamp[b][n]) for n in ctx.names for b in range(4))
    if patches:
        audits = taps.audit
        specs = patches[TAP]
        assert [a["b"] for a in audits] == [b for b, spec in enumerate(specs) if spec]
        for a in audits:
            assert a["win"] == list(specs[a["b"]]["win"])
            assert a["inside_vs_donor_max_abs"] == a["outside_vs_original_max_abs"] == 0
    return out, taps


def measure_cell(ctx, imgs, clamp, unit, keys, rings, trace_taps):
    cell = tuple(unit["cell"])
    classes = unit["classes"]
    natural, taps = forward(ctx, imgs, clamp, capture=[TAP])
    reads = measure.readouts(ctx, natural, cell, classes)
    replay = max(abs(row[k] - unit["clamped"][a][k])
                 for a, row in zip(measure.ARMS, reads) for k in keys)
    assert replay < 1e-4
    control, center, surround, combined = taps.maps[TAP]
    additive = center + surround - control
    geo = ctx.geom.window(TAP, cell)
    local = geometry.expand(geo["core"], rings, *control.shape[-2:])

    same, _ = forward(ctx, imgs, clamp, {TAP: [None, None, None, patch(combined, local)]})
    assert measure.full_diff(same, natural) == 0
    zero, _ = forward(ctx, imgs, clamp, {TAP: [None, None, None, patch(additive, local)]})
    assert measure.full_diff(zero, natural, slice(0, 3), slice(0, 3)) == 0

    results = {"intact": reads, "local_zero": measure.readouts(ctx, zero, cell, classes)}
    trace = {}
    for name, win, joint in (("local_additive", local, additive),
                             ("local_natural", local, combined),
                             ("rf_additive", geo["rf"], additive),
                             ("rf_natural", geo["rf"], combined)):
        specs = [None, patch(center, win), patch(surround, win), patch(joint, win)]
        capture = trace_taps if name == "rf_additive" else ()
        out, captured = forward(ctx, [imgs[0]] * 4, clamp, {TAP: specs}, capture=capture)
        for tap in capture:
            y0, y1, x0, x1 = ctx.geom.window(tap, cell)["core"]
            a = captured.maps[tap][:, :, y0:y1 + 1, x0:x1 + 1].double()
            center_effect, surround_effect = a[1] - a[0], a[2] - a[0]
            effect = a[3] - a[2] - a[1] + a[0]
            rms = float(effect.square().mean().sqrt())
            scale = float(center_effect.square().mean().sqrt() + surround_effect.square().mean().sqrt())
            trace[tap] = dict(rms=rms, normalized=rms / scale if scale else 0.0)
            if tap == "b12":
                assert abs(float(effect[53].mean()) - interaction(measure.readouts(ctx, out, cell, classes), "x53")) < 1e-5
        assert measure.full_diff(out, natural, 0, 0) < 1e-5
        patched_reads = measure.readouts(ctx, out, cell, classes)
        if name == "rf_natural":
            assert max(abs(r["x53"] - b["x53"]) for r, b in zip(patched_reads, reads)) < 1e-5
        results[name] = patched_reads

    return dict(image_id=unit["image_id"], cell=cell, local=local, rf=geo["rf"],
                replay_max=replay, readouts=results, trace=trace,
                interactions={name: {k: interaction(rs, k) for k in keys}
                              for name, rs in results.items()})


def score(rows, keys):
    result = {}
    for key in keys:
        units = [dict(image_id=r["image_id"], **{n: r["interactions"][n][key] for n in ARMS}) for r in rows]
        for u in units:
            u["additive_minus_natural"] = u["local_additive"] - u["local_natural"]
        result[key] = {n: summarize(units, n, 5000, 20261201)
                       for n in (*ARMS, "additive_minus_natural")}
        if (ci := result[key]["intact"]["ci95"]) and not ci[0] <= 0 <= ci[1]:
            result[key]["fraction_of_intact"] = {
                n: ratio(units, n, "intact", 5000, 20261201) for n in ARMS[1:]}
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--trace-downstream", action="store_true")
    args = parser.parse_args()
    proto = store.load_protocol("research/spatial_trace_protocols/input53_surround_trace.toml")
    if errors := cli.validate(proto):
        raise SystemExit("\n".join(errors))
    source = store.RUNS / "input53_surround_trace__trace_discovery__fine3_v1"
    manifest, payloads, _ = store.read_run(source, arrays=False)
    ids, _ = store.split_ids(proto, "discovery")
    observed = [p["units"][0]["image_id"] for p in payloads]
    if manifest["split"] != "discovery" or observed != ids:
        raise SystemExit("Expected complete matching discovery coverage")
    output = store.RUNS / f"block3_downstream_regeneration__{args.tag}.json"
    if output.exists():
        raise SystemExit(f"{output} exists")
    nomination = store.RUNS / "input53_surround_trace__nomination__v1.json"
    candidate = json.loads(nomination.read_text())["nomination"]
    if candidate["tap"] != TAP or candidate["window"]["kind"] != "core":
        raise SystemExit("Expected the nominated block 3 core window")
    det, mods, _ = cli.load(proto)
    ctx = cli.make_ctx(proto, det, mods, [TAP])
    keys = cli.keys_of(proto)
    trace_taps = list(dict.fromkeys(t for i in range(4, 13)
                                  for t in geometry.fine_taps(ctx.f0, i))) if args.trace_downstream else []
    rows = []
    selected = payloads[:2] if args.smoke else payloads
    for i, payload in enumerate(selected, 1):
        iid = payload["units"][0]["image_id"]
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        image_ctx = {"image_id": iid, "raw": raw, "cache": {}}
        with np.load(source / "shards" / f"image_{iid}.npz") as gains:
            for unit in payload["units"]:
                r, c = unit["cell"]
                images, _ = measure.render(ctx, image_ctx, (r, c))
                imgs = [images[a] for a in measure.ARMS]
                clamp = {n: torch.from_numpy(gains[f"r{r}c{c}|gain|ctrl|{n}"]) for n in ctx.names}
                rows.append(measure_cell(ctx, imgs, [clamp] * 4, unit, keys, candidate["window"]["rings"], trace_taps))
        print(f"[{i}/{len(selected)}] {iid}, checks pass", flush=True)
    summary = score(rows, keys)
    with output.open("x") as fh:
        json.dump(dict(smoke=args.smoke, source=store.rel(source), candidate=candidate,
                       rows=rows, trace_taps=trace_taps, summary=summary), fh, indent=1, allow_nan=False)
    print(json.dumps(summary["x53"], indent=1))
    print(output)


if __name__ == "__main__":
    main()
