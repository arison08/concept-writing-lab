"""Trace input 72's natural-surround width effect across all regression channels."""

import argparse
import json

import torch

import block89_transfer as transfer
import natural_surround_controls as controls
import natural_surround_headroom_detector as parent
from block4_relu_interaction import replay
from se_gain_runner.analysis import summarize
from spatial_trace_runner import measure, store

SHORTLIST = [229, 173, 43, 621, 255, 554, 596, 135]
CONTROL = [229, 173, 43, 653, 484, 65, 331, 402]
WIDTH_ROW = 5 * 4 + 2
TOL = 1e-5


def pixels(grid, image, cell, row, seed):
    att = row["attempts"][row["accepted"]]
    w, native = grid.texture(image, cell, "nat", controls.CONFIG["contrast"], seed)
    _, mask = grid.masks()
    shuffled = controls.annulus_matched(grid, image, cell, att["seed"], w)
    perturbations = [att["scale"] * (mask * w),
                     att["scale"] * ((mask * shuffled) * att["shuffled_rms_scale"])]
    arms = {n: {a: controls.render(grid, image, cell, a, p) for a in ("S", "CS")}
            for n, p in zip(("nat", "shuf"), perturbations, strict=True)}
    assert json.loads(json.dumps(controls.pair_stats(grid, cell, arms, native))) == att["stats"]
    ctrl = grid.control_image(image, cell, None)
    center = controls.render_center(grid, image, cell)[0].clamp(0, 1)
    return {n: [ctrl, center, *[v[0].clamp(0, 1) for v in a.values()]] for n, a in arms.items()}


def head_values(det, xs, cell):
    """Actual trained projection, depthwise path and pointwise width readout."""
    r, c = cell
    head = det.circ.head_seq
    post = head[0](det.circ.block[-1](xs))
    width = head[1](post)[:, WIDTH_ROW, r, c].double()
    contributions = post[:, :, r, c].double() * head[1].weight[WIDTH_ROW, :, 0, 0].double()
    err = float((contributions.sum(1) + head[1].bias[WIDTH_ROW] - width).abs().max())
    assert err < TOL
    return contributions, width


def inter(a):
    return a[3] - a[2] - a[1] + a[0]


def cell_test(ctx, batches, cell, ref):
    _, gains, _ = measure.forward(ctx, batches["nat"], [{} for _ in range(4)])
    clamp = [{n: gains.computed[n][0].clone() for n in ctx.names}] * 4
    outs = {n: replay(ctx, imgs, clamp)[0] for n, imgs in batches.items()}
    idx, anchor = ctx.det.anchor_index(0, cell, 5)
    assert anchor == cell
    vectors, measured, checks = {}, {}, []
    for recipient, donor, sign in (("shuf", "nat", 1), ("nat", "shuf", -1)):
        base = outs[recipient]["x"]
        target = outs[donor]["x"]
        combo = base.clone()
        combo[2:] = torch.stack([ctx.det.patch(base[i], target[i], cell, [72]) for i in (2, 3)])
        values, widths = head_values(ctx.det, torch.cat((base, combo)), cell)
        real = outs[recipient]["reg"][:, idx, 2].double()
        checks.append(float((widths[:4] - real).abs().max()))
        effects = sign * (inter(values[4:]) - inter(values[:4]))
        change = sign * float(inter(widths[4:]) - inter(real))
        checks.append(abs(float(effects.sum()) - change))
        if ref:
            for state, width in (("base", widths[:4]), ("72", widths[4:])):
                saved = torch.tensor([r["L0t5:dw"] for r in ref["readouts"][recipient][state]],
                                     dtype=torch.float64)
                checks.append(float((width - saved).abs().max()))
        vectors[recipient], measured[recipient] = effects.tolist(), change
    assert max(checks) < TOL
    return dict(image_id=ref["image_id"] if ref else None, cell=cell, error=max(checks),
                channels=vectors, width=measured)


def score(rows):
    labels = {"229": [229], "shortlist": SHORTLIST, "magnitude_control": CONTROL,
              "other_than_229": [i for i in range(672) if i != 229]}
    estimates, summaries = {}, {}
    for d in ("into_shuffle", "into_natural", "reciprocal"):
        units, channel_rows = [], []
        for r in rows:
            n, s = (torch.tensor(r["channels"][k], dtype=torch.float64) for k in ("nat", "shuf"))
            v = {"into_natural": n, "into_shuffle": s, "reciprocal": (n + s) / 2}[d]
            unit = dict(image_id=r["image_id"], total=float(v.sum()))
            unit.update({name: float(v[ids].sum()) for name, ids in labels.items()})
            unit["shortlist_minus_control"] = unit["shortlist"] - unit["magnitude_control"]
            units.append(unit)
            channel_rows.append(v)
        ids = sorted({u["image_id"] for u in units})
        means = torch.stack([torch.stack([v for u, v in zip(units, channel_rows) if u["image_id"] == iid]).mean(0)
                             for iid in ids]).mean(0)
        estimates[d] = means.tolist()
        summaries[d] = {k: summarize(units, k, 5000, 20261201) for k in units[0] if k != "image_id"}
    return dict(sets=summaries, image_weighted_channel_means=estimates)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    plan, pixel_rows = parent.plan()
    proto, trace, ctx, grid, _ = transfer.setup(2)
    source = controls.OUT / f"headroom_width_routes__{'smoke_v1' if args.smoke else 'v1'}"
    man, payloads, _ = store.read_run(source)
    ids = store.split_ids(trace, "discovery")[0][:2] if args.smoke else plan["image_ids"]
    assert man["image_ids"] == ids and len(payloads) == len(ids)
    refs = {r["image_id"]: p["units"] for p in payloads for r in p["units"]}
    selection = {(r["image_id"], tuple(r["cell"])): r for r in pixel_rows}
    root = controls.OUT / f"headroom_width_channels__{args.tag}"
    out = store.RunStore(root)
    out.open(dict(image_ids=ids, source=store.rel(source), source_hashes=store.shard_hashes(source),
                  pixel_plan=plan, script_sha256=store.sha256(__file__), shortlist=SHORTLIST,
                  magnitude_control=CONTROL, smoke=args.smoke), fresh_only=args.smoke)
    seed = proto["protocol"]["seed"]
    try:
        for pos, iid in enumerate(ids, 1):
            if out.done(iid):
                continue
            raw = ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid)
            image = dict(image_id=iid, raw=raw, cache={})
            rows = []
            for ref in refs.get(iid, ()):
                cell = tuple(ref["cell"])
                if args.smoke:
                    from natural_surround_headroom_gate import assess
                    row = json.loads(json.dumps(assess(dict(grid=grid, b89=proto), image, cell)))
                else:
                    row = selection[iid, cell]
                rows.append(cell_test(ctx, pixels(grid, image, cell, row, seed), cell, ref))
            out.write(iid, dict(image_id=iid, units=rows), {})
            print(f"[{pos}/{len(ids)}] {iid}, {len(rows)} checked cells", flush=True)
        _, saved, _ = store.read_run(root)
        rows = [r for p in saved for r in p["units"]]
        assert len(rows) == sum(map(len, refs.values())) and len(saved) == len(ids)
        if not (root / "score.json").exists():
            store.write_json(root / "score.json", dict(cells=len(rows), max_error=max(r["error"] for r in rows),
                                                      **score(rows)))
        print(root)
    finally:
        out.close()


if __name__ == "__main__":
    main()
