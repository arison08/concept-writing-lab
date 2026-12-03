"""Replay C5 residual-block feature changes on a fixed FCOS destination grid."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_c5_routing as route
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
import fcos_tower_replay as tower
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_c5_blocks"


def capture(model, image, checks):
    layer = model.backbone.body.layer4
    blocks = list(layer)
    if len(blocks) != 3 or [b.conv2.stride for b in blocks] != [(2, 2), (1, 1), (1, 1)]:
        raise RuntimeError("Unexpected ResNet C5 layout")
    if any((b.conv2.kernel_size, b.conv2.padding, b.conv2.dilation) != ((3, 3), (1, 1), (1, 1))
           for b in blocks):
        raise RuntimeError("Unexpected bottleneck support")
    ins, outs, residuals, shortcuts = ([[] for _ in blocks] for _ in range(4))
    with ExitStack() as stack:
        for i, b in enumerate(blocks):
            def record_input(_m, args, i=i):
                ins[i].append(args[0])

            def record_output(_m, _args, value, i=i):
                outs[i].append(value)

            def record_main(_m, _args, value, i=i):
                residuals[i].append(value.clone())

            def record_skip(_m, _args, value, i=i):
                shortcuts[i].append(value)

            stack.enter_context(b.register_forward_pre_hook(record_input))
            stack.enter_context(b.register_forward_hook(record_output))
            stack.enter_context(b.bn3.register_forward_hook(record_main))
            if b.downsample is not None:
                stack.enter_context(b.downsample.register_forward_hook(record_skip))
        runs, maps, traces = fpn.capture(model, image)
    features = {}
    for j, side in enumerate(runs):
        clean = [ins[0][j]] + [x[j] for x in outs]
        main = [x[j] for x in residuals]
        skip = [x[j] if x else ins[i][j] for i, x in enumerate(shortcuts)]
        for i, (a, b) in enumerate(zip(main, skip, strict=True)):
            if not torch.equal((a + b).relu(), clean[i + 1]):
                raise RuntimeError("Native residual decomposition failed")
        checks["backbone_runs"] += 1
        features[side] = clean, main, skip
    return blocks, runs, maps, traces, features


def propagate(valid, stride=1):
    invalid = F.pad((~valid)[None, None].float(), (1, 1, 1, 1), value=1)
    return F.max_pool2d(invalid, 3, stride=stride)[0, 0] == 0


def finish(blocks, x, valid, stage):
    for block in blocks[stage:]:
        x = block(x)
        valid = propagate(valid, block.conv2.stride[0])
    return x, valid


def variants_for_side(blocks, runs, features, side, checks):
    other = "resize" if side == "orig" else "orig"
    r, d = runs[side], runs[other]
    base, rm, rs = features[side]
    donor, dm, ds = features[other]
    output = {}
    r_masks = {l: route.real_mask(r, l, base[0].device) for l in (1, 2)}
    d_masks = {l: route.real_mask(d, l, base[0].device) for l in (1, 2)}

    def transfer(value, level):
        return route.align(value, d_masks[level], d, r, level, "bilinear")

    for stage, (a, b) in enumerate(zip(base, donor, strict=True)):
        level = 1 if stage == 0 else 2
        patch, valid = transfer(b, level)
        output[f"b{stage}"] = finish(blocks, torch.where(valid, patch, a), valid, stage)
        moved, mask = route.align(a, r_masks[level], r, d, level, "bilinear")
        cycle, support = route.align(moved, mask, d, r, level, "bilinear")
        output[f"b{stage}_roundtrip"] = finish(blocks, torch.where(support, cycle, a), support, stage)
        if stage == 0:
            result, _ = finish(blocks, a, r_masks[level], stage)
            if not torch.equal(base[-1], result):
                raise RuntimeError("Native C5 suffix replay failed")
            checks["native_suffix_runs"] += 1
            continue
        i = stage - 1
        m, mv = transfer(dm[i], level)
        s, sv = transfer(ds[i], level)
        if not torch.equal(mv, valid) or not torch.equal(sv, valid):
            raise RuntimeError("Residual and skip support differs")
        for name, z in (("main", m + rs[i]), ("skip", rm[i] + s), ("both_pre_relu", m + s)):
            output[f"b{stage}_{name}"] = finish(
                blocks, torch.where(valid, z.relu(), a), valid, stage)
    return output


def prepare(model, runs, features, blocks, side, checks):
    variants = variants_for_side(blocks, runs, features, side, checks)
    r = runs[side]
    base = features[side][0][-1]
    net = model.backbone.fpn
    project = lambda f: net.get_result_from_inner_blocks(f, -1)
    clean = project(base)
    changes = {name: (project(value) - clean, valid) for name, (value, valid) in variants.items()}
    output = {}
    for level in (0, 1):
        deltas, masks = [], []
        weight = net.layer_blocks[level][0].weight
        for delta, valid in changes.values():
            z, keep = route.route(delta, valid, r, level)
            deltas.append(F.conv2d(z, weight, padding=1))
            masks.append(propagate(keep))
        common = torch.stack(masks).all(0)
        output[level] = dict(zip(changes, deltas, strict=True)), common
    return output


def measure(model, coco, device, iid, rule):
    saved = fpn.load_record(iid)
    cases = fpn.cases(saved, {"resize_only", "neither"}, rule)
    checks = {"backbone_runs": 0, "native_suffix_runs": 0}
    output = {"image_id": iid, "rows": [], "checks": checks, "empty_sides": 0,
              "support": {"kept": 0, "total": 0}}
    if not cases:
        return output
    saved, image = fpn.image_input(coco, iid, device)
    blocks, runs, maps, traces, features = capture(model, image, checks)
    prepared = {side: prepare(model, runs, features, blocks, side, checks) for side in runs}
    head = model.head.classification_head
    stats = {}
    for side, run in runs.items():
        for level in (0, 1):
            logits, stats[side, level] = gn.logits(head, maps[side][level])
            if not torch.equal(logits.flatten(), run.cls[level][:, pilot.PERSON]):
                raise RuntimeError("Classification replay differs")
    anns = saved["annotations"]
    matches = {side: mech.match(t, anns) for side, t in traces.items()}
    for obj in cases:
        pair = obj["correspondence"][rule]["pair"]
        for side, run in runs.items():
            other = "resize" if side == "orig" else "orig"
            gi = matches[side]["gt_ids"].index(obj["ann_id"])
            before = fpn.verify_base(matches[side], saved, side, gi, obj)
            members = mech.region_members(traces[side], tuple(pair[side]))
            results = []
            for level in (0, 1):
                keys = [key for key in members if key[0] == level]
                if not keys:
                    continue
                geo = fpn.geometry(run, runs[other], keys, level, device)
                if geo is None:
                    continue
                y, x, _ = geo
                deltas, common = prepared[side][level]
                keep = common[y, x]
                output["support"]["total"] += len(keep)
                output["support"]["kept"] += int(keep.sum())
                if not keep.any():
                    continue
                y, x = y[keep], x[keep]
                idx = torch.tensor([k[1] for k in keys], device=device)
                base = maps[side][level]
                logits = {"baseline": run.cls[level][idx, pilot.PERSON]}
                for name, change in deltas.items():
                    z = base.clone()
                    z[0, :, y, x] += change[0, :, y, x]
                    p, _ = gn.logits(head, z, stats[side, level])
                    logits[name] = p.flatten()[idx]
                results.append((keys, logits))
            if not results:
                output["empty_sides"] += 1
                continue
            baseline = torch.cat([v["baseline"] for _, v in results])
            teacher = torch.cat([v["b3"] for _, v in results])
            for mode in results[0][1]:
                if mode == "baseline":
                    continue
                overrides = {k: {"cls": v} for ks, row in results for k, v in zip(ks, row[mode], strict=True)}
                replay = mech.replay(run, overrides)
                if replay.box_ov or any(not torch.equal(a, b) for a, b in zip(replay.ctr_eff, run.ctr, strict=True)):
                    raise RuntimeError("Replay changed geometry or centerness")
                after = mech.target(mech.match(replay, anns), gi)
                observed = torch.cat([v[mode] for _, v in results])
                output["rows"].append({"ann_id": obj["ann_id"], "outcome": obj["outcome"], "side": side,
                                       "mode": mode, "changed": before["success"] != after["success"],
                                       "logit_mse": float((observed - teacher).square().mean()),
                                       "zero_mse": float((baseline - teacher).square().mean())})
    return output


def summarize(records):
    result = tower.score(records)
    result["checks"] = {k: sum(r["checks"][k] for r in records) for k in result["checks"]}
    result["empty_sides"] = sum(r["empty_sides"] for r in records)
    result["support"] = {k: sum(r["support"][k] for r in records) for k in ("kept", "total")}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--rule", choices=("primary", "sensitivity"), default="primary")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    _, ids = fpn.registry()
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("No images selected")
    out = OUT / args.tag
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    path = out / "manifest.json"
    manifest = {"image_ids": ids, "rule": args.rule, "device": str(device),
                "source_sha256": digest_of_shards(fpn.SOURCE), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
                "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                                                   for f in (__file__, route.__file__, tower.__file__, gn.__file__)}}}
    if path.exists():
        if json.loads(path.read_text()) != manifest or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, manifest)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            rec = pilot.read_gz(p)
        else:
            rec = measure(model, coco, device, iid, args.rule)
            pilot.write_gz(p, rec)
        records.append(rec)
        if i % 20 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] {args.rule}", flush=True)
    result = summarize(records)
    report = ["# FCOS C5 residual-block replay", "",
              f"Descriptive replay on {len(ids)} development images with {args.rule} alignment and fixed recipient routing. "
              "B0 is the C4 input to layer4. B1–B3 are the outputs of its three residual blocks. B3 is the logit reference. "
              "Branch swaps occur before the final block ReLU. GroupNorm, geometry and centerness stay fixed.", "",
              "| Cohort | Recipient | Feature transplant | Outcomes changed | Logit R² versus zero | 95% interval |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in result["results"]:
        ci = r["ci"]
        fmt = f"{r['r2_vs_zero']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "— | —"
        report.append(f"| {r['outcome']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | {fmt} |")
    report += ["", f"Native replay checks: `{json.dumps(result['checks'])}`.",
               f"Shared patch support: {result['support']['kept']}/{result['support']['total']} cells. "
               f"Case-directions with no support: {result['empty_sides']}."]
    (out / "report.md").write_text("\n".join(report) + "\n")
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
