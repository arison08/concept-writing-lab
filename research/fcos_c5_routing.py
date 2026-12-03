"""Cross C5 content and sequential nearest-neighbor routing in frozen FCOS."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_fpn_sources as src
import fcos_mechanism as mech
import fcos_tower_replay as tower
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_c5_routing"
MODES = ("values", "routing", "both", "roundtrip", "output_reference")
LEVELS = (0, 1)


def grid_for(source, target, level, device):
    sh, sw = source.shapes[level]
    th, tw = target.shapes[level]
    sx, sy = source.spacing_orig(level)
    tx, ty = target.spacing_orig(level)
    yy, xx = torch.meshgrid(torch.arange(th, device=device) * (ty / sy),
                            torch.arange(tw, device=device) * (tx / sx), indexing="ij")
    return torch.stack((2 * xx / max(1, sw - 1) - 1, 2 * yy / max(1, sh - 1) - 1), -1)[None]


def real_mask(run, level, device):
    h, w = run.shapes[level]
    sx, sy = run.spacing_orig(level)
    return ((torch.arange(h, device=device) * sy < run.orig_hw[0])[:, None]
            & (torch.arange(w, device=device) * sx < run.orig_hw[1])[None, :])


def align(values, valid, source, target, level, mode):
    grid = grid_for(source, target, level, values.device)
    new = F.grid_sample(values, grid, mode=mode, padding_mode="border", align_corners=True)
    # Require every interpolation contributor to lie in supported source cells.
    support = F.grid_sample(valid[None, None].float(), grid, mode=mode,
                            align_corners=True)[0, 0]
    grid_inside = (grid[0].abs() <= 1 + 1e-6).all(-1)
    if source.shapes[level][0] == 1 or source.shapes[level][1] == 1:
        raise RuntimeError("Cross-grid comparison needs at least two cells per dimension")
    return new, (support >= 1 - 1e-6) & grid_inside & real_mask(target, level, values.device)


def route(values, valid, run, level):
    for l in range(1, level - 1, -1):
        shape = run.shapes[l]
        values = F.interpolate(values, size=shape, mode="nearest")
        valid = F.interpolate(valid[None, None].float(), size=shape, mode="nearest")[0, 0].bool()
    return values, valid


def crossed(r, d, rec, donor, level, mode):
    mr, md = (real_mask(run, 2, rec.device) for run in (r, d))
    rd_values, rd_support = align(rec, mr, r, d, 2, mode)
    dr_values, dr_support = align(donor, md, d, r, 2, mode)
    rr, vrr = route(rec, mr, r, level)
    dr, vdr = route(dr_values, dr_support, r, level)
    rd, vrd = align(*route(rd_values, rd_support, d, level), d, r, level, mode)
    dd, vdd = align(*route(donor, md, d, level), d, r, level, mode)
    resampled, returned_support = align(rd_values, rd_support, d, r, 2, mode)
    cycle, vc = route(resampled, returned_support, r, level)
    common = vrr & vdr & vrd & vdd & vc
    return {"values": dr - rr, "routing": rd - rr, "both": dd - rr, "roundtrip": cycle - rr}, common


def capture(model, image, checks):
    bodies = []
    net = model.backbone.fpn

    def grab(_module, args):
        bodies.append(list(args[0].values()))

    with net.register_forward_pre_hook(grab):
        runs, maps, traces = fpn.capture(model, image)
    parts, c5 = {}, {}
    for side, body in zip(runs, bodies, strict=True):
        parts[side] = src.pyramid_parts(net, body, maps[side], checks)
        c5[side] = net.get_result_from_inner_blocks(body[-1], -1)
    return runs, maps, traces, parts, c5


def level_changes(model, runs, maps, parts, c5, side, level, interpolation):
    other = "resize" if side == "orig" else "orig"
    r, d = runs[side], runs[other]
    variants, common = crossed(r, d, c5[side], c5[other], level, interpolation)
    weight = model.backbone.fpn.layer_blocks[level][0].weight
    variants = {k: F.conv2d(v, weight, padding=1) for k, v in variants.items()}
    donor_out, support = align(parts[other][level]["c5"], real_mask(d, level, weight.device),
                               d, r, level, "bilinear")
    variants["output_reference"] = donor_out - parts[side][level]["c5"]
    common = (F.avg_pool2d(common[None, None].float(), 3, stride=1, padding=1)[0, 0] >= 1 - 1e-6) & support
    head = model.head.classification_head
    clean, stats = gn.logits(head, maps[side][level])
    if not torch.equal(clean.flatten(), r.cls[level][:, pilot.PERSON]):
        raise RuntimeError("Frozen head check failed")
    return variants, common, stats


def measure(model, coco, device, iid, rule, interpolation):
    checks = {"native_pyramids": 0, "sum_max": 0.0}
    out = {"image_id": iid, "checks": checks, "rows": [], "no_support": 0, "skipped_coarse": 0,
           "coverage": [], "geometry": {}}
    rec = fpn.load_record(iid)
    objects = fpn.cases(rec, {"resize_only", "neither"}, rule)
    if not objects:
        return out
    rec, image = fpn.image_input(coco, iid, device)
    runs, maps, traces, parts, c5 = capture(model, image, checks)
    out["geometry"] = {side: {"input_hw": r.input_hw, "padded_hw": r.padded_hw, "p3_to_p5": r.shapes[:3]}
                       for side, r in runs.items()}
    anns = rec["annotations"]
    matched = {side: mech.match(t, anns) for side, t in traces.items()}
    head = model.head.classification_head
    cached = {}
    for obj in objects:
        pair = obj["correspondence"][rule]["pair"]
        for side, r in runs.items():
            other = "resize" if side == "orig" else "orig"
            gi = matched[side]["gt_ids"].index(obj["ann_id"])
            before = fpn.verify_base(matched[side], rec, side, gi, obj)
            members = mech.region_members(traces[side], tuple(pair[side]))
            results = []
            for level in LEVELS:
                keys = [key for key in members if key[0] == level]
                if not keys:
                    continue
                geo = fpn.geometry(r, runs[other], keys, level, device)
                if geo is None:
                    continue
                if (side, level) not in cached:
                    cached[side, level] = level_changes(model, runs, maps, parts, c5, side, level, interpolation)
                modes, common, stats = cached[side, level]
                y, x, _ = geo
                keep = common[y, x]
                if not keep.any():
                    continue
                out["coverage"].append({"ann_id": obj["ann_id"], "side": side, "outcome": obj["outcome"],
                                        "level": level, "kept_cells": int(keep.sum()), "patch_cells": len(keep)})
                y, x = y[keep], x[keep]
                loc = torch.tensor([k[1] for k in keys], device=device)
                base = maps[side][level]
                vals = {"baseline": r.cls[level][loc, pilot.PERSON]}
                for mode, v in modes.items():
                    z = base.clone()
                    z[0, :, y, x] += v[0, :, y, x]
                    pred, _ = gn.logits(head, z, stats)
                    vals[mode] = pred.flatten()[loc]
                results.append((keys, vals))
            if not results:
                out["no_support"] += 1
                out["skipped_coarse"] += not any(l in LEVELS for l, _ in members)
                continue
            baseline = torch.cat([v["baseline"] for _, v in results])
            logits = {mode: torch.cat([v[mode] for _, v in results]) for mode in MODES}
            joint = logits["both"]
            ref = logits["output_reference"]
            gap = (joint - ref).square().mean()
            interaction = (joint - logits["values"] - logits["routing"] + baseline).square().mean()
            for mode in MODES:
                ov = {key: {"cls": v} for keys, vals in results for key, v in zip(keys, vals[mode], strict=True)}
                tr = mech.replay(r, ov)
                if tr.box_ov or any(not torch.equal(a, b) for a, b in zip(tr.ctr_eff, r.ctr, strict=True)):
                    raise RuntimeError("C5 patch changed boxes or centerness")
                after = mech.target(mech.match(tr, anns), gi)
                out["rows"].append({"ann_id": obj["ann_id"], "side": side, "outcome": obj["outcome"],
                                    "mode": mode, "changed": before["success"] != after["success"],
                                    "logit_mse": float((logits[mode] - joint).square().mean()),
                                    "zero_mse": float((baseline - joint).square().mean()),
                                    "output_reference_zero_mse": float((baseline - ref).square().mean()),
                                    "joint_reference_mse": float(gap), "interaction_mse": float(interaction)})
    return out


def summarize(records):
    result = tower.score(records)
    result["checks"]["native_pyramids"] = sum(r["checks"]["native_pyramids"] for r in records)
    result["no_support"] = sum(r["no_support"] for r in records)
    result["skipped_coarse"] = sum(r["skipped_coarse"] for r in records)
    coverage = [x for r in records for x in r["coverage"]]
    result["coverage"] = {side: {str(level): {
        "kept": sum(x["kept_cells"] for x in coverage if x["side"] == side and x["level"] == level),
        "available": sum(x["patch_cells"] for x in coverage if x["side"] == side and x["level"] == level)
    } for level in LEVELS} for side in ("orig", "resize")}
    result["fidelity"] = {}
    idx = np.random.default_rng(fpn.SEED).integers(0, len(records), (5000, len(records)))
    for side in ("orig", "resize"):
        a = np.zeros((len(records), 7))
        for i, rec in enumerate(records):
            for x in rec["rows"]:
                if x["outcome"] != "resize_only" or x["side"] != side:
                    continue
                if x["mode"] == "values":
                    a[i, 0] += x["logit_mse"]
                if x["mode"] == "routing":
                    a[i, 1] += x["logit_mse"]
                if x["mode"] == "both":
                    a[i, 2:] += x["zero_mse"], x["joint_reference_mse"], x["output_reference_zero_mse"], x["interaction_mse"], 1
        t = a.sum(0)
        if not t[-1] or not t[2] or not t[4]:
            continue
        b = a[idx].sum(1)
        b = b[b[:, 2] > 0]
        result["fidelity"][side] = {
            "n": int(t[-1]), "values_minus_routing_r2": float((t[1] - t[0]) / t[2]),
            "values_minus_routing_ci": np.percentile((b[:, 1] - b[:, 0]) / b[:, 2], (2.5, 97.5)).tolist(),
            "joint_r2_vs_output_reference": float(1 - t[3] / t[4]),
            "interaction_rms_fraction_of_joint": float(np.sqrt(t[5] / t[2])),
        }
    return result


def synthetic_checks():
    def fake(shapes, stride):
        return SimpleNamespace(shapes=shapes, orig_hw=(128, 160),
                               spacing_orig=lambda i: (stride * 2**i, stride * 2**i))

    r = fake([(16, 20), (8, 10), (4, 5)], 8)
    d = fake([(20, 24), (10, 12), (5, 6)], 7)
    ramp = torch.arange(20, dtype=torch.float32).reshape(1, 1, 4, 5)
    for mode in ("bilinear", "nearest"):
        self_swap, ok = crossed(r, r, ramp, ramp, 0, mode)
        if not ok.any() or max(float(x[0, 0, ok].abs().max()) for x in self_swap.values()) > 1e-5:
            raise RuntimeError("Same-grid identity failed")
        constant, ok = crossed(r, d, torch.ones_like(ramp), torch.ones((1, 1, 5, 6)), 0, mode)
        if not ok.any() or max(float(x[0, 0, ok].abs().max()) for x in constant.values()) > 1e-5:
            raise RuntimeError("Constant field must have no content or routing effect")
    routed, _ = route(ramp, torch.ones((4, 5), dtype=torch.bool), r, 0)
    if not torch.equal(routed[0, 0], ramp[0, 0].repeat_interleave(4, 0).repeat_interleave(4, 1)):
        raise RuntimeError("Sequential nearest routing failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rule", choices=("primary", "sensitivity"), default="primary")
    parser.add_argument("--interpolation", choices=("bilinear", "nearest"), default="bilinear")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    synthetic_checks()
    _, ids = fpn.registry()
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("Empty image set")
    out = OUT / args.tag
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    path = out / "manifest.json"
    manifest = {"image_ids": ids, "rule": args.rule, "device": str(device), "interpolation": args.interpolation,
                "source_sha256": digest_of_shards(fpn.SOURCE), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
                "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                    for f in (__file__, src.__file__, gn.__file__, tower.__file__)}}}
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
            record = pilot.read_gz(p)
        else:
            record = measure(model, coco, device, iid, args.rule, args.interpolation)
            pilot.write_gz(p, record)
        records.append(record)
        if i % 20 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] {args.rule}/{args.interpolation}", flush=True)
    result = summarize(records)
    report = ["# FCOS C5 values and FPN routing", "",
              f"Development replay on {len(ids)} images, {args.rule} alignment and {args.interpolation} "
              "cross-grid sampling. P3/P4 only. GroupNorm, boxes and centerness are fixed.",
              "R² targets the joint presmoothing swap. The output reference is the aligned post-smoothing "
              "C5 component on the same patch support.", "",
              "| Cohort | Recipient | Intervention | Outcomes changed | Logit R² | 95% interval |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in result["results"]:
        ci = r["ci"]
        fmt = f"{r['r2_vs_zero']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "— | —"
        report.append(f"| {r['outcome']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | {fmt} |")
    report += ["", "## Checks and paired comparisons", "", f"`{json.dumps(result['checks'])}`",
               "", f"`{json.dumps(result['fidelity'])}`", "",
               f"Patch support by recipient and level (P3=0, P4=1): `{json.dumps(result['coverage'])}`.",
               f"Case-directions without valid support {result['no_support']}. "
               f"Of these, {result['skipped_coarse']} had no P3/P4 member."]
    (out / "report.md").write_text("\n".join(report) + "\n")
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
