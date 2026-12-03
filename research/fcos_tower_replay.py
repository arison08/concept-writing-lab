"""Locate the spatial transfer effect within FCOS's frozen classification tower."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_tower_replay"
RADII = {"centers": 0, "neighbors": 1}
TOL = 2e-4


def tower_blocks(head):
    modules = list(head.conv)
    blocks = [modules[i:i + 3] for i in range(0, len(modules), 3)]
    if len(blocks) != 4 or any(
        len(b) != 3 or not isinstance(b[0], nn.Conv2d) or not isinstance(b[1], nn.GroupNorm)
        or not isinstance(b[2], nn.ReLU) or b[2].inplace
        or (b[0].kernel_size, b[0].stride, b[0].padding, b[0].dilation) !=
        ((3, 3), (1, 1), (1, 1), (1, 1)) for b in blocks
    ):
        raise RuntimeError("Unexpected classification tower")
    final = head.cls_logits
    if (final.kernel_size, final.stride, final.padding, final.dilation) != ((3, 3), (1, 1), (1, 1), (1, 1)):
        raise RuntimeError("Unexpected final classification convolution")
    return blocks


def clean_states(blocks, x):
    states, stats = [x], []
    for conv, norm, relu in blocks:
        x, mom = gn.moments(norm, conv(x))
        x = relu(x)
        states.append(x)
        stats.append(mom)
    return states, stats


def suffix(blocks, stats, x, stage):
    for (conv, _, relu), moments in zip(blocks[stage:], stats[stage:], strict=True):
        x = relu(gn.fixed_norm(conv(x), moments))
    return x


def expand(mask, radius):
    if not radius:
        return mask
    return F.max_pool2d(mask[None, None].float(), 2 * radius + 1,
                        stride=1, padding=radius)[0, 0].bool()


def edits_for_level(head, blocks, run, fmap, region, checks):
    level, keys, _, y, x, values, delta = region
    locs = torch.tensor([k[1] for k in keys], device=fmap.device)
    pre, stats = clean_states(blocks, fmap)
    read = lambda f: head.cls_logits(f)[0, pilot.PERSON].flatten()
    baseline = read(pre[-1])
    if not torch.equal(baseline, run.cls[level][:, pilot.PERSON]):
        raise RuntimeError("Clean tower does not match FCOS")
    donor_input = fmap.clone()
    donor_input[0, :, y, x] = (values + delta).T
    patched = [donor_input]
    for (conv, _, relu), mom in zip(blocks, stats, strict=True):
        patched.append(relu(gn.fixed_norm(conv(patched[-1]), mom)))
    teacher = read(patched[-1])
    h, w = fmap.shape[-2:]
    input_mask = torch.zeros((h, w), dtype=torch.bool, device=fmap.device)
    input_mask[y, x] = True
    centers = torch.zeros_like(input_mask)
    centers.flatten()[locs] = True
    masks = {name: expand(centers, r) for name, r in RADII.items()}
    result = {"teacher": teacher[locs], "baseline": baseline[locs]}
    for stage, (base, donor) in enumerate(zip(pre, patched, strict=True)):
        spread = expand(input_mask, stage)
        error = float((donor - base)[0, :, ~spread].abs().max()) if (~spread).any() else 0.0
        checks["outside_support_max"] = max(checks["outside_support_max"], error)
        if error > TOL:
            raise RuntimeError("Frozen patch escaped its convolutional support")
        rest = lambda f: read(suffix(blocks, stats, f, stage))
        full = rest(torch.where(spread, donor, base))
        err = float((full - teacher).abs().max())
        checks["full_support_max"] = max(checks["full_support_max"], err)
        if err > TOL:
            raise RuntimeError("Restoring full support failed to reproduce teacher")
        for name, mask in masks.items():
            result[f"b{stage}_{name}_add"] = rest(torch.where(mask, donor, base))[locs]
            result[f"b{stage}_{name}_remove"] = rest(torch.where(mask, base, donor))[locs]
        checks["levels"] += 1
    # The last convolution is linear under this intervention. Split each
    # selected logit's teacher change into the center tap and eight neighbors.
    final = head.cls_logits.weight[pilot.PERSON].double()
    yy, xx = locs // w, locs % w
    clean_pad, patch_pad = (F.pad(z[0], (1, 1, 1, 1)) for z in (pre[-1], patched[-1]))

    def taps(z):
        return torch.stack([(z[:, yy + dy, xx + dx].double() * final[:, dy, dx, None]).sum(0)
                            for dy in range(3) for dx in range(3)])

    clean_taps, patch_taps = taps(clean_pad), taps(patch_pad)
    d = patch_taps - clean_taps
    contribution = d[4]
    ring = torch.cat((d[:4], d[5:])).sum(0)
    exact = patch_taps.sum(0) - clean_taps.sum(0)
    err = float((contribution + ring - exact).abs().max())
    checks["tap_sum_max"] = max(checks["tap_sum_max"], err)
    if err > TOL:
        raise RuntimeError("Final filter tap split failed")
    checks["native_tap_difference_max"] = max(checks["native_tap_difference_max"],
                                              float((exact - (teacher - baseline)[locs]).abs().max()))
    result["tap_center_add"] = baseline[locs] + contribution.float()
    result["tap_ring_add"] = baseline[locs] + ring.float()
    return keys, result


def measure(model, coco, device, iid, rule):
    saved = fpn.load_record(iid)
    chosen = fpn.cases(saved, {"resize_only", "neither"}, rule)
    c = {"levels": 0, "full_support_max": 0.0, "outside_support_max": 0.0,
         "tap_sum_max": 0.0, "native_tap_difference_max": 0.0}
    out = {"image_id": iid, "rows": [], "checks": c}
    if not chosen:
        return out
    saved, image = fpn.image_input(coco, iid, device)
    runs, maps, traces = fpn.capture(model, image)
    anns = saved["annotations"]
    base = {s: mech.match(t, anns) for s, t in traces.items()}
    head = model.head.classification_head
    blocks = tower_blocks(head)
    for obj in chosen:
        pair = obj["correspondence"][rule]["pair"]
        for side, run in runs.items():
            gi = base[side]["gt_ids"].index(obj["ann_id"])
            before = fpn.verify_base(base[side], saved, side, gi, obj)
            parts = [edits_for_level(head, blocks, run, maps[side][reg[0]], reg, c)
                     for reg in fpn.regions(runs, maps, traces, pair, side)]
            if not parts:
                continue
            base_logits = torch.cat([r["baseline"] for _, r in parts])
            teacher = torch.cat([r["teacher"] for _, r in parts])
            for mode in parts[0][1]:
                if mode == "baseline":
                    continue
                ov = {k: {"cls": v} for keys, r in parts for k, v in zip(keys, r[mode], strict=True)}
                replay = mech.replay(run, ov)
                if replay.box_ov or any(not torch.equal(a, b) for a, b in zip(replay.ctr_eff, run.ctr, strict=True)):
                    raise RuntimeError("Replay altered box geometry or centerness")
                after = mech.target(mech.match(replay, anns), gi)
                changed = torch.cat([r[mode] for _, r in parts])
                out["rows"].append({"ann_id": obj["ann_id"], "side": side, "outcome": obj["outcome"],
                                    "mode": mode, "changed": before["success"] != after["success"],
                                    "logit_mse": float((changed - teacher).square().mean()),
                                    "zero_mse": float((base_logits - teacher).square().mean())})
    return out


def score(records):
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        for item in rec["rows"]:
            groups[item["outcome"], item["side"], item["mode"]].append((i, item))
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (5000, n))
    results = []
    for (outcome, side, mode), rows in sorted(groups.items()):
        a = np.zeros((n, 4))
        for i, r in rows:
            a[i] += r["changed"], 1, r["logit_mse"], r["zero_mse"]
        t = a.sum(0)
        d = a[idx].sum(1)
        valid = d[:, 3] > 0
        interval = np.percentile(1 - d[valid, 2] / d[valid, 3], [2.5, 97.5]).tolist() if valid.any() else None
        results.append({"outcome": outcome, "side": side, "mode": mode, "changed": int(t[0]),
                        "n": int(t[1]), "r2_vs_zero": float(1 - t[2] / t[3]) if t[3] else None,
                        "ci": interval})
    checks = {k: (sum if k == "levels" else max)(r["checks"][k] for r in records)
              for k in records[0]["checks"]}
    return {"checks": checks, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rule", choices=("primary", "sensitivity"), default="primary")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    _, ids = fpn.registry()
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("Empty image set")
    device = torch.device(args.device)
    model = pilot.load_model(device, mech.FLOOR)
    coco, _, _, _ = pilot.coco_and_order()
    out = OUT / args.tag
    manifest = {"image_ids": ids, "rule": args.rule, "device": str(device), "tolerance": TOL,
                "source_sha256": digest_of_shards(fpn.SOURCE), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
                "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                                                   for f in (__file__, gn.__file__)}}}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, manifest)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for i, iid in enumerate(ids, 1):
        path = shards / f"image_{iid}.json.gz"
        if path.exists():
            record = pilot.read_gz(path)
        else:
            record = measure(model, coco, device, iid, args.rule)
            pilot.write_gz(path, record)
        records.append(record)
        if i % 20 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] {args.rule}", flush=True)
    result = score(records)
    lines = ["# FCOS classification tower spatial replay", "",
             f"Descriptive replay on {len(ids)} development images with {args.rule} alignment.",
             "B0 is tower input. B1–B4 are outputs after each Conv–GroupNorm–ReLU block. "
             "All recipient GroupNorm moments are fixed. The teacher is the full FPN feature patch.", "",
             "| Cohort | Recipient | Replay | Outcomes changed | Logit R² vs zero | 95% interval |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in result["results"]:
        ci = "—" if r["ci"] is None else f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
        r2 = "—" if r["r2_vs_zero"] is None else f"{r['r2_vs_zero']:+.3f}"
        lines.append(f"| {r['outcome']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | {r2} | {ci} |")
    lines += ["", f"Checks: `{json.dumps(result['checks'])}`."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(out / "manifest.json")})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
