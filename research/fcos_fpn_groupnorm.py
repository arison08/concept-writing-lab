"""Separate local feature transfers and spatial GroupNorm effects in frozen FCOS."""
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
import fcos_mechanism as mech
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_fpn_groupnorm"
MODES = ("full_native", "full_fixed", "full_stats_only",
         "shuffle_native", "shuffle_fixed", "shuffle_stats_only")
CONTRASTS = (("full_fixed", "shuffle_fixed"), ("full_native", "full_fixed"),
             ("full_native", "shuffle_native"), ("full_stats_only", "shuffle_stats_only"))
TOL = 2e-4


def moments(layer, x):
    n, c, h, w = x.shape
    value, _, inv_std = torch.native_group_norm(
        x, layer.weight, layer.bias, n, c, h * w, layer.num_groups, layer.eps)
    scale = inv_std.repeat_interleave(c // layer.num_groups, dim=1)[..., None, None]
    return value, (x, value, scale * layer.weight.view(1, -1, 1, 1))


def fixed_norm(x, stats):
    # With fixed moments GroupNorm is affine. Anchor at the native output to avoid
    # reconstructing it with a different floating-point evaluation order.
    reference, value, scale = stats
    return value + (x - reference) * scale


def logits(head, x, given=None):
    saved = []
    for layer in head.conv:
        if isinstance(layer, nn.GroupNorm):
            if given is None:
                x, stats = moments(layer, x)
                saved.append(stats)
            else:
                x = fixed_norm(x, given[len(saved)])
                saved.append(given[len(saved)])
        else:
            x = layer(x)
    return head.cls_logits(x)[0, pilot.PERSON], saved


def remote_mask(run, level, y, x):
    h, w = run.shapes[level]
    mask = torch.zeros((h, w), device=y.device)
    mask[y, x] = 1
    far = F.max_pool2d(mask[None, None], 2 * fpn.RADIUS + 1, stride=1,
                       padding=fpn.RADIUS)[0, 0] == 0
    sx, sy = run.spacing_orig(level)
    rh, rw = run.orig_hw
    return far & (torch.arange(h, device=y.device)[:, None] * sy < rh) & (
        torch.arange(w, device=x.device)[None, :] * sx < rw)


def record_level(head, run, fmap, reg, checks):
    level, keys, _, y, x, values, delta = reg
    base, clean = logits(head, fmap)
    reference = run.cls[level][:, pilot.PERSON].reshape_as(base)
    if not torch.equal(base, reference):
        raise RuntimeError("Classification tower differs from native logits")
    clean_fixed, _ = logits(head, fmap, clean)
    error = float((clean_fixed - base).abs().max())
    checks["clean_fixed_max"] = max(checks["clean_fixed_max"], error)
    if error > TOL:
        raise RuntimeError(f"Clean fixed-statistics replay differs by {error:g}")
    far = remote_mask(run, level, y, x)
    ctr = run.ctr[level].reshape_as(base).sigmoid()
    base_above = (base.sigmoid() * ctr).sqrt()[far] >= mech.OP
    loc = torch.tensor([k[1] for k in keys], device=fmap.device)
    out = {}
    generator = torch.Generator().manual_seed(fpn.SEED + level)
    perm = torch.randperm(len(delta), generator=generator).to(delta.device)
    for name, change in (("full", delta), ("shuffle", delta[perm])):
        edited = fmap.clone()
        edited[0, :, y, x] = (values + change).T
        native, edited_stats = logits(head, edited)
        fixed, _ = logits(head, edited, clean)
        stats_only, _ = logits(head, fmap, edited_stats)
        edited_fixed, _ = logits(head, edited, edited_stats)
        remote_error = float((edited_fixed - stats_only)[far].abs().max()) if far.any() else 0.0
        checks["stats_only_remote_max"] = max(checks["stats_only_remote_max"], remote_error)
        if remote_error > TOL:
            raise RuntimeError(f"Patch and statistics-only replay differ remotely by {remote_error:g}")
        for mode, result in (("native", native), ("fixed", fixed), ("stats_only", stats_only)):
            reference = clean_fixed if mode == "fixed" else base
            shift = result - reference
            remote = shift[far]
            max_remote = float(remote.abs().max()) if remote.numel() else 0.0
            if mode == "fixed":
                checks["fixed_remote_max"] = max(checks["fixed_remote_max"], max_remote)
                if max_remote > TOL:
                    raise RuntimeError(f"Frozen GroupNorm allowed a nonlocal shift of {max_remote:g}")
            # Subtract the fixed no-op on the target logits to remove roundoff from manual GroupNorm.
            values_out = result.flatten()[loc]
            out[f"{name}_{mode}"] = {
                "overrides": dict(zip(keys, ({"cls": v} for v in values_out), strict=True)),
                "remote_ss": float(remote.square().sum()), "remote_n": remote.numel(),
                "remote_crossings": int((((result.sigmoid() * ctr).sqrt()[far] >= mech.OP) != base_above).sum()),
                "local_mean": float(shift.flatten()[loc].mean()), "local_n": len(keys),
            }
    checks["levels"] += 1
    return out


def measure(model, coco, device, iid, rule):
    source = fpn.load_record(iid)
    chosen = fpn.cases(source, {"resize_only", "neither"}, rule)
    checks = {"levels": 0, "clean_fixed_max": 0.0, "fixed_remote_max": 0.0, "stats_only_remote_max": 0.0}
    output = {"image_id": iid, "checks": checks, "rows": []}
    if not chosen:
        return output
    source, image = fpn.image_input(coco, iid, device)
    runs, maps, traces = fpn.capture(model, image)
    anns = source["annotations"]
    matches = {side: mech.match(t, anns) for side, t in traces.items()}
    for obj in chosen:
        pair = obj["correspondence"][rule]["pair"]
        for side in ("orig", "resize"):
            base = matches[side]
            idx = base["gt_ids"].index(obj["ann_id"])
            before = fpn.verify_base(base, source, side, idx, obj)
            regs = fpn.regions(runs, maps, traces, pair, side)
            if not regs:
                continue
            parts = [record_level(model.head.classification_head, runs[side], maps[side][reg[0]], reg, checks)
                     for reg in regs]
            for mode in MODES:
                levels = [part[mode] for part in parts]
                ov = {key: value for level in levels for key, value in level["overrides"].items()}
                trace = mech.replay(runs[side], ov)
                if trace.box_ov or any(not torch.equal(a, b) for a, b in zip(
                        trace.ctr_eff, traces[side].ctr_eff, strict=True)):
                    raise RuntimeError("Recipient geometry or centerness changed")
                after = mech.target(mech.match(trace, anns), idx)
                n = sum(l["remote_n"] for l in levels)
                local_n = sum(l["local_n"] for l in levels)
                output["rows"].append({"ann_id": obj["ann_id"], "outcome": obj["outcome"],
                                       "side": side, "mode": mode, "changed": before["success"] != after["success"],
                                       "remote_n": n, "remote_ss": sum(l["remote_ss"] for l in levels),
                                       "remote_crossings": sum(l["remote_crossings"] for l in levels),
                                       "local_mean": sum(l["local_mean"] * l["local_n"] for l in levels) / local_n})
    return output


def score(records):
    images = len(records)
    agg = defaultdict(lambda: np.zeros((images, 4)))
    amplitudes = defaultdict(list)
    for i, record in enumerate(records):
        for r in record["rows"]:
            key = (r["outcome"], r["side"], r["mode"])
            agg[key][i] += r["changed"], 1, r["remote_n"], r["remote_crossings"]
            if r["remote_n"]:
                amplitudes[key].append(np.sqrt(r["remote_ss"] / r["remote_n"]))
    indices = np.random.default_rng(fpn.SEED).integers(0, images, (5000, images))
    rows, paired = [], []
    for (group, side, mode), a in sorted(agg.items()):
        changed, n, remote, crossings = a.sum(0)
        rows.append({"group": group, "side": side, "mode": mode, "changed": int(changed), "n": int(n),
                     "mean_case_remote_rms": float(np.mean(amplitudes[group, side, mode])) if remote else None,
                     "remote_cells": int(remote), "remote_crossings": int(crossings)})
    for group, side in sorted({(g, s) for g, s, _ in agg}):
        for x, y in CONTRASTS:
            a, b = agg[group, side, x], agg[group, side, y]
            if not np.array_equal(a[:, 1], b[:, 1]):
                raise RuntimeError("Paired interventions have different denominators")
            d = np.stack((a[:, 0] - b[:, 0], a[:, 1]), axis=1)
            n = d[:, 1].sum()
            if not n:
                continue
            totals = d[indices].sum(1)
            totals = totals[totals[:, 1] > 0]
            paired.append({"group": group, "side": side, "contrast": [x, y], "n": int(n),
                           "rate_delta": float(d[:, 0].sum() / n),
                           "ci": np.percentile(totals[:, 0] / totals[:, 1], (2.5, 97.5)).tolist()})
    return {"rows": rows, "contrasts": paired,
            "checks": {k: (sum if k == "levels" else max)(r["checks"][k] for r in records)
                       for k in ("levels", "clean_fixed_max", "fixed_remote_max", "stats_only_remote_max")}}


def write_report(out, result, manifest):
    lines = ["# FCOS feature transfer and GroupNorm", "",
             f"Exploratory replay on {len(manifest['image_ids'])} development images. "
             f"Candidate correspondence uses the {manifest['rule']} rule. "
             "Threshold outcomes and remote logits come from the same annotated interventions.", "",
             "| Group | Recipient | Intervention | Outcomes changed | Mean remote RMS (logits) | Remote score crossings |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in result["rows"]:
        rms = r["mean_case_remote_rms"]
        lines.append(f"| {r['group']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | "
                     + (f"{rms:.5f} |" if rms is not None else "— |")
                     + f" {r['remote_crossings']}/{r['remote_cells']} |")
    lines += ["", "## Paired image bootstrap", "",
              "| Group | Recipient | Contrast | Rate difference | 95% interval |",
              "| --- | --- | --- | ---: | ---: |"]
    for r in result["contrasts"]:
        a, b = r["ci"]
        lines.append(f"| {r['group']} | {r['side']} | {' minus '.join(r['contrast'])} | "
                     f"{r['rate_delta']:+.1%} | [{a:+.1%}, {b:+.1%}] |")
    c = result["checks"]
    lines += ["", f"Checks across {c['levels']} candidate-level patches. Maximum clean fixed-statistics error "
              f"{c['clean_fixed_max']:.3g} logit. Maximum remote shift with statistics fixed "
              f"{c['fixed_remote_max']:.3g} logit. Maximum remote difference between full and "
              f"statistics-only inputs replayed with the same patched moments {c['stats_only_remote_max']:.3g} logit. "
              "Remote crossings are raw person scores at 0.50 before filtering. Only selected logits enter postprocessing."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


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
        raise SystemExit("No development images selected")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(3)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    head = model.head.classification_head
    convs = [x for x in [*head.conv, head.cls_logits] if isinstance(x, nn.Conv2d)]
    if len(convs) != fpn.RADIUS or any((x.kernel_size, x.stride, x.padding, x.dilation) != (
            (3, 3), (1, 1), (1, 1), (1, 1)) for x in convs):
        raise SystemExit("Unexpected classification receptive field")
    if sum(isinstance(x, nn.GroupNorm) for x in head.conv) != 4:
        raise SystemExit("Expected four GroupNorm layers")
    out = OUT / args.tag
    path = out / "manifest.json"
    manifest = {"image_ids": ids, "rule": args.rule, "device": str(device), "tolerance": TOL,
                "weights_sha256": pilot.sha(pilot.CHECKPOINT), "source_sha256": digest_of_shards(fpn.SOURCE),
                "code_sha256": {**fpn.hashes(), pilot.rel(Path(__file__)): pilot.sha(Path(__file__))}}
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
    write_report(out, result, manifest)
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(out / "manifest.json")})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
