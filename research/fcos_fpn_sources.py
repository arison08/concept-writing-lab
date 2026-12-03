"""Replay native FCOS pyramid paths and isolate their resize-induced changes."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
import fcos_tower_replay as tower
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_fpn_sources"
MODES = ("full", "lateral", "top_down", "coarse_extra", "c3", "c4", "c5", "c4_or_c5")
TOL = 2e-5


def up(x, lateral):
    return F.interpolate(x, size=lateral.shape[-2:], mode="nearest")


def pyramid_parts(network, body, native, checks):
    """Split P3–P5 by source using telescoping native affine FPN readouts."""
    if len(body) != 3 or len(native) != 5 or not network.extra_blocks.use_P5:
        raise RuntimeError("Expected FCOS P3–P5 and P5-fed P6/P7")
    layers = list(network.layer_blocks)
    if any(len(block) != 1 or not isinstance(block[0], nn.Conv2d) for block in layers):
        raise RuntimeError("Expected an affine smoothing convolution at each base FPN level")
    c3, c4, c5 = [network.get_result_from_inner_blocks(x, i) for i, x in enumerate(body)]
    i4 = c4 + up(c5, c4)
    i3 = c3 + up(i4, c3)
    smooth = network.get_result_from_layer_blocks
    p3, p4, p5 = smooth(i3, 0), smooth(i4, 1), smooth(c5, 2)
    expected, _ = network.extra_blocks([p3, p4, p5], body, ["0", "1", "2"])
    if any(not torch.equal(a, b) for a, b in zip(expected, native, strict=True)):
        raise RuntimeError("Native FPN replay differed")
    p3_local = smooth(c3, 0)
    p3_mid = smooth(c3 + up(c4, c3), 0)
    p4_local = smooth(c4, 1)
    parts = [{"c3": p3_local, "c4": p3_mid - p3_local, "c5": p3 - p3_mid},
             {"c4": p4_local, "c5": p4 - p4_local}, {"c5": p5},
             {"extra": native[3]}, {"extra": native[4]}]
    for p, terms in zip(native, parts, strict=True):
        err = float((sum(terms.values()) - p).abs().max())
        checks["sum_max"] = max(checks["sum_max"], err)
        if err > TOL:
            raise RuntimeError(f"FPN components did not sum, error {err:g}")
    checks["native_pyramids"] += 1
    return parts


def capture(model, image, checks):
    body = []

    def grab(_module, args):
        body.append(list(args[0].values()))

    net = model.backbone.fpn
    with net.register_forward_pre_hook(grab):
        runs, maps, traces = fpn.capture(model, image)
    components = {side: pyramid_parts(net, tensors, maps[side], checks)
                  for side, tensors in zip(runs, body, strict=True)}
    return runs, maps, traces, components


def sample(x, grid):
    return F.grid_sample(x, grid, mode="bilinear", align_corners=True)[0, :, 0].T


def mode_delta(mode, parts, local, full):
    if mode == "full":
        return full
    if mode in ("lateral", "top_down"):
        names = [k for k in parts if k != "extra" and (k == local) == (mode == "lateral")]
    elif mode == "coarse_extra":
        names = ["extra"] if "extra" in parts else []
    elif mode == "c4_or_c5":
        names = [k for k in ("c4", "c5") if k in parts]
    else:
        names = [mode] if mode in parts else []
    return sum((parts[k] for k in names), torch.zeros_like(full))


def for_level(model, runs, maps, components, side, level, keys, checks):
    other = "resize" if side == "orig" else "orig"
    f = maps[side][level]
    geo = fpn.geometry(runs[side], runs[other], keys, level, f.device)
    if geo is None:
        return None
    y, x, grid = geo
    values = f[0, :, y, x].T
    full = sample(maps[other][level], grid) - values
    parts = {name: sample(v, grid) - components[side][level][name][0, :, y, x].T
             for name, v in components[other][level].items()}
    error = float((sum(parts.values()) - full).abs().max())
    checks["aligned_sum_max"] = max(checks["aligned_sum_max"], error)
    if error > TOL:
        raise RuntimeError(f"Aligned components did not sum, error {error:g}")
    local = ("c3", "c4", "c5")[level] if level < 3 else None
    head = model.head.classification_head
    clean, stats = gn.logits(head, f)
    native = runs[side].cls[level][:, pilot.PERSON]
    if not torch.equal(clean.flatten(), native):
        raise RuntimeError("Classification logits differ")
    loc = torch.tensor([k[1] for k in keys], device=f.device)
    vals = {"baseline": native[loc]}
    for mode in MODES:
        change = mode_delta(mode, parts, local, full)
        if not change.any():
            vals[mode] = vals["baseline"]
            continue
        patch = f.clone()
        patch[0, :, y, x] = (values + change).T
        read, _ = gn.logits(head, patch, stats)
        vals[mode] = read.flatten()[loc]
    return keys, vals


def measure(model, coco, device, iid, rule):
    c = {"native_pyramids": 0, "sum_max": 0.0, "aligned_sum_max": 0.0}
    out = {"image_id": iid, "checks": c, "rows": [], "candidate_levels": {}}
    saved = fpn.load_record(iid)
    cases = fpn.cases(saved, {"resize_only", "neither"}, rule)
    if not cases:
        return out
    saved, image = fpn.image_input(coco, iid, device)
    runs, maps, traces, components = capture(model, image, c)
    anns = saved["annotations"]
    matches = {s: mech.match(t, anns) for s, t in traces.items()}
    counts = Counter()
    for obj in cases:
        pair = obj["correspondence"][rule]["pair"]
        for side, run in runs.items():
            base = matches[side]
            gi = base["gt_ids"].index(obj["ann_id"])
            before = fpn.verify_base(base, saved, side, gi, obj)
            members = mech.region_members(traces[side], tuple(pair[side]))
            pieces = []
            for level in sorted({l for l, _ in members}):
                piece = for_level(model, runs, maps, components, side, level,
                                  [k for k in members if k[0] == level], c)
                if piece is not None:
                    pieces.append(piece)
                    counts[obj["outcome"], side, level] += len(piece[0])
            if not pieces:
                continue
            clean = torch.cat([p["baseline"] for _, p in pieces])
            target = torch.cat([p["full"] for _, p in pieces])
            for mode in MODES:
                ov = {key: {"cls": v} for ks, values in pieces for key, v in zip(ks, values[mode], strict=True)}
                tr = mech.replay(run, ov)
                if tr.box_ov or any(not torch.equal(a, b) for a, b in zip(tr.ctr_eff, run.ctr, strict=True)):
                    raise RuntimeError("Replay changed geometry or centerness")
                after = mech.target(mech.match(tr, anns), gi)
                pred = torch.cat([p[mode] for _, p in pieces])
                out["rows"].append({"ann_id": obj["ann_id"], "outcome": obj["outcome"], "side": side,
                                    "mode": mode, "changed": before["success"] != after["success"],
                                    "logit_mse": float((pred - target).square().mean()),
                                    "zero_mse": float((clean - target).square().mean())})
    out["candidate_levels"] = {"|".join(map(str, k)): v for k, v in counts.items()}
    return out


def summarize(records):
    # Use the tower's same image bootstrap and zero-change comparison.
    result = tower.score(records)
    checks = result["checks"]
    checks["native_pyramids"] = sum(r["checks"]["native_pyramids"] for r in records)
    counts = Counter()
    for r in records:
        counts.update(r["candidate_levels"])
    result["candidate_levels"] = dict(counts)
    contrasts = []
    idx = np.random.default_rng(fpn.SEED).integers(0, len(records), (5000, len(records)))
    for side in ("orig", "resize"):
        for a, b in (("lateral", "top_down"), ("c3", "c4_or_c5")):
            per_image = np.zeros((len(records), 3))
            for i, rec in enumerate(records):
                for row in rec["rows"]:
                    if row["outcome"] != "resize_only" or row["side"] != side:
                        continue
                    if row["mode"] == a:
                        per_image[i] += row["changed"], row["logit_mse"], row["zero_mse"]
                    if row["mode"] == b:
                        per_image[i] -= row["changed"], row["logit_mse"], 0
            d = per_image[idx].sum(1)
            valid = d[:, 2] > 0
            if valid.any():
                value = -per_image[:, 1].sum() / per_image[:, 2].sum()
                contrasts.append({"side": side, "a": a, "b": b, "r2_difference": float(value),
                                  "ci": np.percentile(-d[valid, 1] / d[valid, 2], [2.5, 97.5]).tolist()})
    result["paired_r2"] = contrasts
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
    device = torch.device(args.device)
    model = pilot.load_model(device, mech.FLOOR)
    coco, _, _, _ = pilot.coco_and_order()
    out = OUT / args.tag
    path = out / "manifest.json"
    manifest = {"image_ids": ids, "rule": args.rule, "device": str(device), "tolerance": TOL,
                "weights_sha256": pilot.sha(pilot.CHECKPOINT), "source_sha256": digest_of_shards(fpn.SOURCE),
                "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                    for f in (__file__, gn.__file__, tower.__file__)}}}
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
    result = summarize(records)
    lines = ["# FCOS pyramid source replay", "",
             f"Descriptive classification-only replay on {len(ids)} development images ({args.rule} alignment). "
             "GroupNorm, centerness and box geometry stayed fixed. P6/P7 are reported together as coarse extra levels.",
             "", "| Cohort | Recipient | Path patched | Outcomes changed | Logit R² vs zero | 95% interval |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in result["results"]:
        ci = r["ci"]
        lines.append(f"| {r['outcome']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | "
                     + (f"{r['r2_vs_zero']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |" if ci else "— | — |"))
    lines += ["", "## Paired R² contrasts for resize-only cases", ""]
    for r in result["paired_r2"]:
        lines.append(f"- {r['side']} · {r['a']} minus {r['b']} · {r['r2_difference']:+.3f} "
                     f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}].")
    lines += ["", f"Replay checks: `{json.dumps(result['checks'])}`.",
              f"Candidate coverage by level: `{json.dumps(result['candidate_levels'])}`."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(out / "manifest.json")})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
