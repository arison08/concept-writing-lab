"""Change person scale on a fixed FCOS tensor grid and replay native backbone states."""
import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_c5_routing as routing
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
import fcos_tower_replay as tower
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_fixed_canvas_zoom"
SCALE = 1.2
STAGES = ("c5_full", "b0_local", "b1_local", "b2_local", "b3_local")


def warp(image, center, scale):
    h, w = image.shape[-2:]
    cx, cy = center
    y, x = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype) + 0.5,
                          torch.arange(w, device=image.device, dtype=image.dtype) + 0.5, indexing="ij")
    x, y = cx + (x - cx) / scale, cy + (y - cy) / scale
    grid = torch.stack((2 * x / w - 1, 2 * y / h - 1), dim=-1)
    out = F.grid_sample(image[None], grid[None], align_corners=False, padding_mode="border")[0]
    valid = (x >= 0.5) & (x <= w - 0.5) & (y >= 0.5) & (y <= h - 0.5)
    return out, valid


def zoom_inputs(image, center):
    zoomed, _ = warp(image, center, SCALE)
    cycle, inside = warp(zoomed, center, 1 / SCALE)
    return zoomed, torch.where(inside, cycle, image)


def zoom_annotations(anns, center, shape):
    h, w = shape
    cx, cy = center
    result = []
    for a in anns:
        x1, y1, x2, y2 = a["bbox"]
        x1, x2 = [min(w, max(0, cx + SCALE * (v - cx))) for v in (x1, x2)]
        y1, y2 = [min(h, max(0, cy + SCALE * (v - cy))) for v in (y1, y2)]
        if x2 > x1 and y2 > y1:
            result.append({**a, "bbox": [x1, y1, x2, y2]})
    return result


def capture(model, image):
    blocks = list(model.backbone.body.layer4)
    states, maps = [], []

    def start(_m, args):
        states.append(args[0])

    def stage(_m, _args, out):
        states.append(out)

    def pyramid(_m, _args, out):
        maps.extend(out.values())

    with ExitStack() as stack:
        stack.enter_context(blocks[0].register_forward_pre_hook(start))
        for b in blocks:
            stack.enter_context(b.register_forward_hook(stage))
        stack.enter_context(model.backbone.register_forward_hook(pyramid))
        run = mech.forward(model, image, "orig", 1.0, with_model_ref=False)
    if len(states) != 4 or len(maps) != 5:
        raise RuntimeError("Unexpected backbone layout")
    trace = mech.replay(run)
    if not mech.exact_equal(trace.outputs(), run.native):
        raise RuntimeError("Native detections differ")
    return run, trace, states, maps


def equal_grids(a, b):
    if (a.shapes, a.input_hw, a.padded_hw, a.orig_hw) != (b.shapes, b.input_hw, b.padded_hw, b.orig_hw):
        raise RuntimeError("Fixed-canvas test changed the feature grid")
    if any(not torch.equal(x, y) for x, y in zip(a.anc, b.anc, strict=True)):
        raise RuntimeError("Fixed-canvas test changed anchor locations")


def local_masks(run, keys, device):
    h, w = run.shapes[2]
    mask = torch.zeros((h, w), dtype=torch.bool, device=device)
    for level, loc in keys:
        if level > 1:
            continue
        y, x = run.cell(level, loc)
        for k in range(level, 2):
            fh, fw = run.shapes[k]
            ch, cw = run.shapes[k + 1]
            y, x = y * ch // fh, x * cw // fw
        mask[y, x] = True
    small = tower.expand(mask, 1) & routing.real_mask(run, 2, device)
    c4 = F.interpolate(small[None, None].float(), size=run.shapes[1], mode="nearest")[0, 0].bool()
    return (c4 & routing.real_mask(run, 1, device), small, small, small)


def c5_changes(model, run, base, donor, members):
    blocks = list(model.backbone.body.layer4)
    project = lambda f: model.backbone.fpn.get_result_from_inner_blocks(f, -1)
    masks = local_masks(run, members, base[0].device)
    native = project(base[-1])
    out = {"c5_full": project(donor[-1]) - native}
    reference = base[0]
    for block in blocks:
        reference = block(reference)
    if not torch.equal(reference, base[-1]):
        raise RuntimeError("Clean C5 suffix differs from native")
    for i, (a, b, keep) in enumerate(zip(base, donor, masks, strict=True)):
        x = torch.where(keep, b, a)
        for block in blocks[i:]:
            x = block(x)
        out[f"b{i}_local"] = project(x) - native
    return out


def replay_levels(model, run, maps, members, changes):
    outputs = {name: {} for name in STAGES}
    for level in (0, 1):
        keys = [k for k in members if k[0] == level]
        if not keys:
            continue
        device = maps[level].device
        geo = fpn.geometry(run, run, keys, level, device)
        if geo is None:
            continue
        y, x, _ = geo
        loc = torch.tensor([k[1] for k in keys], device=device)
        frame = maps[level]
        head = model.head.classification_head
        clean, stats = gn.logits(head, frame)
        if not torch.equal(clean.flatten(), run.cls[level][:, pilot.PERSON]):
            raise RuntimeError("Clean fixed-grid classification differs")
        weight = model.backbone.fpn.layer_blocks[level][0].weight
        for name, value in changes.items():
            routed, _ = routing.route(value, routing.real_mask(run, 2, device), run, level)
            delta = F.conv2d(routed, weight, padding=1)
            patched = frame.clone()
            patched[0, :, y, x] += delta[0, :, y, x]
            logits, _ = gn.logits(head, patched, stats)
            outputs[name].update(zip(keys, logits.flatten()[loc], strict=True))
    return outputs


def target(match, ann):
    return mech.target(match, match["gt_ids"].index(ann))


def measure(model, coco, device, iid):
    saved = fpn.load_record(iid)
    cases = [o for o in saved["objects"] if o["group"] == "low_conf" and o["outcome"] in ("resize_only", "neither")]
    out = {"image_id": iid, "native": [], "rows": [], "excluded": 0, "grid_checks": 0}
    if not cases:
        return out
    saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    clean = capture(model, image)
    clean_match = mech.match(clean[1], anns)
    h, w = image.shape[-2:]
    for obj in cases:
        aid = obj["ann_id"]
        x1, y1, x2, y2 = obj["bbox"]
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        if (center[0] - SCALE * (x2 - x1) / 2 < 0 or center[0] + SCALE * (x2 - x1) / 2 > w
                or center[1] - SCALE * (y2 - y1) / 2 < 0 or center[1] + SCALE * (y2 - y1) / 2 > h):
            out["excluded"] += 1
            continue
        zoomed, cycle = zoom_inputs(image, center)
        zoom_anns = zoom_annotations(anns, center, (h, w))
        changed = capture(model, zoomed)
        control = mech.forward(model, cycle, "orig", 1.0, with_model_ref=False)
        for arm in (changed[0], control):
            equal_grids(clean[0], arm)
            out["grid_checks"] += 1
        zoom_match = mech.match(changed[1], zoom_anns)
        cycle_match = mech.match(mech.replay(control), anns)
        base_match = fpn.verify_base(clean_match, saved, "orig", clean_match["gt_ids"].index(aid), obj)
        zoom_match_obj = target(zoom_match, aid)
        cycle_match_obj = target(cycle_match, aid)
        keys = mech.region_members(clean[1], tuple(base_match["key"]))
        out["native"].append({"ann_id": aid, "outcome": obj["outcome"], "baseline": base_match,
                              "zoom": zoom_match_obj, "cycle": cycle_match_obj,
                              "mean_native_logit_zoom": float(np.mean([
                                  float(changed[0].cls[l][k, pilot.PERSON] - clean[0].cls[l][k, pilot.PERSON])
                                  for l, k in keys])),
                              "mean_native_logit_cycle": float(np.mean([
                                  float(control.cls[l][k, pilot.PERSON] - clean[0].cls[l][k, pilot.PERSON])
                                  for l, k in keys]))})
        for side, recv, donor, ground, before in (
            ("orig", clean, changed, anns, base_match),
            ("zoom", changed, clean, zoom_anns, zoom_match_obj),
        ):
            run, _, states, maps = recv
            delta = c5_changes(model, run, states, donor[2], keys)
            modes = replay_levels(model, run, maps, keys, delta)
            if not modes["c5_full"]:
                continue
            teacher = torch.stack(list(modes["c5_full"].values()))
            native = torch.stack([run.cls[l][k, pilot.PERSON] for l, k in modes["c5_full"]])
            full_donor = torch.stack([donor[0].cls[l][k, pilot.PERSON] for l, k in modes["c5_full"]])
            for name, ov in modes.items():
                tr = mech.replay(run, {k: {"cls": v} for k, v in ov.items()})
                if tr.box_ov or any(not torch.equal(a, b) for a, b in zip(tr.ctr_eff, run.ctr, strict=True)):
                    raise RuntimeError("Geometry or centerness changed")
                after = target(mech.match(tr, ground), aid)
                values = torch.stack(list(ov.values()))
                out["rows"].append({"ann_id": aid, "outcome": obj["outcome"], "side": side, "mode": name,
                                    "changed": before["success"] != after["success"],
                                    "conditional_on_zoom_rescue": zoom_match_obj["success"],
                                    "logit_mse": float((teacher - values).square().mean()),
                                    "zero_mse": float((teacher - native).square().mean()),
                                    "native_donor_mse": float((full_donor - teacher).square().mean()),
                                    "native_donor_zero_mse": float((full_donor - native).square().mean()),
                                    "candidate_locations": len(ov)})
    return out


def score(records):
    tower_input = []
    for r in records:
        cases = [x for x in r["rows"] if x["outcome"] != "resize_only" or x["conditional_on_zoom_rescue"]]
        tower_input.append({**r, "checks": {"levels": r["grid_checks"]}, "rows": cases})
    result = tower.score(tower_input)
    outcomes = defaultdict(list)
    for i, r in enumerate(records):
        for row in r["native"]:
            outcomes[row["outcome"]].append((i, row))
    result["native"] = {}
    idx = np.random.default_rng(fpn.SEED).integers(0, len(records), (5000, len(records)))
    for group, entries in outcomes.items():
        a = np.zeros((len(records), 5))
        for i, row in entries:
            a[i] += row["zoom"]["success"], row["cycle"]["success"], 1, row["mean_native_logit_zoom"], row["mean_native_logit_cycle"]
        z, c, n, lz, lc = a.sum(0)
        d = a[idx].sum(1)
        d = d[d[:, 2] > 0]
        result["native"][group] = {"n": int(n), "zoom": int(z), "cycle": int(c), "zoom_logit_mean": lz / n,
                                   "cycle_logit_mean": lc / n, "rate_delta": (z - c) / n,
                                   "ci": np.percentile((d[:, 0] - d[:, 1]) / d[:, 2], (2.5, 97.5)).tolist()}
    result["excluded"] = sum(r["excluded"] for r in records)
    result["c5_vs_native_zoom"] = {}
    for side in ("orig", "zoom"):
        a = np.zeros((len(records), 3))
        for i, rec in enumerate(tower_input):
            for row in rec["rows"]:
                if row["outcome"] == "resize_only" and row["side"] == side and row["mode"] == "c5_full":
                    a[i] += row["native_donor_mse"], row["native_donor_zero_mse"], 1
        t = a.sum(0)
        if t[1]:
            b = a[idx].sum(1)
            b = b[b[:, 1] > 0]
            result["c5_vs_native_zoom"][side] = {"cases": int(t[2]), "r2": float(1 - t[0] / t[1]),
                "ci": np.percentile(1 - b[:, 0] / b[:, 1], (2.5, 97.5)).tolist()}
    return result


def synthetic_checks():
    y, x = torch.meshgrid(torch.arange(32, dtype=torch.float64), torch.arange(40, dtype=torch.float64), indexing="ij")
    image = (x + 2 * y)[None]
    center = (20, 16)
    zoom, _ = warp(image, center, SCALE)
    identity, _ = warp(image, center, 1)
    torch.testing.assert_close(identity, image, atol=1e-12, rtol=0)
    expected = (x + 0.5 - center[0]) / SCALE + center[0] - 0.5 + 2 * (
        (y + 0.5 - center[1]) / SCALE + center[1] - 0.5)
    torch.testing.assert_close(zoom[0], expected, atol=1e-12, rtol=0)
    box = zoom_annotations([{"bbox": [10, 6, 30, 26]}], center, (32, 40))[0]["bbox"]
    assert box == [8, 4, 32, 28]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    synthetic_checks()
    _, ids = fpn.registry()
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("No images selected")
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    out = OUT / args.tag
    path = out / "manifest.json"
    man = {"image_ids": ids, "device": str(device), "zoom": SCALE,
           "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f))
                 for f in (__file__, gn.__file__, tower.__file__, routing.__file__)}},
           "weights_sha256": pilot.sha(pilot.CHECKPOINT), "source_sha256": digest_of_shards(fpn.SOURCE)}
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            r = pilot.read_gz(p)
        else:
            r = measure(model, coco, device, iid)
            pilot.write_gz(p, r)
        records.append(r)
        if i % 20 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}]", flush=True)
    result = score(records)
    lines = ["# FCOS fixed-canvas zoom", "",
             f"Development replay on {len(ids)} images. Zoom enlarges the entire image around the target person "
             "inside the unchanged canvas. The cycle restores original scale with two resamplings. "
             "All grids and anchors are exact across arms.", "",
             "| Cohort | Zoom rescued | Cycle rescued | Difference, 95% CI |", "| --- | ---: | ---: | ---: |"]
    for g, r in result["native"].items():
        a, b = r["ci"]
        lines.append(f"| {g} | {r['zoom']}/{r['n']} | {r['cycle']}/{r['n']} | "
                     f"{r['rate_delta']:+.1%} [{a:+.1%}, {b:+.1%}] |")
    lines += ["", "Native mean person-logit changes on original candidate locations:", ""]
    for g, r in result["native"].items():
        lines.append(f"- {g}: zoom {r['zoom_logit_mean']:+.3f}, cycle {r['cycle_logit_mean']:+.3f}.")
    lines += ["", "The resize-only stage rows include cases independently rescued by fixed-canvas zoom. "
              "B0 is the C4 input to layer4. The local arms share approximately the same image footprint. "
              "R² is relative to the full C5 transfer on selected P3/P4 logits, with recipient GroupNorm, "
              "centerness and geometry held fixed.", "",
              "| Cohort | Recipient | Stage | Threshold changes | Logit R² | 95% interval |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in result["results"]:
        ci = r["ci"]
        text = f"{r['r2_vs_zero']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |" if ci else "— | — |"
        lines.append(f"| {r['outcome']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | {text}")
    lines += ["", f"C5 transfer fidelity versus native zoom logit changes: `{json.dumps(result['c5_vs_native_zoom'])}`.",
              f"Grid equality checks: {result['checks']['levels']}. Target boxes cropped: {result['excluded']}."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
