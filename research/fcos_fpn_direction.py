"""Test whether a shared FPN feature direction mediates FCOS resize recovery."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import fcos_mechanism as mech
import fcos_aug_pilot as pilot
from phase_engine.store import digest_of_shards

SOURCE = mech.OUT / "trace__v2"
OUT = pilot.REPO / "research/audit/fcos_fpn_direction"
SEED = 17
RADIUS = 5  # Four 3×3 tower convolutions and the final 3×3 classification readout.
MODES = ("noop", "logit_oracle", "full", "direction", "residual", "rank4",
         "spatial_shuffle", "random0", "random1", "random2", "random3", "fixed_dose")


def hashes():
    return {pilot.rel(Path(f)): pilot.sha(Path(f)) for f in (__file__, mech.__file__, pilot.__file__)}


def registry():
    man = json.loads((SOURCE / "manifest.json").read_text())
    ids = mech.check_tuning(mech.tuning_registry())
    if man["image_ids"] != ids or not json.loads((SOURCE / "score.json").read_text())["checks"]["all_pass"]:
        raise SystemExit("Expected the complete, checked v2 mechanism trace")
    if mech.code_hashes() != man["code_sha256"]:
        raise SystemExit("Mechanism source code differs from trace v2")
    order = sorted(ids, key=lambda i: hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest())
    return order[:2 * len(ids) // 3], order[2 * len(ids) // 3:]


def load_record(iid):
    return pilot.read_gz(SOURCE / "shards" / f"image_{iid}.json.gz")


def cases(record, group, rule):
    return [o for o in record["objects"]
            if o["group"] == "low_conf" and o["outcome"] in group
            and o["correspondence"][rule]["status"] == "defensible"]


def capture(model, image):
    runs, maps, traces = {}, {}, {}
    for name, scale in mech.SIZES.items():
        def record(_module, _inputs, values):
            maps[name] = list(values.values())

        with model.backbone.register_forward_hook(record):
            runs[name] = mech.forward(model, image, name, scale, with_model_ref=False)
        traces[name] = mech.replay(runs[name])
        if not mech.exact_equal(traces[name].outputs(), runs[name].native):
            raise RuntimeError(f"{name} replay differs from native outputs")
    return runs, maps, traces


def geometry(recipient, donor, keys, level, device):
    """Union of in-image recipient cells in the candidates' convolutional neighborhoods."""
    h, w = recipient.shapes[level]
    dh, dw = donor.shapes[level]
    rx, ry = recipient.spacing_orig(level)
    dx, dy = donor.spacing_orig(level)
    rh, rw = recipient.orig_hw
    bound_y = min(h - 1, math.floor((rh - 1) / ry))
    bound_x = min(w - 1, math.floor((rw - 1) / rx))
    dh = min(dh, math.floor((rh - 1) / dy) + 1)
    dw = min(dw, math.floor((rw - 1) / dx) + 1)
    cells = {(y, x) for _, loc in keys for gy, gx in [divmod(loc, w)]
             for y in range(max(0, gy - RADIUS), min(bound_y, gy + RADIUS) + 1)
             for x in range(max(0, gx - RADIUS), min(bound_x, gx + RADIUS) + 1)
             if y * ry / dy <= dh - 1 and x * rx / dx <= dw - 1}
    if not cells:
        return None
    y, x = torch.tensor(sorted(cells), device=device).unbind(1)
    # align_corners=True maps integer coordinates to exact cell centers.
    gy = 2 * y.float() * (ry / dy) / max(1, donor.shapes[level][0] - 1) - 1
    gx = 2 * x.float() * (rx / dx) / max(1, donor.shapes[level][1] - 1) - 1
    return y, x, torch.stack((gx, gy), dim=-1)[None, None]


def regions(runs, maps, traces, pair, side):
    other = "resize" if side == "orig" else "orig"
    r, d = runs[side], runs[other]
    key = tuple(pair[side])
    keys = mech.region_members(traces[side], key)
    donors, _ = mech.region_donors(r, traces[side], d, traces[other], keys, key, tuple(pair[other]))
    out = []
    for level in sorted({k[0] for k in keys}):
        local = [k for k in keys if k[0] == level]
        cells = geometry(r, d, local, level, maps[side][level].device)
        if cells is None:
            continue
        y, x, grid = cells
        base = maps[side][level]
        values = base[0, :, y, x].T.contiguous()
        sampled = F.grid_sample(maps[other][level], grid, mode="bilinear", align_corners=True)[0, :, 0].T
        out.append((level, local, donors, y, x, values, sampled - values))
    return out


def verify_base(base_match, record, side, ann_index, obj):
    observed = mech.target(base_match, ann_index)
    saved = obj[side]
    if observed["key"] != saved["key"] or observed["matched"] != saved["matched"]:
        raise RuntimeError(f"Candidate changed for image {record['image_id']} annotation {obj['ann_id']}")
    if observed["matched"] and abs(observed["score"] - saved["score"]) > 1e-5:
        raise RuntimeError("Baseline detection score changed")
    return observed


def image_input(coco, iid, device):
    record = load_record(iid)
    image, digest = pilot.load_image(coco, iid, device)
    if digest != record["file_sha256"]:
        raise RuntimeError(f"Image changed for {iid}")
    return record, image


def fit(args, model, coco, device, fit_ids):
    fit_ids = fit_ids[:args.limit]
    source_sha = digest_of_shards(SOURCE)
    vecs, used_ids, used_objects = [], [], 0
    for iid in fit_ids:
        record = load_record(iid)
        selected = cases(record, {"resize_only"}, "primary")
        if not selected:
            continue
        record, image = image_input(coco, iid, device)
        runs, maps, traces = capture(model, image)
        image_vectors = []
        for obj in selected:
            pair = obj["correspondence"]["primary"]["pair"]
            regs = regions(runs, maps, traces, pair, "orig")
            if regs:
                image_vectors.append(torch.cat([r[-1] for r in regs]).mean(0).cpu())
        if image_vectors:
            vecs.append(torch.stack(image_vectors).mean(0))
            used_ids.append(iid)
            used_objects += len(image_vectors)
    if len(vecs) < 2:
        raise SystemExit("Need feature differences from at least two fit images")
    matrix = torch.stack(vecs)
    direction = F.normalize(matrix.mean(0), dim=0)
    if not torch.isfinite(direction).all() or not torch.isclose(direction.norm(), torch.ones(())):
        raise RuntimeError("Fit did not produce a unit direction")
    generator = torch.Generator().manual_seed(SEED)
    random = torch.randn((4, direction.numel()), generator=generator)
    random -= (random @ direction)[:, None] * direction
    random = F.normalize(random, dim=1)
    residuals = matrix - (matrix @ direction)[:, None] * direction
    _, _, vectors = torch.linalg.svd(residuals, full_matrices=False)
    # The first component is identical to the rank-one intervention.
    basis, _ = torch.linalg.qr(torch.cat((direction[None], vectors[:3])).T)
    out = OUT / f"fit__{args.tag}.json"
    pilot.write_new(out, {"fit_split_ids": fit_ids, "used_ids": used_ids, "objects": used_objects,
                          "direction": direction.tolist(), "random": random.tolist(),
                          "basis": basis.T.tolist(),
                          "fixed_dose": float((matrix @ direction).median()), "radius": RADIUS,
                          "source_sha256": source_sha, "files_sha256": hashes(), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
                          "device": str(device), "seed": SEED})
    print(f"Saved {pilot.rel(out)} from {used_objects} cases in {len(used_ids)} images", flush=True)


def intervention(model, run, features, regs, directions, basis, dose, mode, side):
    ov, samples = {}, []
    for level, keys, donors, y, x, values, delta in regs:
        if mode == "logit_oracle":
            logits = None
        else:
            patched = features[level].clone()
            if mode == "full":
                change = delta
            elif mode == "noop":
                change = torch.zeros_like(delta)
            elif mode == "fixed_dose":
                change = directions[0] * dose * (1 if side == "orig" else -1)
            elif mode == "residual":
                change = delta - (delta @ directions[0])[:, None] * directions[0]
            elif mode == "rank4":
                change = (delta @ basis.T) @ basis
            elif mode == "spatial_shuffle":
                generator = torch.Generator().manual_seed(SEED + level)
                perm = torch.randperm(len(delta), generator=generator).to(delta.device)
                change = delta[perm]
            else:
                direction = directions[0] if mode == "direction" else directions[int(mode[-1]) + 1]
                change = (delta @ directions[0])[:, None] * direction
            patched[0, :, y, x] = (values + change).T
            logits = model.head.classification_head([patched])[0, :, pilot.PERSON]
        for key in keys:
            if mode == "logit_oracle":
                dl, di = donors[key]
                value = dose.cls[dl][di, pilot.PERSON]
            else:
                value = logits[key[1]]
            samples.append((key, float(value - run.cls[level][key[1], pilot.PERSON])))
            ov[key] = {"cls": value}
    return mech.replay(run, ov), samples


def evaluate_image(model, coco, device, iid, fit_data, rule):
    record = load_record(iid)
    selected = cases(record, {"resize_only", "neither"}, rule)
    if not selected:
        return []
    record, image = image_input(coco, iid, device)
    runs, maps, traces = capture(model, image)
    anns = record["annotations"]
    matches = {side: mech.match(t, anns) for side, t in traces.items()}
    directions = torch.tensor([fit_data["direction"], *fit_data["random"]], device=device)
    basis = torch.tensor(fit_data["basis"], device=device)
    rows = []
    for obj in selected:
        pair = obj["correspondence"][rule]["pair"]
        for side in ("orig", "resize"):
            idx = matches[side]["gt_ids"].index(obj["ann_id"])
            observed = verify_base(matches[side], record, side, idx, obj)
            regs = regions(runs, maps, traces, pair, side)
            if not regs:
                continue
            other = "resize" if side == "orig" else "orig"
            base_tp, base_fp = mech.counts(matches[side], mech.OP)
            for mode in MODES:
                tr, delta = intervention(model, runs[side], maps[side], regs, directions, basis,
                                         runs[other] if mode == "logit_oracle" else fit_data["fixed_dose"],
                                         mode, side)
                if mode == "noop" and not mech.exact_equal(tr.outputs(), traces[side].outputs()):
                    raise RuntimeError("Classification replay no-op changed the final detections")
                if not mech.raw_boxes_unchanged(traces[side], tr):
                    raise RuntimeError("Classification patch changed raw boxes")
                if any(not torch.equal(a, b) for a, b in zip(tr.ctr_eff, traces[side].ctr_eff, strict=True)):
                    raise RuntimeError("Classification patch changed centerness")
                match = mech.match(tr, anns)
                after = mech.target(match, idx)
                tp, fp = mech.counts(match, mech.OP)
                rows.append({"image_id": iid, "ann_id": obj["ann_id"], "outcome": obj["outcome"],
                             "same_pair": obj["correspondence"]["primary"].get("pair") == obj["correspondence"]["sensitivity"].get("pair"),
                             "side": side, "mode": mode, "before": observed["success"], "after": after["success"],
                             "delta_tp": tp - base_tp, "delta_fp": fp - base_fp,
                             "candidate_logit_delta": delta})
    return rows


def summarize(records):
    groups = defaultdict(list)
    images = len(records)
    for rec in records:
        for row in rec["rows"]:
            groups[row["outcome"], row["side"], row["mode"]].append(row)
    # Missing images contribute zero numerator and denominator in each group.
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, images, size=(5000, images))
    positions = {r["image_id"]: j for j, r in enumerate(records)}
    results = []
    for (outcome, side, mode), rows in sorted(groups.items()):
        counts = np.zeros((images, 2))
        for r in rows:
            j = positions[r["image_id"]]
            counts[j] += (r["before"] != r["after"], 1)
        samples = counts[idx].sum(1)
        rates = samples[samples[:, 1] > 0]
        results.append({"outcome": outcome, "side": side, "mode": mode, "changed": int(counts[:, 0].sum()),
                        "n": len(rows), "ci": np.percentile(rates[:, 0] / rates[:, 1], [2.5, 97.5]).tolist(),
                        "mean_logit_delta": float(np.mean([np.mean([d for _, d in r["candidate_logit_delta"]]) for r in rows]))})
    paired = []
    for outcome, side in sorted({(o, s) for o, s, _ in groups}):
        for subset in ("all", "alignment_agrees"):
            modes = ("direction", "random0", "random1", "random2", "random3")
            arms = [{(r["image_id"], r["ann_id"]): r for r in groups[outcome, side, mode]
                     if subset == "all" or r["same_pair"]} for mode in modes]
            if not arms[0]:
                continue
            if any(a.keys() != arms[0].keys() for a in arms[1:]):
                raise RuntimeError("Direction and random intervention cohorts differ")
            counts = np.zeros((images, 2))
            for key, r in arms[0].items():
                controls = [a[key]["before"] != a[key]["after"] for a in arms[1:]]
                counts[positions[key[0]]] += (float(r["before"] != r["after"]) - np.mean(controls), 1)
            draws = counts[idx].sum(1)
            supported = draws[draws[:, 1] > 0]
            paired.append({"outcome": outcome, "side": side, "subset": subset, "n": len(arms[0]),
                           "delta_rate": float(counts[:, 0].sum() / counts[:, 1].sum()),
                           "ci": np.percentile(supported[:, 0] / supported[:, 1], [2.5, 97.5]).tolist()})
    return results, paired


def evaluate(args, model, coco, device, test_ids):
    fit_data = json.loads(args.fit.read_text())
    if (fit_data["files_sha256"] != hashes() or fit_data["source_sha256"] != digest_of_shards(SOURCE)
            or fit_data["weights_sha256"] != pilot.sha(pilot.CHECKPOINT) or fit_data["device"] != str(device)):
        raise SystemExit("Fit provenance or device differs")
    test_ids = test_ids[:args.limit]
    if set(test_ids) & set(fit_data["fit_split_ids"]):
        raise SystemExit("Fit and test images overlap")
    out = OUT / f"test__{args.tag}"
    manifest = {"fit_sha256": pilot.sha(args.fit), "image_ids": test_ids, "rule": args.rule,
                "files_sha256": hashes(), "device": str(device), "radius": RADIUS}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, manifest)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for iid in test_ids:
        path = shards / f"image_{iid}.json.gz"
        if path.exists():
            records.append(pilot.read_gz(path))
            continue
        rec = {"image_id": iid, "rows": evaluate_image(model, coco, device, iid, fit_data, args.rule)}
        pilot.write_gz(path, rec)
        records.append(rec)
    score, paired = summarize(records)
    report = ["# FCOS FPN feature-direction development test", "",
              f"{len(test_ids)} image-disjoint tuning images. Alignment: {args.rule}. The feature interventions "
              "target annotated cases. They measure mediation and do not estimate deployment performance. The "
              "entire classification level is recomputed with native GroupNorm; only the selected person logits enter "
              "postprocessing. Donor-derived projection magnitudes are also used for the random controls.", "",
              "| Cohort | Recipient | Intervention | Threshold outcomes changed | 95% interval |",
              "| --- | --- | --- | ---: | ---: |"]
    for r in score:
        a, b = r["ci"]
        report.append(f"| {r['outcome']} | {r['side']} | {r['mode']} | {r['changed']}/{r['n']} | {a:.1%}–{b:.1%} |")
    report += ["", "## Shared direction versus mean of four norm-matched random directions", "",
               "| Cohort | Recipient | Subset | Objects | Paired rate difference | 95% interval |",
               "| --- | --- | --- | ---: | ---: | ---: |"]
    for r in paired:
        a, b = r["ci"]
        report.append(f"| {r['outcome']} | {r['side']} | {r['subset']} | {r['n']} | "
                      f"{r['delta_rate']:+.1%} | [{a:+.1%}, {b:+.1%}] |")
    (out / "report.md").write_text("\n".join(report) + "\n")
    pilot.write_new(out / "score.json", {"results": score, "paired_random": paired,
                                       "manifest_sha256": pilot.sha(out / "manifest.json")})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("fit", "evaluate"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--rule", choices=("primary", "sensitivity"), default="primary")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.stage == "evaluate" and args.fit is None:
        ap.error("evaluate requires --fit")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(3)
    train, test = registry()
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    if args.stage == "fit":
        fit(args, model, coco, device, train)
    else:
        evaluate(args, model, coco, device, test)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
