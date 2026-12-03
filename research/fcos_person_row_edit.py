"""Evaluate a gradient-free edit to FCOS's person classification convolution."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_person_row_edit"
DOSES = (0.25, 0.5, 1.0, 2.0)
FP_ALLOWANCE = 0.10  # Added false positives per calibration image.
GRID = np.append(np.arange(0.35, 0.651, 0.005), (mech.OP, 1.0))
BASE, THRESHOLD, EDIT, RANDOM = "baseline", "threshold", "edit", "random"
CONTROLS = (THRESHOLD, RANDOM, "affine", "shuffled")


def hashes():
    return {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f)) for f in (__file__, gn.__file__)}}


def splits():
    train, test = fpn.registry()
    cut = 2 * len(train) // 3
    return train[:cut], train[cut:], test


def grab_tower(head, fn):
    features = []

    def save(_module, inputs):
        features.append(inputs[0])

    with head.cls_logits.register_forward_pre_hook(save):
        out = fn()
    return out, features


def columns(f, locs):
    """Extract the padded 3×3 receptive fields of the final convolution."""
    w = f.shape[-1]
    y, x = locs // w, locs % w
    f = F.pad(f[0], (1, 1, 1, 1))
    return torch.stack([f[:, y + dy, x + dx].T for dy in range(3) for dx in range(3)],
                       dim=-1).flatten(1)


def fit_image(model, coco, device, iid):
    record = fpn.load_record(iid)
    targets = fpn.cases(record, {"resize_only"}, "primary")
    if not targets:
        return None
    record, image = fpn.image_input(coco, iid, device)
    runs, maps, traces = fpn.capture(model, image)
    head = model.head.classification_head
    run = runs["orig"]
    feats = [head.conv(x) for x in maps["orig"]]
    options = {}
    for obj in targets:
        pair = obj["correspondence"]["primary"]["pair"]
        for level, keys, _, y, x, values, delta in fpn.regions(runs, maps, traces, pair, "orig"):
            base = maps["orig"][level]
            z, stats = gn.logits(head, base)
            patch = base.clone()
            patch[0, :, y, x] = (values + delta).T
            new, _ = gn.logits(head, patch, stats)
            for key in keys:
                options.setdefault(key, []).append(float((new - z).flatten()[key[1]]))
    if not options:
        return None
    target_rows, changes, preserve_rows = [], [], []
    for level, f in enumerate(feats):
        t = sorted(loc for l, loc in options if l == level)
        if t:
            target_rows.append(columns(f, torch.tensor(t, device=device)).cpu())
            changes.extend(float(np.mean(options[(level, loc)])) for loc in t)
        scores = (run.cls[level][:, pilot.PERSON].sigmoid() * run.ctr[level].flatten().sigmoid()).sqrt()
        scores = scores.clone()
        scores[t] = -1
        # Preserve strong alternatives, including pre-filter competitors, at all pyramid levels.
        locs = scores.topk(min(len(scores), 12)).indices
        preserve_rows.append(columns(f, locs[scores[locs] >= mech.FLOOR]).cpu())
    return torch.cat(target_rows), torch.tensor(changes), torch.cat(preserve_rows)


def fit_design(samples):
    design, target = [], []
    for x, y, preserve in samples:
        fit_scale = len(x)**-0.5
        design.append(x * fit_scale)
        target.append(y * fit_scale)
        if len(preserve):
            design.append(preserve / len(preserve)**0.5)
            target.append(torch.zeros(len(preserve)))
    return torch.cat(design).double(), torch.cat(target).double()


def fit_row(design, targets):
    # The dual ridge system works even when only a few images contribute.
    gram = design @ design.T
    penalty = gram.diag().mean() * 0.1
    gram.diagonal().add_(penalty)
    return (design.T @ torch.linalg.solve(gram, targets)).float()


def fit(model, coco, device, ids):
    samples, used = [], []
    for iid in ids:
        got = fit_image(model, coco, device, iid)
        if got is not None:
            samples.append(got)
            used.append(iid)
    if len(samples) < 2:
        raise RuntimeError("Need at least two fit images with aligned target features")
    design, target = fit_design(samples)
    row = fit_row(design, target)
    if not torch.isfinite(row).all() or row.norm() == 0:
        raise RuntimeError("Fitted edit row is invalid")
    random = torch.randn(row.shape, generator=torch.Generator().manual_seed(fpn.SEED))
    random -= (random @ row) * row / row.square().sum()
    random *= row.norm() / random.norm()
    native = model.head.classification_head.cls_logits.weight[pilot.PERSON].flatten().double().cpu()
    affine_design = torch.stack((design @ native, torch.cat([
        value for x, _, keep in samples
        for value in (torch.full((len(x),), len(x)**-0.5),
                      torch.full((len(keep),), len(keep)**-0.5) if len(keep) else torch.empty(0))
    ]).double()), dim=1)
    affine = torch.linalg.solve(affine_design.T @ affine_design + 0.1 * torch.eye(2),
                                affine_design.T @ target)
    rng = torch.Generator().manual_seed(fpn.SEED)
    labels = torch.cat([s[1] for s in samples])
    shuffled = labels[torch.randperm(len(labels), generator=rng)]
    shuffled_samples = [(x, y, keep) for (x, _, keep), y in zip(samples, shuffled.split(
        [len(s[1]) for s in samples]), strict=True)]
    _, shuffled_target = fit_design(shuffled_samples)
    return {"used_ids": used, "n_targets": sum(len(s[0]) for s in samples),
            "row": row.tolist(), "random_row": random.tolist(),
            "shuffled_row": fit_row(design, shuffled_target).tolist(),
            "affine_row": (affine[0] * native).float().tolist(), "affine_bias": float(affine[1])}


def forward_orig(model, image):
    head = model.head.classification_head
    return grab_tower(head, lambda: mech.forward(model, image, "orig", 1.0, with_model_ref=False))


def trace_with_edit(run, feats, model, row, dose, bias=0):
    head = model.head.classification_head.cls_logits
    weight, offsets = head.weight.clone(), head.bias.clone()
    weight[pilot.PERSON].add_(row.reshape_as(weight[pilot.PERSON]) * dose)
    offsets[pilot.PERSON] += bias * dose
    logits = [F.conv2d(f, weight, offsets, padding=1)[0].permute(1, 2, 0).reshape(-1, run.K)
              for f in feats]
    keep = torch.arange(run.K, device=weight.device) != pilot.PERSON
    if any(not torch.equal(a[:, keep], b[:, keep]) for a, b in zip(logits, run.cls, strict=True)):
        raise RuntimeError("A person-row edit changed another class logit")
    edited = mech.Run(run.name, logits, run.ctr, run.reg, run.anc, run.shapes, run.padded_hw,
                      run.input_hw, run.orig_hw, run.box_coder, run.floor, run.topk, run.nms_thresh, run.cap)
    return mech.replay(edited)


def check_weight_edit(model, image, run, feats, row):
    head = model.head.classification_head.cls_logits
    saved = head.weight[pilot.PERSON].clone()
    try:
        head.weight[pilot.PERSON].add_(row.reshape_as(saved))
        real, _ = forward_orig(model, image)
    finally:
        head.weight[pilot.PERSON].copy_(saved)
    expected = trace_with_edit(run, feats, model, row, 1.0)
    for a, b, c, d in zip(real.cls, expected.cls_eff, real.ctr, run.ctr, strict=True):
        if not torch.equal(c, d):
            raise RuntimeError("Weight edit changed centerness")
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for a, b in zip(real.decoded, run.decoded, strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("Weight edit changed raw geometry")
    for key in ("labels", "boxes", "scores"):
        torch.testing.assert_close(real.native[key], expected.outputs()[key], atol=0, rtol=0)


def tallies(match, level, cohort, base_hits):
    tp, fp = mech.counts(match, level)
    hits = {a for a, d in zip(match["gt_ids"], match["g2d"]) if d >= 0 and match["scores"][d] >= level}
    return [tp, fp, len(hits & cohort), len(base_hits - hits)]


def collect(model, coco, device, iid, rows, variants, checked):
    source, image = fpn.image_input(coco, iid, device)
    run, feats = forward_orig(model, image)
    trace = mech.replay(run)
    if not mech.exact_equal(trace.outputs(), run.native):
        raise RuntimeError("Baseline does not match native postprocessing")
    if not checked:
        check_weight_edit(model, image, run, feats, rows[EDIT][0])
    match = mech.match(trace, source["annotations"])
    cohort, base_hits = set(), set()
    for a, d in zip(match["gt_ids"], match["g2d"]):
        if d >= 0:
            s = match["scores"][d]
            if mech.BAND[0] <= s < mech.OP:
                cohort.add(a)
            elif s >= mech.OP:
                base_hits.add(a)
    out = {"image_id": iid, "cohort": len(cohort), BASE: tallies(match, mech.OP, cohort, base_hits)}
    for name, dose in variants:
        key = f"{name}:{dose}"
        if name == THRESHOLD:
            out[key] = tallies(match, dose, cohort, base_hits)
        else:
            row, bias = rows[name]
            changed = mech.match(trace_with_edit(run, feats, model, row, dose, bias), source["annotations"])
            out[key] = tallies(changed, mech.OP, cohort, base_hits)
    return out


def choose(cal):
    keys = cal[0].keys() - {"image_id", "cohort"}
    totals = {k: np.sum([r[k] for r in cal], axis=0).tolist() for k in keys}
    tp, fp, *_ = totals[BASE]
    budget = fp + int(FP_ALLOWANCE * len(cal))

    def best(prefix, cap, extra):
        keys = [k for k, v in totals.items() if k.startswith(prefix + ":") and v[1] <= cap]
        keys += [k for k in extra if totals[k][1] <= cap]
        return max(keys, key=lambda k: (totals[k][0], -totals[k][1], -totals[k][3], k), default=None)

    edit = best(EDIT, budget, [BASE])
    if totals[edit][0] <= tp:
        edit = BASE
    cap = totals[edit][1]
    return {"edit": edit, **{k: best(k, cap, [BASE]) for k in CONTROLS},
            "unit_threshold": best(THRESHOLD, totals["edit:1.0"][1], [BASE]), "budget": budget, "totals": totals}


def evaluate(records, sel):
    names = [BASE, EDIT, *(name for name in CONTROLS if sel[name] is not None)]
    keys = [BASE, *(sel[k] for k in names[1:])]
    data = {name: np.array([r[k] for r in records]) for name, k in zip(names, keys, strict=True)}
    indices = np.random.default_rng(fpn.SEED).integers(0, len(records), (5000, len(records)))
    paired = {}
    for name in (name for name in names if name != EDIT):
        d = data[EDIT] - data[name]
        draws = d[indices].mean(1)
        paired[name] = {"delta_per_image": d.mean(0).tolist(),
                        "ci": np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()}
    return {"n_images": len(records), "cohort": sum(r["cohort"] for r in records),
            "totals": {k: v.sum(0).tolist() for k, v in data.items()}, "edit_minus": paired,
            "unit_dose_totals": {k: np.sum([r[k] for r in records], axis=0).tolist()
                                 for k in ("edit:1.0", sel["unit_threshold"])}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    device = torch.device(args.device)
    train, cal, test = splits()
    if args.smoke:
        train, cal, test = train[:37], cal[:3], test[:5]
    out = OUT / args.tag
    manifest = {"fit": train, "calibration": cal, "test": test, "code_sha256": hashes(), "device": str(device),
                "weights_sha256": pilot.sha(pilot.CHECKPOINT), "source_sha256": digest_of_shards(fpn.SOURCE)}
    pilot.write_new(out / "manifest.json", manifest)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    weights = fit(model, coco, device, train)
    pilot.write_new(out / "fit.json", weights)
    rows = {k: (torch.tensor(weights[field], device=device), weights.get(f"{k}_bias", 0))
            for k, field in ((EDIT, "row"), (RANDOM, "random_row"), ("affine", "affine_row"),
                             ("shuffled", "shuffled_row"))}
    variants = [(k, d) for k in rows for d in DOSES] + [(THRESHOLD, float(round(x, 3))) for x in sorted(set(GRID))]
    calibration = [collect(model, coco, device, i, rows, variants, j > 0) for j, i in enumerate(cal)]
    selection = choose(calibration)
    pilot.write_new(out / "calibration.json", {"selection": selection, "images": calibration})
    frozen = sorted(({selection[k] for k in (EDIT, *CONTROLS, "unit_threshold")} | {"edit:1.0"}) - {BASE, None})
    variants = [(key.split(":")[0], float(key.split(":")[1])) for key in frozen]
    records = [collect(model, coco, device, i, rows, variants, True) for i in test]
    pilot.write_new(out / "test_rows.json", records)
    result = evaluate(records, selection)
    pilot.write_new(out / "score.json", result)
    print(json.dumps({"selection": {k: selection[k] for k in (EDIT, *CONTROLS)},
                      "test": result}, indent=2))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
