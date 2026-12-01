"""Develop image-held-out predictors of an input-72 swap from rendered pixels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import solve

import block89_transfer as transfer
import natural_surround_controls as controls
from block4_relu_interaction import replay
from natural_surround_width_channels import WIDTH_ROW, pixels
from se_gain_runner.analysis import summarize
from spatial_trace_runner import measure, store

SOURCE = controls.OUT / "headroom_width_channels__v1"
PIXELS = controls.OUT / "headroom_gate__v1" / "result.json"
OUT = controls.OUT / "input72_pixel_width"
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
SEED = 20261201


def pixel_features(batches, cell):
    """Fixed spatial and spectral features of the input images and their edits."""
    r, c = (16 * i + 8 for i in cell)
    crop = lambda a: a[:, r - 64:r + 64, c - 64:c + 64]
    ctrl, center, nat_s, nat_cs = map(crop, batches["nat"])
    _, _, sh_s, sh_cs = map(crop, batches["shuf"])
    values = torch.stack([ctrl, center - ctrl, nat_s - ctrl, sh_s - ctrl,
                          nat_cs - center, sh_cs - center])
    spatial = F.avg_pool2d(values, 16).flatten()
    luminance = values.mean(1).numpy()
    freq = np.fft.fftfreq(128) * 128
    y, x = np.meshgrid(freq, freq, indexing="ij")
    rad, ang = np.hypot(x, y), np.arctan2(y, x) % np.pi
    taper = np.outer(np.hanning(128), np.hanning(128))
    power = abs(np.fft.fft2(luminance * taper)) ** 2 / 128**4
    bands = [(rad >= low) & (rad < high) & (ang >= a) & (ang < a + np.pi / 4)
             for low, high in ((1, 3), (3, 6), (6, 12), (12, 32))
             for a in np.arange(4) * np.pi / 4]
    energy = np.stack([np.sqrt(power[:, mask].sum(1)) for mask in bands], axis=1).ravel()
    return np.concatenate([spatial.numpy(), energy, luminance.std((1, 2)), [r / 320, c / 320]])


def local_width(det, windows):
    f = det.circ.block[-1](windows)
    h = det.circ.head_seq(f)
    return h[:, WIDTH_ROW, 1, 1]


def hybrid(det, windows, delta):
    """Use pixel-predicted channel-72 changes with the recipient's measured state."""
    before = windows.reshape(-1, 112, 3, 3)
    after = before.clone()
    edits = torch.stack((delta, -delta), dim=1).reshape(-1, 3, 3)
    after[:, 72] += edits
    differences = (local_width(det, after) - local_width(det, before)).reshape(-1, 2, 2)
    return ((differences[:, :, 1] - differences[:, :, 0]) * torch.tensor([1, -1])).numpy()


def fold_indices(ids, count, seed):
    shuffled = np.random.default_rng(seed).permutation(np.unique(ids))
    for group in np.array_split(shuffled, count):
        check = np.isin(ids, group)
        yield ~check, check


def fit(x, y, ids, alpha):
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inv]
    weights *= len(weights) / weights.sum()
    mu = np.average(x, weights=weights, axis=0)
    scale = np.sqrt(np.average((x - mu) ** 2, weights=weights, axis=0))
    valid = scale > 1e-7
    normalized = (x[:, valid] - mu[valid]) / scale[valid]
    ym = np.average(y, weights=weights, axis=0)
    z = normalized * np.sqrt(weights[:, None])
    targets = (y - ym) * np.sqrt(weights[:, None])
    if z.shape[1] > len(z):
        gram = z @ z.T
        gram.flat[::len(z) + 1] += alpha
        coef = z.T @ solve(gram, targets, assume_a="pos")
    else:
        gram = z.T @ z
        gram.flat[::len(gram) + 1] += alpha
        coef = solve(gram, z.T @ targets, assume_a="pos")
    return valid, mu[valid], scale[valid], ym, coef


def predict(model, x):
    valid, mean, scale, intercept, coef = model
    return (x[:, valid] - mean) / scale @ coef + intercept


def by_image(error, ids):
    return [dict(image_id=int(i), error=float(error[ids == i].mean())) for i in np.unique(ids)]


def median(y, ids):
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inv]
    result = []
    for col in y.T:
        order = np.argsort(col)
        index = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
        result.append(col[order[index]])
    return np.array(result)


def cross_validate(x, y, ids):
    preds = {k: np.zeros_like(y) for k in ("ridge", "constant", "zero")}
    choices = []
    for train, check in fold_indices(ids, 5, SEED):
        t, z, groups = x[train], y[train], ids[train]
        losses = []
        for alpha in ALPHAS:
            values = np.empty_like(z)
            for a, b in fold_indices(groups, 4, SEED + 1):
                values[b] = predict(fit(t[a], z[a], groups[a], alpha), t[b])
            losses.append(np.mean([r["error"] for r in by_image(abs(values - z), groups)]))
        alpha = ALPHAS[int(np.argmin(losses))]
        choices.append(alpha)
        preds["ridge"][check] = predict(fit(t, z, groups, alpha), x[check])
        preds["constant"][check] = median(z, groups)
    return preds, choices


def report_scores(y, preds, ids):
    errors = {k: by_image(abs(v - y), ids) for k, v in preds.items()}
    out = {k: summarize(v, "error", 5000, SEED) for k, v in errors.items()}
    for model in preds.keys() - {"zero", "constant"}:
        for baseline in ("zero", "constant"):
            rows = [dict(image_id=a["image_id"], error=a["error"] - b["error"])
                    for a, b in zip(errors[model], errors[baseline], strict=True)]
            out[f"{model}_minus_{baseline}"] = summarize(rows, "error", 5000, SEED)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    root = OUT / args.tag
    source, payloads, _ = store.read_run(SOURCE)
    ids = source["image_ids"]
    if len(payloads) != 46 or len(ids) != 46:
        raise SystemExit("Expected the complete boundary validation development run")
    proto, trace, ctx, grid, _ = transfer.setup(2)
    expected_ids, _ = store.split_ids(trace, "evaluation")
    if ids != expected_ids:
        raise SystemExit("Development IDs differ from the saved boundary validation group")
    pixel_rows = json.loads(PIXELS.read_text())["rows"]
    selected = {(r["image_id"], tuple(r["cell"])): r for r in pixel_rows if r["accepted"] is not None}
    if args.smoke:
        ids, payloads = ids[:2], payloads[:2]
    run = store.RunStore(root)
    run.open(dict(image_ids=ids, source=store.rel(SOURCE), source_hashes=store.shard_hashes(SOURCE),
                  pixel_sha256=store.sha256(PIXELS), script_sha256=store.sha256(__file__),
                  smoke=args.smoke, seed=SEED, alphas=list(ALPHAS)), fresh_only=args.smoke)
    try:
        for n, (iid, payload) in enumerate(zip(ids, payloads, strict=True), 1):
            if run.done(iid):
                continue
            image = dict(image_id=iid, raw=ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid), cache={})
            units = []
            for ref in payload["units"]:
                cell = tuple(ref["cell"])
                batches = pixels(grid, image, cell, selected[iid, cell], proto["protocol"]["seed"])
                _, gains, _ = measure.forward(ctx, batches["nat"], [{} for _ in range(4)])
                clamp = [{k: gains.computed[k][0].clone() for k in ctx.names}] * 4
                ys, xs = ctx.det.window(cell)
                windows = torch.stack([replay(ctx, batches[k], clamp)[0]["x"][2:, :, ys, xs]
                                       for k in ("shuf", "nat")])
                delta = windows[1, :, 72] - windows[0, :, 72]
                width = np.array([ref["width"][k] for k in ("shuf", "nat")])
                reconstruction = hybrid(ctx.det, windows[None], delta[None])[0]
                err = float(abs(width - reconstruction).max())
                assert err < 1e-5
                units.append(dict(image_id=iid, cell=cell, pixels=pixel_features(batches, cell).tolist(),
                                  delta=delta.flatten().tolist(), width=width.tolist(),
                                  windows=windows.tolist(), reconstruction_error=err))
            run.write(iid, dict(image_id=iid, units=units), {})
            print(f"[{n}/{len(ids)}] image {iid}, {len(units)} checked cells", flush=True)
        _, saved, _ = store.read_run(root)
        rows = [r for p in saved for r in p["units"]]
        assert len(saved) == len(ids) and len(rows) == sum(len(p["units"]) for p in payloads)
        if args.smoke:
            print(f"Smoke passed: {len(rows)} cells")
            return
        x, d, w, iids = (np.array([r[k] for r in rows]) for k in ("pixels", "delta", "width", "image_id"))
        dv, da = cross_validate(x, d, iids)
        wv, wa = cross_validate(x, w, iids)
        # This comparison is conditional on knowing the recipient activation window.
        for name in ("ridge", "constant"):
            values = []
            for first in range(0, len(rows), 32):
                last = first + 32
                windows = torch.tensor([r["windows"] for r in rows[first:last]], dtype=torch.float32)
                predicted = torch.tensor(dv[name][first:last], dtype=torch.float32).reshape(-1, 2, 3, 3)
                values.extend(hybrid(ctx.det, windows, predicted).tolist())
            wv[f"recipient_state_{name}"] = np.array(values)
        report = dict(images=len(ids), cells=len(rows),
                      max_reconstruction_error=max(r["reconstruction_error"] for r in rows),
                      width=report_scores(w, wv, iids), activation=report_scores(d, dv, iids),
                      width_alphas=wa, activation_alphas=da)
        store.write_json(root / "development.json", report)
        np.savez_compressed(root / "predictions.npz", image_id=iids, measured_width=w, measured_delta=d,
                            **{f"width_{k}": v for k, v in wv.items()},
                            **{f"delta_{k}": v for k, v in dv.items()})
        print(json.dumps(report, indent=1))
    finally:
        run.close()


if __name__ == "__main__":
    main()
