"""Records-only factorial test of input-72 change and recipient state."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

import input72_pixel_width as model
from natural_surround_width_channels import WIDTH_ROW
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

SOURCE = model.OUT / "development_v1"


def width_response(circuit, windows, delta):
    """Exact composition and variants fixing a gate to its pre-edit regime."""
    x = windows.reshape(-1, 112, 3, 3)
    edits = torch.stack((delta, -delta), dim=1).reshape(-1, 3, 3)
    z0 = F.conv2d(x, circuit.Wf[:, :, None, None], circuit.bf)
    z1 = z0 + edits[:, None] * circuit.Wf[None, :, 72, None, None]
    f0, f1 = F.hardswish(z0), F.hardswish(z1)
    slope = torch.where(z0 <= -3, 0., torch.where(z0 >= 3, 1., z0 / 3 + 0.5))

    def gate(f):
        return F.conv2d(f, circuit.dw_w[:, None], groups=672)[:, :, 0, 0] * circuit.s_h + circuit.dw_b

    g0, g1 = gate(f0), gate(f1)
    ga = gate(f0 + slope * (z1 - z0))
    post0 = F.relu6(g0)
    weight = circuit.W_out[WIDTH_ROW]

    def combine(d):
        v = (d.double() * weight.double()).sum(1).reshape(-1, 2, 2)
        return ((v[:, :, 1] - v[:, :, 0]) * torch.tensor([1, -1])).numpy()

    return {"exact": combine(F.relu6(g1) - post0),
            "fixed_relu6": combine((g1 - g0) * ((g0 > 0) & (g0 < 6))),
            "linearized_hardswish": combine(F.relu6(ga) - post0),
            "both_local": combine((ga - g0) * ((g0 > 0) & (g0 < 6)))}


def evaluate(circuit, x, d):
    scores = {}
    for i in range(0, len(x), 16):
        batch = width_response(circuit, torch.as_tensor(x[i:i + 16], dtype=torch.float32),
                               torch.as_tensor(d[i:i + 16], dtype=torch.float32))
        for k, v in batch.items():
            scores.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in scores.items()}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = model.OUT / f"recipient_state__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    man, records, _ = store.read_run(SOURCE)
    rows = [r for p in records for r in p["units"]]
    assert len(man["image_ids"]) == len(records) == 46 and len(rows) == 333
    x, d, width, ids = (np.array([r[k] for r in rows]) for k in ("windows", "delta", "width", "image_id"))
    d = d.reshape(-1, 2, 3, 3)
    torch.set_num_threads(2)
    circuit = Circuit()
    full = evaluate(circuit, x, d)["exact"]
    verification = float(np.max(np.abs(full - width)))
    assert verification < 1e-5
    modes = ("measured_state_fixed_change", "fixed_state_measured_change", "both_fixed",
             "fixed_relu6", "linearized_hardswish", "both_local", "constant_width", "zero")
    preds = {k: np.zeros_like(width) for k in modes}
    for train, check in model.fold_indices(ids, 5, model.SEED):
        constant = model.median(d[train].reshape(-1, 18), ids[train]).reshape(2, 3, 3)
        _, inv, counts = np.unique(ids[train], return_inverse=True, return_counts=True)
        average_state = np.average(x[train], axis=0, weights=1 / counts[inv])
        fixed_state = np.broadcast_to(average_state, x[check].shape).copy()
        fixed_change = np.broadcast_to(constant, d[check].shape).copy()
        conditional = evaluate(circuit, x[check], fixed_change)
        preds["measured_state_fixed_change"][check] = conditional["exact"]
        for k in ("fixed_relu6", "linearized_hardswish", "both_local"):
            preds[k][check] = conditional[k]
        preds["fixed_state_measured_change"][check] = evaluate(circuit, fixed_state, d[check])["exact"]
        preds["both_fixed"][check] = evaluate(circuit, fixed_state, fixed_change)["exact"]
        preds["constant_width"][check] = model.median(width[train], ids[train])
    results = model.report_scores(width, {"constant" if k == "constant_width" else k: v
                                         for k, v in preds.items()}, ids)
    comparisons = {}
    for name in ("fixed_state_measured_change", "both_fixed", "fixed_relu6", "linearized_hardswish", "both_local"):
        delta = abs(preds[name] - width) - abs(preds["measured_state_fixed_change"] - width)
        comparisons[name] = summarize(model.by_image(delta, ids), "error", 5000, model.SEED)
    root.mkdir()
    store.write_json(root / "score.json", dict(source=store.rel(SOURCE), source_shards=store.shard_hashes(SOURCE),
                    script_sha256=store.sha256(__file__), reconstruction=verification,
                    cells=len(rows), images=len(records), results=results,
                    differences_vs_measured_state_fixed_change=comparisons,
                    image_opens=0, full_detector_forwards=0))
    np.savez_compressed(root / "predictions.npz", image_id=ids, width=width, **preds)
    print(json.dumps({k: round(results[k]["mean"], 5) for k in results if "_minus_" not in k}, indent=1))
    print(root)


if __name__ == "__main__":
    main()
