"""Compare fixed regression channel sets for recipient-conditioned width estimates."""

import argparse
import copy
import json

import numpy as np
import torch

import input72_pixel_width as model
from input72_recipient_state import SOURCE, evaluate
from natural_surround_width_channels import CONTROL, SHORTLIST, WIDTH_ROW
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

GROUPS = {"shortlist": SHORTLIST, "control": CONTROL, "three": [229, 173, 43], "229": [229]}
MARGIN = 0.01


def restrict(circuit, channels):
    limited = copy.copy(circuit)
    limited.W_out = circuit.W_out.clone()
    weights = limited.W_out[WIDTH_ROW]
    weights.zero_()
    weights[channels] = circuit.W_out[WIDTH_ROW, channels]
    return limited


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = model.OUT / f"recipient_shortlist__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    man, records, _ = store.read_run(SOURCE)
    rows = [r for p in records for r in p["units"]]
    assert len(man["image_ids"]) == len(records) == 46 and len(rows) == 333
    x, d, y, ids = (np.array([r[k] for r in rows]) for k in ("windows", "delta", "width", "image_id"))
    prior = model.OUT / "recipient_state__v1" / "predictions.npz"
    with np.load(prior) as existing:
        assert np.array_equal(existing["image_id"], ids) and np.array_equal(existing["width"], y)
        reference = existing["measured_state_fixed_change"].copy()
    torch.set_num_threads(2)
    circuit = Circuit()
    models = {"full": circuit, **{name: restrict(circuit, channels) for name, channels in GROUPS.items()}}
    complement = restrict(circuit, [i for i in range(672) if i not in SHORTLIST])
    preds = {k: np.zeros_like(y) for k in (*models, "constant", "zero")}
    errors = []
    for train, check in model.fold_indices(ids, 5, model.SEED):
        fixed = model.median(d[train], ids[train]).reshape(1, 2, 3, 3)
        change = np.repeat(fixed, check.sum(), axis=0)
        for name, head in models.items():
            preds[name][check] = evaluate(head, x[check], change)["exact"]
        omitted = evaluate(complement, x[check], change)["exact"]
        errors.append(float(abs(preds["shortlist"][check] + omitted - preds["full"][check]).max()))
        preds["constant"][check] = model.median(y[train], ids[train])
    error = float(abs(preds["full"] - reference).max())
    assert error < 1e-6 and max(errors) < 1e-6
    scores = model.report_scores(y, preds, ids)
    paired = {}
    for name in GROUPS:
        for base in ("full", "control"):
            if name == base:
                continue
            delta = abs(preds[name] - y) - abs(preds[base] - y)
            paired[f"{name}_minus_{base}"] = summarize(model.by_image(delta, ids), "error", 5000, model.SEED)
    decision = dict(practical_margin=MARGIN,
                    within_full_margin=paired["shortlist_minus_full"]["ci95"][1] <= MARGIN,
                    improves_on_constant=scores["shortlist_minus_constant"]["ci95"][1] < 0)
    root.mkdir()
    store.write_json(root / "score.json", dict(source=store.rel(SOURCE), source_shards=store.shard_hashes(SOURCE),
                     reference_sha256=store.sha256(prior), script_sha256=store.sha256(__file__),
                     groups=GROUPS, images=len(records), cells=len(rows), full_replay_error=error,
                     reconstruction_error=max(errors), scores=scores, paired=paired, decision=decision))
    np.savez_compressed(root / "predictions.npz", image_id=ids, width=y, **preds)
    print(json.dumps(dict(mae={k: scores[k]["mean"] for k in preds}, paired=paired, decision=decision), indent=1))


if __name__ == "__main__":
    main()
