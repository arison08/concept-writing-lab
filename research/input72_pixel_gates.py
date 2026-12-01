"""Estimate shortlist starting gates from pixels and score crossed width effects."""

import argparse
import json

import numpy as np
import torch

import input72_pixel_width as model
from box_head_sensitivity import LocalHead
from natural_surround_width_channels import SHORTLIST, WIDTH_ROW
from se_gain_runner.analysis import summarize
from spatial_trace_runner import store

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def weighted_average(x, ids):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return np.average(x, weights=1 / counts[inverse], axis=0)


def gate_fit(x, gates, groups, check_x):
    losses = []
    for alpha in ALPHAS:
        predictions = np.empty_like(gates)
        for train, check in model.fold_indices(groups, 4, model.SEED + 1):
            fit = model.fit(x[train], gates[train], groups[train], alpha)
            predictions[check] = model.predict(fit, x[check]).clip(0, 1)
        losses.append(np.mean([u["error"] for u in model.by_image((predictions - gates) ** 2, groups)]))
    alpha = ALPHAS[int(np.argmin(losses))]
    return model.predict(model.fit(x, gates, groups, alpha), check_x).clip(0, 1), alpha


def comparisons(errors, ids, baseline):
    result = {name: summarize(model.by_image(v, ids), "error", 5000, model.SEED)
              for name, v in errors.items()}
    for k in errors.keys() - {baseline}:
        result[k + "_minus_" + baseline] = summarize(
            model.by_image(errors[k] - errors[baseline], ids), "error", 5000, model.SEED)
    return result


def sensitivity(active, slopes, weights):
    return np.einsum("nrac,racp,cp->nrap", active, slopes, weights)


def response(sens, delta):
    return (np.einsum("rp,np->nr", sens[:, 1], delta[:, 1].reshape(-1, 9)) -
            np.einsum("rp,np->nr", sens[:, 0], delta[:, 0].reshape(-1, 9)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = model.OUT / f"pixel_gates__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    source = model.OUT / "development_v1"
    target = model.OUT / "sensitivity__v2" / "targets.npz"
    crossed = model.OUT / "crossed_sensitivity__v1" / "score.json"
    _, payloads, _ = store.read_run(source)
    cells = [r for p in payloads for r in p["units"]]
    x, ids, coords = (np.array([r[k] for r in cells]) for k in ("pixels", "image_id", "cell"))
    assert len(ids) == 333 and len(np.unique(ids)) == 46
    with np.load(target) as t:
        assert np.array_equal(t["image_id"], ids) and np.array_equal(t["cell"], coords)
        gates = ((t["g0_shortlist"] > 0) & (t["g0_shortlist"] < 6)).astype(float)
        slopes, d = t["slope_shortlist"], t["delta72"]
    torch.set_num_threads(2)
    h = LocalHead()
    weights = (h.dw.reshape(672, 9) * (h.s_h * h.W_out[WIDTH_ROW] * h.Wf[:, 72])[:, None])
    weights = weights[SHORTLIST].numpy()
    bank = dict(zip(*np.unique(ids, return_index=True)))
    index = {(int(i), tuple(c)): n for n, (i, c) in enumerate(zip(ids, coords))}
    fold_ids = np.zeros(len(ids), dtype=int)
    names = ("prior", "pixel_full", "pixel_spectral", "measured")
    estimates = {k: np.empty_like(gates) for k in names}
    sens = {k: np.empty((*gates.shape[:3], 9)) for k in names}
    alphas = {}
    for fold, (train, test) in enumerate(model.fold_indices(ids, 5, model.SEED), 1):
        fold_ids[test] = fold
        h_mean = weighted_average(slopes[train], ids[train])
        estimates["prior"][test] = weighted_average(gates[train], ids[train])
        estimates["measured"][test] = gates[test]
        alphas[fold] = {}
        for name, features in (("pixel_full", x), ("pixel_spectral", x[:, 1152:])):
            p, alpha = gate_fit(features[train], gates[train].reshape(-1, 32), ids[train], features[test])
            estimates[name][test] = p.reshape(-1, 2, 2, 8)
            alphas[fold][name] = alpha
        for name in names:
            sens[name][test] = sensitivity(estimates[name][test], h_mean, weights)
        print(f"Fold {fold}: {alphas[fold]}", flush=True)
    gates_score = comparisons({k: (estimates[k] - gates) ** 2 for k in names if k != "measured"},
                              ids, "prior")
    crossed_rows = json.loads(crossed.read_text())["rows"]
    width_scores, replay_error = {}, 0.0
    width_rows = []
    for scale in (0.25, 1.0, 2.0):
        errors, image_ids = {k: [] for k in (*names, "zero")}, []
        for row in crossed_rows:
            if row["scale"] != scale:
                continue
            i = index[row["image_id"], tuple(row["cell"])]
            donor = np.array([bank[k] for k in row["donor_ids"]])
            assert fold_ids[i] == row["fold"] and np.all(fold_ids[donor] == fold_ids[i])
            assert np.all(ids[donor] != ids[i])
            truth = np.asarray(row["exact"])
            pred = {k: response(sens[k][i], d[donor] * scale) for k in names}
            diff = float(abs(pred["measured"] - np.asarray(row["predictions"]["gate_only"])).max())
            replay_error = max(replay_error, diff)
            for k, v in pred.items():
                errors[k].append(float(abs(v - truth).mean()))
            errors["zero"].append(float(abs(truth).mean()))
            image_ids.append(ids[i])
            width_rows.append({"image_id": int(ids[i]), "cell": coords[i].tolist(), "scale": scale,
                               "donor_ids": row["donor_ids"], "truth": truth.tolist(),
                               "predictions": {k: v.tolist() for k, v in pred.items()}})
        assert len(image_ids) == 333
        width_scores[str(scale)] = comparisons({k: np.asarray(v) for k, v in errors.items()},
                                                np.asarray(image_ids), "prior")
    assert replay_error < 1e-5
    root.mkdir()
    store.write_json(root / "score.json", dict(images=46, cells=333, alphas=alphas,
                     primary="quarter-strength width MAE versus the fold-prior gate probabilities",
                     gate_brier=gates_score, width=width_scores, measured_gate_replay_error=replay_error,
                     script_sha256=store.sha256(__file__), target_sha256=store.sha256(target),
                     crossed_sha256=store.sha256(crossed), source_shards=store.shard_hashes(source),
                     rows=width_rows))
    np.savez_compressed(root / "gate_predictions.npz", image_id=ids, cell=coords, gates=gates,
                        **estimates)
    print(json.dumps({"gate_brier": {k: v["mean"] for k, v in gates_score.items()},
                      "quarter_width": {k: v["mean"] for k, v in width_scores["0.25"].items()},
                      "replay_error": replay_error}, indent=1))


if __name__ == "__main__":
    main()
