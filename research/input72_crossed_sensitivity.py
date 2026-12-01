"""Cross held-out recipient windows with held-out input-72 perturbations."""

import argparse
import json

import numpy as np
import torch

import input72_pixel_width as model
from box_head_sensitivity import LocalHead, load_development
from natural_surround_width_channels import SHORTLIST, WIDTH_ROW
from se_gain_runner.analysis import summarize
from spatial_trace_runner import store

SCALES = (0.25, 1.0, 2.0)
NAMES = ("average", "gate_only", "shortlist", "spatial_rank3", "full_linear")


def states(head, windows):
    combined, selected, gates, slopes = [], [], [], []
    for first in range(0, len(windows), 16):
        x = torch.as_tensor(windows[first:first + 16]).reshape(-1, 112, 3, 3)
        st = head.state(x)
        s = head.sensitivity(x, [72], [WIDTH_ROW], st)[:, 0, :, 0]
        combined.append(s.sum(1).reshape(-1, 2, 2, 9).numpy())
        selected.append(s[:, SHORTLIST].sum(1).reshape(-1, 2, 2, 9).numpy())
        gates.append((st["regime"][:, SHORTLIST] == 0).reshape(-1, 2, 2, 8).numpy())
        slopes.append(st["slope"][:, SHORTLIST].reshape(-1, 2, 2, 8, 9).numpy())
    return tuple(np.concatenate(x) for x in (combined, selected, gates, slopes))


def fold_models(head, full, short, gates, slopes, ids, train, test):
    _, inv, counts = np.unique(ids[train], return_inverse=True, return_counts=True)
    weight = 1 / counts[inv]
    avg = np.average(full[train], axis=0, weights=weight)
    h = np.average(slopes[train], axis=0, weights=weight)
    factor = (head.dw.reshape(672, 9) * (head.s_h * head.W_out[WIDTH_ROW] * head.Wf[:, 72])[:, None])
    gate_map = np.einsum("nrac,racp,cp->nrap", gates[test], h, factor[SHORTLIST].numpy())
    short_train = short[train].reshape(-1, 36)
    center = np.average(short_train, axis=0, weights=weight)
    _, _, basis = np.linalg.svd((short_train - center) * np.sqrt(weight[:, None]), full_matrices=False)
    reduced = (short[test].reshape(-1, 36) - center) @ basis[:3].T @ basis[:3] + center
    return dict(average=np.broadcast_to(avg, full[test].shape), gate_only=gate_map,
                shortlist=short[test], spatial_rank3=reduced.reshape(-1, 2, 2, 9), full_linear=full[test])


def crossed(head, windows, perturbations, indices, donors, sensitivities, scale):
    diffs = {}
    delta = perturbations[donors] * scale
    edits = torch.as_tensor(np.stack((delta, -delta), axis=1)).reshape(-1, 1, 3, 3)
    for pos, idx in enumerate(indices):
        x = torch.as_tensor(np.broadcast_to(windows[idx], (len(donors), 2, 2, 112, 3, 3)).copy())
        exact = head.exact(x.reshape(-1, 112, 3, 3), edits, [72], [WIDTH_ROW]).sum(-1).reshape(-1, 2, 2)
        true = ((exact[:, :, 1] - exact[:, :, 0]) * torch.tensor([1., -1.])).numpy()
        response = {}
        for k, s in sensitivities.items():
            # The applied change and oriented output signs cancel for a linear response.
            response[k] = (np.einsum("rp,np->nr", s[pos, :, 1], delta[:, 1].reshape(-1, 9)) -
                           np.einsum("rp,np->nr", s[pos, :, 0], delta[:, 0].reshape(-1, 9)))
        diffs[idx] = true, response
    return diffs


def score(rows):
    # Collapse within recipient image first. Inference is conditional on this fixed perturbation bank.
    output = {}
    stats = ("zero", *NAMES, "gate_only_minus_average", "spatial_rank3_minus_average",
             "shortlist_minus_gate_only", "spatial_rank3_minus_shortlist")
    for scale in SCALES:
        units = []
        for r in rows:
            if r["scale"] != scale:
                continue
            y = np.array(r["exact"])
            err = {k: float(abs(np.array(v) - y).mean()) for k, v in r["predictions"].items()}
            for model_name, baseline in (("gate_only", "average"), ("spatial_rank3", "average"),
                                          ("shortlist", "gate_only"), ("spatial_rank3", "shortlist")):
                err[f"{model_name}_minus_{baseline}"] = err[model_name] - err[baseline]
            units.append(dict(image_id=r["image_id"], zero=float(abs(y).mean()), **err))
        output[str(scale)] = {k: summarize(units, k, 5000, model.SEED) for k in stats}
    return output


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = model.OUT / f"crossed_sensitivity__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    _, windows, perturbations, widths, ids, cells = load_development()
    torch.set_num_threads(2)
    head = LocalHead()
    full, short, gates, slopes = states(head, windows)
    donor_bank = np.unique(ids, return_index=True)[1]
    # Check the crossed evaluator's direction signs and shape on a real same-cell swap.
    check = crossed(head, windows, perturbations, [0], [0], {"full_linear": full[:1]}, 1.0)[0]
    replay_error = float(abs(check[0][0] - widths[0]).max())
    assert replay_error < 1e-5
    rows = []
    for fold, (train, test) in enumerate(model.fold_indices(ids, 5, model.SEED), 1):
        candidates = donor_bank[test[donor_bank]]
        sens = fold_models(head, full, short, gates, slopes, ids, train, test)
        indices = np.flatnonzero(test)
        for scale in SCALES:
            result = crossed(head, windows, perturbations, indices, candidates, sens, scale)
            for idx, (truth, predictions) in result.items():
                mask = ids[candidates] != ids[idx]
                rows.append(dict(image_id=int(ids[idx]), cell=cells[idx].tolist(), scale=scale, fold=fold,
                                 donor_ids=ids[candidates][mask].tolist(), exact=truth[mask].tolist(),
                                 predictions={k: v[mask].tolist() for k, v in predictions.items()}))
        print(f"Fold {fold} complete, {len(indices)} cells and {len(candidates)} held-out patterns", flush=True)
    assert len(rows) == len(ids) * len(SCALES)
    results = score(rows)
    root.mkdir()
    store.write_json(root / "score.json", dict(script_sha256=store.sha256(__file__), cells=len(ids),
                    donors=len(donor_bank), source=store.rel(model.OUT / "development_v1"),
                    replay_error=replay_error, scores=results, rows=rows))
    for scale, scores in results.items():
        print(scale, {k: round(v["mean"], 5) for k, v in scores.items()})


if __name__ == "__main__":
    main()
