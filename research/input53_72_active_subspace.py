"""Test shared edit directions for box correction on held-out tuning recipients."""

import argparse
import json

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_edit as pilot
import input72_pixel_width as folds
from box_head_sensitivity import LocalHead
from input72_control_geometry import geometry, trust_step
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

INPUTS = [53, 72]
RANKS = (2, 4)
N_RANDOM = 8
SEED = 20261201


def learn(matrices, ids):
    _, inverse, count = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / count[inverse]
    covariance = np.einsum("n,nri,nrj->ij", weights, matrices, matrices) / weights.sum()
    values, vecs = np.linalg.eigh(covariance)
    return values[::-1], vecs[:, ::-1]


def evaluate(circuit, head, target, window, edits):
    offsets = np.asarray(target["offsets"])
    anchor = torch.tensor(target["anchor_box"])
    gt = torch.tensor(target["gt_320"])[None]
    changes = head.exact(window.expand(len(edits), -1, -1, -1),
                         torch.as_tensor(edits).reshape(-1, 2, 3, 3), INPUTS,
                         pilot.ROWS).sum(-1).numpy()
    boxes = pilot.decode(circuit.model, offsets + changes, anchor)
    exact = box_iou(boxes, gt)[:, 0].double().numpy()
    assert abs(exact[0] - target["decoded_iou"]) < 1e-5
    return exact - exact[0]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = pilot.OUT / f"active_subspace__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    src = pilot.OUT / "targets__v1.json"
    proto = pilot.OUT / "frozen__v1.json"
    original = pilot.OUT / "control_geometry__v1" / "score.json"
    frozen = json.loads(proto.read_text())
    assert frozen["targets_sha256"] == store.sha256(src)
    ref = json.loads(original.read_text())
    assert ref["targets_sha256"] == store.sha256(src)
    targets = [r for r in json.loads(src.read_text())["objects"] if r["status"] == "target"]
    assert len(targets) == len(ref["rows"]) == 516
    ids = np.array([r["image_id"] for r in targets])
    torch.set_num_threads(2)
    c = Circuit()
    head = LocalHead(c)
    x = torch.as_tensor(np.array([r["window"] for r in targets]), dtype=torch.float64)
    sensitivity = np.concatenate([
        head.sensitivity(w, INPUTS, pilot.ROWS).sum(2).numpy().reshape(-1, 4, 18)
        for w in x.split(16)])
    goals, matrices = [], []
    for r, s in zip(targets, sensitivity, strict=True):
        goal, jac = geometry(c.model, np.asarray(r["offsets"]), torch.tensor(r["anchor_box"]),
                             torch.tensor(r["gt_320"])[None])
        goals.append(goal)
        matrices.append(jac @ s)
    matrices = np.stack(matrices)
    radius = 3 * frozen["target_rms"]  # Same total L2 energy as the 9-position input-72 edit.
    rng = np.random.default_rng(SEED)
    rows, plans = [], []
    for fold, (train, check) in enumerate(folds.fold_indices(ids, 5, SEED), 1):
        vals, shared = learn(matrices[train], ids[train])
        random = [np.linalg.qr(rng.standard_normal((18, max(RANKS))))[0] for _ in range(N_RANDOM)]
        plans.append(dict(fold=fold, images=np.unique(ids[check]).tolist(), eigenvalues=vals.tolist(),
                          shared=shared[:, :max(RANKS)].tolist(), random=[b.tolist() for b in random]))
        for idx in np.flatnonzero(check):
            m, goal, t = matrices[idx], goals[idx], targets[idx]
            assert (t["image_id"], t["ann_id"]) == (ref["rows"][idx]["image_id"], ref["rows"][idx]["ann_id"])
            bases = {"53": np.eye(18)[:, :9], "72": np.eye(18)[:, 9:], "full": np.eye(18)}
            for rank in RANKS:
                bases[f"shared{rank}"] = shared[:, :rank]
                bases.update({f"random{rank}_{i}": b[:, :rank] for i, b in enumerate(random)})
            edits = {}
            for name, basis in bases.items():
                step, _ = trust_step(m @ basis, goal, radius)
                edits[name] = basis @ step
            assert max(np.linalg.norm(e) for e in edits.values()) <= radius + 1e-9
            gains = evaluate(c, head, t, x[idx:idx + 1], np.stack([np.zeros(18), *edits.values()]))
            scores = dict(zip(edits, gains[1:].tolist(), strict=True))
            assert abs(scores["72"] - ref["rows"][idx]["local_designed"]) < 1e-5
            row = dict(image_id=int(ids[idx]), ann_id=t["ann_id"], fold=fold, **scores,
                       local_edit=edits["full"].tolist(), shortlist_edit=edits["shared4"].tolist())
            total = np.sum(m ** 2)
            for rank in RANKS:
                row[f"random{rank}"] = float(np.mean([scores[f"random{rank}_{i}"] for i in range(N_RANDOM)]))
                row[f"shared{rank}_energy"] = float(np.sum((m @ shared[:, :rank]) ** 2) / total) if total else 0.
                row[f"shared{rank}_minus_random"] = row[f"shared{rank}"] - row[f"random{rank}"]
                row[f"shared{rank}_minus_full"] = row[f"shared{rank}"] - row["full"]
            row["full_minus_72"] = row["full"] - row["72"]
            rows.append(row)
        print(f"Fold {fold}: {int(check.sum())} held-out targets", flush=True)
    assert len(rows) == 516
    keys = ("53", "72", "full", "full_minus_72", *(f"{n}{r}{s}" for r in RANKS for n, s in
            (("shared", ""), ("random", ""), ("shared", "_energy"),
             ("shared", "_minus_random"), ("shared", "_minus_full"))))
    score = {k: summarize(rows, k, 5000, SEED) for k in keys}
    root.mkdir()
    store.write_json(root / "score.json", dict(targets=len(rows), images=len(set(ids)), total_l2_cap=radius,
                     target_sha256=store.sha256(src), frozen_sha256=store.sha256(proto),
                     reference_sha256=store.sha256(original), script_sha256=store.sha256(__file__),
                     exposure="development only on scored tuning windows", detector_forwards=0,
                     plans=plans, score=score, rows=rows))
    print(json.dumps({k: v["mean"] for k, v in score.items()}, indent=1))


if __name__ == "__main__":
    main()
