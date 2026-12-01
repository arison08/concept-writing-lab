"""Design small input-72 box corrections from the local head's sensitivity matrix."""

import argparse
import json

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_edit as pilot
from box_head_sensitivity import LocalHead
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

SEED = 20261201
METHODS = ("bank_oracle", "average_designed", "local_designed")


def coordinates(box):
    return np.concatenate(((box[..., :2] + box[..., 2:]) / 2,
                           box[..., 2:] - box[..., :2]), axis=-1)


def trust_step(matrix, goal, radius):
    """Minimize the normalized four-coordinate residual subject to an L2 cap."""
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    proj = u.T @ goal
    inverse = np.divide(proj, s, out=np.zeros_like(proj), where=s > 1e-12)
    if np.linalg.norm(inverse) <= radius:
        return vh.T @ inverse, s
    lo, hi = 0.0, max(1.0, s[0]**2)
    while np.linalg.norm(s * proj / (s*s + hi)) > radius:
        hi *= 2
    for _ in range(48):
        mid = (lo + hi) / 2
        if np.linalg.norm(s * proj / (s*s + mid)) > radius:
            lo = mid
        else:
            hi = mid
    return vh.T @ (s * proj / (s*s + hi)), s


def geometry(model, offsets, anchor, gt):
    e = np.eye(4) * .001
    b = pilot.decode(model, np.concatenate((offsets[None], offsets + e, offsets - e)), anchor).numpy()
    q = coordinates(b)
    scale = np.tile(q[0, 2:], 2)
    assert np.all(scale > 0)
    jac = ((q[1:5] - q[5:]) / (.002 * scale)).T
    return (coordinates(gt.numpy()[0]) - q[0]) / scale, jac


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    root = pilot.OUT / f"control_geometry__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    source = pilot.OUT / "targets__v1.json"
    frozen_path = pilot.OUT / "frozen__v1.json"
    saved_path = pilot.OUT / "score__v1" / "records.json"
    frozen = json.loads(frozen_path.read_text())
    assert frozen["targets_sha256"] == store.sha256(source)
    targets = [r for r in json.loads(source.read_text())["objects"] if r["status"] == "target"]
    payload = json.loads(saved_path.read_text())
    saved = payload["records"] if isinstance(payload, dict) else payload
    assert len(targets) == len(saved) == len(frozen["entries"]) == 516
    ids = np.array([r["image_id"] for r in targets])
    torch.set_num_threads(2)
    circuit = Circuit()
    head = LocalHead(circuit)
    windows = torch.as_tensor(np.array([r["window"] for r in targets]), dtype=torch.float64)
    sens = np.concatenate([head.sensitivity(w, [72], pilot.ROWS).sum(2)[:, :, 0].numpy()
                           for w in windows.split(16)])
    average = {i: pilot.image_mean(sens[ids != i], ids[ids != i]) for i in np.unique(ids)}
    radius = 3 * frozen["target_rms"]
    rows, checks = [], []
    for n, (t, r, entry) in enumerate(zip(targets, saved, frozen["entries"], strict=True)):
        assert (t["image_id"], t["ann_id"], t["anchor"]) == (r["image_id"], r["ann_id"], r["anchor"])
        assert r["candidate_ids"] == ["no_edit"] + [c["id"] for c in entry["candidates"]]
        offset = np.asarray(r["offsets"][0])
        anchor, gt = torch.tensor(t["anchor_box"]), torch.tensor(t["gt_320"])[None]
        goal, jac = geometry(circuit.model, offset, anchor, gt)
        actual_matrix, average_matrix = jac @ sens[n], jac @ average[ids[n]]
        local, singular = trust_step(actual_matrix, goal, radius)
        mean, _ = trust_step(average_matrix, goal, radius)
        assert max(np.linalg.norm(local), np.linalg.norm(mean)) <= radius + 1e-9
        no_edit = np.zeros(9)
        bank = [c["sign"] * c["amplitude"] * np.array(frozen["bank"][c["bank_index"]]["pattern"]).reshape(9)
                for c in entry["candidates"]]
        assert max(np.linalg.norm(v) for v in bank) <= radius + 1e-8
        edits = np.stack([no_edit, *bank, mean, local])
        exact_change = head.exact(windows[n:n+1].expand(len(edits), -1, -1, -1),
                                 torch.as_tensor(edits).reshape(-1, 1, 3, 3), [72], pilot.ROWS).sum(-1).numpy()
        err = float(np.max(abs(exact_change[:-2] - r["delta"])))
        checks.append(err)
        assert err < 1e-5
        boxes = pilot.decode(circuit.model, offset + exact_change, anchor)
        actual = box_iou(boxes, gt)[:, 0].double().numpy()
        assert np.max(abs(actual[:-2] - r["iou"])) < 1e-5
        delta = actual - actual[0]
        normalized_gain = 1 - np.linalg.norm(goal - actual_matrix @ local) / np.linalg.norm(goal)
        rows.append(dict(image_id=t["image_id"], ann_id=t["ann_id"], baseline_iou=float(actual[0]),
                         singular_values=singular.tolist(), budget=radius, local_rms=float(np.linalg.norm(local)/3),
                         normalized_residual_reduction=float(normalized_gain), local_edit=local.tolist(),
                         bank_oracle=float(delta[:-2].max()), average_designed=float(delta[-2]),
                         local_designed=float(delta[-1])))
    for r in rows:
        r["local_minus_bank"] = r["local_designed"] - r["bank_oracle"]
        r["local_minus_average"] = r["local_designed"] - r["average_designed"]
        for name in METHODS:
            r[name + "_worsened"] = float(r[name] < -pilot.TOL_CHANGE)
    keys = (*METHODS, "local_minus_bank", "local_minus_average", "normalized_residual_reduction",
            *(k + "_worsened" for k in METHODS))
    score = {k: summarize(rows, k, 5000, SEED) for k in keys}
    root.mkdir()
    store.write_json(root / "score.json", dict(targets=len(rows), images=len(set(ids)),
                     oracle_guided=True, exposure="post hoc tuning windows",
                     script_sha256=store.sha256(__file__), targets_sha256=store.sha256(source),
                     frozen_sha256=store.sha256(frozen_path), records_sha256=store.sha256(saved_path),
                     delta_replay_max=max(checks), candidate_rms=frozen["target_rms"], score=score, rows=rows))
    print(json.dumps(score, indent=1))


if __name__ == "__main__":
    main()
