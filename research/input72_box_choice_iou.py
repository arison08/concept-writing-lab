"""Rescore the frozen tuning candidates by predicted whole-box IoU."""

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

METHODS = ("width_average", "width_local", "iou_average", "iou_local", "oracle")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    root = pilot.OUT / f"whole_box__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    source = pilot.OUT / "score__v1" / "records.json"
    frozen_path = pilot.OUT / "frozen__v1.json"
    targets_path = pilot.OUT / "targets__v1.json"
    frozen = json.loads(frozen_path.read_text())
    assert frozen["targets_sha256"] == store.sha256(targets_path)
    targets = [r for r in json.loads(targets_path.read_text())["objects"] if r["status"] == "target"]
    raw = json.loads(source.read_text())
    records = raw["records"] if isinstance(raw, dict) else raw
    assert len(targets) == len(records) == len(frozen["entries"]) == 516
    ids = np.array([r["image_id"] for r in targets])
    torch.set_num_threads(2)
    circuit = Circuit()
    head = LocalHead(circuit)
    sensitivities = np.concatenate([
        head.sensitivity(torch.tensor([r["window"] for r in targets[i:i + 16]], dtype=torch.float64),
                         [72], pilot.ROWS).sum(2)[:, :, 0].numpy()
        for i in range(0, len(targets), 16)])
    average = {i: pilot.image_mean(sensitivities[ids != i], ids[ids != i]) for i in np.unique(ids)}
    rows, errors = [], []
    for n, (t, r, entry) in enumerate(zip(targets, records, frozen["entries"], strict=True)):
        assert (t["image_id"], t["ann_id"], t["anchor"]) == (r["image_id"], r["ann_id"], r["anchor"])
        candidates = [np.zeros((3, 3))]
        candidates.extend(c["sign"] * c["amplitude"] * np.array(frozen["bank"][c["bank_index"]]["pattern"])
                          for c in entry["candidates"])
        assert r["candidate_ids"] == ["no_edit"] + [c["id"] for c in entry["candidates"]]
        edits = np.stack(candidates).reshape(-1, 9)
        baseline = np.array(r["offsets"][0])
        anchor = torch.tensor(t["anchor_box"])
        gt = torch.tensor(t["gt_320"])[None]
        exact_boxes = pilot.decode(circuit.model, np.array(r["offsets"]), anchor)
        actual = box_iou(exact_boxes, gt)[:, 0].double().numpy()
        error = float(abs(actual - r["iou"]).max())
        errors.append(error)
        assert error < 1e-6
        predicted = {}
        for k, s in (("iou_average", average[t["image_id"]]), ("iou_local", sensitivities[n])):
            offsets = baseline + edits @ s.T
            predicted[k] = box_iou(pilot.decode(circuit.model, offsets, anchor), gt)[:, 0].double().numpy()
        assert all(abs(x[0] - actual[0]) < 1e-6 for x in predicted.values())
        assert np.max(abs(edits @ sensitivities[n, 2] - r["predicted_dw"]["full_linear"])) < 1e-10
        picks = {"width_average": r["choice"]["average"], "width_local": r["choice"]["full_linear"],
                 "oracle": int(np.argmax(actual)), **{k: int(np.argmax(v)) for k, v in predicted.items()}}
        row = dict(image_id=t["image_id"], ann_id=t["ann_id"], direction=t["direction"], picks=picks,
                   predicted_iou={k: v.tolist() for k, v in predicted.items()})
        for k, i in picks.items():
            delta = float(actual[i] - actual[0])
            row.update({k: delta, k+"_regret": float(actual.max() - actual[i]),
                        k+"_worsened": float(delta < -pilot.TOL_CHANGE), k+"_declined": float(i == 0)})
        rows.append(row)
    for row in rows:
        row["iou_local_minus_width"] = row["iou_local"] - row["width_local"]
        row["iou_local_minus_average"] = row["iou_local"] - row["iou_average"]
    fields = [k+s for k in METHODS for s in ("", "_regret", "_worsened", "_declined")]
    fields += ["iou_local_minus_width", "iou_local_minus_average"]
    stats = {k: summarize(rows, k, 5000, 20261201) for k in fields}
    root.mkdir()
    store.write_json(root / "score.json", dict(source_sha256=store.sha256(source), frozen_sha256=store.sha256(frozen_path),
                     script_sha256=store.sha256(__file__), checks=dict(iou_replay_max=max(errors)), scores=stats,
                     images=len(np.unique(ids)), targets=len(rows), exposure="post hoc on scored tuning targets",
                     records=rows))
    print({k: stats[k] for k in (*METHODS, "iou_local_minus_width", "iou_local_minus_average")})


if __name__ == "__main__":
    main()
