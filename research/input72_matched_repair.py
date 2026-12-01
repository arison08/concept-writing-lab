"""Compare repairability of output-matched anchors using saved tuning windows."""

import argparse
import json

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_edit as pilot
from box_head_sensitivity import LocalHead
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

SEED = 20261201
# Calipers on IoU, log sizes, normalized center error and log size error.
CALIPERS = np.array([.12, .55, .55, .30, .30, .40, .40, 1.5])


def features(t, p):
    b, g = (np.asarray(t[k]) for k in ("decoded_320", "gt_320"))
    size, truth = b[2:] - b[:2], g[2:] - g[:2]
    center = ((g[:2] + g[2:]) - (b[:2] + b[2:])) / (2 * truth)
    p = np.clip(p, 1e-8, 1 - 1e-8)
    return np.r_[t["decoded_iou"], np.log(size), center, np.log(truth / size), np.log(p / (1-p))]


def match(targets, x, cols):
    candidates = []
    for i, a in enumerate(targets):
        for j in range(i + 1, len(targets)):
            b = targets[j]
            if (a["image_id"] == b["image_id"] or a["category_id"] != b["category_id"]
                    or a["direction"] != b["direction"]):
                continue
            dist = abs(x[i, cols] - x[j, cols]) / CALIPERS[cols]
            if np.all(dist <= 1):
                candidates.append((float(np.linalg.norm(dist)), i, j))
    selected, used = [], set()
    for dist, i, j in sorted(candidates):
        group = {targets[k]["image_id"] for k in (i, j)}
        if not group & used:
            selected.append((dist, i, j))
            used |= group
    return selected


def iou(circuit, t, offsets):
    boxes = pilot.decode(circuit.model, offsets, torch.tensor(t["anchor_box"]))
    return box_iou(boxes, torch.tensor(t["gt_320"])[None])[:, 0].double().numpy()


def paired_stats(values):
    a = np.asarray(values)
    rng = np.random.default_rng(SEED)
    draws = a[rng.integers(0, len(a), size=(5000, len(a)))].mean(1)
    return dict(mean=float(a.mean()), ci95=np.percentile(draws, [2.5, 97.5]).tolist())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    source = pilot.OUT / "targets__v1.json"
    frozen_path = pilot.OUT / "frozen__v1.json"
    census_path = store.REPO / "research/audit/rome_feasibility_tune_v1.json"
    frozen = json.loads(frozen_path.read_text())
    assert frozen["targets_sha256"] == store.sha256(source)
    root = pilot.OUT / f"matched_repair__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    targets = [t for t in json.loads(source.read_text())["objects"] if t["status"] == "target"]
    assert len(targets) == 516
    census = {(r["image_id"], r["ann_id"], r["anchor"]["index"]): r["logits"]["p_correct"]
              for r in json.loads(census_path.read_text())["objects"] if r["anchor"]}
    keys = [(t["image_id"], t["ann_id"], t["anchor"]) for t in targets]
    x = np.stack([features(t, census.get(k, .5)) for t, k in zip(targets, keys, strict=True)])
    # The geometry-only comparison also uses unscored anchors. The score match
    # uses only exact joins to the saved census, never another anchor's score.
    scored = [i for i, k in enumerate(keys) if k in census]
    matching = {"geometry": match(targets, x, slice(0, 7)),
                "geometry_and_score": [(d, scored[i], scored[j]) for d, i, j in
                                       match([targets[i] for i in scored], x[scored], slice(None))]}
    directions = [np.array(p["pattern"]) for p in frozen["bank"]]
    # Every pair receives the entire fixed bank, at the pilot's RMS and both signs.
    edits = np.stack([np.zeros((3, 3))] + [
        sign * p * frozen["target_rms"] / np.sqrt(np.mean(p ** 2))
        for p in directions for sign in (1, -1)])
    flat = edits.reshape(-1, 9)
    torch.set_num_threads(2)
    circuit = Circuit()
    head = LocalHead(circuit)
    windows = torch.tensor([t["window"] for t in targets], dtype=torch.float64)
    s = np.concatenate([head.sensitivity(z, [72], pilot.ROWS).sum(2)[:, :, 0].numpy()
                        for z in windows.split(16)])
    ids = np.array([t["image_id"] for t in targets])
    root.mkdir()
    store.write_json(root / "plan.json", dict(target_sha256=store.sha256(source),
                     census_sha256=store.sha256(census_path), frozen_sha256=store.sha256(frozen_path),
                     script_sha256=store.sha256(__file__), calipers=CALIPERS.tolist(),
                     target_keys=keys, matching=matching, rms=frozen["target_rms"], candidates=len(edits)))
    results = {}
    for name, pairs in matching.items():
        rows = []
        for dist, i, j in pairs:
            train = (ids != ids[i]) & (ids != ids[j])
            average = pilot.image_mean(s[train], ids[train])
            exact, local, visible = [], [], []
            for k in (i, j):
                t = targets[k]
                baseline = np.asarray(t["offsets"])
                window = windows[k:k + 1].expand(len(edits), -1, -1, -1)
                correction = np.concatenate([
                    head.exact(window[a:a + 32], torch.as_tensor(edits[a:a + 32])[:, None],
                               [72], pilot.ROWS).sum(-1).numpy()
                    for a in range(0, len(edits), 32)])
                ys = [iou(circuit, t, baseline + delta)
                      for delta in (correction, flat @ s[k].T, flat @ average.T)]
                assert abs(ys[0][0] - t["decoded_iou"]) < 1e-5
                for out, v in zip((exact, local, visible), ys, strict=True):
                    out.append(v - v[0])
            a, b, c = map(np.stack, (exact, local, visible))
            gap, local_gap, visible_gap = (v[0] - v[1] for v in (a, b, c))
            y = float(a[0].max() - a[1].max())
            prediction = float(b[0].max() - b[1].max())
            baseline = float(c[0].max() - c[1].max())
            agree = lambda p, t: float(np.mean(np.sign(p) == np.sign(t)))
            rows.append(dict(images=[int(ids[i]), int(ids[j])], indices=[i,j], distance=dist,
                             exact_room_gap=y, local_room_gap=prediction, average_room_gap=baseline,
                             local_order=agree(prediction, y), average_order=agree(baseline, y),
                             same_edit_local=float(abs(local_gap[1:] - gap[1:]).mean()),
                             same_edit_average=float(abs(visible_gap[1:] - gap[1:]).mean()),
                             same_edit_order_local=agree(local_gap[1:], gap[1:]),
                             same_edit_order_average=agree(visible_gap[1:], gap[1:]),
                             room_gap_local_error=abs(prediction-y), room_gap_average_error=abs(baseline-y)))
        for r in rows:
            r["same_edit_paired"] = r["same_edit_local"] - r["same_edit_average"]
            r["room_gap_paired"] = r["room_gap_local_error"] - r["room_gap_average_error"]
        keys_out = ("local_order", "average_order", "same_edit_local", "same_edit_average",
                    "same_edit_order_local", "same_edit_order_average", "same_edit_paired",
                    "room_gap_local_error", "room_gap_average_error", "room_gap_paired")
        results[name] = dict(pairs=len(rows), scores={k: paired_stats([r[k] for r in rows])
                             for k in keys_out} if rows else {}, rows=rows)
        print(name, len(rows), results[name]["scores"], flush=True)
    store.write_json(root / "score.json", dict(plan_sha256=store.sha256(root / "plan.json"),
                     targets_with_saved_scores=len(scored), detector_forwards=0, results=results))


if __name__ == "__main__":
    main()
