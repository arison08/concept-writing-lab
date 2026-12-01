"""Test joint box and class-logit control at a fixed anchor and edit budget."""

import argparse
import copy
import json

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_edit as pilot
import input72_pixel_width as folds
from box_head_sensitivity import LocalHead
from input53_72_active_subspace import INPUTS, learn
from input72_control_geometry import geometry, trust_step
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

RANK = 4
BOX_UNIT = .2
LOGIT_UNIT = .5
SEED = 20261201
METHODS = ("box_basis", "joint_basis", "unrestricted", "random_basis")


def class_head(circuit):
    seq = circuit.model.head.classification_head.module_list[0]
    conv, bn = seq[0][0], seq[0][1]
    readout = seq[1].weight[:, :, 0, 0]
    copied = copy.copy(circuit)
    copied.dw_w = conv.weight[:, 0]
    copied.s_h = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    copied.dw_b = bn.bias - copied.s_h * bn.running_mean
    copied.W_out = readout[5 * 91:6 * 91]
    assert copied.W_out.shape == (91, 672)
    return LocalHead(copied), seq


def class_gradient(head, window, category):
    st = head.state(window)
    term = (head.dw[None] * st["slope"]).flatten(2)
    weight = head.W_out[category] * head.s_h[None] * (st["regime"] == 0)
    return torch.einsum("nc,ncp,ci->nip", weight, term, head.Wf[:, INPUTS]).reshape(-1, 18).numpy()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    a = p.parse_args()
    root = pilot.OUT / f"joint_control__{a.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    source = pilot.OUT / "targets__v1.json"
    protocol = pilot.OUT / "frozen__v1.json"
    frozen = json.loads(protocol.read_text())
    assert frozen["targets_sha256"] == store.sha256(source)
    targets = [r for r in json.loads(source.read_text())["objects"] if r["status"] == "target"]
    assert len(targets) == 516
    ids = np.array([r["image_id"] for r in targets])
    torch.set_num_threads(2)
    c = Circuit()
    reg = LocalHead(c)
    cls, cls_seq = class_head(c)
    x = torch.as_tensor(np.array([r["window"] for r in targets]), dtype=torch.float64)
    cats = torch.tensor([r["category_id"] for r in targets])
    reg_sens = np.concatenate([reg.sensitivity(batch, INPUTS, pilot.ROWS).sum(2).numpy().reshape(-1, 4, 18)
                              for batch in x.split(16)])
    cls_sens = np.concatenate([class_gradient(cls, x[i:i+16], cats[i:i+16])
                              for i in range(0, len(x), 16)])
    goals, matrices = [], []
    for t, s, k in zip(targets, reg_sens, cls_sens, strict=True):
        goal, jac = geometry(c.model, np.asarray(t["offsets"]), torch.tensor(t["anchor_box"]),
                             torch.tensor(t["gt_320"])[None])
        goals.append(np.r_[goal / BOX_UNIT, 1.0])
        matrices.append(np.vstack((jac @ s / BOX_UNIT, k / LOGIT_UNIT)))
    m = np.stack(matrices)
    radius = 3 * frozen["target_rms"]
    out, plans, errors = [], [], []
    rng = np.random.default_rng(SEED)
    for fold, (train, check) in enumerate(folds.fold_indices(ids, 5, SEED), 1):
        _, box = learn(m[train, :4], ids[train])
        _, joint = learn(m[train], ids[train])
        random = [np.linalg.qr(rng.standard_normal((18, RANK)))[0] for _ in range(8)]
        bases = {"box_basis": box[:, :RANK], "joint_basis": joint[:, :RANK], "unrestricted": np.eye(18)}
        bases.update({f"random{i}": b for i,b in enumerate(random)})
        plans.append(dict(images=np.unique(ids[check]).tolist(), box=box[:, :RANK].tolist(),
                          joint=joint[:, :RANK].tolist(), random=[b.tolist() for b in random]))
        for i in np.flatnonzero(check):
            t, category = targets[i], int(cats[i])
            edits = {k: q @ trust_step(m[i] @ q, goals[i], radius)[0] for k, q in bases.items()}
            assert max(np.linalg.norm(e) for e in edits.values()) <= radius + 1e-9
            e = torch.as_tensor(np.stack([np.zeros(18), *edits.values()])).reshape(-1, 2, 3, 3)
            original = x[i:i+1].expand(len(e), -1, -1, -1)
            modified = original.float().clone()
            modified[:, INPUTS] += e.float()
            delta = reg.exact(original, e, INPUTS, pilot.ROWS).sum(-1).numpy()
            boxes = pilot.decode(c.model, np.asarray(t["offsets"]) + delta, torch.tensor(t["anchor_box"]))
            ious = box_iou(boxes, torch.tensor(t["gt_320"])[None])[:, 0].double().numpy()
            assert abs(ious[0] - t["decoded_iou"]) < 1e-5
            logits = cls_seq(c.block[-1](modified))[:, 5*91:6*91, 1, 1].double()
            logit_delta = logits[:, category] - logits[0, category]
            class_exact = cls.exact(original, e, INPUTS, [category]).sum((1, 2))
            err = float((class_exact - logit_delta).abs().max())
            assert err < 3e-5
            errors.append(err)
            prob = logits.softmax(1)[:, category]
            row = dict(image_id=int(ids[i]), ann_id=t["ann_id"], fold=fold)
            scores = {}
            for n, k in enumerate(edits, 1):
                di = float(ious[n] - ious[0])
                ld = float(logit_delta[n])
                dp = float(prob[n] - prob[0])
                scores[k] = np.array([di, ld, dp, di > 0 and dp > 0, ld >= .5])
            scores["random_basis"] = np.stack([scores[f"random{k}"] for k in range(len(random))]).mean(0)
            for name in METHODS:
                for j, k in enumerate(("iou", "logit", "prob", "both_positive", "hit_logit_goal")):
                    row[f"{name}_{k}"] = float(scores[name][j])
            row["joint_minus_box_iou"] = row["joint_basis_iou"] - row["box_basis_iou"]
            row["joint_minus_box_logit"] = row["joint_basis_logit"] - row["box_basis_logit"]
            row["joint_minus_box_both_positive"] = row["joint_basis_both_positive"] - row["box_basis_both_positive"]
            out.append(row)
        print(f"Fold {fold}: {int(check.sum())} held-out targets", flush=True)
    assert len(out) == len(targets)
    stats = {k: summarize(out, k, 5000, SEED) for k in out[0] if k not in ("image_id", "ann_id", "fold")}
    root.mkdir()
    store.write_json(root / "score.json", dict(script_sha256=store.sha256(__file__), source_sha256=store.sha256(source),
                     rms_reference=frozen["target_rms"], total_l2_cap=radius, normalized_box_unit=BOX_UNIT,
                     logit_goal=LOGIT_UNIT, rank=RANK, class_replay_max=max(errors),
                     targets=len(out), exposure="ground-truth-guided tuning windows", detector_forwards=0,
                     plans=plans, score=stats, rows=out))
    print(json.dumps({k: round(v["mean"], 6) for k,v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()
