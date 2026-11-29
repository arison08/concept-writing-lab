"""Channel 229 gate on intact images: which visual cue predicts when the gate opens?

Gate: pre-ReLU6 value of channel 229 in the source-0 regression head, at each 20x20 feature cell,
on the INTACT image (no perturbation). Active = pre > 0.

Images: COCO val2017, sorted IDs then random.Random(0).shuffle, slice ids[2800:2900] (fresh).
Discovery: ids[2800:2850]. Test: ids[2850:2900]. Smoke: 3 images from each.

Cues per cell (region = the cell's 16 x 16 pixels of the 320 input; approximate receptive area):
  fg         : fraction of the region covered by annotated object masks
  vert       : mean |horizontal intensity gradient| (vertical contours)
  horiz      : mean |vertical intensity gradient| (horizontal contours)
  vert_ratio : vert / (vert + horiz)
  contrast   : standard deviation of grayscale intensity in the region

Matched pairs: each active cell is paired with the nearest inactive cell in the same image
(Chebyshev distance <= 3 cells). Pairs are reported as wins, ties and losses for the cue.

AUC: rank-based, with tied scores given average ranks. Checked on a tiny all-tied example (must be 0.5)
and a separable example (must be 1.0) before any result is computed.

Selection: cue, direction and threshold are chosen on DISCOVERY only (largest |AUC - 0.5|, then the
threshold that maximises discovery balanced accuracy). The test set is scored with that fixed rule.
Baselines: constant predictions (all active / all inactive) have balanced accuracy 0.5 by construction.

Rescore mode: re-scores the records saved in an earlier JSON (no images are read), using the same code.

Usage:
  .venv/bin/python research/gate_visual_rule.py --limit 3 --tag smoke                 (smoke test)
  .venv/bin/python research/gate_visual_rule.py --rescore research/audit/gate_visual_rule_smoke.json --tag smoke_rescored
  .venv/bin/python research/gate_visual_rule.py --limit 50 --tag pilot                 (full pilot)
"""
import argparse
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.utils import save_image

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
CROPS = AUDIT / "gate_crops"
CHANNEL = 229
GRID = 20
CELL = 16
INPUT = 320
MAX_DIST = 3
SEED = 0
CUES = ["fg", "vert", "horiz", "vert_ratio", "contrast"]


def auc(pos, neg):
    """ROC AUC = P(positive > negative) + 0.5 P(tie), via average ranks (ties share the mean rank)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sorted_v = allv[order]
    ranks = np.empty(len(allv), float)
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + 1 + j + 1)   # average rank for the tie group (1-based)
        i = j + 1
    r_pos = ranks[:n_p].sum()
    return float((r_pos - n_p * (n_p + 1) / 2) / (n_p * n_n))


def self_check_auc():
    all_tied = auc([0.3, 0.3, 0.3], [0.3, 0.3, 0.3, 0.3])
    separable = auc([2.0, 3.0], [0.0, 1.0])
    assert abs(all_tied - 0.5) < 1e-12, f"all-tied AUC should be 0.5, got {all_tied}"
    assert abs(separable - 1.0) < 1e-12, f"separable AUC should be 1.0, got {separable}"
    return {"all_tied_example_auc": all_tied, "separable_example_auc": separable}


def pairs_from_records(records):
    """Nearest inactive neighbour (Chebyshev <= MAX_DIST) for each active cell, within the same image."""
    pairs = []
    by_img = {}
    for q in records:
        by_img.setdefault(q["image_id"], []).append(q)
    for iid, qs in by_img.items():
        act = [q for q in qs if q["active"]]
        ina = [q for q in qs if not q["active"]]
        for a in act:
            best, best_d = None, 1e9
            for b in ina:
                d = max(abs(a["cell"][0] - b["cell"][0]), abs(a["cell"][1] - b["cell"][1]))
                if d <= MAX_DIST and d < best_d:
                    best, best_d = b, d
            if best is not None:
                pairs.append((a, best))
    return pairs


def balanced_accuracy(pred, y):
    pred, y = np.asarray(pred, bool), np.asarray(y, bool)
    if y.any() and (~y).any():
        return float(0.5 * (pred[y].mean() + (~pred[~y]).mean()))
    return float("nan")


def pair_outcomes(pairs, cue):
    out = {"wins": 0, "ties": 0, "losses": 0, "by_image": {}}
    for a, b in pairs:
        key = str(a["image_id"])
        d = out["by_image"].setdefault(key, {"wins": 0, "ties": 0, "losses": 0})
        if a[cue] > b[cue]:
            out["wins"] += 1; d["wins"] += 1
        elif a[cue] == b[cue]:
            out["ties"] += 1; d["ties"] += 1
        else:
            out["losses"] += 1; d["losses"] += 1
    n = len(pairs)
    out["n_pairs"] = n
    out["win_rate"] = out["wins"] / n if n else None
    return out


def evaluate(disc, test):
    """Selection on discovery only; test scored with the frozen rule. Returns all metrics."""
    disc_pairs = pairs_from_records(disc)
    test_pairs = pairs_from_records(test)
    cue_stats = {}
    for cue in CUES:
        pos = [q[cue] for q in disc if q["active"]]
        neg = [q[cue] for q in disc if not q["active"]]
        cue_stats[cue] = {"auc": auc(pos, neg), "pairs": pair_outcomes(disc_pairs, cue)}
    chosen = max(CUES, key=lambda k: abs(cue_stats[k]["auc"] - 0.5) if cue_stats[k]["auc"] == cue_stats[k]["auc"] else -1)
    sign = 1 if cue_stats[chosen]["auc"] >= 0.5 else -1
    y_disc = np.array([q["active"] for q in disc])
    v_disc = np.array([q[chosen] for q in disc], float)
    best_t, best_bacc = None, -1.0
    for t in np.unique(np.quantile(v_disc, np.linspace(0.02, 0.98, 49))):
        bacc = balanced_accuracy(sign * v_disc >= sign * t, y_disc)
        if bacc > best_bacc:
            best_bacc, best_t = bacc, float(t)
    rule = f"gate opens when {chosen} {'>=' if sign > 0 else '<='} {best_t:.4f}"
    y_test = np.array([q["active"] for q in test])
    v_test = np.array([q[chosen] for q in test], float)
    pred_test = sign * v_test >= sign * best_t
    test_stats = {
        "cells": len(test), "active_cells": int(y_test.sum()),
        "auc_cue_alone": auc(v_test[y_test], v_test[~y_test]),
        "balanced_accuracy_rule": balanced_accuracy(pred_test, y_test),
        "balanced_accuracy_constant_all_active": balanced_accuracy(np.ones_like(y_test), y_test),
        "balanced_accuracy_constant_all_inactive": balanced_accuracy(np.zeros_like(y_test), y_test),
        "pairs": pair_outcomes(test_pairs, chosen),
    }
    return {"cue_stats": cue_stats, "chosen_cue": chosen, "direction": sign, "threshold": best_t,
            "discovery_balanced_accuracy": best_bacc, "rule": rule, "test": test_stats,
            "discovery_cells": len(disc), "discovery_active": int(y_disc.sum()),
            "discovery_pairs": len(disc_pairs)}


def write_outputs(tag, result, out_extra):
    tag_s = f"_{tag}" if tag else ""
    json_file = AUDIT / f"gate_visual_rule{tag_s}.json"
    json_file.write_text(json.dumps({**out_extra, **result}, indent=2))
    md = [f"# Channel 229 gate, visual cue: {tag or 'run'}", "",
          f"Discovery: {result['discovery_cells']} cells ({result['discovery_active']} active), "
          f"{result['discovery_pairs']} matched pairs.",
          f"Test: {result['test']['cells']} cells ({result['test']['active_cells']} active), "
          f"{result['test']['pairs']['n_pairs']} matched pairs.", "",
          "Discovery cue statistics (AUC with tied scores at average rank; pairs = active cell vs nearest inactive neighbour):",
          "", "| cue | AUC | pairs wins | ties | losses | win rate |", "|---|---|---|---|---|---|"]
    for cue in CUES:
        cs = result["cue_stats"][cue]
        pr = cs["pairs"]
        wr = "n/a" if pr["win_rate"] is None else f"{pr['win_rate']:.3f}"
        md.append(f"| {cue} | {cs['auc']:.3f} | {pr['wins']} | {pr['ties']} | {pr['losses']} | {wr} |")
    t = result["test"]
    md += ["", f"Proposed rule (discovery only): {result['rule']} (discovery balanced accuracy {result['discovery_balanced_accuracy']:.3f}).",
           "", "Test set, frozen rule:",
           f"- AUC of the cue alone: {t['auc_cue_alone']:.3f}",
           f"- balanced accuracy, rule: {t['balanced_accuracy_rule']:.3f}",
           f"- balanced accuracy, constant all-active: {t['balanced_accuracy_constant_all_active']:.3f}; constant all-inactive: "
           f"{t['balanced_accuracy_constant_all_inactive']:.3f} (baseline 0.5)",
           f"- matched pairs: {t['pairs']['wins']} wins, {t['pairs']['ties']} ties, {t['pairs']['losses']} losses "
           f"(win rate {t['pairs']['win_rate'] if t['pairs']['win_rate'] is None else round(t['pairs']['win_rate'], 3)})",
           "", "Test pairs by image (wins / ties / losses):"]
    for img, d in t["pairs"]["by_image"].items():
        md.append(f"- image {img}: {d['wins']} / {d['ties']} / {d['losses']}")
    md += ["", "Auc self-check: " + json.dumps(out_extra.get("auc_self_check", {})), ""]
    md_file = AUDIT / f"gate_visual_rule{tag_s}_summary.md"
    md_file.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {json_file}\nsaved: {md_file}")


def rescore(path, tag):
    prev = json.loads(Path(path).read_text())
    disc = prev["records"]["discovery"]
    test = prev["records"]["test"]
    result = evaluate(disc, test)
    extra = {"rescored_from": str(path), "auc_self_check": self_check_auc(),
             "discovery_ids": prev.get("discovery_ids"), "test_ids": prev.get("test_ids"),
             "channel": prev.get("channel"), "weights": prev.get("weights")}
    write_outputs(tag, result, {**extra, "records": {"discovery": disc, "test": test}})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--tag", default="")
    p.add_argument("--rescore", default="")
    args = p.parse_args()
    if args.rescore:
        rescore(args.rescore, args.tag)
        return
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)
    check = self_check_auc()
    print("AUC self-check:", check, flush=True)

    weights = SCRIPT_WEIGHTS
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    ids = sorted(coco.getImgIds())
    random.Random(SEED).shuffle(ids)
    disc_ids = ids[2800:2850][:args.limit]
    test_ids = ids[2850:2900][:args.limit]

    block = model.backbone.features[0]
    seq = model.head.regression_head.module_list[0]
    dw, bn = seq[0][0], seq[0][1]
    mean = torch.tensor(model.transform.image_mean).view(3, 1, 1)
    std = torch.tensor(model.transform.image_std).view(3, 1, 1)

    def records_for(iid, split):
        info = coco.loadImgs(iid)[0]
        raw = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                         mode=ImageReadMode.RGB).float() / 255.0
        il, _ = model.transform([raw])
        img = (il.tensors[0] * std + mean).clamp(0, 1)
        gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
        with torch.no_grad():
            feat0 = block(il.tensors)
            z = bn(dw(feat0))[0, CHANNEL]
        fg_map = torch.zeros(INPUT, INPUT)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
            m = torch.from_numpy(coco.annToMask(ann)).float()[None, None]
            fg_map = torch.maximum(fg_map, F.interpolate(m, size=(INPUT, INPUT), mode="nearest")[0, 0])
        gx = F.pad((gray[:, 1:] - gray[:, :-1]).abs(), (0, 1))
        gy = F.pad((gray[1:, :] - gray[:-1, :]).abs(), (0, 0, 0, 1))
        recs = []
        for r in range(GRID):
            for c in range(GRID):
                sl = (slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL))
                vert = float(gx[sl].mean())
                horiz = float(gy[sl].mean())
                pre = float(z[r, c])
                recs.append({"image_id": iid, "cell": [r, c], "pre": pre, "active": pre > 0,
                             "fg": float(fg_map[sl].mean()), "vert": vert, "horiz": horiz,
                             "vert_ratio": vert / (vert + horiz + 1e-9), "contrast": float(gray[sl].std())})
        pairs = pairs_from_records(recs)
        for k, (a, b) in enumerate(pairs[:2]):
            crops = []
            for q in (a, b):
                r, c = q["cell"]
                cy, cx = r * CELL + CELL // 2, c * CELL + CELL // 2
                y0 = max(0, min(INPUT - 64, cy - 32))
                x0 = max(0, min(INPUT - 64, cx - 32))
                crops.append(img[:, y0:y0 + 64, x0:x0 + 64])
            save_image(torch.stack(crops), CROPS / f"{split}_{iid}_{k}.png", nrow=2, padding=2)
        return recs

    disc, test = [], []
    for iid in disc_ids:
        disc.extend(records_for(iid, "discovery"))
    for iid in test_ids:
        test.extend(records_for(iid, "test"))
    print(f"discovery: {len(disc)} cells, {sum(q['active'] for q in disc)} active; "
          f"test: {len(test)} cells, {sum(q['active'] for q in test)} active", flush=True)
    result = evaluate(disc, test)
    write_outputs(args.tag, result, {"weights": str(weights), "discovery_ids": disc_ids, "test_ids": test_ids,
                                     "channel": CHANNEL, "auc_self_check": check,
                                     "records": {"discovery": disc, "test": test}})


SCRIPT_WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1

if __name__ == "__main__":
    main()
