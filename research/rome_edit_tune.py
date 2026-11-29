"""Tuning-only comparison of single-row person edits at SSDLite level 0, anchor type tall 1:3 (notes/research_track.md s7).

Edit site. Level-0 classification head: Conv2d(672 -> 546, 1x1) after depthwise + BN + ReLU6. Output row
r = a*91 + k with a = 5 (tall_1to3) and k = 1 (person), so r = 456. For any level-0 cell feature x (the 672-d post-ReLU6
input of that conv), the person logit of the cell's type-5 anchor is W[r].x + b[r]. Only W[r] and b[r] change, so an
edit moves exactly the 400 level-0 type-5 person logits. Every other logit, all regression outputs, and all boxes stay
fixed. This is verified bitwise on every evaluated image.

Splits. Original tuning split ids[0:500], halved by image into fit and check by research/audit/rome_feasibility_split.json.
Everything that is fitted (keys, moments, the similar-class list, edit vectors) uses FIT IMAGES ONLY. Check images are
used only for evaluation. No image outside ids[0:500] is loaded. [4000:5000] stays sealed, and so do [500:4000].

Targets (frozen census, research/audit/rome_feasibility_tune_v1.json). Small non-crowd persons whose geometrically
selected anchor is L0 / tall_1to3, with decoded IoU >= 0.50 and a final miss: 16 fit objects in 15 images, 8 check
objects in 6 images. Key k_j = level-0 feature at the target's cell. Mean key k = mean over fit targets.

Edits, all scaled to a mean fit-target logit increase of exactly DELTA = +1.5:
  none           no change
  bias           b[r] += DELTA                      (same +1.5 at all 400 anchors)
  identity       W[r] += DELTA * k / (k.k)          (minimum-norm update with mean-key increase DELTA)
  preservation   W[r] += DELTA * u,  u = (C + lambda I)^-1 k / (k^T (C + lambda I)^-1 k)
Because k is the mean of the fit keys, mean_j DELTA*u.k_j = DELTA*u.k = DELTA for both rank-one edits.
C is the uncentered second moment of preservation features from fit images, with equal stratum weights:
  background      level-0 cells whose type-5 decoded box has IoU < 0.10 with every annotation (incl. crowd).
                  Half the weight goes to a uniform sample (<= BG_UNIFORM per image, seeded). The other half goes
                  to look-alike background: the BG_HARD background cells per image with the highest person logit.
  similar_fg      non-person objects of the SIMILAR_N classes with the highest mean person probability at their
                  usable type-5 cells (decoded IoU >= 0.5, >= SIMILAR_MIN_CELLS cells), chosen on fit.
                  Up to FG_CELLS_PER_OBJECT best cells per object.
  larger_people   non-crowd persons with area > 1024, cells with type-5 decoded IoU >= 0.5, up to FG_CELLS_PER_OBJECT.
lambda = LAMBDA_REL * trace(C) / 672 is fixed in advance. A sensitivity grid is reported at the logit level only,
on fit strata, without check postprocessing.

Evaluation on all 250 check images. For each edit, the row is written into the model weights and model([image]) is run.
A traced copy of the postprocessor, fed with the edited head output, must reproduce it exactly. That copy also
records each detection's source anchor. Matching is the census one-to-one greedy COCO-order matching at IoU >= 0.5
against all non-crowd annotations. Reported per edit against no change:
  - actual logit increase at the 8 check targets (fit is +1.5 by construction)
  - recovered baseline misses: check targets, other small persons, larger persons, other classes
  - lost matches: objects matched with no change and unmatched after the edit (any class and size)
  - person false positives: unmatched final person detections that do not have intersection/detection area >= 0.5
    with a crowd person region (COCO crowd rule). Counts are given at score thresholds and overall, including
    those from L0 type-5 anchors.
  - small-person recall at a matched person-FP budget. For each tau in TAUS, budget B = the no-change model's
    person-FP count at score >= tau over check images. Each edit uses the lowest score threshold whose
    person-FP count is <= B (ties kept together). Paired difference vs no change with a 95% image bootstrap.
  - logit drift on check preservation strata (built the same way, using the fit-chosen similar classes), outside
    the moment fit.

Usage:
  .venv/bin/python research/rome_edit_tune.py --smoke --tag smoke
  .venv/bin/python research/rome_edit_tune.py --tag tune_v1
"""
import argparse
import contextlib
import io
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.ops import box_iou, boxes as box_ops

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_feasibility as rf  # noqa: E402

REPO, AUDIT, COCO_ROOT = rf.REPO, rf.AUDIT, rf.COCO_ROOT
CENSUS = AUDIT / "rome_feasibility_tune_v1.json"
PERSON, TYPE, LEVEL, K = 1, 5, 0, 91
ROW = TYPE * K + PERSON
DELTA = 1.5
EDITS = ["none", "bias", "identity", "preservation"]
BG_IOU_MAX = 0.10
BG_UNIFORM = 32
BG_HARD = 8
FG_IOU_MIN = 0.50
FG_CELLS_PER_OBJECT = 4
SIMILAR_N = 10
SIMILAR_MIN_CELLS = 10
STRATUM_WEIGHTS = {"background_uniform": 1 / 6, "background_hard": 1 / 6, "similar_fg": 1 / 3,
                   "larger_people": 1 / 3}
LAMBDA_REL = 1e-2
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
TAUS = [0.05, 0.1, 0.2, 0.3, 0.5]
FP_THRESHOLDS = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
CROWD_IOA = 0.5
BOOT_REPS = 2000
SEED = 20261201
TOL = 1e-4


# ------------------------------------------------------------------------------------------------ setup
def load():
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    return weights, model, weights.transforms(), coco


def splits(coco):
    tune, tchk = rf.tuning_ids(coco)
    sp = json.loads(rf.SPLIT_FILE.read_text())
    assert sp["tuning_sha256"] == tchk["sha256"]
    assert set(sp["fit"]) | set(sp["check"]) == set(tune) and not set(sp["fit"]) & set(sp["check"])
    return sp["fit"], sp["check"], tchk


def conv0(model):
    c = model.head.classification_head.module_list[LEVEL][1]
    assert c.weight.shape[:2] == (6 * K, 672)
    return c


@contextlib.contextmanager
def edited(model, dw, db):
    c = conv0(model)
    w0, b0 = c.weight[ROW, :, 0, 0].clone(), c.bias[ROW].clone()
    with torch.no_grad():
        c.weight[ROW, :, 0, 0] += dw
        c.bias[ROW] += db
    try:
        yield
    finally:
        with torch.no_grad():
            c.weight[ROW, :, 0, 0] = w0
            c.bias[ROW] = b0


def image_pass(model, preprocess, coco, iid):
    """Unedited explicit pipeline. Returns cached features and everything needed to re-run the head."""
    info = coco.imgs[iid]
    img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
    x = preprocess(img)
    cap = {}
    h = conv0(model).register_forward_pre_hook(lambda _m, a: cap.__setitem__("x", a[0].detach().clone()))
    try:
        images, _ = model.transform([x])
        feats = list(model.backbone(images.tensors).values())
        head = model.head(feats)
    finally:
        h.remove()
    anchors = model.anchor_generator(images, feats)[0]
    ih, iw = images.image_sizes[0]
    dec = box_ops.clip_boxes_to_image(model.box_coder.decode_single(head["bbox_regression"][0], anchors), (ih, iw))
    f0 = cap["x"][0]
    assert f0.shape == (672, 20, 20)
    cells = f0.reshape(672, 400).T.contiguous()          # cell = y*20 + x
    h0, w0 = x.shape[-2:]
    scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
    anns = coco.imgToAnns[iid]

    def xyxy(a):
        bx, by, bw, bh = a["bbox"]
        return [bx, by, bx + bw, by + bh]
    nc = [a for a in anns if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    cr = [a for a in anns if a["iscrowd"]]
    return {
        "image_id": iid, "x": x, "images": images, "feats": feats, "head": head, "dec": dec, "cells": cells,
        "t5_logits": head["cls_logits"][0][T5].clone(), "t5_dec": dec[T5].clone(),
        "orig": (h0, w0), "scale": scale, "anns": nc,
        "gt": torch.tensor([xyxy(a) for a in nc], dtype=torch.float32).reshape(-1, 4),
        "gt_lab": torch.tensor([a["category_id"] for a in nc], dtype=torch.int64),
        "crowd_person": torch.tensor([xyxy(a) for a in cr if a["category_id"] == PERSON],
                                     dtype=torch.float32).reshape(-1, 4),
        "all_gt320": torch.tensor([xyxy(a) for a in anns], dtype=torch.float32).reshape(-1, 4) * scale,
    }


T5 = torch.arange(400) * 6 + TYPE   # level-0 flat anchor index of each cell's type-5 anchor


def readout_error(model, fw):
    c = conv0(model)
    pred = fw["cells"] @ c.weight[ROW, :, 0, 0] + c.bias[ROW]
    return float((pred - fw["head"]["cls_logits"][0][T5, PERSON]).abs().max())


# ------------------------------------------------------------------------------------------------ strata
def strata_for_image(fw, rng):
    """Cell indices for each preservation stratum in one image (unedited model)."""
    db = fw["t5_dec"]
    p_person = torch.softmax(fw["t5_logits"], -1)[:, PERSON]
    logit_person = fw["t5_logits"][:, PERSON]
    out = {"background_uniform": [], "background_hard": [], "fg": []}
    if len(fw["all_gt320"]):
        bg = box_iou(db, fw["all_gt320"]).max(1).values < BG_IOU_MAX
    else:
        bg = torch.ones(400, dtype=torch.bool)
    bg_idx = torch.where(bg)[0].numpy()
    if len(bg_idx):
        out["background_uniform"] = sorted(rng.choice(bg_idx, min(BG_UNIFORM, len(bg_idx)), replace=False).tolist())
        order = bg_idx[np.argsort(-logit_person[bg_idx].numpy(), kind="stable")]
        out["background_hard"] = order[:BG_HARD].tolist()
    if len(fw["gt"]):
        ious = box_iou(db, fw["gt"] * fw["scale"])        # (400, G)
        for g, a in enumerate(fw["anns"]):
            col = ious[:, g]
            ok = torch.where(col >= FG_IOU_MIN)[0]
            if not len(ok):
                continue
            ok = ok[torch.argsort(-col[ok], stable=True)][:FG_CELLS_PER_OBJECT]
            for c in ok.tolist():
                out["fg"].append({"cell": c, "category_id": a["category_id"], "area": a["area"], "ann_id": a["id"],
                                  "p_person": float(p_person[c])})
    return out


def collect_strata(fws, similar=None, seed=SEED):
    """Feature matrices per stratum. If `similar` is None, also return per-class stats for choosing it."""
    rng = np.random.default_rng(seed)
    rows = defaultdict(list)
    meta = defaultdict(list)
    cls_stats = defaultdict(list)
    for fw in fws:
        s = strata_for_image(fw, rng)
        for name in ("background_uniform", "background_hard"):
            for c in s[name]:
                rows[name].append(fw["cells"][c])
                meta[name].append((fw["image_id"], c))
        for f in s["fg"]:
            if f["category_id"] == PERSON:
                if f["area"] > rf.SMALL_AREA_MAX:
                    rows["larger_people"].append(fw["cells"][f["cell"]])
                    meta["larger_people"].append((fw["image_id"], f["cell"]))
            else:
                cls_stats[f["category_id"]].append(f["p_person"])
                if similar is None or f["category_id"] in similar:
                    rows[f"fg_{f['category_id']}"].append(fw["cells"][f["cell"]])
                    meta[f"fg_{f['category_id']}"].append((fw["image_id"], f["cell"]))
    return rows, meta, cls_stats


def choose_similar(cls_stats, names):
    ranked = sorted(((float(np.mean(v)), c, len(v)) for c, v in cls_stats.items() if len(v) >= SIMILAR_MIN_CELLS),
                    reverse=True)
    pick = [c for _, c, _ in ranked[:SIMILAR_N]]
    table = [{"category_id": c, "name": names[c], "mean_p_person": m, "cells": n} for m, c, n in ranked]
    return pick, table


def stack_strata(rows, similar):
    S = {n: torch.stack(rows[n]).double() for n in ("background_uniform", "background_hard", "larger_people")
         if rows.get(n)}
    fg = [v for c in similar for v in rows.get(f"fg_{c}", [])]
    if fg:
        S["similar_fg"] = torch.stack(fg).double()
    return S


def moment(S):
    C = torch.zeros(672, 672, dtype=torch.float64)
    used = {}
    wsum = 0.0
    for n, w in STRATUM_WEIGHTS.items():
        if n in S:
            C += w * (S[n].T @ S[n]) / len(S[n])
            used[n] = {"vectors": len(S[n]), "weight": w}
            wsum += w
    return C / wsum, used


def solve_direction(C, k, lam_rel):
    lam = lam_rel * float(torch.trace(C)) / C.shape[0]
    A = C + lam * torch.eye(C.shape[0], dtype=torch.float64)
    z = torch.linalg.solve(A, k)
    resid = float((A @ z - k).abs().max() / k.abs().max())
    u = z / (z @ k)
    return u, {"lambda_rel": lam_rel, "lambda": lam, "solve_rel_residual": resid,
               "min_eig_A": float(torch.linalg.eigvalsh(A)[0])}


def drift(S, du, db):
    out = {}
    for n, X in S.items():
        d = X @ du + db
        out[n] = {"n": len(X), "mean": float(d.mean()), "mean_abs": float(d.abs().mean()),
                  "p95_abs": float(d.abs().quantile(0.95)), "max": float(d.max())}
    return out


# ------------------------------------------------------------------------------------------------ evaluation
def crowd_ignored(box, crowd):
    if not len(crowd):
        return False
    lt = torch.max(box[:2], crowd[:, :2])
    rb = torch.min(box[2:], crowd[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    area = (box[2] - box[0]) * (box[3] - box[1])
    return bool((inter / area.clamp(min=1e-9) >= CROWD_IOA).any())


def evaluate(model, fw, dw, db):
    """Edited head on cached features -> traced postprocess; must equal model([x]) with the same edit."""
    with edited(model, dw.float(), float(db)):
        head = model.head(fw["feats"])
        ref = model([fw["x"]])[0]
    base = fw["head"]
    lg, lg0 = head["cls_logits"][0], base["cls_logits"][0]
    diff = lg != lg0
    mask = torch.zeros_like(diff)
    mask[T5, PERSON] = True
    analytic = lg0[T5, PERSON] + (fw["cells"].double() @ dw.double()).float() + float(db)
    checks = {
        "only_row_entries_changed": bool(not (diff & ~mask).any()),
        "regression_unchanged": bool(torch.equal(head["bbox_regression"], base["bbox_regression"])),
        "analytic_delta_max_abs": float((analytic - lg[T5, PERSON]).abs().max()),
    }
    pp = rf.traced_postprocess(model, lg, fw["dec"])
    final = model.transform.postprocess(
        [{"boxes": pp["boxes"][pp["keep"]].clone(), "scores": pp["scores"][pp["keep"]],
          "labels": pp["labels"][pp["keep"]]}], fw["images"].image_sizes, [fw["orig"]])[0]
    same = len(ref["boxes"]) == len(final["boxes"]) and torch.equal(ref["labels"], final["labels"])
    checks["postprocess_equal"] = bool(same and (not len(ref["boxes"]) or (
        float((ref["boxes"] - final["boxes"]).abs().max()) <= rf.TOL_BOX_PX
        and float((ref["scores"] - final["scores"]).abs().max()) <= rf.TOL_SCORE)))
    g2d, d2g = rf.greedy_match(final["boxes"], final["scores"], final["labels"], fw["gt"], fw["gt_lab"])
    src = pp["anchor"][pp["keep"]]
    matched = {fw["anns"][g]["id"]: d for g, d in d2g.items()}
    person_dets = []
    for d in range(len(final["boxes"])):
        if int(final["labels"][d]) != PERSON:
            continue
        g = g2d.get(d)
        a = int(src[d])
        person_dets.append([float(final["scores"][d]), a,
                            None if g is None else fw["anns"][g]["id"],
                            bool(g is None and crowd_ignored(final["boxes"][d], fw["crowd_person"])),
                            bool(a < 2400 and a % 6 == TYPE)])
    return {"matched": matched, "matched_src": {aid: int(src[d]) for aid, d in matched.items()},
            "person_dets": person_dets, "checks": checks}


def sort_dets(sc, fp, tps):
    order = np.argsort(-sc, kind="stable")
    return sc[order], np.cumsum(fp[order]), np.cumsum(tps[order])


def recall_at_budget(sorted_dets, n_small, budget):
    """Lowest score threshold whose person-FP count is <= budget; detections tied at the cut stay together.
    Returns (small-person recall, threshold, FP count used)."""
    sc, cum_fp, cum_tp = sorted_dets
    n = len(sc)
    if not n:
        return 0.0, None, 0
    k = int(np.searchsorted(cum_fp, budget, side="right"))
    if 0 < k < n and sc[k] == sc[k - 1]:
        k = int(np.searchsorted(-sc, -sc[k], side="left"))
    if not k:
        return 0.0, None, 0
    return (float(cum_tp[k - 1]) / n_small if n_small else 0.0), float(sc[k - 1]), int(cum_fp[k - 1])


def budget_unit_test():
    sc = np.array([0.9, 0.8, 0.7, 0.7, 0.6, 0.5])
    fp = np.array([0, 1, 0, 1, 0, 0])          # 0.6 is crowd-ignored: neither FP nor small TP
    tp = np.array([1, 0, 1, 0, 0, 1])
    d = sort_dets(sc, fp, tp)
    return {"budget0_stops_before_first_fp": recall_at_budget(d, 3, 0)[0] == 1 / 3,
            "budget1_keeps_tie_group_out": recall_at_budget(d, 3, 1)[0] == 1 / 3,
            "budget2_counts_ignored_as_non_fp": recall_at_budget(d, 3, 2)[0] == 1.0}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="keys from all fit targets, preservation from the fit target images, 3 check images")
    args = ap.parse_args()
    out_json = AUDIT / f"rome_edit_tune_{args.tag}.json"
    out_md = AUDIT / f"rome_edit_tune_{args.tag}_summary.md"
    if out_json.exists() or out_md.exists():
        raise SystemExit(f"Output tag '{args.tag}' already exists. Choose a fresh --tag.")
    torch.manual_seed(0)
    weights, model, preprocess, coco = load()
    names = weights.meta["categories"]
    fit, check, tchk = splits(coco)
    census = json.loads(CENSUS.read_text())
    assert census["checks_passed"]
    tgt = [o for o in census["objects"] if o["category_id"] == PERSON and o["anchor"]["level"] == LEVEL
           and o["anchor"]["type"] == TYPE and o["usable"] and not o["final_hit"]]
    assert all(o["anchor"]["cls_weight_row"] == ROW for o in tgt)
    fit_t = [o for o in tgt if o["split"] == "fit"]
    chk_t = [o for o in tgt if o["split"] == "check"]
    fit_t_imgs = sorted({o["image_id"] for o in fit_t})
    chk_t_imgs = sorted({o["image_id"] for o in chk_t})
    if args.smoke:
        fit_imgs = fit_t_imgs
        extra = next(i for i in check if i not in chk_t_imgs)
        chk_imgs = chk_t_imgs[:2] + [extra]
    else:
        fit_imgs, chk_imgs = list(fit), list(check)
    allowed = set(fit) | set(check)
    assert set(fit_imgs) <= set(fit) and set(chk_imgs) <= set(check) and set(fit_imgs) | set(chk_imgs) <= allowed

    t0 = time.time()
    checks = {"tuning_sha256": tchk["sha256"], "budget_unit_test": budget_unit_test()}
    readout_err = 0.0
    with torch.inference_mode():
        # ---------------- fit: keys and preservation strata
        fit_fw = []
        for n, iid in enumerate(fit_imgs, 1):
            fw = image_pass(model, preprocess, coco, iid)
            readout_err = max(readout_err, readout_error(model, fw))
            for k in ("x", "images", "feats", "head", "dec"):
                fw.pop(k)
            fit_fw.append(fw)
            if n % 50 == 0 or n == len(fit_imgs):
                print(f"[fit {n}/{len(fit_imgs)}] {time.time() - t0:.0f}s", flush=True)
        by_id = {fw["image_id"]: fw for fw in fit_fw}
        keys, key_err = [], 0.0
        c0 = conv0(model)
        for o in fit_t:
            cell = o["anchor"]["index"] // 6
            assert o["anchor"]["index"] % 6 == TYPE and o["anchor"]["index"] < 2400
            kv = by_id[o["image_id"]]["cells"][cell]
            key_err = max(key_err, abs(float(kv @ c0.weight[ROW, :, 0, 0] + c0.bias[ROW]) - o["logits"]["correct"]))
            keys.append(kv.double())
        Kf = torch.stack(keys)
        k = Kf.mean(0)
        rows, meta, cls_stats = collect_strata(fit_fw)
        similar, similar_table = choose_similar(cls_stats, names)
        S_fit = stack_strata(rows, similar)
        C, used = moment(S_fit)
        checks["moment_symmetric_max_abs"] = float((C - C.T).abs().max())
        u_pres, solve_info = solve_direction(C, k, LAMBDA_REL)
        u_id = k / (k @ k)
        edits = {"none": (torch.zeros(672, dtype=torch.float64), 0.0),
                 "bias": (torch.zeros(672, dtype=torch.float64), DELTA),
                 "identity": (DELTA * u_id, 0.0),
                 "preservation": (DELTA * u_pres, 0.0)}
        fit_inc = {e: (Kf @ dw + db) for e, (dw, db) in edits.items()}
        checks["fit_key_readout_max_abs"] = key_err
        checks["fit_mean_increase"] = {e: float(v.mean()) for e, v in fit_inc.items()}
        checks["fit_mean_increase_ok"] = all(abs(float(fit_inc[e].mean()) - DELTA) <= TOL for e in EDITS[1:])
        fit_drift = {e: drift(S_fit, dw, db) for e, (dw, db) in edits.items()}
        # leave-one-target-image-out transfer on fit: refit the key without one image, score that image's keys
        t_img = np.array([o["image_id"] for o in fit_t])

        def loio(direction):
            held = []
            for g in sorted(set(t_img.tolist())):
                tr, te = t_img != g, t_img == g
                held += (Kf[te] @ (DELTA * direction(Kf[tr].mean(0)))).tolist()
            return {"mean": float(np.mean(held)), "median": float(np.median(held)), "min": float(np.min(held)),
                    "fraction_ge_1": float(np.mean(np.array(held) >= 1.0))} if held else None

        sens = []
        for lr in LAMBDA_GRID:
            u, info = solve_direction(C, k, lr)
            inc = Kf @ (DELTA * u)
            sens.append({**info, "update_norm": float((DELTA * u).norm()),
                         "fit_target_increase": {"mean": float(inc.mean()), "min": float(inc.min()),
                                                 "max": float(inc.max())},
                         "loio_heldout_target_increase": loio(lambda kk, lr=lr: solve_direction(C, kk, lr)[0]),
                         "fit_drift": drift(S_fit, DELTA * u, 0.0)})
        checks["identity_loio_heldout_target_increase"] = loio(lambda kk: kk / (kk @ kk))
        del fit_fw

        # ---------------- check: full evaluation
        chk_rng = np.random.default_rng(SEED + 1)
        per_image, chk_rows = [], defaultdict(list)
        chk_keys = {o["ann_id"]: None for o in chk_t}
        census_hits = {o["ann_id"]: o["final_hit"] for o in census["objects"] if o["split"] == "check"}
        hit_mismatch = 0
        eval_checks = defaultdict(list)
        small_person_ids, small_person_total = set(), 0
        for n, iid in enumerate(chk_imgs, 1):
            fw = image_pass(model, preprocess, coco, iid)
            readout_err = max(readout_err, readout_error(model, fw))
            for o in chk_t:
                if o["image_id"] == iid:
                    chk_keys[o["ann_id"]] = fw["cells"][o["anchor"]["index"] // 6].double()
            s = strata_for_image(fw, chk_rng)
            for name in ("background_uniform", "background_hard"):
                chk_rows[name] += [fw["cells"][c] for c in s[name]]
            for f in s["fg"]:
                if f["category_id"] == PERSON and f["area"] > rf.SMALL_AREA_MAX:
                    chk_rows["larger_people"].append(fw["cells"][f["cell"]])
                elif f["category_id"] in similar:
                    chk_rows[f"fg_{f['category_id']}"].append(fw["cells"][f["cell"]])
            small = {a["id"] for a in fw["anns"] if a["category_id"] == PERSON and a["area"] <= rf.SMALL_AREA_MAX}
            small_person_ids |= small
            res = {}
            for e, (dw, db) in edits.items():
                r = evaluate(model, fw, dw, db)
                for kk, v in r["checks"].items():
                    eval_checks[kk].append(v)
                res[e] = r
            for aid, hit in census_hits.items():
                if any(a["id"] == aid for a in fw["anns"]):
                    hit_mismatch += hit != (aid in res["none"]["matched"])
            per_image.append({"image_id": iid,
                              "anns": {a["id"]: {"category_id": a["category_id"], "area": a["area"]}
                                       for a in fw["anns"]},
                              "edits": {e: {"matched": sorted(r["matched"]), "matched_src": r["matched_src"],
                                            "person_dets": r["person_dets"]} for e, r in res.items()}})
            if n % 25 == 0 or n == len(chk_imgs):
                print(f"[check {n}/{len(chk_imgs)}] {time.time() - t0:.0f}s", flush=True)
        small_person_total = len(small_person_ids)
        S_chk = stack_strata(chk_rows, similar)

    checks["l0_type5_person_readout_max_abs"] = readout_err
    checks["census_final_hit_mismatch_check"] = hit_mismatch
    checks["edit_only_row_entries_changed_all"] = all(eval_checks["only_row_entries_changed"])
    checks["edit_regression_unchanged_all"] = all(eval_checks["regression_unchanged"])
    checks["edit_analytic_delta_max_abs"] = max(eval_checks["analytic_delta_max_abs"])
    checks["traced_postprocess_equals_model_all"] = all(eval_checks["postprocess_equal"])
    checks["solve"] = solve_info
    ok = (all(checks["budget_unit_test"].values()) and checks["fit_mean_increase_ok"]
          and checks["fit_key_readout_max_abs"] <= TOL and readout_err <= TOL and hit_mismatch == 0
          and checks["edit_only_row_entries_changed_all"] and checks["edit_regression_unchanged_all"]
          and checks["edit_analytic_delta_max_abs"] <= TOL and checks["traced_postprocess_equals_model_all"]
          and checks["moment_symmetric_max_abs"] <= 1e-9 and solve_info["solve_rel_residual"] <= 1e-8
          and solve_info["min_eig_A"] > 0)

    # ---------------- summaries
    chk_tid = {o["ann_id"] for o in chk_t if o["image_id"] in chk_imgs}
    ann_info = {}
    for im in per_image:
        for aid, a in im["anns"].items():
            ann_info[aid] = a

    def kind(aid):
        a = ann_info[aid]
        if aid in chk_tid:
            return "check_target"
        if a["category_id"] == PERSON:
            return "small_person_other" if a["area"] <= rf.SMALL_AREA_MAX else "larger_person"
        return "other_class"

    results = {}
    for e, (dw, db) in edits.items():
        rec, lost = Counter(), Counter()
        lost_rows, rec_rows = [], []
        for im in per_image:
            b, m = set(im["edits"]["none"]["matched"]), set(im["edits"][e]["matched"])
            for aid in sorted(m - b):
                rec[kind(aid)] += 1
                rec_rows.append({"image_id": im["image_id"], "ann_id": aid, "kind": kind(aid),
                                 "category_id": ann_info[aid]["category_id"],
                                 "src_anchor": im["edits"][e]["matched_src"][aid]})
            for aid in sorted(b - m):
                lost[kind(aid)] += 1
                lost_rows.append({"image_id": im["image_id"], "ann_id": aid, "kind": kind(aid),
                                  "category_id": ann_info[aid]["category_id"], "area": ann_info[aid]["area"]})
        fp = {}
        for t in FP_THRESHOLDS + [0.0]:
            dets = [d for im in per_image for d in im["edits"][e]["person_dets"] if d[0] >= t]
            fp[str(t)] = {"person_fp": sum(d[2] is None and not d[3] for d in dets),
                          "person_fp_from_l0_type5": sum(d[2] is None and not d[3] and d[4] for d in dets),
                          "person_dets": len(dets)}
        inc = [float(chk_keys[a] @ dw + db) for a in sorted(chk_tid)] if chk_tid else []
        results[e] = {"recovered": dict(rec), "lost": dict(lost), "recovered_rows": rec_rows, "lost_rows": lost_rows,
                      "person_fp": fp, "update_norm": float(dw.norm()), "bias_shift": db,
                      "check_target_increase": {"values": inc, "mean": float(np.mean(inc)) if inc else None,
                                                "min": float(np.min(inc)) if inc else None,
                                                "max": float(np.max(inc)) if inc else None},
                      "check_drift": drift(S_chk, dw, db) if S_chk else {},
                      "fit_drift": fit_drift[e]}

    # matched-FP-budget recall with paired image bootstrap
    img_ids = [im["image_id"] for im in per_image]
    small_by_img = {im["image_id"]: {a for a, v in im["anns"].items() if v["category_id"] == PERSON
                                     and v["area"] <= rf.SMALL_AREA_MAX} for im in per_image}
    arrs = {e: {} for e in EDITS}
    for im in per_image:
        sm = small_by_img[im["image_id"]]
        for e in EDITS:
            D = im["edits"][e]["person_dets"]
            arrs[e][im["image_id"]] = (np.array([d[0] for d in D], dtype=np.float64),
                                       np.array([d[2] is None and not d[3] for d in D], dtype=np.int64),
                                       np.array([d[2] in sm for d in D], dtype=np.int64))
    nsmall_img = {i: len(small_by_img[i]) for i in img_ids}

    def budget_table(ids):
        nsm = sum(nsmall_img[i] for i in ids)
        srt = {e: sort_dets(*(np.concatenate([arrs[e][i][j] for i in ids]) if ids else np.zeros(0)
                              for j in range(3))) for e in EDITS}
        out = {}
        for tau in TAUS:
            sc0 = np.concatenate([arrs["none"][i][0] for i in ids])
            fp0 = np.concatenate([arrs["none"][i][1] for i in ids])
            B = int(fp0[sc0 >= tau].sum())
            out[str(tau)] = {e: recall_at_budget(srt[e], nsm, B) for e in EDITS}
            out[str(tau)]["budget"] = B
        return out, nsm

    point, n_small = budget_table(img_ids)
    rng = np.random.default_rng(SEED)
    boots = {str(t): {e: [] for e in EDITS[1:]} for t in TAUS}
    if len(img_ids) > 1:
        for _ in range(BOOT_REPS):
            ids = [img_ids[j] for j in rng.integers(0, len(img_ids), len(img_ids))]
            tb, _ = budget_table(ids)
            for t in TAUS:
                for e in EDITS[1:]:
                    boots[str(t)][e].append(tb[str(t)][e][0] - tb[str(t)]["none"][0])
    budget = {}
    for t in TAUS:
        row = {"budget_person_fp": point[str(t)]["budget"]}
        for e in EDITS:
            r, thr, nfp = point[str(t)][e]
            row[e] = {"small_person_recall": r, "threshold": thr, "person_fp": nfp}
            if e != "none":
                v = boots[str(t)][e]
                row[e]["diff_vs_none"] = r - point[str(t)]["none"][0]
                row[e]["diff_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
        budget[str(t)] = row
    recall_any = {e: sum(len(set(im["edits"][e]["matched"]) & small_by_img[im["image_id"]]) for im in per_image)
                  / max(n_small, 1) for e in EDITS}

    meta = {"tag": args.tag, "smoke": args.smoke, "script": "research/rome_edit_tune.py",
            "weights": str(weights), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "edit_site": {"module": "head.classification_head.module_list[0][1]", "row": ROW,
                          "anchor_type": "tall_1to3", "class": "person"},
            "delta": DELTA, "lambda_rel": LAMBDA_REL, "stratum_weights": STRATUM_WEIGHTS,
            "strata_rules": {"bg_iou_max": BG_IOU_MAX, "bg_uniform_per_image": BG_UNIFORM,
                             "bg_hard_per_image": BG_HARD, "fg_iou_min": FG_IOU_MIN,
                             "fg_cells_per_object": FG_CELLS_PER_OBJECT, "similar_n": SIMILAR_N,
                             "similar_min_cells": SIMILAR_MIN_CELLS},
            "fit_images": fit_imgs, "check_images": chk_imgs,
            "fit_targets": [o["ann_id"] for o in fit_t], "check_targets": sorted(chk_tid),
            "n_fit_target_images": len(fit_t_imgs), "n_check_target_images": len({o["image_id"] for o in chk_t
                                                                                  if o["image_id"] in chk_imgs}),
            "sealed": "only ids[0:500] loaded; [500:5000] including the [4000:5000] edit-evaluation slice untouched",
            "taus": TAUS, "crowd_ioa": CROWD_IOA, "boot_reps": BOOT_REPS, "seed": SEED}
    payload = {"meta": meta, "checks_passed": ok, "checks": checks, "similar_classes": similar,
               "similar_class_table": similar_table, "moment_strata_fit": used,
               "check_strata_sizes": {n: len(X) for n, X in S_chk.items()},
               "edit_vectors": {e: {"dw": dw.tolist(), "db": db} for e, (dw, db) in edits.items()},
               "lambda_sensitivity_fit_only": sens,
               "fit_target_increase": {e: v.tolist() for e, v in fit_inc.items()},
               "results": results, "budget_recall": budget, "small_person_recall_final_output": recall_any,
               "n_small_person_check": n_small, "per_image": per_image}
    out_json.write_text(json.dumps(payload, indent=1, default=str) + "\n")
    write_md(out_md, payload, names)
    print(json.dumps(checks, indent=1, default=str))
    for e in EDITS:
        r = results[e]
        print(f"{e:<13} norm {r['update_norm']:.3f} check-target inc {rf.fmt(r['check_target_increase']['mean'])} "
              f"recovered {r['recovered']} lost {r['lost']} FP@0.1 {r['person_fp']['0.1']['person_fp']}")
    print(f"wrote {out_json} and {out_md}; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def write_md(path, P, names):
    m, R = P["meta"], P["results"]
    L = [f"# Single-row person edit at L0 / tall 1:3 on tuning fit/check ({m['tag']})", ""]
    L.append(f"Fit: {len(m['fit_images'])} images, {len(m['fit_targets'])} target keys in "
             f"{m['n_fit_target_images']} images. Check: {len(m['check_images'])} images, {len(m['check_targets'])} "
             f"targets in {m['n_check_target_images']} images, {P['n_small_person_check']} small non-crowd persons. "
             f"Edits scaled to a mean fit-target increase of +{m['delta']}. lambda_rel {m['lambda_rel']}. {m['sealed']}.")
    L += ["", f"## Checks: {'PASSED' if P['checks_passed'] else 'FAILED'}", ""]
    for k, v in P["checks"].items():
        L.append(f"- {k}: {v}")
    L += ["", "## Preservation moment (fit)", "",
          f"Strata: {P['moment_strata_fit']}",
          f"Similar classes (fit-chosen by mean person probability at usable type-5 cells): "
          f"{[names[c] for c in P['similar_classes']]}", "",
          "## Edits on check", "",
          "| edit | update norm | bias | check-target increase mean [min, max] | recovered | lost | person FP ≥0.1 "
          "(L0 t5) | person FP ≥0.3 | person FP all |",
          "|---|---:|---:|---|---|---|---:|---:|---:|"]
    for e in EDITS:
        r = R[e]
        ci = r["check_target_increase"]
        fp = r["person_fp"]
        L.append(f"| {e} | {r['update_norm']:.3f} | {r['bias_shift']:.2f} | {rf.fmt(ci['mean'])} "
                 f"[{rf.fmt(ci['min'])}, {rf.fmt(ci['max'])}] | {r['recovered'] or '–'} | {r['lost'] or '–'} | "
                 f"{fp['0.1']['person_fp']} ({fp['0.1']['person_fp_from_l0_type5']}) | {fp['0.3']['person_fp']} | "
                 f"{fp['0.0']['person_fp']} |")
    L += ["", "## Small-person recall at a matched person-FP budget (check)", "",
          "Budget = no-change person-FP count at score ≥ τ. Each edit uses its lowest threshold within the budget. "
          "Differences vs no change with a 95% paired image bootstrap.", "",
          "| τ | budget | none | bias | identity | preservation |", "|---:|---:|---:|---|---|---|"]
    for t, row in P["budget_recall"].items():
        cells = []
        for e in EDITS[1:]:
            x = row[e]
            ci = x["diff_ci95"]
            cells.append(f"{x['small_person_recall']:.4f} ({x['diff_vs_none']:+.4f}"
                         + (f", [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "") + f"; thr {rf.fmt(x['threshold'])})")
        L.append(f"| {t} | {row['budget_person_fp']} | {row['none']['small_person_recall']:.4f} | " + " | ".join(cells)
                 + " |")
    L.append("")
    L.append(f"Small-person recall over the full final output (300 cap): "
             f"{ {e: round(v, 4) for e, v in P['small_person_recall_final_output'].items()} }")
    L += ["", "## Logit drift by preservation stratum", "",
          "| edit | stratum | fit mean | fit mean abs | check n | check mean | check mean abs | check p95 abs | check max |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for e in EDITS[1:]:
        for n, d in R[e]["check_drift"].items():
            f = R[e]["fit_drift"].get(n, {})
            L.append(f"| {e} | {n} | {rf.fmt(f.get('mean'))} | {rf.fmt(f.get('mean_abs'))} | {d['n']} | "
                     f"{rf.fmt(d['mean'])} | {rf.fmt(d['mean_abs'])} | {rf.fmt(d['p95_abs'])} | {rf.fmt(d['max'])} |")
    L += ["", "## Ridge sensitivity (fit strata only, no check scoring)", "",
          "Held-out = leave-one-target-image-out on fit: the key is refit without one image, and that image's "
          f"targets are scored. Identity edit held-out: {P['checks'].get('identity_loio_heldout_target_increase')}.", "",
          "| lambda_rel | update norm | fit target inc min/max | held-out inc mean / min / frac ≥1 | bg_uniform mean abs "
          "| bg_hard mean | similar mean | larger people mean |", "|---:|---:|---|---|---:|---:|---:|---:|"]
    for s in P["lambda_sensitivity_fit_only"]:
        d = s["fit_drift"]
        L.append(f"| {s['lambda_rel']:g} | {s['update_norm']:.3f} | {s['fit_target_increase']['min']:.2f} / "
                 f"{s['fit_target_increase']['max']:.2f} | "
                 + (lambda h: "–" if not h else f"{h['mean']:.2f} / {h['min']:.2f} / {h['fraction_ge_1']:.2f}")(
                     s["loio_heldout_target_increase"])
                 + f" | {rf.fmt(d.get('background_uniform', {}).get('mean_abs'))} | "
                 f"{rf.fmt(d.get('background_hard', {}).get('mean'))} | {rf.fmt(d.get('similar_fg', {}).get('mean'))} | "
                 f"{rf.fmt(d.get('larger_people', {}).get('mean'))} |")
    L += ["", "## Lost and recovered objects (check)", ""]
    for e in EDITS[1:]:
        L.append(f"- {e} recovered: " + ("; ".join(f"{x['image_id']}/{x['ann_id']} {names[x['category_id']]} "
                                                    f"{x['kind']} (anchor {x['src_anchor']})"
                                                    for x in R[e]["recovered_rows"][:20]) or "none"))
        L.append(f"- {e} lost: " + ("; ".join(f"{x['image_id']}/{x['ann_id']} {names[x['category_id']]} "
                                               f"{x['kind']} area {x['area']:.0f}" for x in R[e]["lost_rows"][:20])
                                     or "none"))
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
