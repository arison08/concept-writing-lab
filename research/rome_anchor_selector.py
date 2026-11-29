"""Tuning-only test of anchor selection: can pre-edit information choose where to apply the +1.5 person boost?

Context. The fresh oracle recovered 28/29 person / L0 / tall-1:3 usable-box misses when ground truth chose the anchor.
Shared row edits had to boost every tall-1:3 anchor, and they promoted many false positives. This script asks whether
information available before any edit can identify the anchors worth boosting.

Candidates. The 400 level-0 tall-1:3 (type-5) anchors of every tuning image (ids[0:500]); the edit site is row 456.
A selector ranks the candidates. For a global cutoff c, every candidate with selector score >= c gets +BOOST on its
raw person logit. All selected anchors in an image are boosted jointly. Boxes, all other logits, and the
postprocessor are unchanged. The normal softmax, top-k, NMS, the 300 cap, and one-to-one matching are then rerun.

Pre-edit features of a candidate (no ground truth; unedited model and its normal postprocess only):
  score       log person probability
  margin      person - background logit, person - best other foreground logit
  survival    the person candidate's fate in the baseline postprocess (below threshold, per-class top-k drop,
              NMS suppressed, cap drop, in final output); log-score gap to the image's cap-last score and to its
              300th person candidate
  overlap     max IoU with baseline final person detections and the log score of the best-overlapping one;
              max IoU with higher-scoring person candidates and their count at IoU > 0.5;
              max IoU with final non-person detections
  geometry    log decoded box area in original-image pixels, log height/width, IoU of the decoded box with its
              default anchor
Selectors:
  person_score   rank by person probability alone (no training)
  score_margin   logistic on score + margin
  overlap        logistic on score + margin + survival + overlap
  full           logistic on all features
  random         seeded random ranking (control)
  oracle         the census target anchors only (GT-chosen; reference point, one configuration)
Logistic models: standardized features, class-balanced loss, L2 = L2_PENALTY on weights, SciPy L-BFGS. They are
trained on N_FOLDS - 1 image-level folds and score the held-out fold. Training label "recoverable": the candidate's
decoded box has IoU >= 0.5 with a small non-crowd person that the baseline misses. Ground truth is used only for
training labels and evaluation.

Folds. The 500 tuning images are shuffled with SEED. Images holding recoverable anchors are dealt round-robin first,
then the rest, so positives spread across folds. Held-out scores of the person_score and random selectors need no
training. Cutoffs are pooled over held-out scores at the ranks in N_GRID (anchors boosted over all 500 images).

Outcomes per (selector, cutoff), summed over images:
  recovered     objects unmatched at baseline and matched after boosting, split into census targets, other small
                persons, larger persons, and other classes
  lost          objects matched at baseline and unmatched after boosting (any class and size)
  net person FP change in the final output (unmatched person detections, COCO crowd rule), overall and at score >= 0.1
Primary readout: small-person recoveries at fixed budgets of net new person false positives (FP_BUDGETS). Each
selector uses its most aggressive cutoff within the budget. A paired image bootstrap gives the difference from
person_score. Per-image contributions are additive, so the cutoff choice is recomputed in every replicate.
Average precision for the recoverable label on held-out folds is also reported.

Usage:
  .venv/bin/python research/rome_anchor_selector.py --smoke --tag smoke
  .venv/bin/python research/rome_anchor_selector.py --tag tune_v1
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
from scipy.optimize import minimize
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.ops import box_iou, boxes as box_ops

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_feasibility as rf  # noqa: E402
import rome_edit_tune as ret  # noqa: E402
import rome_edit_tradeoff as rtr  # noqa: E402

REPO, AUDIT, COCO_ROOT = rf.REPO, rf.AUDIT, rf.COCO_ROOT
CENSUS = AUDIT / "rome_feasibility_tune_v1.json"
ORACLE = AUDIT / "rome_oracle_boost_tune_v1.json"
PERSON, TYPE = 1, 5
T5 = torch.arange(400) * 6 + TYPE
BOOST = 1.5
N_FOLDS = 5
N_GRID = [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560]
FP_BUDGETS = [0, 10, 25, 50, 100, 200]
PRIMARY_BUDGET = 50
L2_PENALTY = 1.0
RECOVERABLE_IOU = 0.5
BOOT_REPS = 2000
SEED = 20261203
STAGES = ["below_threshold", "topk_dropped", "nms_suppressed", "cap_dropped", "in_final"]
GROUPS = {
    "score": ["log_p_person"],
    "margin": ["margin_bg", "margin_fg"],
    "survival": [f"stage_{s}" for s in STAGES] + ["gap_cap", "gap_topk"],
    "overlap": ["iou_final_person", "log_score_overlap_final_person", "iou_higher_person_cand",
                "n_higher_person_cand_iou50", "iou_final_other"],
    "geometry": ["log_area_orig", "log_aspect", "iou_default_anchor"],
}
SELECTORS = {
    "score_margin": GROUPS["score"] + GROUPS["margin"],
    "overlap": GROUPS["score"] + GROUPS["margin"] + GROUPS["survival"] + GROUPS["overlap"],
    "full": sum(GROUPS.values(), []),
}
FEATURES = sum(GROUPS.values(), [])
ALL_SELECTORS = ["person_score", "score_margin", "overlap", "full", "random"]


# ------------------------------------------------------------------------------------------------ model pass
def load():
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    return weights, model, weights.transforms(), coco


def forward(model, preprocess, coco, iid):
    info = coco.imgs[iid]
    img = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
    x = preprocess(img)
    images, _ = model.transform([x])
    feats = list(model.backbone(images.tensors).values())
    head = model.head(feats)
    anchors = model.anchor_generator(images, feats)[0]
    ih, iw = images.image_sizes[0]
    dec = box_ops.clip_boxes_to_image(model.box_coder.decode_single(head["bbox_regression"][0], anchors), (ih, iw))
    h0, w0 = x.shape[-2:]
    anns = coco.imgToAnns[iid]

    def xyxy(a):
        bx, by, bw, bh = a["bbox"]
        return [bx, by, bx + bw, by + bh]
    nc = [a for a in anns if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
    return {"image_id": iid, "x": x, "images": images, "orig": (h0, w0), "logits": head["cls_logits"][0],
            "anchors": anchors, "dec": dec, "scale": torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0]),
            "anns": nc, "gt": torch.tensor([xyxy(a) for a in nc], dtype=torch.float32).reshape(-1, 4),
            "gt_lab": torch.tensor([a["category_id"] for a in nc], dtype=torch.int64),
            "crowd_person": torch.tensor([xyxy(a) for a in anns if a["iscrowd"] and a["category_id"] == PERSON],
                                         dtype=torch.float32).reshape(-1, 4)}


def run(model, fw, logits):
    pp = rf.traced_postprocess(model, logits, fw["dec"])
    final = model.transform.postprocess(
        [{"boxes": pp["boxes"][pp["keep"]].clone(), "scores": pp["scores"][pp["keep"]],
          "labels": pp["labels"][pp["keep"]]}], fw["images"].image_sizes, [fw["orig"]])[0]
    g2d, d2g = rf.greedy_match(final["boxes"], final["scores"], final["labels"], fw["gt"], fw["gt_lab"])
    matched = {fw["anns"][g]["id"] for g in d2g}
    fp_all = fp10 = 0
    for d in range(len(final["boxes"])):
        if int(final["labels"][d]) == PERSON and d not in g2d and not ret.crowd_ignored(final["boxes"][d],
                                                                                         fw["crowd_person"]):
            fp_all += 1
            fp10 += float(final["scores"][d]) >= 0.1
    return pp, final, matched, fp_all, fp10


def features(model, fw, pp, final):
    lg = fw["logits"][T5]
    p = torch.softmax(lg, -1)
    valid = [c for c in range(1, lg.shape[1]) if c != PERSON]
    other_fg = lg[:, valid].max(1).values
    keep_all, keep = pp["keep_all"], pp["keep"]
    cap = model.detections_per_img
    pos = {(int(a), int(l)): j for j, (a, l) in enumerate(zip(pp["anchor"].tolist(), pp["labels"].tolist()))}
    rank = {int(j): r for r, j in enumerate(keep_all.tolist())}
    cap_last = float(pp["scores"][keep[-1]]) if len(keep) else model.score_thresh
    pmask = pp["labels"] == PERSON
    p_scores = pp["scores"][pmask]
    p_boxes = pp["boxes"][pmask]
    topk_last = float(p_scores.min()) if len(p_scores) else model.score_thresh
    in_final = torch.zeros(len(pp["labels"]), dtype=torch.bool)
    in_final[keep] = True
    fpm = in_final & pmask
    f_boxes, f_scores = pp["boxes"][fpm], pp["scores"][fpm]
    fo_boxes = pp["boxes"][in_final & ~pmask]
    db = fw["dec"][T5]
    F = np.zeros((400, len(FEATURES)))
    col = {n: i for i, n in enumerate(FEATURES)}
    pp_person = p[:, PERSON]
    F[:, col["log_p_person"]] = torch.log(pp_person.clamp(min=1e-12)).numpy()
    F[:, col["margin_bg"]] = (lg[:, PERSON] - lg[:, 0]).numpy()
    F[:, col["margin_fg"]] = (lg[:, PERSON] - other_fg).numpy()
    stage = []
    for c in range(400):
        a = int(T5[c])
        if float(pp_person[c]) <= model.score_thresh:
            s = "below_threshold"
        elif (a, PERSON) not in pos:
            s = "topk_dropped"
        elif pos[(a, PERSON)] not in rank:
            s = "nms_suppressed"
        elif rank[pos[(a, PERSON)]] >= cap:
            s = "cap_dropped"
        else:
            s = "in_final"
        stage.append(s)
        F[c, col[f"stage_{s}"]] = 1.0
    F[:, col["gap_cap"]] = F[:, col["log_p_person"]] - np.log(cap_last)
    F[:, col["gap_topk"]] = F[:, col["log_p_person"]] - np.log(topk_last)
    if len(f_boxes):
        iou_f = box_iou(db, f_boxes)
        best = iou_f.max(1)
        F[:, col["iou_final_person"]] = best.values.numpy()
        F[:, col["log_score_overlap_final_person"]] = torch.log(f_scores[best.indices]).numpy() * (
            best.values > 0).numpy()
    if len(p_boxes):
        iou_c = box_iou(db, p_boxes)
        higher = p_scores[None, :] > pp_person[:, None]
        iou_h = torch.where(higher, iou_c, torch.zeros_like(iou_c))
        F[:, col["iou_higher_person_cand"]] = iou_h.max(1).values.numpy()
        F[:, col["n_higher_person_cand_iou50"]] = (iou_h > 0.5).sum(1).numpy()
    if len(fo_boxes):
        F[:, col["iou_final_other"]] = box_iou(db, fo_boxes).max(1).values.numpy()
    sx, sy = 1 / float(fw["scale"][0]), 1 / float(fw["scale"][1])
    w = ((db[:, 2] - db[:, 0]) * sx).clamp(min=1e-3)
    h = ((db[:, 3] - db[:, 1]) * sy).clamp(min=1e-3)
    F[:, col["log_area_orig"]] = torch.log(w * h).numpy()
    F[:, col["log_aspect"]] = torch.log(h / w).numpy()
    F[:, col["iou_default_anchor"]] = box_iou(db, fw["anchors"][T5]).diag().numpy()
    return F, stage


# ------------------------------------------------------------------------------------------------ learning
def fit_logistic(X, y):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    n_pos, n_neg = y.sum(), len(y) - y.sum()
    w = np.where(y == 1, 0.5 / max(n_pos, 1), 0.5 / max(n_neg, 1))

    def loss(theta):
        b, beta = theta[0], theta[1:]
        z = Z @ beta + b
        lp = -np.logaddexp(0, -z)
        ln = -np.logaddexp(0, z)
        # balanced weights sum to 1; the penalty is scaled by the positive count
        L = -(w * (y * lp + (1 - y) * ln)).sum() + 0.5 * L2_PENALTY * (beta @ beta) / max(n_pos, 1)
        s = 1 / (1 + np.exp(-z))
        g = w * (s - y)
        grad = np.concatenate([[g.sum()], Z.T @ g + L2_PENALTY * beta / max(n_pos, 1)])
        return L, grad

    res = minimize(loss, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return {"mu": mu, "sd": sd, "theta": res.x, "converged": bool(res.success), "n_pos": int(n_pos)}


def predict(m, X):
    return ((X - m["mu"]) / m["sd"]) @ m["theta"][1:] + m["theta"][0]


def average_precision(score, y):
    if y.sum() == 0:
        return None
    order = np.argsort(-score, kind="stable")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    return float((prec * ys).sum() / ys.sum())


def make_folds(img_ids, pos_imgs, k, seed):
    rng = np.random.default_rng(seed)
    a = [i for i in img_ids if i in pos_imgs]
    b = [i for i in img_ids if i not in pos_imgs]
    rng.shuffle(a)
    rng.shuffle(b)
    fold = {}
    for j, i in enumerate(a + b):
        fold[i] = j % k
    return fold


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true", help="8 census-target images + 12 others, 2 folds, 100 reps")
    args = ap.parse_args()
    stem = AUDIT / f"rome_anchor_selector_{args.tag}"
    outs = [Path(f"{stem}.json"), Path(f"{stem}_summary.md"), Path(f"{stem}.svg")]
    if any(p.exists() for p in outs):
        raise SystemExit(f"Output tag '{args.tag}' already exists. Choose a fresh --tag.")
    n_folds, reps = (2, 100) if args.smoke else (N_FOLDS, BOOT_REPS)
    n_grid = [n for n in N_GRID if n <= (160 if args.smoke else 10 ** 9)]
    torch.manual_seed(0)
    weights, model, preprocess, coco = load()
    tune, tchk = rf.tuning_ids(coco)
    split = json.loads(rf.SPLIT_FILE.read_text())
    assert split["tuning_sha256"] == tchk["sha256"]
    census = json.loads(CENSUS.read_text())
    targets = [o for o in census["objects"] if o["category_id"] == PERSON and o["anchor"]["level"] == 0
               and o["anchor"]["type"] == TYPE and o["usable"] and not o["final_hit"]]
    target_anchor = defaultdict(dict)                 # image -> cell -> ann_id
    for o in targets:
        target_anchor[o["image_id"]][o["anchor"]["index"] // 6] = o["ann_id"]
    target_ids = {o["ann_id"] for o in targets}
    if args.smoke:
        t_imgs = sorted(target_anchor)[:8]
        imgs = t_imgs + [i for i in tune if i not in target_anchor][:12]
    else:
        imgs = list(tune)
    assert set(imgs) <= set(tune)
    census_hit = {o["ann_id"]: o["final_hit"] for o in census["objects"]}
    t0 = time.time()
    checks = defaultdict(list)

    # ---------------- pass 1: baseline, features, labels
    per = {}
    with torch.inference_mode():
        for n, iid in enumerate(imgs, 1):
            fw = forward(model, preprocess, coco, iid)
            pp, final, matched, fp_all, fp10 = run(model, fw, fw["logits"])
            ref = model([fw["x"]])[0]
            checks["baseline_equals_model"].append(
                len(ref["boxes"]) == len(final["boxes"]) and torch.equal(ref["labels"], final["labels"])
                and (not len(ref["boxes"]) or float((ref["boxes"] - final["boxes"]).abs().max()) <= rf.TOL_BOX_PX))
            for a in fw["anns"]:
                if a["id"] in census_hit:
                    checks["census_hit_mismatch"].append(int(census_hit[a["id"]] != (a["id"] in matched)))
            F, stage = features(model, fw, pp, final)
            missed_small = [g for g, a in enumerate(fw["anns"]) if a["category_id"] == PERSON
                            and a["area"] <= rf.SMALL_AREA_MAX and a["id"] not in matched]
            y = np.zeros(400, dtype=np.int64)
            rec_obj = {}
            if missed_small:
                iou = box_iou(fw["dec"][T5], fw["gt"][missed_small] * fw["scale"])
                best = iou.max(1)
                y = (best.values >= RECOVERABLE_IOU).numpy().astype(np.int64)
                rec_obj = {c: fw["anns"][missed_small[int(best.indices[c])]]["id"] for c in np.where(y)[0]}
            tgt = target_anchor.get(iid, {})
            for c, aid in tgt.items():
                checks["target_anchor_recoverable"].append(bool(y[c]))
            per[iid] = {"F": F, "y": y, "stage": stage, "matched": matched, "fp_all": fp_all, "fp10": fp10,
                        "targets": tgt, "recoverable_obj": rec_obj,
                        "anns": {a["id"]: (a["category_id"], a["area"]) for a in fw["anns"]}}
            if n % 50 == 0 or n == len(imgs):
                print(f"[pass1 {n}/{len(imgs)}] {time.time() - t0:.0f}s", flush=True)

    pos_imgs = {i for i, r in per.items() if r["y"].any()}
    fold = make_folds(imgs, pos_imgs, n_folds, SEED)
    # ---------------- held-out scores
    scores = {s: {} for s in ALL_SELECTORS}
    rng = np.random.default_rng(SEED + 1)
    col = {n: i for i, n in enumerate(FEATURES)}
    models = {}
    for i in imgs:
        scores["person_score"][i] = per[i]["F"][:, col["log_p_person"]].copy()
        scores["random"][i] = rng.random(400)
    for s, feats in SELECTORS.items():
        idx = [col[f] for f in feats]
        models[s] = []
        for f in range(n_folds):
            tr = [i for i in imgs if fold[i] != f]
            te = [i for i in imgs if fold[i] == f]
            assert not set(tr) & set(te)
            X = np.concatenate([per[i]["F"][:, idx] for i in tr])
            y = np.concatenate([per[i]["y"] for i in tr])
            m = fit_logistic(X, y)
            models[s].append({"fold": f, "converged": m["converged"], "n_pos": m["n_pos"],
                              "weights_standardized": dict(zip(feats, m["theta"][1:].round(4).tolist()))})
            for i in te:
                scores[s][i] = predict(m, per[i]["F"][:, idx])
    Y = np.concatenate([per[i]["y"] for i in imgs])
    T = np.concatenate([np.isin(np.arange(400), list(per[i]["targets"])) for i in imgs]).astype(np.int64)
    ap_tab = {s: {"recoverable_AP": average_precision(np.concatenate([scores[s][i] for i in imgs]), Y),
                  "target_AP": average_precision(np.concatenate([scores[s][i] for i in imgs]), T)}
              for s in ALL_SELECTORS}
    cutoffs = {}
    for s in ALL_SELECTORS:
        pooled = np.sort(np.concatenate([scores[s][i] for i in imgs]))[::-1]
        cutoffs[s] = [float(pooled[min(n, len(pooled)) - 1]) for n in n_grid]

    # ---------------- pass 2: boosted postprocessing
    configs = [(s, j) for s in ALL_SELECTORS for j in range(len(n_grid))] + [("oracle", 0)]
    contrib = {c: {} for c in configs}          # config -> image -> dict
    with torch.inference_mode():
        for n, iid in enumerate(imgs, 1):
            fw = forward(model, preprocess, coco, iid)
            r = per[iid]
            pp0, _, m0, fp0, fp100 = run(model, fw, fw["logits"])
            checks["pass2_baseline_reproduces"].append(m0 == r["matched"] and fp0 == r["fp_all"])
            cache = {}
            for c in configs:
                s, j = c
                sel = sorted(r["targets"]) if s == "oracle" else np.where(scores[s][iid] >= cutoffs[s][j])[0].tolist()
                key = tuple(sel)
                if key not in cache:
                    if not sel:
                        cache[key] = (r["matched"], r["fp_all"], r["fp10"])
                    else:
                        lg = fw["logits"].clone()
                        lg[T5[sel], PERSON] += BOOST
                        checks["boost_entries_changed_ok"].append(int((lg != fw["logits"]).sum()) == len(sel))
                        _, _, m, fpa, fpt = run(model, fw, lg)
                        cache[key] = (m, fpa, fpt)
                m, fpa, fpt = cache[key]
                rec = m - r["matched"]
                lost = r["matched"] - m

                def kind(aid):
                    cat, area = r["anns"][aid]
                    if aid in target_ids:
                        return "target"
                    if cat == PERSON:
                        return "small_person_other" if area <= rf.SMALL_AREA_MAX else "larger_person"
                    return "other_class"
                kc = Counter(kind(a) for a in rec)
                contrib[c][iid] = {"n_boosted": len(sel), "n_boosted_recoverable": int(r["y"][sel].sum()) if sel else 0,
                                   "rec_target": kc["target"], "rec_small_other": kc["small_person_other"],
                                   "rec_larger": kc["larger_person"], "rec_other_class": kc["other_class"],
                                   "lost": len(lost), "lost_person": sum(r["anns"][a][0] == PERSON for a in lost),
                                   "net_fp": fpa - r["fp_all"], "net_fp10": fpt - r["fp10"]}
            if n % 50 == 0 or n == len(imgs):
                print(f"[pass2 {n}/{len(imgs)}] {time.time() - t0:.0f}s", flush=True)

    # oracle reproduction: single-target images vs the saved per-object oracle at +1.5
    orc = {o["ann_id"]: next(b for b in o["boosts"] if b["delta"] == BOOST)["recovered"]
           for o in json.loads(ORACLE.read_text())["objects"]}
    for iid in imgs:
        tg = per[iid]["targets"]
        if len(tg) == 1:
            aid = next(iter(tg.values()))
            checks["oracle_single_target_matches_saved"].append(
                bool(contrib[("oracle", 0)][iid]["rec_target"]) == orc[aid])

    # ---------------- aggregate
    keys = ["n_boosted", "n_boosted_recoverable", "rec_target", "rec_small_other", "rec_larger", "rec_other_class",
            "lost", "lost_person", "net_fp", "net_fp10"]
    A = {c: np.array([[contrib[c][i][k] for k in keys] for i in imgs], dtype=np.float64) for c in configs}
    K = {k: j for j, k in enumerate(keys)}
    curves = {}
    for s in ALL_SELECTORS:
        curves[s] = []
        for j, nb in enumerate(n_grid):
            tot = A[(s, j)].sum(0)
            curves[s].append({"n_target": nb, "cutoff": cutoffs[s][j], **{k: float(tot[K[k]]) for k in keys},
                              "rec_small_person": float(tot[K["rec_target"]] + tot[K["rec_small_other"]])})
    oracle_tot = A[("oracle", 0)].sum(0)
    oracle_row = {k: float(oracle_tot[K[k]]) for k in keys}
    oracle_row["rec_small_person"] = oracle_row["rec_target"] + oracle_row["rec_small_other"]

    def at_budget(tot_by_cut, B):
        """Most aggressive cutoff with net person FP <= B. tot_by_cut: (n_cut, n_keys)."""
        ok = np.where(tot_by_cut[:, K["net_fp"]] <= B)[0]
        if not len(ok):
            return 0.0, 0.0, None
        j = int(ok.max())
        return (float(tot_by_cut[j, K["rec_target"]] + tot_by_cut[j, K["rec_small_other"]]),
                float(tot_by_cut[j, K["rec_target"]]), j)

    stack = {s: np.stack([A[(s, j)] for j in range(len(n_grid))], 0) for s in ALL_SELECTORS}   # (cut, img, key)
    budget = {}
    brng = np.random.default_rng(SEED + 2)
    boots = {B: {s: [] for s in ALL_SELECTORS if s != "person_score"} for B in FP_BUDGETS}
    bt = {B: {s: [] for s in ALL_SELECTORS if s != "person_score"} for B in FP_BUDGETS}
    for _ in range(reps):
        idx = brng.integers(0, len(imgs), len(imgs))
        sums = {s: stack[s][:, idx, :].sum(1) for s in ALL_SELECTORS}
        for B in FP_BUDGETS:
            base = at_budget(sums["person_score"], B)
            for s in boots[B]:
                v = at_budget(sums[s], B)
                boots[B][s].append(v[0] - base[0])
                bt[B][s].append(v[1] - base[1])
    for B in FP_BUDGETS:
        row = {}
        for s in ALL_SELECTORS:
            sm, tg, j = at_budget(stack[s].sum(1), B)
            row[s] = {"small_person_recovered": sm, "targets_recovered": tg,
                      "n_boosted": n_grid[j] if j is not None else 0,
                      "budget_not_binding": j == len(n_grid) - 1}
            if s != "person_score":
                base = at_budget(stack["person_score"].sum(1), B)
                row[s]["diff_small_vs_person_score"] = sm - base[0]
                row[s]["diff_small_ci95"] = [float(np.percentile(boots[B][s], 2.5)),
                                             float(np.percentile(boots[B][s], 97.5))]
                row[s]["diff_targets_vs_person_score"] = tg - base[1]
                row[s]["diff_targets_ci95"] = [float(np.percentile(bt[B][s], 2.5)), float(np.percentile(bt[B][s], 97.5))]
        budget[str(B)] = row

    agg_checks = {
        "tuning_sha256": tchk["sha256"],
        "baseline_equals_model_all": all(checks["baseline_equals_model"]),
        "census_hit_mismatches": int(sum(checks["census_hit_mismatch"])),
        "target_anchors_recoverable_all": all(checks["target_anchor_recoverable"]),
        "pass2_baseline_reproduces_all": all(checks["pass2_baseline_reproduces"]),
        "boost_entries_changed_ok_all": all(checks["boost_entries_changed_ok"]),
        "oracle_single_target_matches_saved": f"{sum(checks['oracle_single_target_matches_saved'])}/"
                                              f"{len(checks['oracle_single_target_matches_saved'])}",
        "logistic_converged_all": all(m["converged"] for v in models.values() for m in v),
        "folds_disjoint_and_cover": sorted(Counter(fold.values()).items()),
    }
    ok = (agg_checks["baseline_equals_model_all"] and agg_checks["census_hit_mismatches"] == 0
          and agg_checks["target_anchors_recoverable_all"] and agg_checks["pass2_baseline_reproduces_all"]
          and agg_checks["boost_entries_changed_ok_all"] and agg_checks["logistic_converged_all"]
          and all(checks["oracle_single_target_matches_saved"]))
    counts = {"images": len(imgs), "candidates": 400 * len(imgs), "recoverable_anchors": int(Y.sum()),
              "recoverable_objects": len({(i, a) for i in imgs for a in per[i]["recoverable_obj"].values()}),
              "images_with_recoverable": len(pos_imgs), "census_targets": int(T.sum()),
              "missed_small_persons": sum(1 for i in imgs for aid, (c, ar) in per[i]["anns"].items()
                                          if c == PERSON and ar <= rf.SMALL_AREA_MAX and aid not in per[i]["matched"]),
              "baseline_person_fp_all": sum(per[i]["fp_all"] for i in imgs),
              "baseline_person_fp_ge_0.1": sum(per[i]["fp10"] for i in imgs),
              "recoverable_by_stage": dict(Counter(per[i]["stage"][c] for i in imgs for c in np.where(per[i]["y"])[0])),
              "all_candidates_by_stage": dict(Counter(s for i in imgs for s in per[i]["stage"]))}
    meta = {"tag": args.tag, "smoke": args.smoke, "script": "research/rome_anchor_selector.py", "weights": str(weights),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "boost": BOOST, "n_folds": n_folds,
            "n_grid": n_grid, "fp_budgets": FP_BUDGETS, "primary_budget": PRIMARY_BUDGET, "l2": L2_PENALTY,
            "recoverable_iou": RECOVERABLE_IOU, "features": FEATURES, "selectors": SELECTORS, "boot_reps": reps,
            "seed": SEED, "images": imgs, "fold_of_image": {str(i): f for i, f in fold.items()},
            "sealed": "only ids[0:500] loaded; [500:5000] including [4000:5000] untouched"}
    payload = {"meta": meta, "checks_passed": ok, "checks": agg_checks, "counts": counts, "average_precision": ap_tab,
               "logistic_models": models, "curves": curves, "oracle": oracle_row, "budget": budget,
               "per_image": {str(c): contrib[c] for c in configs}}
    Path(f"{stem}.json").write_text(json.dumps(payload, indent=1, default=str) + "\n")
    plot(stem, curves, oracle_row)
    write_md(Path(f"{stem}_summary.md"), payload, stem)
    print(json.dumps(agg_checks, indent=1, default=str))
    print(json.dumps(counts, indent=1))
    for B in FP_BUDGETS:
        print(f"budget {B:>4}: " + "  ".join(f"{s} {budget[str(B)][s]['small_person_recovered']:.0f}"
                                            for s in ALL_SELECTORS))
    print(f"wrote {stem}.json, _summary.md, .svg; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def plot(stem, curves, oracle):
    pan = []
    for ykey, ylab in (("rec_small_person", "small persons recovered"), ("rec_target", "census targets recovered")):
        ser = [{"name": s, "points": [(r["net_fp"], r[ykey]) for r in rows]} for s, rows in curves.items()]
        ser.append({"name": "oracle (GT anchors)", "points": [(oracle["net_fp"], oracle[ykey])]})
        pan.append({"title": f"{ylab} vs net new person FPs", "xlabel": "net new person false positives (final output)",
                    "ylabel": ylab, "series": ser})
    ser = [{"name": s, "points": [(r["n_boosted"], r["net_fp"]) for r in rows]} for s, rows in curves.items()]
    pan.append({"title": "Net new person FPs vs anchors boosted", "xlabel": "anchors boosted (all images)",
                "ylabel": "net new person false positives", "series": ser})
    rtr.svg_figure(Path(f"{stem}.svg"), pan, f"Anchor selection on tuning images, +{BOOST} at selected L0 tall-1:3 "
                   "anchors, image-level folds")


def write_md(path, P, stem):
    m, L = P["meta"], []
    L.append(f"# Anchor selection for the +{m['boost']} person boost ({m['tag']})")
    L.append("")
    L.append(f"{P['counts']['images']} tuning images, {m['n_folds']} image-level folds, candidates = L0 tall-1:3 "
             f"anchors. Training label: decoded IoU ≥ {m['recoverable_iou']} with a missed small person. "
             f"{m['sealed']}. Figure: `{Path(str(stem) + '.svg').name}`.")
    L += ["", f"## Checks: {'PASSED' if P['checks_passed'] else 'FAILED'}", ""]
    L += [f"- {k}: {v}" for k, v in P["checks"].items()]
    L += ["", "## Counts", ""] + [f"- {k}: {v}" for k, v in P["counts"].items()]
    L += ["", "## Held-out ranking quality (pooled over folds)", "", "| selector | AP recoverable | AP census targets |",
          "|---|---:|---:|"]
    for s, v in P["average_precision"].items():
        L.append(f"| {s} | {rf.fmt(v['recoverable_AP'])} | {rf.fmt(v['target_AP'])} |")
    L += ["", f"## Small-person recoveries at fixed net new person-FP budgets (primary budget {m['primary_budget']})",
          "", "Each selector uses its most aggressive cutoff within the budget. Differences are from person_score, with a "
          "95% paired image bootstrap that recomputes the cutoff choice. * = the largest grid N was still within "
          "budget, so the budget did not bind.", "",
          "| budget | " + " | ".join(P["budget"]["0"].keys()) + " |", "|---:|" + "---|" * len(P["budget"]["0"])]
    for B, row in P["budget"].items():
        cells = []
        for s, v in row.items():
            t = (f"{v['small_person_recovered']:.0f} ({v['targets_recovered']:.0f} tgt; N={v['n_boosted']}"
                 + ("*" if v["budget_not_binding"] else "") + ")")
            if "diff_small_ci95" in v:
                ci = v["diff_small_ci95"]
                t += f" {v['diff_small_vs_person_score']:+.0f} [{ci[0]:+.0f}, {ci[1]:+.0f}]"
            cells.append(t)
        L.append(f"| {B} | " + " | ".join(cells) + " |")
    L += ["", f"Oracle (census target anchors only): {P['oracle']}", "", "## Curves", "",
          "| selector | N | boosted recoverable | targets rec | other small rec | larger rec | other-class rec | lost "
          "| net person FP | net FP ≥0.1 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s, rows in P["curves"].items():
        for r in rows:
            L.append(f"| {s} | {r['n_target']} | {r['n_boosted_recoverable']:.0f} | {r['rec_target']:.0f} | "
                     f"{r['rec_small_other']:.0f} | {r['rec_larger']:.0f} | {r['rec_other_class']:.0f} | "
                     f"{r['lost']:.0f} | {r['net_fp']:+.0f} | {r['net_fp10']:+.0f} |")
    L += ["", "## Logistic weights (standardized, fold 0)", ""]
    for s, v in P["logistic_models"].items():
        L.append(f"- {s} (positives {v[0]['n_pos']}): {v[0]['weights_standardized']}")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
