"""Can SSDLite choose a whole-box input-72 edit without ground truth at inference? Tuning evidence.

Protocol: research/input72_box_choice_protocol.md.

  detect [--smoke] --tag T        eligible person detections from unedited outputs only (no annotation is read)
  freeze --detect PATH --tag T    candidates, folds, neighbor rule, learned-chooser spec, seeds (no responses)
  score  --frozen PATH --tag T    responses and verification, then ground-truth matching, fold-wise choosers, report

End-to-end detection and held-out runs are pending. [4000:5000] and the proposed final cohort stay sealed.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_edit as pilot
import input72_pixel_width as pw
import rome_feasibility as rome
from box_head_sensitivity import COHORT, LocalHead
from se_gain_runner.analysis import summarize
from spatial_trace_runner import store

OUT = pilot.OUT.parent / "input72_box_choice"
PROTOCOL = store.REPO / "research/input72_box_choice_protocol.md"
PERSON = 1
SCORE_MIN = 0.30
MAX_AREA = 96 ** 2
NEIGHBOR_SCORE, NEIGHBOR_IOU = 0.05, 0.5
CAND_SEED, FOLD_SEED = 20261203, 20261204
MARGINS = (0.0, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, float("inf"))
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
MIN_TRAIN = 20
TOL = pilot.TOL_CHANGE
REPS = 5000
LABEL = ("Tuning evidence on the 500 already-used tuning images: choices use no ground truth at inference; ground "
         "truth labels training folds and scores held-out choices. End-to-end detection and held-out runs are pending.")
METHODS = ("no_edit", "random", "neighbor_fixed", "neighbor_tuned", "learned", "oracle")


# ------------------------------------------------------------------------------------------------ unedited pass
def detections(model, x_img):
    """Unedited pass with pilot's checks, plus logits, the traced postprocess and final detections."""
    u = pilot.unedited(model, x_img)
    _, head_out = pilot.forward(model, u["images"].tensors)
    if not torch.equal(head_out["bbox_regression"][0], u["reg"]):
        raise SystemExit("second unedited forward differs")
    with torch.no_grad():
        pp = rome.traced_postprocess(model, head_out["cls_logits"][0], u["decoded"])
        h0, w0 = x_img.shape[-2:]
        keep = pp["keep"]
        final = model.transform.postprocess([{"boxes": pp["boxes"][keep].clone(), "scores": pp["scores"][keep],
                                              "labels": pp["labels"][keep]}], u["images"].image_sizes, [(h0, w0)])[0]
    return u, pp, final


def eligible(u, pp, final):
    """Protocol eligibility from unedited outputs only."""
    lay, out = u["layout"], []
    person = pp["scores_all"][:, PERSON]
    for j, pos in enumerate(pp["keep"].tolist()):
        i = int(pp["anchor"][pos])
        label, score = int(pp["labels"][pos]), float(pp["scores"][pos])
        y, x = int(lay["y"][i]), int(lay["x"][i])
        b = final["boxes"][j]
        area = float((b[2] - b[0]) * (b[3] - b[1]))
        if not (label == PERSON and score >= SCORE_MIN and int(lay["level"][i]) == pilot.LEVEL
                and int(lay["type"][i]) == pilot.TYPE and 1 <= y <= pilot.GRID - 2 and 1 <= x <= pilot.GRID - 2
                and area <= MAX_AREA):
            continue
        box = u["decoded"][i]
        assert torch.equal(box, pp["boxes"][pos])
        mask = person >= NEIGHBOR_SCORE
        mask[i] = False
        idx = torch.nonzero(mask)[:, 0]
        if len(idx):
            ov = box_iou(box[None], u["decoded"][idx])[0]
            idx = idx[ov >= NEIGHBOR_IOU]
        out.append(dict(rank=j, anchor=i, cell=[y, x], score=score, box_320=box.tolist(), box_orig=b.tolist(),
                        area_orig=area, offsets=u["reg"][i].tolist(), anchor_box=u["anchors"][i].tolist(),
                        window=u["x"][:, y - 1:y + 2, x - 1:x + 2].tolist(),
                        neighbors=dict(anchors=idx.tolist(), boxes=u["decoded"][idx].tolist(),
                                       scores=person[idx].tolist())))
    return out


def detect(args):
    path = OUT / f"detect__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, tune_checks = pilot.load()
    head = LocalHead(circuit)
    images, dets, t0 = [], [], time.time()
    for n, iid in enumerate(tune, 1):
        u, pp, final = detections(model, pilot.image_tensor(preprocess, coco, iid))
        rows = eligible(u, pp, final)
        for r in rows:
            local = pilot.local_offsets(head, circuit, np.array(r["window"]))
            r.update(image_id=iid, local_offsets_max_abs=float(abs(local - np.array(r["offsets"])).max()))
        images.append(dict(image_id=iid, n_eligible=len(rows), n_final=int(len(final["boxes"])), checks=u["checks"]))
        dets.extend(rows)
        if args.smoke and sum(im["n_eligible"] > 0 for im in images) == 2:
            break
        if n % 50 == 0:
            print(f"[{n}/{len(tune)}] {len(dets)} eligible detections, {time.time() - t0:.0f}s", flush=True)
    if args.smoke:
        images = [im for im in images if im["n_eligible"]]
    worst = pilot.worst_checks(images, [])
    worst["local_offsets_vs_head_max_abs"] = max((r["local_offsets_max_abs"] for r in dets), default=0.0)
    bad = {k: v for k, v in worst.items() if (isinstance(v, bool) and not v) or
           (not isinstance(v, bool) and v > (1e-3 if "px" in k else 1e-4))}
    if bad:
        raise SystemExit(f"unedited detector checks failed: {bad}")
    summary = dict(images_scanned=len(images), eligible=len(dets),
                   images_with_eligible=len({r["image_id"] for r in dets}),
                   with_neighbors=sum(len(r["neighbors"]["anchors"]) > 0 for r in dets))
    OUT.mkdir(parents=True, exist_ok=True)
    store.write_json(path, dict(label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL),
                                script_sha256=store.sha256(__file__), tuning_checks=tune_checks,
                                ground_truth_read=False, image_ids=[im["image_id"] for im in images],
                                rules=dict(score_min=SCORE_MIN, max_area_orig=MAX_AREA, neighbor_score=NEIGHBOR_SCORE,
                                           neighbor_iou=NEIGHBOR_IOU),
                                checks=worst, summary=summary, images=images, detections=dets))
    print(json.dumps(dict(summary=summary, checks=worst), indent=1))


# ------------------------------------------------------------------------------------------------ freeze
def draw(dets, n_bank):
    out = []
    for d in dets:
        rng = np.random.default_rng([CAND_SEED, d["image_id"], d["anchor"]])
        picks = rng.choice(n_bank, size=pilot.N_PATTERNS, replace=False)
        out.append([[int(p), s] for p in picks for s in (1, -1)])
    return out


def folds_of(image_ids):
    ids = np.array(sorted(image_ids))
    out = {}
    for f, (_, test) in enumerate(pw.fold_indices(ids, 5, FOLD_SEED), 1):
        out.update({int(i): f for i in ids[test]})
    return out


def freeze(args):
    path = OUT / f"frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    dpath = Path(args.detect)
    d = json.loads(dpath.read_text())
    patterns, target_rms = pilot.bank()
    cands = draw(d["detections"], len(patterns))
    entries = [dict(image_id=r["image_id"], anchor=r["anchor"], rank=r["rank"],
                    candidates=[dict(id=f"{patterns[p]['donor_image']}:{patterns[p]['arm']}:{'+' if s > 0 else '-'}",
                                     bank_index=p, sign=s, amplitude=patterns[p]["amplitude"]) for p, s in c])
               for r, c in zip(d["detections"], cands, strict=True)]
    store.write_json(path, dict(
        label=LABEL, detect=store.rel(dpath), detect_sha256=store.sha256(dpath), smoke=d["smoke"],
        protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        pilot_sha256=store.sha256(pilot.__file__), cohort_ids_sha256=store.sha256(COHORT),
        candidate_seed=CAND_SEED, fold_seed=FOLD_SEED, inner_fold_seed=FOLD_SEED + 1, target_rms=target_rms,
        folds=folds_of(d["image_ids"]), margins=list(MARGINS), alphas=list(ALPHAS), min_train=MIN_TRAIN,
        candidate_order="pattern draw order, then sign +, then sign -; option 0 is no edit",
        tie_rule="argmax picks the earliest option; edit only if the top score exceeds the (fitted) threshold",
        methods=list(METHODS), bank=patterns, entries=entries,
        sealed="tuning images only; final cohort read as IDs; [4000:5000] never read"))
    print(f"Froze {len(entries)} detections x 12 candidates; {len(set(d['image_ids']))} images in 5 folds")


# ------------------------------------------------------------------------------------------------ responses
def options(entry, bank):
    cand = [c["sign"] * c["amplitude"] * np.array(bank[c["bank_index"]]["pattern"]) for c in entry["candidates"]]
    return np.concatenate([np.zeros((1, 3, 3)), np.stack(cand)])


def responses(head, model, window, base, anchor, E):
    """Exact local-head offsets (13, 4) and decoded clipped boxes (13, 4) for the options E."""
    X = torch.as_tensor(np.broadcast_to(np.asarray(window, dtype=np.float64), (len(E), 112, 3, 3)).copy())
    delta = head.exact(X, torch.as_tensor(E, dtype=torch.float64)[:, None], [72], pilot.ROWS).sum(-1).numpy()
    offsets = np.asarray(base, dtype=np.float64)[None] + delta
    return offsets, pilot.decode(model, offsets, anchor)


def reproduce_pilot(head, model):
    """Reproduce input72_box_edit score__v1 candidate responses with this script's response function."""
    fpath = pilot.OUT / "frozen__v1.json"
    rpath = pilot.OUT / "score__v1" / "records.json"
    if not (fpath.exists() and rpath.exists()):
        return None
    frozen = json.loads(fpath.read_text())
    targets = [r for r in json.loads((store.REPO / frozen["targets"]).read_text())["objects"] if r["status"] == "target"]
    records = json.loads(rpath.read_text())["records"]
    worst_off, worst_iou = 0.0, 0.0
    for t, rec, e in zip(targets, records, frozen["entries"], strict=True):
        offsets, boxes = responses(head, model, t["window"], rec["offsets"][0], torch.tensor(t["anchor_box"]),
                                   options(e, frozen["bank"]))
        iou = box_iou(boxes, torch.tensor(t["gt_320"])[None])[:, 0].double().numpy()
        worst_off = max(worst_off, float(abs(offsets - np.array(rec["offsets"])).max()))
        worst_iou = max(worst_iou, float(abs(iou - np.array(rec["iou"])).max()))
    return dict(targets=len(records), offsets_max_abs=worst_off, iou_max_abs=worst_iou)


def iou1(a, b):
    return box_iou(torch.as_tensor(a, dtype=torch.float64).reshape(-1, 4),
                   torch.as_tensor(b, dtype=torch.float64).reshape(-1, 4))[:, 0].numpy()


def view(det, boxes):
    """Inference view: everything a chooser may use. No ground truth."""
    nb = det["neighbors"]
    boxes = np.asarray(boxes, dtype=np.float64)
    if nb["anchors"]:
        w = np.array(nb["scores"])
        consensus = (np.array(nb["boxes"]) * w[:, None]).sum(0) / w.sum()
        agreement = iou1(boxes, consensus)
        agreement = agreement - agreement[0]
    else:
        consensus, agreement = None, np.zeros(len(boxes))
    return dict(score=det["score"], boxes=boxes, consensus=consensus, agreement=agreement,
                n_neighbors=len(nb["anchors"]))


def params(box):
    w, h = box[..., 2] - box[..., 0], box[..., 3] - box[..., 1]
    return (box[..., 0] + box[..., 2]) / 2, (box[..., 1] + box[..., 3]) / 2, w, h


def features(v):
    """(12, 13) learned-chooser features for options 1..12."""
    cx0, cy0, w0, h0 = params(v["boxes"][0])
    cx, cy, w, h = params(v["boxes"][1:])
    d = np.stack([(cx - cx0) / w0, (cy - cy0) / h0, np.log(w / w0), np.log(h / h0)], axis=1)
    if v["consensus"] is None:
        g = np.zeros(4)
    else:
        cxc, cyc, wc, hc = params(v["consensus"])
        g = np.array([(cxc - cx0) / w0, (cyc - cy0) / h0, np.log(wc / w0), np.log(hc / h0)])
    aspect = np.log(h0 / w0)
    return np.column_stack([d, d * g, v["agreement"][1:], d[:, 2] * aspect, d[:, 3] * aspect,
                            d[:, 2] * np.log(w0), d[:, 3] * np.log(h0)])


# ------------------------------------------------------------------------------------------------ choosers
def neighbor_choice(v, margin):
    k = int(np.argmax(v["agreement"][1:])) + 1
    gain = float(v["agreement"][k])
    return (k if v["n_neighbors"] and gain > margin else 0), gain


def image_weighted(values, image_ids):
    return float(np.mean([np.mean(values[image_ids == i]) for i in np.unique(image_ids)]))


def fit_margin(views, gains, image_ids):
    if len(views) < MIN_TRAIN:
        return float("inf")
    best, best_m = -np.inf, None
    for m in MARGINS:
        realized = np.array([g[neighbor_choice(v, m)[0]] for v, g in zip(views, gains)])
        score = image_weighted(realized, image_ids)
        if score >= best - 1e-15:                                 # ties go to the larger margin
            best, best_m = max(best, score), m
    return best_m


def ridge(F, y, w, alpha):
    w = w / w.mean()
    scale = np.sqrt(np.average(F ** 2, axis=0, weights=w))
    scale[scale < 1e-12] = 1.0
    Z = F / scale
    A = (Z * w[:, None]).T @ Z + alpha * np.eye(F.shape[1])
    return np.linalg.solve(A, (Z * w[:, None]).T @ y) / scale


def rows_for(views, gains, image_ids):
    F = np.concatenate([features(v) for v in views])
    y = np.concatenate([g[1:] for g in gains])
    img = np.repeat(image_ids, 12)
    _, inv, counts = np.unique(img, return_inverse=True, return_counts=True)
    return F, y, img, 1.0 / counts[inv]


def fit_learned(views, gains, image_ids):
    """Penalty by inner image folds (weighted MSE); threshold on inner out-of-fold predictions."""
    if len(views) < MIN_TRAIN or len(np.unique(image_ids)) < 4:
        return dict(coef=np.zeros(13), alpha=None, threshold=float("inf"), fallback=True)
    inner = list(pw.fold_indices(image_ids, 4, FOLD_SEED + 1))
    losses, oof = [], {}
    F, y, img, w = rows_for(views, gains, image_ids)
    for alpha in ALPHAS:
        pred_rows = {}
        for tr, te in inner:
            Ft, yt, _, wt = rows_for([v for v, m in zip(views, tr) if m], [g for g, m in zip(gains, tr) if m],
                                     image_ids[tr])
            coef = ridge(Ft, yt, wt, alpha)
            for n in np.flatnonzero(te):
                pred_rows[n] = features(views[n]) @ coef
        sq = np.concatenate([pred_rows[n] - gains[n][1:] for n in range(len(views))]) ** 2
        losses.append(float(np.average(sq, weights=w)))
        oof[alpha] = pred_rows
    alpha = ALPHAS[int(np.argmin(losses))]
    top = np.array([oof[alpha][n].max() for n in range(len(views))])
    pick = np.array([int(np.argmax(oof[alpha][n])) + 1 for n in range(len(views))])
    realized_if_edit = np.array([gains[n][pick[n]] for n in range(len(views))])
    best, threshold = -np.inf, None
    for t in sorted({0.0, *[float(x) for x in top if x > 0], float("inf")}):
        score = image_weighted(np.where(top > t, realized_if_edit, 0.0), image_ids)
        if score >= best - 1e-15:
            best, threshold = max(best, score), t
    return dict(coef=ridge(F, y, w, alpha), alpha=alpha, threshold=threshold, fallback=False, inner_losses=losses)


def learned_choice(v, fitted):
    pred = features(v) @ fitted["coef"]
    k = int(np.argmax(pred)) + 1
    return (k if pred[k - 1] > fitted["threshold"] else 0), float(pred[k - 1]), k


def fit_fold(train):
    """train: list of (view, gains, image_id) for matched detections in the training images."""
    views = [t[0] for t in train]
    gains = [t[1] for t in train]
    ids = np.array([t[2] for t in train], dtype=int)
    return dict(margin=fit_margin(views, gains, ids), learned=fit_learned(views, gains, ids))


def choose(v, fitted):
    """The full choice function. Receives only the inference view and fold parameters fitted on other images."""
    nf, ngain = neighbor_choice(v, 0.0)
    nt, _ = neighbor_choice(v, fitted["margin"])
    lc, lgain, ltop = learned_choice(v, fitted["learned"])
    return (dict(neighbor_fixed=nf, neighbor_tuned=nt, learned=lc),
            dict(neighbor=ngain, learned=lgain, learned_top=ltop))


def same_fit(a, b):
    return a["margin"] == b["margin"] and np.array_equal(a["learned"]["coef"], b["learned"]["coef"]) and \
        a["learned"]["threshold"] == b["learned"]["threshold"]


# ------------------------------------------------------------------------------------------------ score
def score(args):
    root = OUT / f"score__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    dpath = store.REPO / frozen["detect"]
    if store.sha256(dpath) != frozen["detect_sha256"] or store.sha256(PROTOCOL) != frozen["protocol_sha256"]:
        raise SystemExit("detections or protocol changed since freeze")
    det = json.loads(dpath.read_text())
    dets = det["detections"]
    patterns, _ = pilot.bank()
    if patterns != frozen["bank"] or draw(dets, len(patterns)) != [[[c["bank_index"], c["sign"]] for c in e["candidates"]]
                                                                 for e in frozen["entries"]]:
        raise SystemExit("bank or candidate draw no longer reproduces the frozen manifest")
    if folds_of(det["image_ids"]) != {int(k): v for k, v in frozen["folds"].items()}:
        raise SystemExit("folds no longer reproduce the frozen manifest")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, _ = pilot.load()
    head = LocalHead(circuit)
    assert set(det["image_ids"]) <= set(tune)
    checks = dict(reproduce_pilot=reproduce_pilot(head, model), eligible_set_reproduced=True,
                  zero_edit_identical=True, local_vs_patched_offsets_max_abs=0.0, local_vs_patched_box_max_abs_px=0.0,
                  no_edit_box_vs_detector_max_abs_px=0.0, preservation_outside_max_abs=0.0,
                  preservation_inside_vs_pattern_max_abs=0.0)
    by_image = {}
    for n, d in enumerate(dets):
        by_image.setdefault(d["image_id"], []).append(n)
    views, finals, t0 = [None] * len(dets), {}, time.time()
    # Stage 1: responses and verification. No annotation is read here.
    for count, (iid, members) in enumerate(by_image.items(), 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = detections(model, x_img)
        again = eligible(u, pp, final)
        expected = [dets[n] for n in members]
        same = [(a["anchor"], a["rank"], a["offsets"], a["box_320"]) for a in again] == \
               [(a["anchor"], a["rank"], a["offsets"], a["box_320"]) for a in expected]
        checks["eligible_set_reproduced"] &= same
        finals[iid] = dict(boxes=final["boxes"], scores=final["scores"], labels=final["labels"],
                           scale=[u["size"][1] / x_img.shape[-1], u["size"][0] / x_img.shape[-2]])
        for n in members:
            d, entry = dets[n], frozen["entries"][n]
            assert (entry["image_id"], entry["anchor"]) == (d["image_id"], d["anchor"])
            E = options(entry, frozen["bank"])
            anchor = u["anchors"][d["anchor"]]
            offsets, boxes = responses(head, model, d["window"], d["offsets"], anchor, E)
            y, x = d["cell"]
            patch = pilot.Patch(model.backbone.features[0], (y, x), torch.as_tensor(E, dtype=torch.float32))
            try:
                _, out = pilot.forward(model, u["images"].tensors.expand(len(E), -1, -1, -1).contiguous())
            finally:
                patch.remove()
            zero = pilot.Patch(model.backbone.features[0], (y, x), torch.zeros(1, 3, 3))
            try:
                _, zout = pilot.forward(model, u["images"].tensors)
            finally:
                zero.remove()
            _, base = pilot.forward(model, u["images"].tensors)
            checks["zero_edit_identical"] &= bool(torch.equal(zout["bbox_regression"], base["bbox_regression"])
                                                  and torch.equal(zout["cls_logits"], base["cls_logits"]))
            patched = out["bbox_regression"][:, d["anchor"]].double().numpy()
            pboxes = pilot.decode(model, patched, anchor)
            checks["local_vs_patched_offsets_max_abs"] = max(checks["local_vs_patched_offsets_max_abs"],
                                                             float(abs(offsets - patched).max()))
            checks["local_vs_patched_box_max_abs_px"] = max(checks["local_vs_patched_box_max_abs_px"],
                                                            float((boxes - pboxes).abs().max()))
            checks["no_edit_box_vs_detector_max_abs_px"] = max(checks["no_edit_box_vs_detector_max_abs_px"], float(
                (boxes[0] - torch.tensor(d["box_320"])).abs().max()))
            checks["preservation_outside_max_abs"] = max(checks["preservation_outside_max_abs"],
                                                         patch.audit["outside_max_abs"])
            checks["preservation_inside_vs_pattern_max_abs"] = max(checks["preservation_inside_vs_pattern_max_abs"],
                                                                   patch.audit["inside_vs_pattern_max_abs"])
            views[n] = view(d, boxes.double().numpy())
        if count % 25 == 0 or count == len(by_image):
            print(f"[{count}/{len(by_image)}] images, {sum(v is not None for v in views)} detections, "
                  f"{time.time() - t0:.0f}s", flush=True)
    tol = dict(local_vs_patched_offsets_max_abs=1e-4, local_vs_patched_box_max_abs_px=1e-3,
               no_edit_box_vs_detector_max_abs_px=1e-3, preservation_outside_max_abs=0.0,
               preservation_inside_vs_pattern_max_abs=1e-6)
    failed = [k for k, v in tol.items() if checks[k] > v]
    failed += [k for k in ("eligible_set_reproduced", "zero_edit_identical") if not checks[k]]
    rp = checks["reproduce_pilot"]
    if rp and (rp["offsets_max_abs"] > 1e-9 or rp["iou_max_abs"] > 1e-6):
        failed.append("reproduce_pilot")
    if failed:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in failed} }")

    # Stage 2: ground truth, read only now.
    gt = {}
    for iid, members in by_image.items():
        anns = [a for a in coco.imgToAnns[iid] if not a["iscrowd"] and a["bbox"][2] > 0 and a["bbox"][3] > 0]
        boxes = torch.tensor([[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                              for a in anns], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([a["category_id"] for a in anns], dtype=torch.int64)
        f = finals[iid]
        gt_of_det, _ = rome.greedy_match(f["boxes"], f["scores"], f["labels"], boxes, labels)
        sx, sy = f["scale"]
        for n in members:
            g = gt_of_det.get(dets[n]["rank"])
            if g is None or int(labels[g]) != PERSON:
                gt[n] = None
                continue
            box = (boxes[g] * torch.tensor([sx, sy, sx, sy])).double().numpy()
            iou = iou1(views[n]["boxes"], box)
            gt[n] = dict(ann_id=anns[g]["id"], gt_320=box.tolist(), iou=iou, gain=iou - iou[0])
    fold = {int(k): v for k, v in frozen["folds"].items()}
    ids = np.array([d["image_id"] for d in dets])
    choices, conf, fits, withheld = [None] * len(dets), [None] * len(dets), {}, dict(identical=True, refit_identical=True)
    rng = np.random.default_rng(FOLD_SEED + 2)
    for f in range(1, 6):
        test = [n for n in range(len(dets)) if fold[dets[n]["image_id"]] == f]
        train = [(views[n], gt[n]["gain"], dets[n]["image_id"]) for n in range(len(dets))
                 if fold[dets[n]["image_id"]] != f and gt[n] is not None]
        fitted = fit_fold(train)
        fits[f] = dict(margin=finite(fitted["margin"]), alpha=fitted["learned"]["alpha"],
                       threshold=finite(fitted["learned"]["threshold"]), fallback=fitted["learned"]["fallback"],
                       train_matched=len(train), coef=fitted["learned"]["coef"].tolist())
        # Withholding check 1: refit after permuting and deleting held-out labels gives identical parameters.
        shadow = copy.deepcopy(gt)
        held = [n for n in test if shadow[n] is not None]
        perm = rng.permutation(len(held))
        for a, b in zip(held, np.array(held)[perm]):
            shadow[a] = gt[int(b)]
        train2 = [(views[n], shadow[n]["gain"], dets[n]["image_id"]) for n in range(len(dets))
                  if fold[dets[n]["image_id"]] != f and shadow[n] is not None]
        withheld["refit_identical"] &= same_fit(fitted, fit_fold(train2))
        for n in test:
            c, s = choose(views[n], fitted)
            # Withholding check 2: the same call on a view carrying ground truth, or permuted ground truth.
            noisy = dict(views[n], ground_truth=gt[n], other=shadow[n])
            c2, s2 = choose(noisy, fitted)
            withheld["identical"] &= (c == c2 and s == s2)
            choices[n], conf[n] = c, s
    if not (withheld["identical"] and withheld["refit_identical"]):
        raise SystemExit(f"ground-truth withholding check failed: {withheld}")
    checks["withholding"] = withheld
    records = []
    for n, d in enumerate(dets):
        rec = dict(image_id=d["image_id"], anchor=d["anchor"], rank=d["rank"], score=d["score"], fold=fold[d["image_id"]],
                   candidate_ids=["no_edit"] + [c["id"] for c in frozen["entries"][n]["candidates"]],
                   amplitudes=[0.0] + [c["amplitude"] for c in frozen["entries"][n]["candidates"]],
                   boxes=views[n]["boxes"].tolist(), n_neighbors=views[n]["n_neighbors"],
                   consensus=None if views[n]["consensus"] is None else views[n]["consensus"].tolist(),
                   agreement=views[n]["agreement"].tolist(), choices=choices[n],
                   confidence=dict(neighbor=conf[n]["neighbor"], learned=conf[n]["learned"]),
                   learned_top=conf[n]["learned_top"],
                   matched=gt[n] is not None)
        if gt[n] is not None:
            rec.update(ann_id=gt[n]["ann_id"], gt_320=gt[n]["gt_320"], iou=gt[n]["iou"].tolist(),
                       oracle=int(np.argmax(gt[n]["iou"])))
        records.append(rec)
    scores, curves = summarize_all(records), curve(records)
    root.mkdir(parents=True)
    result = dict(label=LABEL, smoke=frozen["smoke"], frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL),
                  detect_summary=det["summary"], unedited_checks=det["checks"], verification=checks, tolerances=tol,
                  folds=fits, counts=counts(records), scores=scores, curve=curves)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, records=records))
    (root / "curve.svg").write_text(svg(curves))
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(counts=result["counts"], verification=checks,
                          primary={k: round(v["mean"], 5) for k, v in scores.items()
                                   if k.endswith("_delta_iou") and "_minus_" not in k}), indent=1, default=str))


# ------------------------------------------------------------------------------------------------ scoring
def counts(records):
    m = [r for r in records if r["matched"]]
    return dict(eligible=len(records), images_with_eligible=len({r["image_id"] for r in records}),
                matched=len(m), matched_images=len({r["image_id"] for r in m}),
                unmatched=len(records) - len(m),
                unmatched_images=len({r["image_id"] for r in records if not r["matched"]}),
                with_neighbors=sum(r["n_neighbors"] > 0 for r in records))


def picks(r):
    out = {"no_edit": 0, "oracle": r.get("oracle", 0), **r["choices"]}
    return out


def summarize_all(records):
    units = []
    for r in (x for x in records if x["matched"]):
        iou = np.array(r["iou"])
        u = dict(image_id=r["image_id"])
        for m, k in picks(r).items():
            d = float(iou[k] - iou[0])
            u.update({f"{m}_delta_iou": d, f"{m}_regret": float(iou.max() - iou[k]),
                      f"{m}_improved": float(d > TOL), f"{m}_worsened": float(d < -TOL), f"{m}_left_alone": float(k == 0)})
        d = iou[1:] - iou[0]
        u.update(random_delta_iou=float(d.mean()), random_regret=float(iou.max() - iou[1:].mean()),
                 random_improved=float(np.mean(d > TOL)), random_worsened=float(np.mean(d < -TOL)), random_left_alone=0.0)
        for a, b in (("learned", "neighbor_tuned"), ("learned", "random"), ("neighbor_tuned", "random"),
                     ("neighbor_fixed", "random"), ("learned", "neighbor_fixed")):
            u[f"{a}_minus_{b}_delta_iou"] = u[f"{a}_delta_iou"] - u[f"{b}_delta_iou"]
        units.append(u)
    out = {k: summarize(units, k, REPS, FOLD_SEED) for k in units[0] if k != "image_id"} if units else {}
    un = [r for r in records if not r["matched"]]
    for m in ("neighbor_fixed", "neighbor_tuned", "learned"):
        out[f"{m}_unmatched_edit_rate"] = summarize([dict(image_id=r["image_id"], v=float(r["choices"][m] > 0))
                                                     for r in un], "v", REPS, FOLD_SEED) if un else None
    return out


def top(r, name):
    """(confidence, top option) for a method's edit-rate sweep; option 0 or a non-finite confidence never edits."""
    if name == "oracle":
        return float(max(r["iou"]) - r["iou"][0]), r["oracle"]
    if name == "neighbor":
        if not r["n_neighbors"]:
            return -np.inf, 0
        k = int(np.argmax(r["agreement"][1:])) + 1
        return float(r["agreement"][k]), k
    return float(r["confidence"]["learned"]), r["learned_top"]


def curve(records, points=21):
    """Sweep each method's edit threshold over quantiles of its confidence on all eligible detections (matched
    detections only for the oracle)."""
    matched = [r for r in records if r["matched"]]
    unmatched = [r for r in records if not r["matched"]]
    out = {}
    for name in ("neighbor", "learned", "oracle"):
        pool = matched if name == "oracle" else records
        conf = np.array([top(r, name)[0] for r in pool], dtype=float)
        finite = conf[np.isfinite(conf)]
        grid = np.quantile(finite, np.linspace(0, 1, points)).tolist() if len(finite) else []
        rows = []
        for t in sorted({*grid, float("inf")}):
            def edits(r):
                c, k = top(r, name)
                return bool(np.isfinite(c) and c >= t and k)
            d = np.array([(r["iou"][top(r, name)[1]] - r["iou"][0]) if edits(r) else 0.0 for r in matched])
            rows.append(dict(threshold=t if np.isfinite(t) else "inf",
                             edit_rate_matched=float(np.mean([edits(r) for r in matched])) if matched else 0.0,
                             edit_rate_unmatched=(float(np.mean([edits(r) for r in unmatched]))
                                                  if unmatched and name != "oracle" else None),
                             mean_delta_iou=float(d.mean()) if len(d) else 0.0,
                             improved=float(np.mean(d > TOL)) if len(d) else 0.0,
                             worsened=float(np.mean(d < -TOL)) if len(d) else 0.0))
        out[name] = sorted(rows, key=lambda x: (x["edit_rate_matched"], x["mean_delta_iou"]))
    return out


def finite(x):
    return "inf" if isinstance(x, float) and not np.isfinite(x) else x


# ------------------------------------------------------------------------------------------------ report
def svg(curves, width=560, height=340, pad=56):
    colors = {"neighbor": "#2a6fdb", "learned": "#d9822b", "oracle": "#6b6b6b"}
    pts = [p for c in curves.values() for p in c]
    ymin = min(0.0, min(p["mean_delta_iou"] for p in pts))
    ymax = max(1e-4, max(p["mean_delta_iou"] for p in pts))
    X = lambda v: pad + v * (width - 2 * pad)
    Y = lambda v: height - pad - (v - ymin) / (ymax - ymin) * (height - 2 * pad)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" '
             'font-size="12">', f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<line x1="{pad}" y1="{Y(0)}" x2="{width - pad}" y2="{Y(0)}" stroke="#999"/>',
             f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#333"/>',
             f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#333"/>',
             f'<text x="{width / 2}" y="{height - 16}" text-anchor="middle">Edit rate on matched detections</text>',
             f'<text x="16" y="{height / 2}" text-anchor="middle" transform="rotate(-90 16 {height / 2})">'
             'Mean IoU change vs no edit</text>']
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<text x="{X(v)}" y="{height - pad + 16}" text-anchor="middle">{v:.0%}</text>')
    for v in np.linspace(ymin, ymax, 5):
        parts.append(f'<text x="{pad - 6}" y="{Y(v) + 4}" text-anchor="end">{v:+.4f}</text>')
    for i, (name, rows) in enumerate(curves.items()):
        line = " ".join(f"{X(p['edit_rate_matched']):.1f},{Y(p['mean_delta_iou']):.1f}" for p in rows)
        parts.append(f'<polyline points="{line}" fill="none" stroke="{colors[name]}" stroke-width="2"/>')
        parts.append(f'<text x="{width - pad - 90}" y="{pad + 16 * i}" fill="{colors[name]}">{name}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def fmt(s, pct=False, signed=False, digits=4):
    if s is None:
        return "—"
    if pct:
        f = "{:+.1f}%" if signed else "{:.1f}%"
        val = lambda v: f.format(100 * v)
    else:
        f = ("{:+." if signed else "{:.") + f"{digits}f}}"
        val = lambda v: f.format(v)
    ci = s.get("ci95")
    return val(s["mean"]) + (f" [{val(ci[0])}, {val(ci[1])}]" if ci else "")


def report(r):
    c, s, v = r["counts"], r["scores"], r["verification"]
    lines = ["# Choosing a whole-box input-72 edit without ground truth", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images with an eligible detection. It verifies the "
                  "pipeline; the numbers are not a result.", ""]
    rp = v["reproduce_pilot"]
    lines += [
        f"{c['eligible']} eligible person detections in {c['images_with_eligible']} of "
        f"{r['detect_summary']['images_scanned']} tuning images: score ≥ {SCORE_MIN}, interior level-0 type-5 "
        f"source anchor, original-frame area ≤ 96². Eligibility used no ground truth. {c['matched']} detections in "
        f"{c['matched_images']} images were matched to a person afterwards. {c['unmatched']} in "
        f"{c['unmatched_images']} images were unmatched. {c['with_neighbors']} had at least one neighbor. Every "
        "method saw the same 12 frozen quarter-strength candidates plus no edit, as exact local-head boxes. "
        "Intervals resample images. [Protocol](../../../input72_box_choice_protocol.md) · "
        f"[Frozen manifest](../{Path(r['frozen']).name}) · [Curve](curve.svg)", "",
        "Verification: "
        + (f"`score__v1` reproduced (offsets {rp['offsets_max_abs']:.1e}, IoU {rp['iou_max_abs']:.1e}); "
           if rp else "")
        + f"eligible set reproduced {v['eligible_set_reproduced']}; zero edit identical {v['zero_edit_identical']}; "
        f"local versus patched forward {v['local_vs_patched_offsets_max_abs']:.1e} offsets and "
        f"{v['local_vs_patched_box_max_abs_px']:.1e} px; no-edit box versus detector "
        f"{v['no_edit_box_vs_detector_max_abs_px']:.1e} px; outside-window change "
        f"{v['preservation_outside_max_abs']:.1e}; held-out ground truth withheld: choices identical "
        f"{v['withholding']['identical']}, refits identical {v['withholding']['refit_identical']}.", ""]
    if s:
        lines += ["## Matched detections", "",
                  "| Choice | IoU change vs no edit (primary) | Regret vs best exact candidate | Improved | Worsened | "
                  "Left alone |", "|---|---:|---:|---:|---:|---:|"]
        for m in METHODS:
            lines.append(f"| {m} | {fmt(s[m + '_delta_iou'], signed=True)} | {fmt(s[m + '_regret'])} | "
                         f"{fmt(s[m + '_improved'], pct=True)} | {fmt(s[m + '_worsened'], pct=True)} | "
                         f"{fmt(s[m + '_left_alone'], pct=True)} |")
        lines += ["", "| Paired difference in IoU change | Mean [95% interval] |", "|---|---:|"]
        for a, b in (("learned", "neighbor_tuned"), ("learned", "neighbor_fixed"), ("learned", "random"),
                     ("neighbor_tuned", "random"), ("neighbor_fixed", "random")):
            lines.append(f"| {a} − {b} | {fmt(s[f'{a}_minus_{b}_delta_iou'], signed=True)} |")
    lines += ["", "## Unmatched detections", "", "| Choice | Edit rate |", "|---|---:|"]
    for m in ("neighbor_fixed", "neighbor_tuned", "learned"):
        lines.append(f"| {m} | {fmt(s.get(m + '_unmatched_edit_rate'), pct=True)} |")
    lines += ["", "Random always edits. No edit never does.", "", "## Fitted thresholds by fold", "",
              "| Fold | Matched training detections | Neighbor margin | Learned penalty | Learned threshold |",
              "|---:|---:|---:|---:|---:|"]
    for f, x in r["folds"].items():
        lines.append(f"| {f} | {x['train_matched']} | {x['margin']} | {x['alpha']} | "
                     f"{x['threshold'] if isinstance(x['threshold'], str) else round(x['threshold'], 6)} |")
    lines += ["", "## IoU versus edit rate", "", "Detection-pooled over matched detections. Thresholds sweep each "
              "method's confidence (agreement gain, predicted gain, exact gain for the oracle).", "",
              "| Method | Edit rate (matched) | Edit rate (unmatched) | Mean IoU change | Improved | Worsened |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, rows in r["curve"].items():
        step = max(1, len(rows) // 6)
        for p in rows[::step] + ([rows[-1]] if (len(rows) - 1) % step else []):
            ue = "—" if p["edit_rate_unmatched"] is None else f"{p['edit_rate_unmatched']:.1%}"
            lines.append(f"| {name} | {p['edit_rate_matched']:.1%} | {ue} | {p['mean_delta_iou']:+.5f} | "
                         f"{p['improved']:.1%} | {p['worsened']:.1%} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("detect")
    a.add_argument("--tag", required=True)
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--threads", type=int, default=4)
    f = sub.add_parser("freeze")
    f.add_argument("--detect", required=True)
    f.add_argument("--tag", required=True)
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"detect": detect, "freeze": freeze, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
