"""Tuning-only feasibility test: can quarter-strength input-72 edits improve real small-object boxes at a fixed
level-0 type-5 anchor? Oracle-guided fixed-anchor test (ground truth supplies the desired width direction).

Protocol: research/input72_box_edit_protocol.md (rules fixed before any edit response is computed).

  targets [--smoke] --tag T        unedited detector on the 500 tuning images; target selection and detector checks
  freeze  --targets PATH --tag T   candidate bank, per-target candidates, amplitudes, tie rule, seed; no responses
  score   --frozen PATH --tag T    exact responses, verification against patched forwards, decoding, choice, scoring

Final detection, NMS and held-out scoring are pending. [4000:5000] and the proposed final cohort stay sealed.
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights
from torchvision.ops import box_iou
from torchvision.ops import boxes as box_ops

import input72_pixel_width as pw
import rome_feasibility as rome
from box_head_sensitivity import COHORT, LocalHead, load_development
from input72_intervention_choice import STRENGTH, rms
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

OUT = store.REPO / "research/audit/input72_box_edit"
PROTOCOL = store.REPO / "research/input72_box_edit_protocol.md"
DEVELOPMENT = pw.OUT / "development_v1"
LEVEL, TYPE, GRID = 0, 5, 20
ROWS = [TYPE * 4 + j for j in range(4)]          # dx, dy, dw, dh of type 5
DW = ROWS[2]
MIN_IOU = 0.30
MIN_WIDTH_PX, MIN_WIDTH_REL = 1.0, 0.10
N_PATTERNS = 6
SEED = 20261203
TOL_CHANGE = 1e-6
REPS = 5000
LABEL = ("Oracle-guided fixed-anchor test on already-used tuning images: ground truth supplies the desired width "
         "direction. Final detection, NMS and held-out scoring are pending.")
OPTIONS = ("no_edit", "random", "average", "full_linear", "oracle")


# ------------------------------------------------------------------------------------------------ detector
def load():
    circuit = Circuit()
    model = circuit.model
    for p in model.parameters():
        p.requires_grad_(False)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(rome.COCO_ROOT / "annotations/instances_val2017.json"))
    tune, tune_checks = rome.tuning_ids(coco)
    cohort = json.loads(COHORT.read_text())["image_ids"]
    if set(cohort) & set(tune):
        raise SystemExit("tuning images overlap the proposed final cohort")
    return circuit, model, weights.transforms(), coco, tune, tune_checks


def image_tensor(preprocess, coco, iid):
    info = coco.imgs[iid]
    img = read_image(str(rome.COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
    return preprocess(img)


class Patch:
    """Pre-hook on features[0][-1]: captures the projection input x and optionally adds per-batch input-72 edits
    over a 3x3 window. Audits that nothing else changes."""

    def __init__(self, block, cell=None, patterns=None):
        self.cell, self.patterns, self.x, self.audit = cell, patterns, None, {}
        self.handle = block[-1].register_forward_pre_hook(self)

    def __call__(self, module, args):
        x = args[0]
        self.x = x.detach().clone()
        if self.patterns is None:
            return None
        y, c = self.cell
        delta = torch.zeros_like(x)
        delta[:, 72, y - 1:y + 2, c - 1:c + 2] = self.patterns.to(x.dtype)
        new = x + delta
        diff = new - x
        inside = torch.zeros_like(x, dtype=torch.bool)
        inside[:, 72, y - 1:y + 2, c - 1:c + 2] = True
        self.audit = dict(outside_max_abs=float(diff[~inside].abs().max()),
                          inside_vs_pattern_max_abs=float((diff[:, 72, y - 1:y + 2, c - 1:c + 2]
                                                           - self.patterns.to(x.dtype)).abs().max()))
        return (new,) + tuple(args[1:])

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def forward(model, tensors):
    feats = list(model.backbone(tensors).values())
    return feats, model.head(feats)


def unedited(model, x_img):
    """Explicit pipeline with rome's indexing checks and postprocess agreement; returns everything needed."""
    captured = {"cls": {}, "reg": {}}
    hooks = []
    for name, mods in (("cls", model.head.classification_head.module_list),
                       ("reg", model.head.regression_head.module_list)):
        for k, m in enumerate(mods):
            hooks.append(m[1].register_forward_pre_hook(
                lambda _m, args, name=name, k=k: captured[name].__setitem__(k, args[0].detach().clone())))
    patch = Patch(model.backbone.features[0])
    try:
        with torch.no_grad():
            images, _ = model.transform([x_img])
            feats, head_out = forward(model, images.tensors)
    finally:
        patch.remove()
        for h in hooks:
            h.remove()
    anchors = model.anchor_generator(images, feats)[0]
    size = images.image_sizes[0]
    layout = rome.anchor_layout(model, feats, size)
    reg, logits = head_out["bbox_regression"][0], head_out["cls_logits"][0]
    decoded = box_ops.clip_boxes_to_image(model.box_coder.decode_single(reg, anchors), size)
    checks = {"anchor_geometry_max_abs_px": float((anchors - layout["expected"]).abs().max())}
    checks.update({f"readout_{k}_max_abs": v for k, v in rome.readout_errors(model, captured, head_out, layout).items()})
    with torch.no_grad():
        pp = rome.traced_postprocess(model, logits, decoded)
        h0, w0 = x_img.shape[-2:]
        final = model.transform.postprocess(
            [{"boxes": pp["boxes"][pp["keep"]].clone(), "scores": pp["scores"][pp["keep"]],
              "labels": pp["labels"][pp["keep"]]}], images.image_sizes, [(h0, w0)])[0]
        ref = model([x_img])[0]
    checks["postprocess_same_count"] = len(ref["boxes"]) == len(final["boxes"])
    if checks["postprocess_same_count"] and len(ref["boxes"]):
        checks["postprocess_labels_equal"] = bool(torch.equal(ref["labels"], final["labels"]))
        checks["postprocess_box_max_abs_px"] = float((ref["boxes"] - final["boxes"]).abs().max())
        checks["postprocess_score_max_abs"] = float((ref["scores"] - final["scores"]).abs().max())
    return dict(images=images, size=size, anchors=anchors, layout=layout, reg=reg, decoded=decoded,
                x=patch.x[0], checks=checks)


def local_offsets(head, circuit, window):
    """Unedited four type-5 offsets at the centre of a (112, 3, 3) window through the folded local head."""
    st = head.state(torch.as_tensor(window, dtype=torch.float64)[None])
    post = F.relu6(st["g0"])[0]
    return (head.W_out[ROWS] @ post + circuit.b_out[ROWS].double()).numpy()


# ------------------------------------------------------------------------------------------------ targets
def select(coco, iid, u):
    """Apply the protocol's target rules to one image. Returns object rows (every eligible small object) and targets."""
    anns = coco.imgToAnns[iid]
    h0, w0 = coco.imgs[iid]["height"], coco.imgs[iid]["width"]
    ih, iw = u["size"]
    scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
    lay = u["layout"]
    offset = lay["levels"][LEVEL]["flat_offset"]
    idx = offset + torch.arange(GRID * GRID) * 6 + TYPE
    assert bool((lay["level"][idx] == LEVEL).all() and (lay["type"][idx] == TYPE).all())
    rows = []
    for a in anns:
        if a["area"] > rome.SMALL_AREA_MAX:
            continue
        row = dict(image_id=iid, ann_id=a["id"], category_id=a["category_id"], area=a["area"])
        if a["iscrowd"]:
            rows.append(dict(row, status="crowd"))
            continue
        bx, by, bw, bh = a["bbox"]
        if bw <= 0 or bh <= 0:
            rows.append(dict(row, status="degenerate"))
            continue
        gt = torch.tensor([bx, by, bx + bw, by + bh]) * scale
        ious = box_iou(gt[None], u["decoded"][idx])[0]
        best = float(ious.max())
        j = int(torch.nonzero(ious == ious.max())[0])                        # lowest flat index among ties
        i = int(idx[j])
        y, x = int(lay["y"][i]), int(lay["x"][i])
        box = u["decoded"][i]
        w_dec, w_gt = float(box[2] - box[0]), float(gt[2] - gt[0])
        err = w_dec - w_gt
        row.update(anchor=i, cell=[y, x], decoded_iou=best, ties=int((ious == ious.max()).sum()),
                   gt_320=gt.tolist(), decoded_320=box.tolist(), width_decoded=w_dec, width_gt=w_gt,
                   width_error=err, direction="widen" if err < 0 else "narrow")
        if best < MIN_IOU:
            status = "unmatched"
        elif not (1 <= y <= GRID - 2 and 1 <= x <= GRID - 2):
            status = "border"
        elif abs(err) < max(MIN_WIDTH_PX, MIN_WIDTH_REL * w_gt):
            status = "small_width_error"
        else:
            status = "candidate"
        rows.append(dict(row, status=status))
    # shared anchors: keep the highest decoded IoU, ties to the lower annotation id
    by_anchor = {}
    for r in rows:
        if r["status"] == "candidate":
            by_anchor.setdefault(r["anchor"], []).append(r)
    for group in by_anchor.values():
        group.sort(key=lambda r: (-r["decoded_iou"], r["ann_id"]))
        group[0]["status"] = "target"
        for r in group[1:]:
            r["status"] = "shared_anchor"
    return rows


def targets(args):
    path = OUT / f"targets__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, tune_checks = load()
    head = LocalHead(circuit)
    images, objects, t0 = [], [], time.time()
    for n, iid in enumerate(tune, 1):
        x_img = image_tensor(preprocess, coco, iid)
        u = unedited(model, x_img)
        rows = select(coco, iid, u)
        for r in rows:
            if r["status"] != "target":
                continue
            y, x = r["cell"]
            window = u["x"][:, y - 1:y + 2, x - 1:x + 2]
            local = local_offsets(head, circuit, window)
            r.update(window=window.tolist(), offsets=u["reg"][r["anchor"]].tolist(),
                     anchor_box=u["anchors"][r["anchor"]].tolist(),
                     local_offsets_max_abs=float(abs(local - u["reg"][r["anchor"]].double().numpy()).max()))
        images.append(dict(image_id=iid, n_small=len(rows), n_targets=sum(r["status"] == "target" for r in rows),
                           checks=u["checks"]))
        objects.extend(rows)
        if args.smoke and sum(im["n_targets"] > 0 for im in images) == 2:
            break
        if n % 50 == 0:
            print(f"[{n}/{len(tune)}] {sum(r['status'] == 'target' for r in objects)} targets, "
                  f"{time.time() - t0:.0f}s", flush=True)
    if args.smoke:
        images = [im for im in images if im["n_targets"]]
        keep = {im["image_id"] for im in images}
        objects = [r for r in objects if r["image_id"] in keep]
    worst = worst_checks(images, objects)
    bad = {k: v for k, v in worst.items() if (isinstance(v, bool) and not v) or
           (not isinstance(v, bool) and v > (1e-3 if "px" in k else 1e-4))}
    if bad:
        raise SystemExit(f"unedited detector checks failed: {bad}")
    counts = {}
    for r in objects:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    tgt = [r for r in objects if r["status"] == "target"]
    summary = dict(images_scanned=len(images), small_objects=len(objects), status_counts=counts, targets=len(tgt),
                   target_images=len({r["image_id"] for r in tgt}),
                   widen=sum(r["direction"] == "widen" for r in tgt),
                   narrow=sum(r["direction"] == "narrow" for r in tgt))
    OUT.mkdir(parents=True, exist_ok=True)
    store.write_json(path, dict(label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL),
                                script_sha256=store.sha256(__file__), tuning_checks=tune_checks,
                                rules=dict(min_iou=MIN_IOU, min_width_px=MIN_WIDTH_PX, min_width_rel=MIN_WIDTH_REL,
                                           level=LEVEL, type=TYPE, interior="rows and columns 1-18"),
                                checks=worst, summary=summary, images=images, objects=objects))
    print(json.dumps(dict(summary=summary, checks=worst), indent=1))


def worst_checks(images, objects):
    out = {}
    for im in images:
        for k, v in im["checks"].items():
            out[k] = (out.get(k, True) and v) if isinstance(v, bool) else max(out.get(k, 0.0), v)
    tgt = [r for r in objects if r["status"] == "target"]
    out["local_offsets_vs_head_max_abs"] = max((r["local_offsets_max_abs"] for r in tgt), default=0.0)
    return out


# ------------------------------------------------------------------------------------------------ freeze
def bank():
    _, _, deltas, _, ids, _ = load_development()
    first = np.unique(ids, return_index=True)[1]
    sizes = rms(deltas, (2, 3)).reshape(-1, 1)
    target_rms = STRENGTH * float(pw.median(sizes, np.repeat(ids, 2))[0])
    patterns = []
    for k in first:
        for arm, name in enumerate(("S", "CS")):
            p = deltas[k, arm]
            patterns.append(dict(donor_image=int(ids[k]), arm=name, pattern_rms=float(rms(p, (0, 1))),
                                 amplitude=target_rms / float(rms(p, (0, 1))), pattern=p.tolist()))
    return patterns, target_rms


def draw(tgt, n_bank):
    out = []
    for t in tgt:
        rng = np.random.default_rng([SEED, t["image_id"], t["ann_id"]])
        picks = rng.choice(n_bank, size=N_PATTERNS, replace=False)
        out.append([[int(p), s] for p in picks for s in (1, -1)])
    return out


def freeze(args):
    path = OUT / f"frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    tpath = Path(args.targets)
    t = json.loads(tpath.read_text())
    tgt = [r for r in t["objects"] if r["status"] == "target"]
    patterns, target_rms = bank()
    candidates = draw(tgt, len(patterns))
    entries = []
    for r, cands in zip(tgt, candidates, strict=True):
        entries.append(dict(image_id=r["image_id"], ann_id=r["ann_id"], anchor=r["anchor"], cell=r["cell"],
                            direction=r["direction"],
                            candidates=[dict(id=f"{patterns[p]['donor_image']}:{patterns[p]['arm']}:{'+' if s > 0 else '-'}",
                                             bank_index=p, sign=s, amplitude=patterns[p]["amplitude"])
                                        for p, s in cands]))
    store.write_json(path, dict(
        label=LABEL, targets=store.rel(tpath), targets_sha256=store.sha256(tpath), smoke=t["smoke"],
        protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        development_hashes=store.shard_hashes(DEVELOPMENT), cohort_ids_sha256=store.sha256(COHORT),
        seed=SEED, patterns_per_target=N_PATTERNS, signs=[1, -1], strength=STRENGTH, target_rms=target_rms,
        candidate_order="pattern draw order, then sign +, then sign -; option 0 is no edit",
        tie_rule=("choose the candidate with the largest s x predicted dw change; if that value <= 0 choose no edit; "
                  "exact ties go to the earliest candidate in frozen order"),
        methods=list(OPTIONS), primary="paired decoded IoU change versus no edit, 95% image bootstrap",
        sealed="tuning images only; final cohort read as IDs; [4000:5000] never read",
        bank=patterns, entries=entries))
    print(f"Froze {len(entries)} targets x {2 * N_PATTERNS} candidates from a {len(patterns)}-pattern bank; "
          f"common RMS {target_rms:.4f}")


# ------------------------------------------------------------------------------------------------ score
def decode(model, offsets, anchor):
    boxes = model.box_coder.decode_single(torch.as_tensor(offsets, dtype=torch.float32),
                                          anchor.expand(len(offsets), 4))
    return box_ops.clip_boxes_to_image(boxes, (320, 320))


def score(args):
    root = OUT / f"score__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    tpath = store.REPO / frozen["targets"]
    if store.sha256(tpath) != frozen["targets_sha256"] or store.sha256(PROTOCOL) != frozen["protocol_sha256"]:
        raise SystemExit("targets or protocol changed since freeze")
    t = json.loads(tpath.read_text())
    tgt = [r for r in t["objects"] if r["status"] == "target"]
    patterns, target_rms = bank()
    if patterns != frozen["bank"] or draw(tgt, len(patterns)) != [[[c["bank_index"], c["sign"]] for c in e["candidates"]]
                                                                for e in frozen["entries"]]:
        raise SystemExit("bank or candidate draw no longer reproduces the frozen manifest")
    torch.set_num_threads(args.threads)
    circuit, model, preprocess, coco, tune, _ = load()
    head = LocalHead(circuit)
    allowed = set(tune)
    assert all(r["image_id"] in allowed for r in tgt)
    # full first-order dw sensitivity of every target (for full_linear and the leave-one-image-out average)
    windows = np.array([r["window"] for r in tgt], dtype=np.float64)
    S = head.sensitivity(torch.as_tensor(windows), [72], [DW])[:, 0, :, 0].sum(1).numpy()    # (n, 9)
    ids = np.array([r["image_id"] for r in tgt])
    records, checks = [], dict(zero_edit_reg_identical=True, zero_edit_local_max_abs=0.0,
                               local_vs_patched_forward_max_abs=0.0, local_vs_real_window_head_max_abs=0.0,
                               unedited_offsets_vs_reforward_max_abs=0.0, no_edit_box_vs_detector_max_abs_px=0.0,
                               preservation_outside_max_abs=0.0, preservation_inside_vs_pattern_max_abs=0.0,
                               local_vs_patched_iou_max_abs=0.0)
    by_image = {}
    for n, r in enumerate(tgt):
        by_image.setdefault(r["image_id"], []).append(n)
    t0 = time.time()
    for count, (iid, members) in enumerate(by_image.items(), 1):
        x_img = image_tensor(preprocess, coco, iid)
        with torch.no_grad():
            images, _ = model.transform([x_img])
            feats, base_out = forward(model, images.tensors)
        anchors_all = model.anchor_generator(images, feats)[0]
        for n in members:
            r, entry = tgt[n], frozen["entries"][n]
            assert (entry["image_id"], entry["ann_id"]) == (r["image_id"], r["ann_id"])
            y, x = r["cell"]
            others = ids != iid
            s_avg = image_mean(S[others], ids[others]) if others.any() else np.zeros(9)
            cand = np.stack([c["sign"] * c["amplitude"] * np.array(patterns[c["bank_index"]]["pattern"])
                             for c in entry["candidates"]])                                   # (12, 3, 3)
            E = np.concatenate([np.zeros((1, 3, 3)), cand])                                  # option 0 = no edit
            X = torch.as_tensor(np.broadcast_to(windows[n], (len(E), 112, 3, 3)).copy())
            delta = head.exact(X, torch.as_tensor(E)[:, None], [72], ROWS).sum(-1).numpy()   # (13, 4)
            # full patched forward with every option in one batch
            patch = Patch(model.backbone.features[0], (y, x), torch.as_tensor(E, dtype=torch.float32))
            try:
                with torch.no_grad():
                    _, out = forward(model, images.tensors.expand(len(E), -1, -1, -1).contiguous())
            finally:
                patch.remove()
            patched = out["bbox_regression"][:, r["anchor"]].double().numpy()
            # zero-edit identity: a batch-1 forward with a zero pattern hooked in must be bit-identical
            zero = Patch(model.backbone.features[0], (y, x), torch.zeros(1, 3, 3))
            try:
                with torch.no_grad():
                    _, zero_out = forward(model, images.tensors)
            finally:
                zero.remove()
            base = base_out["bbox_regression"][0, r["anchor"]].double().numpy()
            # real head modules on the patched 3x3 window
            win = torch.as_tensor(windows[n], dtype=torch.float32).expand(len(E), -1, -1, -1).clone()
            win[:, 72] += torch.as_tensor(E, dtype=torch.float32)
            with torch.no_grad():
                real = circuit.head_seq(circuit.block[-1](win))[:, ROWS, 1, 1].double().numpy()
            anchor = anchors_all[r["anchor"]]
            assert float((anchor - torch.tensor(r["anchor_box"])).abs().max()) < 1e-4
            offsets = base[None] + delta
            boxes = decode(model, offsets, anchor)
            boxes_patched = decode(model, patched, anchor)
            gt = torch.tensor(r["gt_320"])[None]
            iou = box_iou(boxes, gt)[:, 0].double().numpy()
            iou_patched = box_iou(boxes_patched, gt)[:, 0].double().numpy()
            checks["zero_edit_reg_identical"] &= bool(torch.equal(zero_out["bbox_regression"],
                                                                  base_out["bbox_regression"])
                                                      and torch.equal(zero_out["cls_logits"], base_out["cls_logits"]))
            checks["zero_edit_local_max_abs"] = max(checks["zero_edit_local_max_abs"], float(abs(delta[0]).max()))
            checks["local_vs_patched_forward_max_abs"] = max(checks["local_vs_patched_forward_max_abs"],
                                                             float(abs(offsets - patched).max()))
            checks["local_vs_real_window_head_max_abs"] = max(checks["local_vs_real_window_head_max_abs"],
                                                              float(abs(offsets - real).max()))
            checks["unedited_offsets_vs_reforward_max_abs"] = max(checks["unedited_offsets_vs_reforward_max_abs"],
                                                                  float(abs(base - np.array(r["offsets"])).max()))
            checks["no_edit_box_vs_detector_max_abs_px"] = max(checks["no_edit_box_vs_detector_max_abs_px"], float(
                (boxes[0] - torch.tensor(r["decoded_320"])).abs().max()))
            checks["preservation_outside_max_abs"] = max(checks["preservation_outside_max_abs"],
                                                         patch.audit["outside_max_abs"])
            checks["preservation_inside_vs_pattern_max_abs"] = max(checks["preservation_inside_vs_pattern_max_abs"],
                                                                   patch.audit["inside_vs_pattern_max_abs"])
            checks["local_vs_patched_iou_max_abs"] = max(checks["local_vs_patched_iou_max_abs"],
                                                         float(abs(iou - iou_patched).max()))
            sign = 1.0 if r["direction"] == "widen" else -1.0
            flat = E.reshape(len(E), 9)
            predicted = {"average": flat @ s_avg, "full_linear": flat @ S[n]}
            width = (boxes[:, 2] - boxes[:, 0]).double().numpy()
            records.append(dict(image_id=iid, ann_id=r["ann_id"], category_id=r["category_id"], anchor=r["anchor"],
                                cell=r["cell"], direction=r["direction"], gt_320=r["gt_320"],
                                candidate_ids=["no_edit"] + [c["id"] for c in entry["candidates"]],
                                amplitudes=[0.0] + [c["amplitude"] for c in entry["candidates"]],
                                offsets=offsets.tolist(), delta=delta.tolist(), boxes=boxes.tolist(),
                                iou=iou.tolist(), width=width.tolist(), width_gt=r["width_gt"],
                                predicted_dw={k: v.tolist() for k, v in predicted.items()},
                                choice={k: choose(v, sign) for k, v in predicted.items()},
                                patched_vs_local_max_abs=float(abs(offsets - patched).max())))
        if count % 25 == 0 or count == len(by_image):
            print(f"[{count}/{len(by_image)}] images scored, {len(records)} targets, {time.time() - t0:.0f}s",
                  flush=True)
    tol = dict(zero_edit_local_max_abs=1e-12, local_vs_patched_forward_max_abs=1e-4,
               local_vs_real_window_head_max_abs=1e-4, unedited_offsets_vs_reforward_max_abs=1e-5,
               no_edit_box_vs_detector_max_abs_px=1e-3, preservation_outside_max_abs=0.0,
               preservation_inside_vs_pattern_max_abs=1e-6, local_vs_patched_iou_max_abs=1e-4)
    failed = [k for k, v in tol.items() if checks[k] > v] + ([] if checks["zero_edit_reg_identical"] else
                                                             ["zero_edit_reg_identical"])
    if failed:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in failed} }")
    scores = summarize_scores(records)
    root.mkdir(parents=True)
    result = dict(label=LABEL, frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL), smoke=frozen["smoke"],
                  targets=len(records), images=len(by_image), target_summary=t["summary"],
                  unedited_checks=t["checks"], verification=checks, tolerances=tol, scores=scores)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, records=records))
    (root / "report.md").write_text(report(result, records, frozen))
    print(json.dumps(dict(verification=checks, primary={g: {k: round(v["mean"], 5) for k, v in s.items()
                                                            if k.endswith("_delta_iou") and "_minus_" not in k}
                                                        for g, s in scores.items()}), indent=1))


def image_mean(values, ids):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return np.average(values, axis=0, weights=1 / counts[inverse])


def choose(predicted, sign):
    """Option index chosen under the frozen rule (option 0 is no edit; predicted[0] is the no-edit prediction 0)."""
    gains = sign * np.asarray(predicted[1:])
    k = int(np.argmax(gains))                      # earliest among exact ties
    return 0 if gains[k] <= 0 else k + 1


def outcome_units(records):
    units = []
    for r in records:
        iou, width = np.array(r["iou"]), np.array(r["width"])
        sign = 1.0 if r["direction"] == "widen" else -1.0
        oracle = float(iou.max())
        u = dict(image_id=r["image_id"], direction=r["direction"], oracle_iou=oracle, base_iou=float(iou[0]))
        picks = {"no_edit": None, "random": None, "average": r["choice"]["average"],
                 "full_linear": r["choice"]["full_linear"], "oracle": int(np.argmax(iou))}
        for name, k in picks.items():
            if name == "random":
                d = iou[1:] - iou[0]
                dw = sign * (width[1:] - width[0])
                u["random_delta_iou"] = float(d.mean())
                u["random_improved"] = float(np.mean(d > TOL_CHANGE))
                u["random_worsened"] = float(np.mean(d < -TOL_CHANGE))
                u["random_width_right_iou_fell"] = float(np.mean((dw > 0) & (d < -TOL_CHANGE)))
                u["random_no_edit"] = 0.0
                u["random_regret"] = oracle - float(iou[1:].mean())
                continue
            k = 0 if k is None else k
            d = float(iou[k] - iou[0])
            dw = sign * float(width[k] - width[0])
            u[f"{name}_delta_iou"] = d
            u[f"{name}_improved"] = float(d > TOL_CHANGE)
            u[f"{name}_worsened"] = float(d < -TOL_CHANGE)
            u[f"{name}_width_right_iou_fell"] = float(k > 0 and dw > 0 and d < -TOL_CHANGE)
            u[f"{name}_no_edit"] = float(k == 0)
            u[f"{name}_regret"] = oracle - float(iou[k])
        for a, b in (("full_linear", "average"), ("full_linear", "random"), ("average", "random")):
            u[f"{a}_minus_{b}_delta_iou"] = u[f"{a}_delta_iou"] - u[f"{b}_delta_iou"]
        # descriptive, over all twelve candidates
        d = iou[1:] - iou[0]
        dw = sign * (width[1:] - width[0])
        u["candidates_width_right"] = float(np.mean(dw > 0))
        u["candidates_width_right_iou_fell"] = float(np.mean((dw > 0) & (d < -TOL_CHANGE)))
        u["candidates_max_abs_delta_iou"] = float(abs(d).max())
        u["width_change_px_abs_mean"] = float(abs(width[1:] - width[0]).mean())
        units.append(u)
    return units


def summarize_scores(records):
    units = outcome_units(records)
    out = {}
    for group in ("all", "widen", "narrow"):
        us = [u for u in units if group == "all" or u["direction"] == group]
        if not us:
            continue
        fields = [k for k in us[0] if k not in ("image_id", "direction")]
        out[group] = {k: summarize(us, k, REPS, SEED) for k in fields}
        out[group]["targets"] = {"mean": float(len(us)), "images": len({u["image_id"] for u in us})}
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt(s, pct=False, signed=False, digits=5):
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


def report(r, records, frozen):
    ts = r["target_summary"]
    v = r["verification"]
    lines = ["# Input-72 edits on real small-object boxes (tuning feasibility)", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images that contain a target. It verifies the pipeline; the "
                  "numbers below are not a result.", ""]
    lines += [
        f"{ts['targets']} targets in {ts['target_images']} images ({ts['widen']} widen, {ts['narrow']} narrow) from "
        f"{ts['small_objects']} small objects in {ts['images_scanned']} already-used tuning images. Status counts: "
        + ", ".join(f"{k} {n}" for k, n in sorted(ts["status_counts"].items())) + ". Each target keeps one level-0 "
        "type-5 anchor and its ground-truth box. Every method gets the same 12 frozen candidates plus no edit. Each "
        f"candidate is a development-bank input-72 pattern at common RMS {frozen['target_rms']:.4f} (quarter "
        "strength), applied with sign + and −. Class scores are never edited or used. Intervals resample images "
        f"(targets averaged within image). [Protocol](../../../input72_box_edit_protocol.md) · "
        f"[Frozen manifest](../{Path(r['frozen']).name})", "",
        "Verification (max abs): " + ", ".join(f"{k} {val}" if isinstance(val, bool) else f"{k} {val:.1e}"
                                               for k, val in v.items()) + ".", ""]
    for group, title in (("all", "All targets"), ("widen", "Widening targets"), ("narrow", "Narrowing targets")):
        s = r["scores"].get(group)
        if not s:
            continue
        lines += [f"## {title} ({int(s['targets']['mean'])} targets, {s['targets']['images']} images)", "",
                  "| Choice | IoU change vs no edit (primary) | Regret vs oracle | Improved | Worsened | No edit | "
                  "Width right, IoU fell |", "|---|---:|---:|---:|---:|---:|---:|"]
        for m in OPTIONS:
            lines.append(f"| {m} | {fmt(s[m + '_delta_iou'], signed=True)} | {fmt(s[m + '_regret'])} | "
                         f"{fmt(s[m + '_improved'], pct=True)} | {fmt(s[m + '_worsened'], pct=True)} | "
                         f"{fmt(s[m + '_no_edit'], pct=True)} | {fmt(s[m + '_width_right_iou_fell'], pct=True)} |")
        lines += ["", "| Paired difference in IoU change | Mean [95% interval] |", "|---|---:|"]
        for a, b in (("full_linear", "average"), ("full_linear", "random"), ("average", "random")):
            lines.append(f"| {a} − {b} | {fmt(s[f'{a}_minus_{b}_delta_iou'], signed=True)} |")
        lines += ["", f"Across all candidates: unedited IoU {fmt(s['base_iou'], digits=3)}; mean absolute width change "
                  f"{fmt(s['width_change_px_abs_mean'], digits=3)} px; largest IoU change per target "
                  f"{fmt(s['candidates_max_abs_delta_iou'])}; width moved the intended way for "
                  f"{fmt(s['candidates_width_right'], pct=True)} of candidates. For "
                  f"{fmt(s['candidates_width_right_iou_fell'], pct=True)} of candidates, width moved the intended "
                  "way while height or position made IoU fall.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("targets")
    a.add_argument("--tag", required=True)
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--threads", type=int, default=4)
    f = sub.add_parser("freeze")
    f.add_argument("--targets", required=True)
    f.add_argument("--tag", required=True)
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"targets": targets, "freeze": freeze, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
