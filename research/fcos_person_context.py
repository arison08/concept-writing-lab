"""Separate person enlargement from surrounding-scene zoom on a fixed FCOS canvas.

Each eligible low-confidence person from the 93-image development split is rendered as untouched, identity
composite, person-only, context-only and person+context composites, plus the v1 native whole-scene zoom and two
round-trip resampling controls. All arms share the input canvas, so padding, feature grids and anchor locations are
identical. The four composites form a 2×2 design (person scale × context scale). The person, context and joint
stimuli are then traced through native-index C4/C5 transplants against the identity composite.
"""
import argparse
import hashlib
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_c5_routing as routing
import fcos_fixed_canvas_zoom as zoom
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
import fcos_tower_replay as tower
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_person_context"
PRIOR = pilot.REPO / "research/audit/fcos_fixed_canvas_zoom/v1"
SCALE = zoom.SCALE

# Rendering conventions, fixed before any new score was computed.
DILATE_PX = 3              # removal ring: target mask dilated by a (2r+1)² square, minus other objects' masks
FEATHER_SIGMA = 1.0        # foreground alpha = target mask convolved with this Gaussian (px)
CONTAINER_FRAC = 0.5       # an object holding this fraction of the target's pixels is background, not a neighbour
FEATHER_RADIUS = 3         # truncation radius of the feather kernel; alpha support stays inside the removal mask
FILL_RULE = "push_pull_bilinear"  # deterministic pyramid fill from unmasked pixels (see fill())

# Exclusions, applied in this order. Thresholds were set from mask geometry only (no new detector output).
CROWD_FRAC = 0.10          # crowd: this fraction of the target mask lies inside a crowd region
OVERLAP_FRAC = 0.10        # overlap: another non-crowd object has this fraction of its mask shared with the
OVERLAP_PX = 10            # target or newly covered by the enlarged target mask, and at least this many pixels
LOW_FILL = 0.75            # sensitivity: fill revealed beyond the identity composite ≤ this × target mask area

# Prespecified reading rules for the report.
R2_BAR = 0.8               # local replay "reproduces" its own full C5 transfer at pooled R² ≥ this
DISCREPANCY_RATIO = 0.5    # a control discrepancy is large when its case RMS ≥ this × the joint-effect RMS
DISCREPANCY_FLIPS = 0.2    # ...or when it flips this fraction of threshold outcomes

TOL_SYNTHETIC = 1e-12      # float64 synthetic identities
TOL_COMPOSITE = 1e-6       # float32 a·x + (1 − a)·x versus x where the feather overlaps protected neighbour pixels
TOL_BOX_PX = 2.0           # warped-mask bounding box versus the analytically transformed annotation box
N_BOOT = 5000

COMPOSITES = ("identity", "person", "context", "both")
ARMS = ("untouched",) + COMPOSITES + ("native_zoom", "roundtrip_native", "roundtrip_composite")
STIMULI = ("person", "context", "both")
SIDES = ("forward", "reverse")    # forward: identity recipient, stimulus donor; reverse: the opposite
STAGES = zoom.STAGES
COHORTS = ("resize_only", "neither")
CONTRASTS = {
    "person (context original)": {"person": 1, "identity": -1},
    "person (context zoomed)": {"both": 1, "context": -1},
    "context (person original)": {"context": 1, "identity": -1},
    "context (person enlarged)": {"both": 1, "person": -1},
    "joint": {"both": 1, "identity": -1},
    "interaction": {"both": 1, "person": -1, "context": -1, "identity": 1},
}
DISCREPANCIES = {
    "identity − untouched": {"identity": 1, "untouched": -1},
    "both composite − native zoom": {"both": 1, "native_zoom": -1},
    "composite round trip − identity": {"roundtrip_composite": 1, "identity": -1},
    "native round trip − untouched": {"roundtrip_native": 1, "untouched": -1},
}
METRICS = ("recovered", "logit", "anchor_logit", "ctr", "box_iou")


# ------------------------------------------------------------------------------------------------ rendering
def gaussian_blur(x, sigma=FEATHER_SIGMA, radius=FEATHER_RADIUS):
    t = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t.square() / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[0]
    y = F.conv2d(x[None], k.view(1, 1, 1, -1).expand(c, 1, 1, -1), padding=(0, radius), groups=c)
    return F.conv2d(y, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), padding=(radius, 0), groups=c)[0]


def dilate(mask, radius=DILATE_PX):
    return F.max_pool2d(mask[None, None].to(torch.float32), 2 * radius + 1, stride=1, padding=radius)[0, 0] > 0


def fill(image, hole):
    """Push-pull fill: average unmasked pixels down a 2× pyramid until every cell has support, then fill each
    finer level's empty cells from the bilinearly upsampled coarser estimate. Unmasked pixels are unchanged."""
    w = (~hole).to(image.dtype)[None]
    v = image * w
    pyramid = [(v, w)]
    while not bool((w > 0).all()) and min(v.shape[-2:]) > 1:
        v = F.avg_pool2d(v[None], 2, ceil_mode=True)[0]
        w = F.avg_pool2d(w[None], 2, ceil_mode=True)[0]
        pyramid.append((v, w))
    v, w = pyramid[-1]
    est = v / w.clamp_min(1e-12)
    for v, w in reversed(pyramid[:-1]):
        up = F.interpolate(est[None], size=v.shape[-2:], mode="bilinear", align_corners=False)[0]
        est = torch.where(w > 0, v / w.clamp_min(1e-12), up)
    return torch.where(hole[None], est, image)


def composite(fg, alpha, bg):
    return alpha * fg + (1 - alpha) * bg


def cycle(x, center):
    """v1 round trip on any channel count: zoom in, zoom back, restore original pixels without support."""
    return zoom.zoom_inputs(x, center)[1]


def removal_region(mask, others=None):
    """Target mask plus a dilated ring that never erases pixels owned by another annotated object."""
    ring = dilate(mask) & ~mask
    if others is not None:
        ring &= ~others
    return mask | ring


def render(image, mask, center, others=None):
    """All arms for one target. `mask` is the boolean COCO instance mask, `center` the annotation-box center and
    `others` the union of every other non-crowd instance mask in the image."""
    removal = removal_region(mask, others)
    alpha = gaussian_blur(mask[None].to(image.dtype))[0].clamp(0, 1)
    plate = fill(image, removal)
    hole = removal.to(image.dtype)
    big = lambda x: zoom.warp(x, center, SCALE)[0]
    fg_s, alpha_s, plate_s, hole_s = big(image), big(alpha[None])[0], big(plate), big(hole[None])[0]
    arms = {
        "untouched": image,
        "identity": composite(image, alpha, plate),
        "person": composite(fg_s, alpha_s, plate),
        "context": composite(image, alpha, plate_s),
        "both": composite(fg_s, alpha_s, plate_s),
        "native_zoom": zoom.zoom_inputs(image, center)[0],
        "roundtrip_native": cycle(image, center),
        "roundtrip_composite": composite(cycle(image, center), cycle(alpha[None], center)[0], cycle(plate, center)),
    }
    area = float(mask.sum())
    visible = {
        "identity": (1 - alpha) * hole, "person": (1 - alpha_s) * hole,
        "context": (1 - alpha) * hole_s, "both": (1 - alpha_s) * hole_s,
    }
    # A second copy of the target in a zoomed background needs target-mask pixels that survive removal.
    kept = (mask & ~removal)[None].to(image.dtype)
    outside = ~removal & (alpha == 0)
    protected = ~removal & (alpha > 0)
    mask_s = big(mask[None].to(image.dtype))[0]
    excess = {k: max(0.0, float(visible[k].sum() - visible["identity"].sum())) / area for k in STIMULI}
    meta = {
        "mask_px": area,
        "removal_px": float(removal.sum()),
        "ring_kept_for_neighbours_px": float((dilate(mask) & ~removal).sum()),
        "excess_fill_frac": excess,
        "visible_fill_px": {k: float(v.sum()) for k, v in visible.items()},
        "visible_fill_frac": {k: float(v.sum()) / area for k, v in visible.items()},
        "duplicate_residual": float(big(kept).max()),
        "identity_outside_edit_exact": bool(torch.equal(arms["identity"][:, outside], image[:, outside])),
        "identity_protected_max_abs": float((arms["identity"] - image)[:, protected].abs().max())
        if bool(protected.any()) else 0.0,
    }
    return arms, {"alpha": alpha, "alpha_s": alpha_s, "hole": hole, "hole_s": hole_s, "mask_s": mask_s}, meta


def tensor_sha(x):
    return hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ annotations
def scale_box(box, center):
    cx, cy = center
    x1, y1, x2, y2 = box
    return [cx + SCALE * (x1 - cx), cy + SCALE * (y1 - cy), cx + SCALE * (x2 - cx), cy + SCALE * (y2 - cy)]


def arm_annotations(anns, aid, center, shape):
    """Per-arm ground truth. Arms whose surroundings are zoomed use the v1 transform (scale about the target
    center, clip to the canvas, drop boxes with no area left). The target box follows the person's own scale.
    Other people keep their annotations when partly covered by the edited target (see the overlap exclusion)."""
    target = next(a for a in anns if a["ann"] == aid)
    zoomed = zoom.zoom_annotations(anns, center, shape)
    if not any(a["ann"] == aid for a in zoomed):
        raise RuntimeError("Target annotation lost in zoom")
    enlarged = {**target, "bbox": scale_box(target["bbox"], center)}
    swap = lambda group, new: [new if a["ann"] == aid else a for a in group]
    same = list(anns)
    return {"untouched": same, "identity": same, "roundtrip_native": same, "roundtrip_composite": same,
            "person": swap(same, enlarged), "context": swap(zoomed, target),
            "both": zoomed, "native_zoom": zoomed}


def target_box(arm_anns, aid):
    return next(a["bbox"] for a in arm_anns if a["ann"] == aid)


# ------------------------------------------------------------------------------------------------ exclusions
def cropped(box, shape):
    """The v1 rule: the 1.20× target box must stay on the canvas."""
    h, w = shape
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return (cx - SCALE * (x2 - x1) / 2 < 0 or cx + SCALE * (x2 - x1) / 2 > w
            or cy - SCALE * (y2 - y1) / 2 < 0 or cy + SCALE * (y2 - y1) / 2 > h)


def exclusions(mask, box, others, shape):
    """`others`: [{"ann", "category", "crowd", "mask"}] for every other annotation in the image (all categories).
    Returns (reasons in prespecified order, geometry)."""
    reasons, geo = [], {}
    if mask is None or not bool(mask.any()):
        reasons.append("missing_mask")
    if cropped(box, shape):
        reasons.append("crop")
    if "missing_mask" in reasons:
        return reasons, geo
    x1, y1, x2, y2 = box
    center = ((x1 + x2) / 2, (y1 + y2) / 2)
    grown = (zoom.warp(mask[None].to(torch.float32), center, SCALE)[0][0] >= 0.5) & ~mask
    area = int(mask.sum())
    hits = []
    for o in others:
        shared, covered, total = int((o["mask"] & mask).sum()), int((o["mask"] & grown).sum()), int(o["mask"].sum())
        if shared or covered:
            hits.append({"ann": o["ann"], "category": o["category"], "crowd": o["crowd"], "shared_px": shared,
                         "newly_covered_px": covered, "other_px": total,
                         "rewritten_frac": (shared + covered) / max(1, total), "target_shared_frac": shared / area})
    geo["neighbours"] = hits
    geo["max_rewritten_frac"] = max([h["rewritten_frac"] for h in hits if not h["crowd"]], default=0.0)
    geo["crowd_target_frac"] = max([h["target_shared_frac"] for h in hits if h["crowd"]], default=0.0)
    if geo["crowd_target_frac"] >= CROWD_FRAC:
        reasons.append("crowd")
    if any(not h["crowd"] and h["rewritten_frac"] >= OVERLAP_FRAC and h["shared_px"] + h["newly_covered_px"]
           >= OVERLAP_PX for h in hits):
        reasons.append("overlap")
    return reasons, geo


def others_union(masks, aid, target):
    """Pixels the removal ring must keep: other non-crowd objects, except containers that hold at least
    CONTAINER_FRAC of the target's own pixels (a person seen through a vehicle window)."""
    out = torch.zeros_like(target)
    area = max(1, int(target.sum()))
    for k, m in masks.items():
        if k != aid and m["mask"] is not None and not m["crowd"]:
            if int((m["mask"] & target).sum()) < CONTAINER_FRAC * area:
                out |= m["mask"]
    return out


def instance_masks(coco, iid, device):
    out = {}
    for a in coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=None)):
        m = coco.annToMask(a) if a.get("segmentation") else None
        out[a["id"]] = {"ann": a["id"], "category": a["category_id"], "crowd": int(a["iscrowd"]),
                        "mask": None if m is None else torch.from_numpy(m).to(device).bool()}
    return out


# ------------------------------------------------------------------------------------------------ cohort
def guard(ids):
    _, test = fpn.registry()
    outside = [i for i in ids if i not in set(test)]
    if outside:
        raise SystemExit(f"IDs outside the 93-image development split: {outside}")
    registered = set(json.loads(mech.REGISTRATION.read_text())["image_ids"])
    if registered & set(ids):
        raise SystemExit("Development IDs overlap the registered 300-image cohort")
    return ids


def build_cohort(coco, ids, device):
    """Cohorts from saved baseline outcomes, exclusions and visible-fill flags from masks and rendering only."""
    rows = []
    for iid in ids:
        record = fpn.load_record(iid)
        cases = [o for o in record["objects"]
                 if o["group"] == "low_conf" and o["outcome"] in COHORTS]
        if not cases:
            continue
        _, image = fpn.image_input(coco, iid, device)
        shape = tuple(image.shape[-2:])
        masks = instance_masks(coco, iid, device)
        for obj in cases:
            aid = obj["ann_id"]
            own = masks.get(aid)
            others = [m for k, m in masks.items() if k != aid and m["mask"] is not None]
            mask = None if own is None else own["mask"]
            reasons, geo = exclusions(mask, obj["bbox"], others, shape)
            x1, y1, x2, y2 = obj["bbox"]
            row = {"image_id": iid, "ann_id": aid, "outcome": obj["outcome"], "bbox": obj["bbox"],
                   "center": [(x1 + x2) / 2, (y1 + y2) / 2], "baseline": obj["orig"],
                   "excluded": reasons, "geometry": geo}
            if "missing_mask" not in reasons:
                _, _, meta = render(image, mask, row["center"], others_union(masks, aid, mask))
                row["render"] = meta
                row["low_fill"] = max(meta["excess_fill_frac"].values()) <= LOW_FILL
            rows.append(row)
    return rows


# ------------------------------------------------------------------------------------------------ measurement
def fixed_metrics(run, trace, keys, anchor, box):
    gt = torch.as_tensor(box, dtype=torch.float64).view(1, 4)
    logit = [float(run.cls[l][k, pilot.PERSON]) for l, k in keys]
    ctr = [float(run.ctr[l][k, 0]) for l, k in keys]
    iou = [mech.iou1(trace.box_orig(l, k).double().cpu(), gt) for l, k in keys]
    return {"logit": float(np.mean(logit)), "ctr": float(np.mean(ctr)), "box_iou": float(np.mean(iou)),
            "anchor_logit": float(run.cls[anchor[0]][anchor[1], pilot.PERSON]),
            "per_key": {"logit": logit, "ctr": ctr, "box_iou": iou}}


def stage_rows(model, runs, arm_anns, keys, aid, before):
    rows = []
    for stim in STIMULI:
        for side in SIDES:
            recv, donor = (runs["identity"], runs[stim]) if side == "forward" else (runs[stim], runs["identity"])
            ground = arm_anns["identity" if side == "forward" else stim]
            start = before["identity" if side == "forward" else stim]
            run, _, states, maps = recv
            delta = zoom.c5_changes(model, run, states, donor[2], keys)
            modes = zoom.replay_levels(model, run, maps, keys, delta)
            if not modes["c5_full"]:
                continue
            locs = list(modes["c5_full"])
            teacher = torch.stack([modes["c5_full"][k] for k in locs])
            native = torch.stack([run.cls[l][k, pilot.PERSON] for l, k in locs])
            full_donor = torch.stack([donor[0].cls[l][k, pilot.PERSON] for l, k in locs])
            for name in STAGES:
                ov = modes[name]
                values = torch.stack([ov[k] for k in locs])
                tr = mech.replay(run, {k: {"cls": v} for k, v in ov.items()})
                if tr.box_ov or any(not torch.equal(a, b) for a, b in zip(tr.ctr_eff, run.ctr, strict=True)):
                    raise RuntimeError("Geometry or centerness changed")
                after = zoom.target(mech.match(tr, ground), aid)
                rows.append({"stimulus": stim, "side": side, "mode": name, "candidate_locations": len(locs),
                             "before_success": start["success"], "after_success": after["success"],
                             "after_score": after["score"],
                             "teacher_delta": (teacher - native).tolist(),
                             "replay_delta": (values - native).tolist(),
                             "donor_delta": (full_donor - native).tolist()})
    return rows


def prior_zoom(iid):
    p = PRIOR / "shards" / f"image_{iid}.json.gz"
    if not p.exists():
        return {}
    return {r["ann_id"]: r["zoom"] for r in pilot.read_gz(p)["native"]}


def measure(model, coco, device, iid, entries, panel_dir=None):
    saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    shape = tuple(image.shape[-2:])
    clean = zoom.capture(model, image)
    clean_match = mech.match(clean[1], anns)
    masks = instance_masks(coco, iid, device)
    prior = prior_zoom(iid)
    out = {"image_id": iid, "cases": [], "rows": [], "checks": defaultdict(int)}
    objects = {o["ann_id"]: o for o in saved["objects"]}
    for e in entries:
        aid, center = e["ann_id"], tuple(e["center"])
        mask = masks[aid]["mask"]
        protect = others_union(masks, aid, mask)
        arms, aux, meta = render(image, mask, center, protect)
        again, _, _ = render(image, mask, center, protect)
        if any(not torch.equal(arms[k], again[k]) for k in ARMS):
            raise RuntimeError("Rendering is not deterministic")
        if meta != e["render"]:
            raise RuntimeError("Rendering metadata differs from the prespecified cohort file")
        if (not meta["identity_outside_edit_exact"] or meta["identity_protected_max_abs"] > TOL_COMPOSITE
                or meta["duplicate_residual"] != 0):
            raise RuntimeError("Composite identity or duplicate check failed")
        out["checks"]["render_deterministic"] += 1
        anns_by_arm = arm_annotations(anns, aid, center, shape)
        # Annotation transform against the rendered mask: bounding box of the scaled soft mask at 0.5.
        ys, xs = torch.nonzero(aux["mask_s"] >= 0.5, as_tuple=True)
        observed = [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
        expected = target_box(anns_by_arm["person"], aid)
        ys0, xs0 = torch.nonzero(mask, as_tuple=True)
        raw = [float(xs0.min()), float(ys0.min()), float(xs0.max()) + 1, float(ys0.max()) + 1]
        box_err = max(abs(a - b) for a, b in zip(observed, scale_box(raw, center)))
        if box_err > TOL_BOX_PX:
            raise RuntimeError(f"Scaled mask box differs from the transformed box by {box_err:.3f} px")
        out["checks"]["box_transform"] += 1
        base_match = fpn.verify_base(clean_match, saved, "orig", clean_match["gt_ids"].index(aid), objects[aid])
        keys = mech.region_members(clean[1], tuple(base_match["key"]))
        runs = {"untouched": clean}
        for arm in ARMS[1:]:
            runs[arm] = zoom.capture(model, arms[arm])
            zoom.equal_grids(clean[0], runs[arm][0])
            out["checks"]["grid_equal"] += 1
        case = {"image_id": iid, "ann_id": aid, "outcome": e["outcome"], "low_fill": e["low_fill"],
                "keys": [list(k) for k in keys], "render": meta,
                "stimulus_sha256": {k: tensor_sha(v) for k, v in arms.items()},
                "mask_box_error_px": box_err, "annotation_box_vs_mask_box": [
                    a - b for a, b in zip(expected, scale_box(raw, center))], "arms": {}}
        for arm in ARMS:
            run, trace = runs[arm][0], runs[arm][1]
            box = target_box(anns_by_arm[arm], aid)
            t = zoom.target(mech.match(trace, anns_by_arm[arm]), aid)
            tp, fp = mech.counts(mech.match(trace, anns_by_arm[arm]), mech.OP)
            case["arms"][arm] = {**t, "recovered": int(t["success"]), "target_box": box,
                                 "image_tp": tp, "image_fp_descriptive": fp,
                                 **fixed_metrics(run, trace, keys, tuple(base_match["key"]), box)}
        if case["arms"]["untouched"]["key"] != base_match["key"]:
            raise RuntimeError("Untouched arm does not reproduce the baseline match")
        if aid in prior:
            same = {k: case["arms"]["native_zoom"][k] for k in ("matched", "key", "score", "success")}
            case["v1_native_zoom_equal"] = same == {k: prior[aid][k] for k in same}
            out["checks"]["v1_native_compared"] += 1
            out["checks"]["v1_native_equal"] += int(case["v1_native_zoom_equal"])
        before = {arm: case["arms"][arm] for arm in ("identity",) + STIMULI}
        for row in stage_rows(model, runs, anns_by_arm, keys, aid, before):
            out["rows"].append({"ann_id": aid, "outcome": e["outcome"], "low_fill": e["low_fill"],
                                "stimulus_recovered": case["arms"][row["stimulus"]]["recovered"], **row})
            out["checks"]["stage_rows"] += 1
        out["cases"].append(case)
        if panel_dir is not None:
            save_panel(panel_dir / f"image_{iid}_ann_{aid}.jpg", arms, aux, e, case)
        del runs
    out["checks"] = dict(out["checks"])
    return out


# ------------------------------------------------------------------------------------------------ panels
def save_panel(path, arms, aux, entry, case):
    x1, y1, x2, y2 = entry["bbox"]
    cx, cy = entry["center"]
    h, w = arms["untouched"].shape[-2:]
    half = 1.25 * max(x2 - x1, y2 - y1) * SCALE
    a, b = max(0, int(cx - half)), min(w, int(cx + half) + 1)
    c, d = max(0, int(cy - half)), min(h, int(cy + half) + 1)
    size = 220
    tiles = []
    fills = {"identity": (aux["alpha"], aux["hole"]), "person": (aux["alpha_s"], aux["hole"]),
             "context": (aux["alpha"], aux["hole_s"]), "both": (aux["alpha_s"], aux["hole_s"])}
    for arm in ARMS:
        img = arms[arm][:, c:d, a:b].clamp(0, 1)
        tiles.append((arm, img))
        if arm in fills:
            alpha, hole = fills[arm]
            vis = ((1 - alpha) * hole)[c:d, a:b]
            tint = img.clone()
            tint[0] = img[0] * (1 - vis) + vis
            tint[1] = img[1] * (1 - vis)
            tint[2] = img[2] * (1 - vis) + vis
            tiles.append((f"{arm}: fill", tint))
    pics = []
    for name, t in tiles:
        p = Image.fromarray((t.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
        p = p.resize((size, max(1, round(size * p.height / p.width))), Image.BILINEAR)
        canvas = Image.new("RGB", (size, p.height + 30), "white")
        canvas.paste(p, (0, 30))
        draw = ImageDraw.Draw(canvas)
        info = case["arms"].get(name.split(":")[0], {})
        label = name if ":" in name else f"{name} {info.get('score') or 0:.2f} ({info.get('logit', 0):+.2f})"
        if ":" in name:
            label += f" {entry['render']['visible_fill_frac'][name.split(':')[0]]:.2f}"
        draw.text((4, 8), label, fill="black")
        pics.append(canvas)
    cols = 4
    th = max(p.height for p in pics)
    sheet = Image.new("RGB", (cols * size, th * ((len(pics) + cols - 1) // cols)), "white")
    for i, p in enumerate(pics):
        sheet.paste(p, ((i % cols) * size, (i // cols) * th))
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=88)
    path.write_bytes(buf.getvalue())


# ------------------------------------------------------------------------------------------------ scoring
def ratio_ci(a, idx, den_col=-1):
    """a: per-image sums with the denominator in the last column; returns (estimate, [lo, hi]) per column."""
    t = a.sum(0)
    b = a[idx].sum(1)
    b = b[b[:, den_col] > 0]
    est = t[:-1] / t[den_col] if t[den_col] else np.full(a.shape[1] - 1, np.nan)
    lo, hi = np.percentile(b[:, :-1] / b[:, den_col:], (2.5, 97.5), axis=0) if len(b) else (est, est)
    return est, lo, hi


def arm_value(case, arm, metric):
    return float(case["arms"][arm][metric])


def contrast_table(cases_by_image, n, idx, weights):
    out = {}
    for metric in METRICS:
        a = np.zeros((n, 2))
        values = []
        for i, cases in cases_by_image.items():
            for c in cases:
                v = sum(w * arm_value(c, arm, metric) for arm, w in weights.items())
                a[i] += v, 1
                values.append(v)
        if not values:
            continue
        est, lo, hi = ratio_ci(a, idx)
        out[metric] = {"n": len(values), "mean": float(est[0]), "ci": [float(lo[0]), float(hi[0])],
                       "rms": float(np.sqrt(np.mean(np.square(values)))),
                       "nonzero": int(sum(v != 0 for v in values))}
    return out


def r2_table(rows, n, idx):
    a = np.zeros((n, 6))
    for i, r in rows:
        t, v, d = (np.asarray(r[k]) for k in ("teacher_delta", "replay_delta", "donor_delta"))
        a[i, 0] += np.square(t - v).sum()
        a[i, 1] += np.square(t).sum()
        a[i, 2] += np.square((t - t.mean()) - (v - v.mean())).sum()
        a[i, 3] += np.square(t - t.mean()).sum()
        a[i, 4] += np.square(d - t).sum()
        a[i, 5] += np.square(d).sum()
    t = a.sum(0)
    b = a[idx].sum(1)
    out = {}
    for name, (num, den) in {"pooled": (0, 1), "within_case": (2, 3), "c5_vs_native": (4, 5)}.items():
        ok = b[:, den] > 0
        out[name] = {"r2": float(1 - t[num] / t[den]) if t[den] else None,
                     "ci": np.percentile(1 - b[ok, num] / b[ok, den], (2.5, 97.5)).tolist() if ok.any() else None}
    out["teacher_rms"] = float(np.sqrt(t[1] / max(1, sum(len(r["teacher_delta"]) for _, r in rows))))
    return out


def score(records, cohort):
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (N_BOOT, n))
    result = {"cohort": {}, "contrasts": {}, "discrepancies": {}, "arms": {}, "stages": [], "checks": {}}
    for g in COHORTS:
        rows = [r for r in cohort if r["outcome"] == g]
        reasons = defaultdict(int)
        for r in rows:
            if r["excluded"]:
                reasons[r["excluded"][0]] += 1
        result["cohort"][g] = {"saved": len(rows), "eligible": sum(not r["excluded"] for r in rows),
                               "excluded_first_reason": dict(reasons),
                               "excluded_any_reason": {k: sum(k in r["excluded"] for r in rows)
                                                       for k in ("missing_mask", "crop", "crowd", "overlap")},
                               "low_fill": sum(bool(r.get("low_fill")) and not r["excluded"] for r in rows)}
    for subset in ("all", "low_fill"):
        for g in COHORTS:
            by_image = {i: [c for c in rec["cases"] if c["outcome"] == g and (subset == "all" or c["low_fill"])]
                        for i, rec in enumerate(records)}
            label = f"{g}/{subset}"
            result["contrasts"][label] = {k: contrast_table(by_image, n, idx, w) for k, w in CONTRASTS.items()}
            result["discrepancies"][label] = {k: contrast_table(by_image, n, idx, w) for k, w in DISCREPANCIES.items()}
            flips = {}
            for k, w in DISCREPANCIES.items():
                a, b = [arm for arm, s in w.items() if s > 0][0], [arm for arm, s in w.items() if s < 0][0]
                flips[k] = sum(c["arms"][a]["recovered"] != c["arms"][b]["recovered"]
                               for cs in by_image.values() for c in cs)
            result["discrepancies"][label]["_flips"] = flips
            arms = {}
            for arm in ARMS:
                cs = [c for v in by_image.values() for c in v]
                if cs:
                    arms[arm] = {"n": len(cs), "recovered": sum(c["arms"][arm]["recovered"] for c in cs),
                                 "matched": sum(c["arms"][arm]["matched"] for c in cs),
                                 "logit": float(np.mean([c["arms"][arm]["logit"] for c in cs])),
                                 "visible_fill_frac_median": float(np.median([
                                     c["render"]["visible_fill_frac"][arm] for c in cs]))
                                 if arm in COMPOSITES else None}
            result["arms"][label] = arms
    groups = defaultdict(list)
    for i, rec in enumerate(records):
        for r in rec["rows"]:
            groups[r["outcome"], r["stimulus"], r["side"], r["mode"], "all"].append((i, r))
            if r["stimulus_recovered"]:
                groups[r["outcome"], r["stimulus"], r["side"], r["mode"], "recovered_only"].append((i, r))
    for (g, stim, side, mode, subset), rows in sorted(groups.items()):
        changed = sum(r["before_success"] != r["after_success"] for _, r in rows)
        result["stages"].append({"outcome": g, "stimulus": stim, "side": side, "mode": mode, "subset": subset,
                                 "n": len(rows), "threshold_changes": changed,
                                 "after_success": sum(r["after_success"] for _, r in rows),
                                 "before_success": sum(r["before_success"] for _, r in rows),
                                 **r2_table(rows, n, idx)})
    checks = defaultdict(int)
    for rec in records:
        for k, v in rec["checks"].items():
            checks[k] += v
    result["checks"] = dict(checks)
    result["fp_policy"] = ("Image-level false positives use each arm's transformed person annotations with the "
                           "pilot greedy matcher and crowd rule. Edited occlusion and clipped boxes make them "
                           "descriptive only.")
    result["fp_descriptive"] = {arm: int(sum(c["arms"][arm]["image_fp_descriptive"]
                                             for rec in records for c in rec["cases"])) for arm in ARMS}
    return result


# ------------------------------------------------------------------------------------------------ report
def fmt_ci(r, pct=False):
    if r is None:
        return "—"
    m, (lo, hi) = r["mean"], r["ci"]
    if pct:
        return f"{m:+.1%} [{lo:+.1%}, {hi:+.1%}]"
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def verdict(r):
    lo, hi = r["ci"]
    return "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"


def write_report(out, result, man):
    L = ["# FCOS person versus context on a fixed canvas", "",
         f"Development replay on {len(man['image_ids'])} images from the 93-image FCOS split, frozen pretrained "
         f"weights, {SCALE:.2f}× about the target box center. Composites remove the target with a "
         f"{DILATE_PX}-px dilated COCO mask, fill the hole with `{FILL_RULE}`, and paste the person with a "
         f"Gaussian feather (σ = {FEATHER_SIGMA} px, radius {FEATHER_RADIUS}). Recovery is the same annotation "
         "matched at score ≥ 0.50 and IoU ≥ 0.50; missing matches stay in the denominator. Logits are means over "
         "candidate locations fixed from the untouched run. Intervals are paired 95% image bootstraps.", "",
         "## Cohort and exclusions", "",
         "| Cohort | Saved | Eligible | Missing mask | Crop | Crowd | Overlap | Low-fill subgroup |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g, c in result["cohort"].items():
        e = c["excluded_first_reason"]
        L.append(f"| {g} | {c['saved']} | {c['eligible']} | {e.get('missing_mask', 0)} | {e.get('crop', 0)} | "
                 f"{e.get('crowd', 0)} | {e.get('overlap', 0)} | {c['low_fill']} |")
    L += ["", f"Exclusions count the first failing rule in the order shown. Overlap means another non-crowd object "
          f"(any category) has ≥ {OVERLAP_FRAC:.0%} and ≥ {OVERLAP_PX} px of its mask shared with the target or "
          f"newly covered by the {SCALE:.2f}× target mask. Crowd means ≥ {CROWD_FRAC:.0%} of the target mask lies "
          "inside a crowd region. These thresholds were set from mask geometry before any new detector output. "
          "The removal ring never erases another object's pixels. The context arm necessarily reveals a band of "
          f"fill around the original-size person, so the low-fill subgroup bounds fill revealed beyond the identity "
          f"composite at ≤ {LOW_FILL:.0%} of the target mask area in every stimulus.", "",
          "## Arms", "", "| Cohort | Arm | Recovered | Matched | Mean logit | Median visible fill |",
          "| --- | --- | ---: | ---: | ---: | ---: |"]
    for g in COHORTS:
        for arm, r in result["arms"].get(f"{g}/all", {}).items():
            fill_text = "—" if r["visible_fill_frac_median"] is None else f"{r['visible_fill_frac_median']:.2f}"
            L.append(f"| {g} | {arm} | {r['recovered']}/{r['n']} | {r['matched']}/{r['n']} | "
                     f"{r['logit']:+.3f} | {fill_text} |")
    for subset in ("all", "low_fill"):
        L += ["", f"## 2×2 contrasts ({'all eligible cases' if subset == 'all' else 'low-fill sensitivity'})", "",
              "| Cohort | Contrast | n | Recovery | Mean logit | Anchor logit | Centerness | Box IoU |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for g in COHORTS:
            for k, r in result["contrasts"][f"{g}/{subset}"].items():
                if not r:
                    continue
                L.append(f"| {g} | {k} | {r['recovered']['n']} | {fmt_ci(r['recovered'], True)} | "
                         f"{fmt_ci(r['logit'])} | {fmt_ci(r['anchor_logit'])} | {fmt_ci(r['ctr'])} | "
                         f"{fmt_ci(r['box_iou'])} |")
        L += ["", "Control discrepancies on the same cases:", "",
              "| Cohort | Discrepancy | Recovery | Flips | Mean logit | Logit RMS | Joint-effect RMS | Large |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        for g in COHORTS:
            d = result["discrepancies"][f"{g}/{subset}"]
            joint = result["contrasts"][f"{g}/{subset}"].get("joint", {}).get("logit")
            for k in DISCREPANCIES:
                r = d.get(k)
                if not r:
                    continue
                flips, n = d["_flips"][k], r["recovered"]["n"]
                big = joint is not None and (r["logit"]["rms"] >= DISCREPANCY_RATIO * joint["rms"]
                                             or flips >= DISCREPANCY_FLIPS * n)
                L.append(f"| {g} | {k} | {fmt_ci(r['recovered'], True)} | {flips}/{n} | {fmt_ci(r['logit'])} | "
                         f"{r['logit']['rms']:.3f} | {joint['rms'] if joint else float('nan'):.3f} | "
                         f"{'yes' if big else 'no'} |")
    L += ["", f"A discrepancy is flagged large when its case RMS is ≥ {DISCREPANCY_RATIO} × the joint-effect RMS "
          f"or it flips ≥ {DISCREPANCY_FLIPS:.0%} of threshold outcomes. A large identity discrepancy means the "
          "composite baseline is itself an intervention; a large composite-versus-native gap means the 2×2 does "
          "not reproduce native zoom, so its person/context split describes the composite stimulus only.", "",
          "## Backbone trace", "",
          "Native-index transplants on the unchanged grid. Forward: identity composite recipient, stimulus donor. "
          "Reverse: stimulus recipient, identity donor. B0 is the local C4 input to layer4; B1–B3 are local block "
          "outputs; C5 full is the reference. Recipient GroupNorm moments, boxes, centerness and nonselected "
          "logits stay fixed. Only P3/P4 candidates are replayed. R² is relative to the stimulus's own full C5 "
          f"transfer; the bar is {R2_BAR}. C5 → native is the full transfer's fidelity to the stimulus's native "
          "logit change on the same candidates.", "",
          "Changes list threshold-outcome changes for B0/B1/B2/B3/C5 full. Pooled R² for B1–B3 is shown without "
          "intervals; score.json holds every interval.", ""]
    f2 = lambda r: "—" if r["r2"] is None else (f"{r['r2']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
                                               if r["ci"] else f"{r['r2']:+.3f}")
    f1 = lambda r: "—" if r["r2"] is None else f"{r['r2']:+.3f}"
    table = {(s["outcome"], s["subset"], s["stimulus"], s["side"], s["mode"]): s for s in result["stages"]}
    for subset, title in (("all", "All eligible cases with P3/P4 candidates"),
                          ("recovered_only", "Conditional subgroup: cases the stimulus itself recovered")):
        L += [f"**{title}.**", "",
              "| Cohort | Stimulus | Direction | n | B0 R² | B0 within-case | B1 | B2 | B3 | Changes | "
              "Teacher RMS | C5 → native R² |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
        for g in COHORTS:
            for stim in STIMULI:
                for side in SIDES:
                    row = {m: table.get((g, subset, stim, side, m)) for m in STAGES}
                    if row["c5_full"] is None:
                        continue
                    b0 = row["b0_local"]
                    changes = "/".join(str(row[m]["threshold_changes"]) for m in
                                       ("b0_local", "b1_local", "b2_local", "b3_local", "c5_full"))
                    L.append(f"| {g} | {stim} | {side} | {b0['n']} | {f2(b0['pooled'])} | "
                             f"{f1(b0['within_case'])} | {f1(row['b1_local']['pooled'])} | "
                             f"{f1(row['b2_local']['pooled'])} | {f1(row['b3_local']['pooled'])} | {changes} | "
                             f"{b0['teacher_rms']:.3f} | {f2(row['c5_full']['c5_vs_native'])} |")
        L.append("")
    L += ["", "## Answers", ""] + answers(result) + [
        "", f"Image-level false positives are descriptive: {result['fp_policy']} Totals over cases by arm: "
        f"`{json.dumps(result['fp_descriptive'])}`.",
        f"Checks: `{json.dumps(result['checks'])}`."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def answers(result):
    lines = []
    for g in COHORTS:
        c = result["contrasts"].get(f"{g}/all", {})
        if not c:
            continue
        p, q, j, x = (c[k] for k in ("person (context original)", "context (person original)", "joint",
                                     "interaction"))
        qz = c["context (person enlarged)"]
        if not p:
            continue
        lines.append(f"- **{g}, person enlargement alone:** recovery {fmt_ci(p['recovered'], True)} "
                     f"({verdict(p['recovered'])}); logit {fmt_ci(p['logit'])} ({verdict(p['logit'])}).")
        lines.append(f"- **{g}, context alone and interaction:** context recovery {fmt_ci(q['recovered'], True)}, "
                     f"logit {fmt_ci(q['logit'])} ({verdict(q['logit'])}); interaction logit "
                     f"{fmt_ci(x['logit'])} ({verdict(x['logit'])}), interaction recovery {fmt_ci(x['recovered'], True)}; "
                     f"context with the person enlarged: recovery {fmt_ci(qz['recovered'], True)}, logit "
                     f"{fmt_ci(qz['logit'])}; joint logit {fmt_ci(j['logit'])}.")
        for stim in STIMULI:
            parts = []
            for side in SIDES:
                s = next((s for s in result["stages"] if (s["outcome"], s["stimulus"], s["side"], s["mode"],
                          s["subset"]) == (g, stim, side, "b0_local", "all")), None)
                full = next((s for s in result["stages"] if (s["outcome"], s["stimulus"], s["side"], s["mode"],
                             s["subset"]) == (g, stim, side, "c5_full", "all")), None)
                if s is None or s["pooled"]["r2"] is None:
                    continue
                meets = s["pooled"]["r2"] >= R2_BAR
                parts.append(f"{side} B0 R² {s['pooled']['r2']:+.3f} (within-case "
                             f"{s['within_case']['r2'] if s['within_case']['r2'] is not None else float('nan'):+.3f}, "
                             f"{'meets' if meets else 'below'} {R2_BAR}), C5 → native "
                             f"{full['c5_vs_native']['r2'] if full and full['c5_vs_native']['r2'] is not None else float('nan'):+.3f}, "
                             f"teacher RMS {s['teacher_rms']:.3f}")
            if parts:
                lines.append(f"- **{g}, {stim} in local C4 replay:** " + "; ".join(parts) + ".")
    lines.append("")
    lines.append("Verdicts are mechanical readings of the 95% intervals. A B0 fit is only interpretable when the "
                 "stimulus moves the logits (teacher RMS) and the full C5 transfer reproduces the native change.")
    return lines


# ------------------------------------------------------------------------------------------------ checks
def synthetic_checks():
    zoom.synthetic_checks()
    d = torch.float64
    h, w = 64, 80
    y, x = torch.meshgrid(torch.arange(h, dtype=d), torch.arange(w, dtype=d), indexing="ij")
    image = torch.stack((0.1 + 0.002 * x, 0.2 + 0.003 * y, 0.5 + 0.001 * (x + y)))
    mask = torch.zeros(h, w, dtype=torch.bool)
    mask[22:42, 32:46] = True
    image[:, mask] = torch.tensor([1.0, 0.0, 0.0], dtype=d)[:, None]       # a pure red "person"
    center = (39.0, 32.0)
    arms, aux, meta = render(image, mask, center)
    again, _, _ = render(image, mask, center)
    assert all(torch.equal(arms[k], again[k]) for k in ARMS), "rendering not deterministic"
    # Fill leaves unmasked pixels exactly and stays inside the visible range.
    removal = dilate(mask)
    plate = fill(image, removal)
    assert torch.equal(plate[:, ~removal], image[:, ~removal])
    vis = image[:, ~removal]
    assert bool((plate[:, removal] >= vis.min(1).values[:, None] - 1e-12).all())
    assert bool((plate[:, removal] <= vis.max(1).values[:, None] + 1e-12).all())
    assert float(plate[0, mask].max()) < 0.5, "fill drew target pixels"
    # Identity coordinates and composite algebra with an oracle plate (fill = original pixels).
    assert meta["identity_outside_edit_exact"] and meta["identity_protected_max_abs"] <= TOL_COMPOSITE
    alpha = aux["alpha"]
    assert float((alpha * (~removal)).abs().max()) == 0, "feather leaves the removal region"
    oracle_id = composite(image, alpha, image)
    torch.testing.assert_close(oracle_id, image, atol=TOL_SYNTHETIC, rtol=0)
    fg_s, a_s = zoom.warp(image, center, SCALE)[0], zoom.warp(alpha[None], center, SCALE)[0][0]
    torch.testing.assert_close(composite(fg_s, a_s, fg_s), arms["native_zoom"], atol=TOL_SYNTHETIC, rtol=0)
    # No second copy of the target in the context-only arm: red pixels only under the original-scale alpha.
    red = (arms["context"][0] > 0.6) & (arms["context"][1] < 0.3)
    assert not bool((red & (alpha == 0)).any()), "context arm duplicated the target"
    assert meta["duplicate_residual"] == 0
    red_p = (arms["person"][0] > 0.6) & (arms["person"][1] < 0.3)
    assert not bool((red_p & (aux["alpha_s"] == 0)).any()), "person arm left the original target visible"
    assert meta["visible_fill_frac"]["context"] > meta["visible_fill_frac"]["identity"]
    # Annotation transforms: the enlarged target box equals the scaled mask's box; context keeps the target box.
    anns = [{"ann": 1, "bbox": [32.0, 22.0, 46.0, 42.0], "crowd": 0},
            {"ann": 2, "bbox": [0.0, 0.0, 10.0, 10.0], "crowd": 0},
            {"ann": 3, "bbox": [70.0, 50.0, 80.0, 64.0], "crowd": 0}]
    by_arm = arm_annotations(anns, 1, center, (h, w))
    assert target_box(by_arm["identity"], 1) == anns[0]["bbox"]
    assert target_box(by_arm["context"], 1) == anns[0]["bbox"]
    assert target_box(by_arm["person"], 1) == target_box(by_arm["both"], 1) == scale_box(anns[0]["bbox"], center)
    assert by_arm["person"][1] == anns[1] and by_arm["context"][1]["bbox"] != anns[1]["bbox"]
    ys, xs = torch.nonzero(aux["mask_s"] >= 0.5, as_tuple=True)
    got = [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
    assert max(abs(a - b) for a, b in zip(got, scale_box(anns[0]["bbox"], center))) <= TOL_BOX_PX
    # Exclusions: an overlapping second person, a crowd region, a crop near the border and a missing mask.
    other = torch.zeros(h, w, dtype=torch.bool)
    other[30:50, 40:60] = True
    reasons, _ = exclusions(mask, anns[0]["bbox"], [{"ann": 9, "category": 1, "crowd": 0, "mask": other}], (h, w))
    assert reasons == ["overlap"], reasons
    far = torch.zeros(h, w, dtype=torch.bool)
    far[0:6, 70:80] = True
    assert exclusions(mask, anns[0]["bbox"], [{"ann": 9, "category": 1, "crowd": 0, "mask": far}], (h, w))[0] == []
    assert exclusions(mask, anns[0]["bbox"], [{"ann": 9, "category": 1, "crowd": 1, "mask": other}],
                      (h, w))[0] == ["crowd"]
    # A container that encloses the target (a person seen through a bus window) is barely rewritten.
    box_mask = torch.zeros(h, w, dtype=torch.bool)
    box_mask[2:64, 4:80] = True
    assert exclusions(mask, anns[0]["bbox"], [{"ann": 9, "category": 6, "crowd": 0, "mask": box_mask}],
                      (h, w))[0] == []
    # An adjacent neighbour keeps its own pixels: the removal ring stops at its mask.
    side = torch.zeros(h, w, dtype=torch.bool)
    side[22:42, 46:52] = True
    scene = image.clone()
    scene[:, side] = torch.tensor([0.0, 1.0, 0.0], dtype=d)[:, None]
    arms_n, _, _ = render(scene, mask, center, side)
    torch.testing.assert_close(arms_n["identity"][:, side], scene[:, side], atol=TOL_SYNTHETIC, rtol=0)
    assert not torch.equal(render(scene, mask, center)[0]["identity"][:, side], scene[:, side])
    edge = torch.zeros(h, w, dtype=torch.bool)
    edge[2:30, 70:79] = True
    assert exclusions(edge, [70.0, 2.0, 79.0, 30.0], [], (h, w))[0] == ["crop"]
    assert exclusions(None, anns[0]["bbox"], [], (h, w))[0] == ["missing_mask"]
    return {"tolerance_synthetic": TOL_SYNTHETIC, "tolerance_composite": TOL_COMPOSITE,
            "tolerance_box_px": TOL_BOX_PX, "passed": True}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="first N development images in registry order")
    ap.add_argument("--ids", type=int, nargs="+", help="explicit development image IDs")
    ap.add_argument("--panels", type=int, default=12, help="save panels for the first N eligible cases (-1 = all)")
    ap.add_argument("--test", action="store_true", help="run synthetic checks only")
    args = ap.parse_args()
    synth = synthetic_checks()
    print("Synthetic checks passed", flush=True)
    if args.test:
        return
    if not args.tag:
        raise SystemExit("--tag is required for a run")
    _, ids = fpn.registry()
    ids = guard(args.ids if args.ids else ids[:args.limit])
    if not ids:
        raise SystemExit("No images selected")
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    out = OUT / args.tag
    files = (__file__, zoom.__file__, gn.__file__, tower.__file__, routing.__file__)
    man = {"image_ids": ids, "device": str(device), "scale": SCALE,
           "torch": torch.__version__, "cuda": torch.version.cuda,
           "rendering": {"dilate_px": DILATE_PX, "dilate_shape": "square", "feather_sigma": FEATHER_SIGMA,
                         "feather_radius": FEATHER_RADIUS, "fill": FILL_RULE, "resampling": "zoom.warp bilinear, "
                         "align_corners=False, border padding; round trips restore unsupported pixels"},
           "exclusions": {"order": ["missing_mask", "crop", "crowd", "overlap"], "overlap_frac": OVERLAP_FRAC,
                          "overlap_px": OVERLAP_PX, "low_fill": LOW_FILL},
           "reading": {"r2_bar": R2_BAR, "discrepancy_ratio": DISCREPANCY_RATIO,
                       "discrepancy_flips": DISCREPANCY_FLIPS, "bootstrap": N_BOOT, "seed": fpn.SEED},
           "synthetic": synth,
           "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f)) for f in files}},
           "weights_sha256": pilot.sha(pilot.CHECKPOINT), "source_sha256": digest_of_shards(fpn.SOURCE),
           "prior_v1_score_sha256": pilot.sha(PRIOR / "score.json")}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    # Cohort, exclusions and low-fill flags are fixed from saved outcomes, masks and rendering before any model run.
    cohort_path = out / "cohort.json"
    with torch.inference_mode():
        cohort = build_cohort(coco, ids, device)
    if cohort_path.exists():
        if json.loads(cohort_path.read_text())["cases"] != json.loads(json.dumps(cohort)):
            raise SystemExit("Cohort differs from the saved prespecification")
    else:
        pilot.write_new(cohort_path, {"manifest_sha256": pilot.sha(path), "cases": cohort})
    eligible = defaultdict(list)
    for r in cohort:
        if not r["excluded"]:
            eligible[r["image_id"]].append(r)
    print(f"Cohort: {len(cohort)} saved cases, {sum(map(len, eligible.values()))} eligible", flush=True)
    model = pilot.load_model(device, mech.FLOOR)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records, panels_left = [], (10 ** 9 if args.panels < 0 else args.panels)
    start = time.time()
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            r = pilot.read_gz(p)
        else:
            panel_dir = out / "panels" if panels_left > 0 else None
            with torch.inference_mode():
                r = measure(model, coco, device, iid, eligible.get(iid, []), panel_dir)
            panels_left -= len(r["cases"])
            pilot.write_gz(p, r)
        records.append(r)
        print(f"[{i}/{len(ids)}] image {iid}: {len(r['cases'])} cases, {time.time() - start:.0f}s", flush=True)
    result = score(records, cohort)
    write_report(out, result, man)
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(path),
                                         "cohort_sha256": pilot.sha(cohort_path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    main()
