"""Cross FCOS fixed-canvas zoom (1.00x, 1.20x) with a 3x3 grid of small input translations.

Development test of robustness across nearby placements. The same 93 development images, frozen pretrained FCOS
and the saved resize-only and neither-recovered low-confidence cohorts are used. Translations are -8, 0 and +8 px
per axis in FCOS's resized input coordinates, converted to source pixels with the actual transform dimensions.
Each arm is one bilinear affine resampling of the original image (border fill) on the unchanged canvas, so input,
padding, pyramid grids and anchors are identical across arms. The 1.00x zero-shift arm is the untouched image.
Eligibility is decided from baseline boxes, baseline candidate cells and transform geometry before any new score
is measured, with one rule across all 18 arms. Readouts keep the original fixed candidate cells and their
spatially corresponding (mapped) cells and neighborhoods distinct. The `c4` stage is a gated diagnostic replay of
native-index C4 swaps at three prespecified offsets.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw
from scipy import stats as sstats
from torch.nn import functional as F

import fcos_aug_pilot as pilot
import fcos_c5_routing as routing
import fcos_fixed_canvas_zoom as fcz
import fcos_fpn_direction as fpn
import fcos_fpn_groupnorm as gn
import fcos_mechanism as mech
import fcos_tower_replay as tower
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_scale_shift_grid"
ZOOM_V1 = fcz.OUT / "v1"
PERSON = pilot.PERSON
COHORTS = ("resize_only", "neither")
SCALES = (1.0, fcz.SCALE)
OFFSETS = (-8, 0, 8)                                       # resized-input pixels per axis
SHIFTS = tuple((dx, dy) for dy in OFFSETS for dx in OFFSETS)
ZERO = SHIFTS.index((0, 0))
ARMS = tuple((s, dx, dy) for s in SCALES for dx, dy in SHIFTS)
NBHD = 1                                                   # corresponding neighborhood: 3x3 cells per mapped member
MOST = 5                                                   # "benefits at most offsets": at least 5 of 9
GATE = 0.5                                                 # C4 replay gate: interaction RMS / |mean scale effect|
GATE_COHORT, GATE_MEASURE = "resize_only", "mapped"
C4_SHIFTS = ((0, 0), (-8, 0), (8, 0))                      # prespecified C4 replay offsets
STRIDE_SHIFT = (32, -32)                                   # integer-stride tensor shift (x, y), one C5 cell
STRIDE_MARGIN = 96                                         # interior: input px from any fill, padding or edge
BOOT = 5000
MEASURES = ("success", "fixed", "mapped", "nbhd")


# ------------------------------------------------------------------------------------------------ geometry
class Geometry:
    """Arm (scale, dx, dy) maps a source point p to c + s (p - c) + t; t is (dx, dy) input px in source units.
    Scale-1 arms ignore the person center, so they are shared by every person in an image."""

    def __init__(self, run, center):
        self.h, self.w = run.orig_hw
        self.ry, self.rx = run.ratio()
        self.input_hw, self.shapes = run.input_hw, run.shapes
        self.spacing = [run.spacing_orig(l) for l in range(run.L)]       # (x, y) source px per cell
        self.stride = list(run.stride)                                    # (y, x) input px per cell
        self.center = center

    @staticmethod
    def identity(arm):
        return arm[0] == 1 and arm[1] == 0 and arm[2] == 0

    def params(self, arm):
        s, dx, dy = arm
        return s, (0.0, 0.0) if s == 1 else self.center, (dx * self.rx, dy * self.ry)

    def forward(self, arm, x, y):
        s, (cx, cy), (tx, ty) = self.params(arm)
        return cx + s * (x - cx) + tx, cy + s * (y - cy) + ty

    def inverse(self, arm, x, y):
        s, (cx, cy), (tx, ty) = self.params(arm)
        return cx + (x - tx - cx) / s, cy + (y - ty - cy) / s

    def map_cell(self, arm, gy, gx, stride):
        """Nearest cell to the mapped anchor, computed in input px so scale-1 shifts stay exact integers.
        A half-cell tie (P4 at 8 px) rounds up: +8 moves one P4 cell, -8 keeps the cell."""
        s, dx, dy = arm
        sy, sx = stride
        x, y = gx * sx, gy * sy
        if s == 1:
            x, y = x + dx, y + dy
        else:
            cx, cy = self.center[0] / self.rx, self.center[1] / self.ry
            x, y = cx + s * (x - cx) + dx, cy + s * (y - cy) + dy
        return math.floor(y / sy + 0.5), math.floor(x / sx + 0.5)

    def mapped(self, arm, l, loc):
        gy, gx = divmod(int(loc), self.shapes[l][1])
        return self.map_cell(arm, gy, gx, self.stride[l])

    def supported(self, arm, l, gy, gx):
        """In the grid, inside the unpadded image, and sampled from inside the source pixel-center hull."""
        h, w = self.shapes[l]
        if not (0 <= gy < h and 0 <= gx < w):
            return False
        sx, sy = self.spacing[l]
        if gx * sx >= self.w or gy * sy >= self.h:
            return False
        if self.identity(arm):
            return True
        x, y = self.inverse(arm, gx * sx, gy * sy)
        return 0.5 <= x <= self.w - 0.5 and 0.5 <= y <= self.h - 0.5

    def box(self, arm, b):
        x1, y1 = self.forward(arm, b[0], b[1])
        x2, y2 = self.forward(arm, b[2], b[3])
        return x1, y1, x2, y2


def neighborhood(geo, arm, members):
    keys, mapped = set(), []
    for l, loc in members:
        my, mx = geo.mapped(arm, l, loc)
        mapped.append((l, my, mx))
        keys.update((l, my + i, mx + j) for i in range(-NBHD, NBHD + 1) for j in range(-NBHD, NBHD + 1))
    return mapped, sorted(keys)


def eligibility(geo, box, members):
    """One rule over all 18 arms, from baseline geometry only."""
    reasons = Counter()
    for arm in ARMS:
        x1, y1, x2, y2 = geo.box(arm, box)
        if x1 < 0 or y1 < 0 or x2 > geo.w or y2 > geo.h:
            reasons["target_crop"] += 1
            if arm == (SCALES[1], 0, 0):
                reasons["already_cropped_in_zoom_v1"] = 1
        if any(not geo.supported(arm, l, *divmod(loc, geo.shapes[l][1])) for l, loc in members):
            reasons["fixed_cell_support"] += 1
        _, cells = neighborhood(geo, arm, members)
        if any(not geo.supported(arm, l, y, x) for l, y, x in cells):
            reasons["mapped_neighborhood_support"] += 1
    return dict(reasons)


# ------------------------------------------------------------------------------------------------ rendering
def warp(image, center, scale, shift):
    """fcz.warp plus a translation; with shift (0, 0) the arithmetic is identical to fcz.warp."""
    h, w = image.shape[-2:]
    cx, cy = center
    tx, ty = shift
    y, x = torch.meshgrid(torch.arange(h, device=image.device, dtype=image.dtype) + 0.5,
                          torch.arange(w, device=image.device, dtype=image.dtype) + 0.5, indexing="ij")
    x, y = cx + (x - tx - cx) / scale, cy + (y - ty - cy) / scale
    grid = torch.stack((2 * x / w - 1, 2 * y / h - 1), dim=-1)
    out = F.grid_sample(image[None], grid[None], align_corners=False, padding_mode="border")[0]
    valid = (x >= 0.5) & (x <= w - 0.5) & (y >= 0.5) & (y <= h - 0.5)
    return out, valid


def render(image, geo, arm):
    if geo.identity(arm):
        return image, torch.ones(image.shape[-2:], dtype=torch.bool, device=image.device)
    s, c, t = geo.params(arm)
    return warp(image, c, s, t)


def transform_anns(anns, geo, arm):
    if geo.identity(arm):
        return anns
    out = []
    for a in anns:
        x1, y1, x2, y2 = geo.box(arm, a["bbox"])
        x1, x2 = [min(geo.w, max(0, v)) for v in (x1, x2)]
        y1, y2 = [min(geo.h, max(0, v)) for v in (y1, y2)]
        if x2 > x1 and y2 > y1:
            out.append({**a, "bbox": [x1, y1, x2, y2]})
    return out


# ------------------------------------------------------------------------------------------------ model runs
def run_arm(model, image, base):
    run = mech.forward(model, image, "orig", 1.0, with_model_ref=False)
    trace = mech.replay(run)
    if not mech.exact_equal(trace.outputs(), run.native):
        raise RuntimeError("Native replay differs")
    if base is not None:
        fcz.equal_grids(base, run)
    return run, trace


def cell_info(trace, m, l, loc, gbox):
    st = trace.stage(l, loc)
    info = {"level": l, "loc": int(loc), "logit": float(trace.cls_eff[l][loc, PERSON]),
            "ctr": float(trace.ctr_eff[l][loc, 0]), "score": st["score"],
            "iou": mech.iou1(trace.box_orig(l, loc), gbox), "stage": st["stage"]}
    if st["stage"] == "final":
        d = m["keys"].index((l, int(loc)))
        info["assigned_ann"] = m["gt_ids"][m["d2g"][d]] if m["d2g"][d] >= 0 else None
    return info


def readout(trace, anns, aid, geo, arm, members):
    m = mech.match(trace, anns)
    gi = m["gt_ids"].index(aid)
    tgt = mech.target(m, gi)
    gbox = m["gt_boxes"][gi]
    mapped, cells = neighborhood(geo, arm, members)
    mapped_keys = [(l, y * geo.shapes[l][1] + x) for l, y, x in mapped]
    nb = [(l, y * geo.shapes[l][1] + x) for l, y, x in cells]
    logits = [float(trace.cls_eff[l][k, PERSON]) for l, k in nb]
    best = int(np.argmax(logits))
    rec = {"arm": list(arm), "target": tgt,
           "fixed": [cell_info(trace, m, l, k, gbox) for l, k in members],
           "mapped": [cell_info(trace, m, l, k, gbox) for l, k in mapped_keys],
           "nbhd": {"cells": len(nb), "mean_logit": float(np.mean(logits)),
                    "best": cell_info(trace, m, *nb[best], gbox)}}
    if tgt["matched"]:
        key = tuple(tgt["key"])
        rec["winner"] = {**cell_info(trace, m, *key, gbox), "in_fixed": key in members,
                         "in_mapped": key in mapped_keys, "in_nbhd": key in nb, "is_nbhd_best": key == nb[best]}
    rec["fixed_mean"] = float(np.mean([c["logit"] for c in rec["fixed"]]))
    rec["mapped_mean"] = float(np.mean([c["logit"] for c in rec["mapped"]]))
    rec["nbhd_max"] = logits[best]
    return rec


# ------------------------------------------------------------------------------------------------ index controls
def shift_tensor(t, dx, dy):
    out = torch.zeros_like(t)
    h, w = t.shape[-2:]
    out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        t[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def direct(model, tensor):
    c4 = []
    hook = model.backbone.body.layer4.register_forward_pre_hook(lambda _m, a: c4.append(a[0]))
    try:
        feats = list(model.backbone(tensor).values())
    finally:
        hook.remove()
    cls = model.head(feats)["cls_logits"][0, :, PERSON]
    sizes = [f.shape[-2] * f.shape[-1] for f in feats]
    maps = [c.view(f.shape[-2:]) for c, f in zip(cls.split(sizes), feats, strict=True)]
    return c4[0][0], maps


def offset_profile(a, b, interior, pred, alternatives):
    """RMS of b[g + o] - a[g] over interior cells g for each candidate offset o (dy, dx); same cells for all o."""
    h, w = a.shape[-2:]
    cells = torch.nonzero(interior)
    offs = [pred] + [o for o in alternatives if o != pred]
    ok = torch.ones(len(cells), dtype=torch.bool, device=cells.device)
    for oy, ox in offs:
        ok &= (cells[:, 0] + oy >= 0) & (cells[:, 0] + oy < h) & (cells[:, 1] + ox >= 0) & (cells[:, 1] + ox < w)
    cells = cells[ok]
    if not len(cells):
        return None
    ref = a[..., cells[:, 0], cells[:, 1]]
    rms = {o: float((b[..., cells[:, 0] + o[0], cells[:, 1] + o[1]] - ref).double().square().mean().sqrt())
           for o in offs}
    best = min(rms, key=rms.get)
    second = min(v for o, v in rms.items() if o != pred) if len(rms) > 1 else None
    return {"cells": len(cells), "pred": list(pred), "argmin": list(best), "pass": best == pred,
            "rms_pred": rms[pred], "rms_next": second, "ref_sd": float(ref.double().std()),
            "rms_zero_offset": rms.get((0, 0))}


def candidates(pred):
    alt = [(pred[0] + i, pred[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    return alt + [(pred[1], pred[0]), (0, 0)]


def interior_mask(geo, shape, spacing, arm_shift, pad_hw, margin):
    """Cells whose anchor lies >= margin input px inside the base content and the shifted content."""
    h, w = shape
    sx, sy = spacing
    ih, iw = geo.input_hw
    dx, dy = arm_shift
    gy = torch.arange(h)[:, None].double() * (sy / geo.ry)
    gx = torch.arange(w)[None, :].double() * (sx / geo.rx)
    ok = (gx >= margin) & (gx <= iw - 1 - margin) & (gy >= margin) & (gy <= ih - 1 - margin)
    px, py = gx + dx, gy + dy
    ok &= (px >= max(0, dx) + margin) & (px <= min(pad_hw[1], iw + dx) - 1 - margin)
    ok &= (py >= max(0, dy) + margin) & (py <= min(pad_hw[0], ih + dy) - 1 - margin)
    return ok


def stride_check(model, image, base, geo):
    """Same-size integer-stride tensor shift. The predicted cell offsets come from Geometry.map_cell."""
    images, _ = model.transform([image])
    tensor = images.tensors
    if tuple(tensor.shape[-2:]) != tuple(base.padded_hw) or tuple(images.image_sizes[0]) != tuple(base.input_hw):
        raise RuntimeError("Unexpected transform for the integer-stride control")
    c4a, la = direct(model, tensor)
    if any(not torch.equal(x.flatten(), c[:, PERSON]) for x, c in zip(la, base.cls, strict=True)):
        raise RuntimeError("Direct head replay differs from the native forward")
    dx, dy = STRIDE_SHIFT
    c4b, lb = direct(model, shift_tensor(tensor, dx, dy))
    arm = (1.0, dx, dy)
    out = {}
    for name, l, a, b in (("P3", 0, la[0], lb[0]), ("P4", 1, la[1], lb[1]), ("P5", 2, la[2], lb[2]),
                          ("C4", 1, c4a, c4b)):
        if tuple(a.shape[-2:]) != tuple(base.shapes[l]):
            raise RuntimeError(f"{name} grid differs from level {l}")
        pred = geo.map_cell(arm, 0, 0, base.stride[l])
        if base.stride[l][0] * pred[0] != dy or base.stride[l][1] * pred[1] != dx:
            raise RuntimeError(f"{name} cell mapping does not match the tensor shift")
        interior = interior_mask(geo, base.shapes[l], geo.spacing[l], (dx, dy), base.padded_hw, STRIDE_MARGIN)
        out[name] = offset_profile(a, b, interior.to(a.device), pred, candidates(pred))
    return out


def render_shift_check(base, small, geo):
    """P3 logits of the rendered +/-8 px scale-1 arms, read at Geometry-mapped cells (one P3 cell)."""
    a = base.cls[0][:, PERSON].view(base.shapes[0])
    out = {}
    for (dx, dy), (run, _) in small.items():
        if (dx == 0) == (dy == 0):
            continue
        arm = (1.0, dx, dy)
        pred = geo.map_cell(arm, 0, 0, base.stride[0])
        interior = interior_mask(geo, base.shapes[0], geo.spacing[0], (dx, dy), base.padded_hw, STRIDE_MARGIN)
        b = run.cls[0][:, PERSON].view(base.shapes[0])
        out[f"{dx:+d},{dy:+d}"] = offset_profile(a, b, interior.to(a.device), pred, candidates(pred))
    return out


# ------------------------------------------------------------------------------------------------ measurement
def zoom_v1_rows(iid):
    p = ZOOM_V1 / "shards" / f"image_{iid}.json.gz"
    return pilot.read_gz(p) if p.exists() else None


def measure(model, coco, device, iid, v1_device):
    saved = fpn.load_record(iid)
    cases = [o for o in saved["objects"] if o["group"] == "low_conf" and o["outcome"] in COHORTS]
    out = {"image_id": iid, "persons": [], "checks": {}}
    if not cases:
        return out
    saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    base, base_trace = run_arm(model, image, None)
    base_match = mech.match(base_trace, anns)
    checks = {"native_replays_exact": 1, "grid_checks": 0, "render_repeat_exact": 0, "identity_untouched": False,
              "zoom_render_equal_v1_code": 0, "zoom_anns_equal_v1_code": 0, "v1_compared": 0,
              "v1_max_abs_diff": 0.0, "v1_same_target": 0}
    persons = []
    for obj in cases:
        aid = obj["ann_id"]
        before = fpn.verify_base(base_match, saved, "orig", base_match["gt_ids"].index(aid), obj)
        members = [tuple(k) for k in mech.region_members(base_trace, tuple(before["key"]))]
        x1, y1, x2, y2 = obj["bbox"]
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        geo = Geometry(base, center)
        reasons = eligibility(geo, obj["bbox"], members)
        persons.append({"ann_id": aid, "outcome": obj["outcome"], "bbox": obj["bbox"], "center": list(center),
                        "baseline": before, "members": [list(k) for k in members],
                        "member_levels": dict(Counter(str(l) for l, _ in members)),
                        "exclusions": reasons, "eligible": not reasons, "_geo": geo})
    geo0 = Geometry(base, None)
    out["geometry"] = {"orig_hw": list(base.orig_hw), "input_hw": list(base.input_hw),
                       "padded_hw": list(base.padded_hw), "shapes": [list(s) for s in base.shapes],
                       "source_shift_px": {f"{dx:+d},{dy:+d}": [dx * geo0.rx, dy * geo0.ry] for dx, dy in SHIFTS}}
    out["stride_check"] = stride_check(model, image, base, geo0)
    eligible = [p for p in persons if p["eligible"]]
    if eligible:
        small = {}
        for dx, dy in SHIFTS:
            arm = (1.0, dx, dy)
            if geo0.identity(arm):
                small[dx, dy] = (base, base_trace)
                continue
            img, _ = render(image, geo0, arm)
            if not torch.equal(img, render(image, geo0, arm)[0]):
                raise RuntimeError("Rendering is not deterministic")
            checks["render_repeat_exact"] += 1
            small[dx, dy] = run_arm(model, img, base)
            checks["grid_checks"] += 1
            checks["native_replays_exact"] += 1
        checks["identity_untouched"] = render(image, geo0, (1.0, 0, 0))[0] is image
        rerun = mech.forward(model, render(image, geo0, (1.0, 8, 8))[0], "orig", 1.0, with_model_ref=False)
        checks["forward_repeat_exact"] = all(torch.equal(a, b) for a, b in zip(rerun.cls, small[8, 8][0].cls))
        out["render_shift_check"] = render_shift_check(base, small, geo0)
        v1 = zoom_v1_rows(iid) if v1_device else None
        v1_native = {r["ann_id"]: r for r in v1["native"]} if v1 else {}
        for p in eligible:
            geo, aid = p["_geo"], p["ann_id"]
            members = [tuple(k) for k in p["members"]]
            arms = []
            for s, dx, dy in ARMS:
                arm = (s, dx, dy)
                if s == 1:
                    run, trace = small[dx, dy]
                else:
                    img, _ = render(image, geo, arm)
                    if not torch.equal(img, render(image, geo, arm)[0]):
                        raise RuntimeError("Rendering is not deterministic")
                    checks["render_repeat_exact"] += 1
                    if (dx, dy) == (0, 0):
                        if not torch.equal(img, fcz.zoom_inputs(image, tuple(p["center"]))[0]):
                            raise RuntimeError("Zero-shift zoom differs from the fixed-canvas zoom runner")
                        checks["zoom_render_equal_v1_code"] += 1
                    run, trace = run_arm(model, img, base)
                    checks["grid_checks"] += 1
                    checks["native_replays_exact"] += 1
                ground = transform_anns(anns, geo, arm)
                if s != 1 and (dx, dy) == (0, 0):
                    if ground != fcz.zoom_annotations(anns, tuple(p["center"]), tuple(base.orig_hw)):
                        raise RuntimeError("Zero-shift zoom annotations differ from the fixed-canvas runner")
                    checks["zoom_anns_equal_v1_code"] += 1
                    old = v1_native.get(aid)
                    if old is not None:
                        rec_logit = float(np.mean([float(run.cls[l][k, PERSON] - base.cls[l][k, PERSON])
                                                   for l, k in members]))
                        new_t = mech.target(mech.match(trace, ground), mech.match(trace, ground)["gt_ids"].index(aid))
                        diffs = [abs(rec_logit - old["mean_native_logit_zoom"])]
                        if new_t["matched"] and old["zoom"]["matched"]:
                            diffs.append(abs(new_t["score"] - old["zoom"]["score"]))
                        checks["v1_compared"] += 1
                        checks["v1_max_abs_diff"] = max(checks["v1_max_abs_diff"], *diffs)
                        same = (new_t["key"] == old["zoom"]["key"] and new_t["success"] == old["zoom"]["success"]
                                and new_t["matched"] == old["zoom"]["matched"])
                        checks["v1_same_target"] += int(same)
                arms.append(readout(trace, ground, aid, geo, arm, members))
            p["arms"] = arms
            if p["arms"][ZERO]["target"]["key"] != p["baseline"]["key"]:
                raise RuntimeError("Untouched zero-shift arm differs from the saved baseline")
    for p in persons:
        p.pop("_geo")
    out["persons"] = persons
    out["checks"] = checks
    return out


# ------------------------------------------------------------------------------------------------ scoring
def person_matrix(p, measure):
    def value(a):
        if measure == "success":
            return float(a["target"]["success"])
        return a[{"fixed": "fixed_mean", "mapped": "mapped_mean", "nbhd": "nbhd_max"}[measure]]
    return np.array([[value(p["arms"][i * len(SHIFTS) + t]) for t in range(len(SHIFTS))]
                     for i in range(len(SCALES))])


def estimate(a, f, idx):
    value = f(a.sum(0))
    draws = f(a[idx].sum(1))
    draws = draws[np.isfinite(draws)]
    ci = np.percentile(draws, (2.5, 97.5)).tolist() if len(draws) else None
    return {"value": float(value) if np.isfinite(value) else None, "ci": ci}


def div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def score_native(records):
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (BOOT, n))
    out = {"cohorts": {}, "exclusions": {}, "checks": {}}
    for c in COHORTS:
        people = [(i, p) for i, r in enumerate(records) for p in r["persons"] if p["outcome"] == c]
        live = [(i, p) for i, p in people if p["eligible"]]
        out["exclusions"][c] = {"cases": len(people), "eligible": len(live),
                                "by_reason": dict(Counter(k for _, p in people for k in p["exclusions"]))}
        if not live:
            continue
        res = {"n": len(live), "images": len({i for i, _ in live})}
        mats = {m: [(i, person_matrix(p, m)) for i, p in live] for m in MEASURES}
        # Readout 1: per-person average over nine offsets, then image bootstrap.
        summary = {}
        for m in MEASURES:
            a = np.zeros((n, 5))
            for i, x in mats[m]:
                d = x[1] - x[0]
                a[i] += 1, d.mean(), np.delete(d, ZERO).mean(), x[1].mean(), x[0].mean()
            summary[m] = {k: estimate(a, lambda t, j=j: div(t[..., j], t[..., 0]), idx)
                          for j, k in ((1, "scale_effect"), (2, "scale_effect_shifted_only"),
                                       (3, "mean_at_1.20"), (4, "mean_at_1.00"))}
            per = []
            for t, (dx, dy) in enumerate(SHIFTS):
                b = np.zeros((n, 2))
                for i, x in mats[m]:
                    b[i] += 1, x[1, t] - x[0, t]
                per.append({"dx": dx, "dy": dy, **estimate(b, lambda u: div(u[..., 1], u[..., 0]), idx)})
            summary[m]["per_offset"] = per
        res["readout1"] = summary
        gains = [int(((x[1] == 1) & (x[0] == 0)).sum()) for _, x in mats["success"]]
        losses = [int(((x[1] == 0) & (x[0] == 1)).sum()) for _, x in mats["success"]]
        logit_up = [int(((x[1] - x[0]) > 0).sum()) for _, x in mats["mapped"]]
        bucket = lambda v: "most" if v >= MOST else ("few" if v > 0 else "none")
        res["benefit"] = {"recovery_gain_offsets": dict(Counter(bucket(v) for v in gains)),
                          "recovery_loss_offsets": dict(Counter(bucket(v) for v in losses)),
                          "mapped_logit_up_offsets": dict(Counter(bucket(v) for v in logit_up)),
                          "gain_histogram": dict(Counter(gains)), "rule": f"most >= {MOST}/9, few 1-{MOST - 1}"}
        # Readout 2: where the winning candidate lies.
        w = Counter()
        for _, p in live:
            for t in range(len(SHIFTS)):
                lo, hi = p["arms"][t], p["arms"][len(SHIFTS) + t]
                for tag, arm in (("1.00", lo), ("1.20", hi)):
                    if arm["target"]["success"]:
                        w[f"success_{tag}"] += 1
                        w[f"success_{tag}_winner_in_nbhd"] += arm["winner"]["in_nbhd"]
                        w[f"success_{tag}_winner_in_fixed"] += arm["winner"]["in_fixed"]
                    w[f"nbhd_best_final_{tag}"] += arm["nbhd"]["best"]["stage"] == "final"
                if hi["target"]["success"] and not lo["target"]["success"]:
                    w["gain"] += 1
                    w["gain_winner_in_nbhd"] += hi["winner"]["in_nbhd"]
                    w["gain_winner_is_nbhd_best"] += hi["winner"]["is_nbhd_best"]
                    w["gain_winner_in_fixed"] += hi["winner"]["in_fixed"]
                    w["gain_nbhd_max_logit_up"] += hi["nbhd_max"] > lo["nbhd_max"]
                    w["gain_low_matched"] += lo["target"]["matched"]
                    w["gain_same_level_as_low_winner"] += bool(lo["target"]["matched"]) and \
                        hi["target"]["key"][0] == lo["target"]["key"][0]
        res["readout2"] = dict(w)
        # Readout 3: translation variation, scale effect and interaction, per person then pooled.
        r3 = {}
        for m in MEASURES:
            k = len(SHIFTS)
            a = np.zeros((n, 5 + k))
            for i, x in mats[m]:
                d = x[1] - x[0]
                s = d.mean()
                inter = d - s
                trans = x - x.mean(1, keepdims=True)
                a[i, :5] += 1, s, s * s, (inter ** 2).sum(), (trans ** 2).sum()
                a[i, 5:] += inter
            mean_s = lambda t: div(t[..., 1], t[..., 0])
            int_rms = lambda t: np.sqrt(div(t[..., 3], k * t[..., 0]))
            trans_sd = lambda t: np.sqrt(div(t[..., 4], 2 * k * t[..., 0]))
            prof = a[:, 5:].sum(0) / a[:, 0].sum()
            boot = a[idx].sum(1)
            boot = boot[boot[:, 0] > 0]
            bprof = boot[:, 5:] / boot[:, :1]
            cov = np.cov(bprof, rowvar=False)
            wald = float(prof @ np.linalg.pinv(cov, rcond=1e-10) @ prof) if np.isfinite(cov).all() else None
            r3[m] = {"mean_scale_effect": estimate(a, mean_s, idx),
                     "rms_scale_effect": estimate(a, lambda t: np.sqrt(div(t[..., 2], t[..., 0])), idx),
                     "translation_sd_within_scale": estimate(a, trans_sd, idx),
                     "interaction_rms": estimate(a, int_rms, idx),
                     "interaction_to_scale": estimate(a, lambda t: div(int_rms(t), np.abs(mean_s(t))), idx),
                     "translation_to_scale": estimate(a, lambda t: div(trans_sd(t), np.abs(mean_s(t))), idx),
                     "systematic_profile": [{"dx": dx, "dy": dy, "value": float(prof[t]),
                                             "ci": np.percentile(bprof[:, t], (2.5, 97.5)).tolist()}
                                            for t, (dx, dy) in enumerate(SHIFTS)],
                     "systematic_wald": wald, "systematic_df": k - 1,
                     "systematic_p": float(sstats.chi2.sf(wald, k - 1)) if wald is not None else None,
                     "people_nonconstant_effect": int(sum(np.ptp(x[1] - x[0]) > 1e-9 for _, x in mats[m]))}
        res["readout3"] = r3
        out["cohorts"][c] = res
    g = out["cohorts"].get(GATE_COHORT, {}).get("readout3", {}).get(GATE_MEASURE)
    ratio = g["interaction_to_scale"]["value"] if g else None
    out["c4_gate"] = {"cohort": GATE_COHORT, "measure": GATE_MEASURE, "threshold": GATE, "ratio": ratio,
                      "sizeable": None if ratio is None else bool(ratio >= GATE)}
    out["checks"] = check_summary(records)
    return out


def check_summary(records):
    agg = Counter()
    bad, rend, maxd = [], [], 0.0
    for r in records:
        c = r["checks"]
        for k in ("native_replays_exact", "grid_checks", "render_repeat_exact", "zoom_render_equal_v1_code",
                  "zoom_anns_equal_v1_code", "v1_compared", "v1_same_target"):
            agg[k] += c.get(k, 0)
        if "forward_repeat_exact" in c:
            agg["forward_repeat_runs"] += 1
            agg["forward_repeat_exact"] += c["forward_repeat_exact"]
        if any(p["eligible"] for p in r["persons"]):
            agg["identity_untouched"] += c["identity_untouched"]
        maxd = max(maxd, c.get("v1_max_abs_diff", 0.0))
        for name, v in r.get("stride_check", {}).items():
            if v is None:
                continue
            agg[f"stride_{name}_runs"] += 1
            agg[f"stride_{name}_pass"] += v["pass"]
            if not v["pass"]:
                bad.append((r["image_id"], name))
        for name, v in r.get("render_shift_check", {}).items():
            if v is None:
                continue
            agg["render_shift_runs"] += 1
            agg["render_shift_pass"] += v["pass"]
            if not v["pass"]:
                rend.append((r["image_id"], name))
    return {**agg, "v1_max_abs_diff": maxd, "stride_failures": bad, "render_shift_failures": rend,
            "stride_rel_rms_max": {n: max((r["stride_check"][n]["rms_pred"] / r["stride_check"][n]["rms_next"]
                                           for r in records if r.get("stride_check", {}).get(n)), default=None)
                                   for n in ("P3", "P4", "P5", "C4")}}


# ------------------------------------------------------------------------------------------------ report
def fmt(e, pct=False):
    if not e or e["value"] is None:
        return "—"
    f = (lambda v: f"{100 * v:+.1f}") if pct else (lambda v: f"{v:+.3f}")
    ci = f" [{f(e['ci'][0])}, {f(e['ci'][1])}]" if e["ci"] else ""
    return f(e["value"]) + ci


def write_native_report(out, ids, res, man):
    L = ["# FCOS fixed-canvas scale x translation grid", "",
         f"Development test of robustness across nearby placements on {len(ids)} images. Scales "
         f"{', '.join(f'{s:.2f}x' for s in SCALES)} are crossed with offsets {OFFSETS} px per axis in resized input "
         "coordinates. Each arm is one bilinear affine resampling of the original with border fill; the 1.00x "
         "zero-shift arm is the untouched image. Input, padding, grids and anchors are identical in every arm. "
         "Eligibility uses baseline geometry only and the same rule in all 18 arms.", "",
         "## Eligibility", "", "| Cohort | Cases | Eligible | Exclusion reasons (people) |", "| --- | ---: | ---: | --- |"]
    for c, e in res["exclusions"].items():
        L.append(f"| {c} | {e['cases']} | {e['eligible']} | {json.dumps(e['by_reason'])} |")
    L += ["", "## 1. Paired 1.20x − 1.00x effect, averaged over nine offsets per person", "",
          "Recovery is in percentage points. Logits are raw person logits: `fixed` = original candidate cells, "
          "`mapped` = their transformed cells, `nbhd` = maximum over 3×3 neighborhoods of mapped cells. The "
          "shifted-only column drops the untouched zero-shift pair, whose 1.00x arm has no resampling.", "",
          "| Cohort | People | Measure | Effect, 95% CI | Shifted-only | Mean at 1.20x | Mean at 1.00x |",
          "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        for m in MEASURES:
            s = r["readout1"][m]
            p = m == "success"
            L.append(f"| {c} | {r['n']} | {m} | {fmt(s['scale_effect'], p)} | "
                     f"{fmt(s['scale_effect_shifted_only'], p)} | {fmt(s['mean_at_1.20'], p)} | "
                     f"{fmt(s['mean_at_1.00'], p)} |")
    L += ["", "Per offset (dx, dy), recovery difference and mapped logit difference:", "",
          "| Cohort | " + " | ".join(f"{dx:+d},{dy:+d}" for dx, dy in SHIFTS) + " |",
          "| --- |" + " ---: |" * len(SHIFTS)]
    for c, r in res["cohorts"].items():
        for m in ("success", "mapped", "fixed"):
            vals = [x["value"] for x in r["readout1"][m]["per_offset"]]
            f = (lambda v: f"{100 * v:+.0f}") if m == "success" else (lambda v: f"{v:+.2f}")
            L.append(f"| {c} {m} | " + " | ".join(f(v) if v is not None else "—" for v in vals) + " |")
    L += ["", "People by number of offsets with a 1.20x-only recovery (most ≥ 5/9):", ""]
    for c, r in res["cohorts"].items():
        b = r["benefit"]
        L.append(f"- {c}: recovery gain {json.dumps(b['recovery_gain_offsets'])}, recovery loss "
                 f"{json.dumps(b['recovery_loss_offsets'])}, mapped logit up {json.dumps(b['mapped_logit_up_offsets'])}.")
    L += ["", "## 2. Winning candidates", ""]
    for c, r in res["cohorts"].items():
        w = r["readout2"]
        L.append(f"- {c}: {w.get('gain', 0)} offset-pairs where only 1.20x recovers; winner inside the mapped "
                 f"neighborhood {w.get('gain_winner_in_nbhd', 0)}, the neighborhood's highest-logit cell "
                 f"{w.get('gain_winner_is_nbhd_best', 0)}, an original fixed cell {w.get('gain_winner_in_fixed', 0)}; "
                 f"neighborhood max logit higher at 1.20x in {w.get('gain_nbhd_max_logit_up', 0)}. Successes with "
                 f"winner in neighborhood: 1.20x {w.get('success_1.20_winner_in_nbhd', 0)}/{w.get('success_1.20', 0)}, "
                 f"1.00x {w.get('success_1.00_winner_in_nbhd', 0)}/{w.get('success_1.00', 0)}.")
    L += ["", "## 3. Translation variation, scale effect and interaction", "",
          "Per person: scale effect S = mean over offsets of Δ; interaction RMS = RMS over offsets of Δ − S; "
          "translation SD = RMS deviation across offsets within each scale. Pooled across people. The systematic "
          "test asks whether the mean Δ profile varies by offset (bootstrap-covariance Wald, 8 df).", "",
          "| Cohort | Measure | Mean S | Translation SD | Interaction RMS | Interaction / abs(S) | Wald p | "
          "Non-constant Δ |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for c, r in res["cohorts"].items():
        for m in MEASURES:
            x = r["readout3"][m]
            pv = f"{x['systematic_p']:.3f}" if x["systematic_p"] is not None else "—"
            L.append(f"| {c} | {m} | {fmt(x['mean_scale_effect'])} | {fmt(x['translation_sd_within_scale'])} | "
                     f"{fmt(x['interaction_rms'])} | {fmt(x['interaction_to_scale'])} | {pv} | "
                     f"{x['people_nonconstant_effect']}/{r['n']} |")
    g = res["c4_gate"]
    L += ["", f"C4 replay gate (prespecified): {g['cohort']} {g['measure']} interaction/|S| ≥ {g['threshold']}: "
          f"ratio {g['ratio'] if g['ratio'] is None else round(g['ratio'], 3)}, sizeable = {g['sizeable']}.", "",
          "## Checks", "", f"`{json.dumps(res['checks'])}`", "",
          "Interpretation limit: small translations change image resampling and candidate assignment, so an "
          "interaction alone does not identify one internal grid as its cause. Whole-scene zoom also changes "
          "context. These are development images used for earlier FCOS diagnostics."]
    (out / "report.md").write_text("\n".join(L) + "\n")


def write_cases(out, records):
    rows = []
    for r in records:
        for p in r["persons"]:
            row = {"image_id": r["image_id"], "ann_id": p["ann_id"], "outcome": p["outcome"],
                   "eligible": p["eligible"], "exclusions": json.dumps(p["exclusions"]),
                   "members": len(p["members"]), "baseline_score": p["baseline"]["score"]}
            if p["eligible"]:
                s, m = person_matrix(p, "success"), person_matrix(p, "mapped")
                fx = person_matrix(p, "fixed")
                row.update({"success_1.00": int(s[0].sum()), "success_1.20": int(s[1].sum()),
                            "recovery_effect": float((s[1] - s[0]).mean()),
                            "mapped_effect": float((m[1] - m[0]).mean()), "fixed_effect": float((fx[1] - fx[0]).mean()),
                            "mapped_interaction_rms": float(np.sqrt((((m[1] - m[0]) - (m[1] - m[0]).mean()) ** 2).mean())),
                            "gain_offsets": int(((s[1] == 1) & (s[0] == 0)).sum())})
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "cases.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def stimulus_panel(out, coco, records, device):
    pick = next(((r, p) for r in records for p in r["persons"] if p["eligible"]), None)
    if pick is None:
        return None
    r, p = pick
    _, image = fpn.image_input(coco, r["image_id"], device)
    hw = tuple(r["geometry"]["orig_hw"])
    geo = Geometry.__new__(Geometry)                       # carries only the transform parameters
    geo.h, geo.w = hw
    ih, iw = r["geometry"]["input_hw"]
    geo.ry, geo.rx = hw[0] / ih, hw[1] / iw
    geo.center = tuple(p["center"])
    x1, y1, x2, y2 = p["bbox"]
    half = 0.75 * max(x2 - x1, y2 - y1) * SCALES[-1]
    cx, cy = geo.center
    crop = [max(0, cx - half), max(0, cy - half), min(geo.w, cx + half), min(geo.h, cy + half)]
    size = 180
    tiles = []
    for arm in ARMS:
        img, valid = render(image, geo, arm)
        a = (img.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy().copy()
        a[~valid.cpu().numpy()] = (a[~valid.cpu().numpy()] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
        pil = Image.fromarray(a).crop(tuple(int(round(v)) for v in crop))
        d = ImageDraw.Draw(pil)
        d.rectangle([v - o for v, o in zip(geo.box(arm, p["bbox"]), crop[:2] * 2)], outline=(0, 255, 0), width=2)
        pil = pil.resize((size, size), Image.BILINEAR)
        ImageDraw.Draw(pil).text((4, 4), f"{arm[0]:.2f}x {arm[1]:+d},{arm[2]:+d}", fill=(255, 255, 0))
        tiles.append(pil)
    panel = Image.new("RGB", (6 * size + 12, 3 * size), (30, 30, 30))
    for k, tile in enumerate(tiles):
        s, t = divmod(k, len(SHIFTS))
        row, col = divmod(t, 3)
        panel.paste(tile, (col * size + s * (3 * size + 12), row * size))
    panel.save(out / "stimulus_panel.jpg", quality=88)
    return {"image_id": r["image_id"], "ann_id": p["ann_id"], "crop_source_px": crop,
            "layout": "left 3x3 = 1.00x, right 3x3 = 1.20x; rows dy -8,0,+8; columns dx -8,0,+8; magenta = border fill; green = transformed target box"}


# ------------------------------------------------------------------------------------------------ C4 diagnostic
def c4_measure(model, coco, device, src_rec):
    iid = src_rec["image_id"]
    live = [p for p in src_rec["persons"] if p["eligible"]]
    out = {"image_id": iid, "rows": [], "checks": {"grid_checks": 0, "logits_match_native_stage": 0}}
    if not live:
        return out
    saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    base = fcz.capture(model, image)
    for p in live:
        aid = p["ann_id"]
        geo = Geometry(base[0], tuple(p["center"]))
        members = [tuple(k) for k in p["members"]]
        for dx, dy in C4_SHIFTS:
            t = SHIFTS.index((dx, dy))
            caps = {}
            for s, side in ((SCALES[0], "small"), (SCALES[1], "large")):
                arm = (s, dx, dy)
                caps[side] = base if geo.identity(arm) else fcz.capture(model, render(image, geo, arm)[0])
                fcz.equal_grids(base[0], caps[side][0])
                out["checks"]["grid_checks"] += 1
                stored = p["arms"][SCALES.index(s) * len(SHIFTS) + t]
                got = [float(caps[side][0].cls[l][k, PERSON]) for l, k in members]
                if got != [c["logit"] for c in stored["fixed"]]:
                    raise RuntimeError("C4 stage logits differ from the native stage")
                out["checks"]["logits_match_native_stage"] += 1
            small_geo = Geometry(base[0], None)
            keys = sorted({(l, y * geo.shapes[l][1] + x) for l, k in members
                           for y, x in [small_geo.mapped((1.0, dx, dy), l, k)]})
            grounds = {"small": transform_anns(anns, small_geo, (1.0, dx, dy)),
                       "large": transform_anns(anns, geo, (SCALES[1], dx, dy))}
            befores = {side: mech.target(m, m["gt_ids"].index(aid))
                       for side in caps for m in [mech.match(caps[side][1], grounds[side])]}
            for side, recv, donor in (("small", caps["small"], caps["large"]), ("large", caps["large"], caps["small"])):
                run, _, states, maps = recv
                delta = fcz.c5_changes(model, run, states, donor[2], keys)
                modes = fcz.replay_levels(model, run, maps, keys, delta)
                if not modes["c5_full"]:
                    continue
                teacher = torch.stack(list(modes["c5_full"].values()))
                native = torch.stack([run.cls[l][k, PERSON] for l, k in modes["c5_full"]])
                full_donor = torch.stack([donor[0].cls[l][k, PERSON] for l, k in modes["c5_full"]])
                for name, ov in modes.items():
                    tr = mech.replay(run, {k: {"cls": v} for k, v in ov.items()})
                    if tr.box_ov or any(not torch.equal(a, b) for a, b in zip(tr.ctr_eff, run.ctr, strict=True)):
                        raise RuntimeError("Geometry or centerness changed")
                    after = mech.target(mech.match(tr, grounds[side]), mech.match(tr, grounds[side])["gt_ids"].index(aid))
                    values = torch.stack(list(ov.values()))
                    out["rows"].append({
                        "ann_id": aid, "outcome": p["outcome"], "dx": dx, "dy": dy, "side": side, "mode": name,
                        "changed": befores[side]["success"] != after["success"],
                        "before": befores[side]["success"], "after": after["success"],
                        "logit_mse": float((teacher - values).square().mean()),
                        "zero_mse": float((teacher - native).square().mean()),
                        "native_mse": float((full_donor - values).square().mean()),
                        "native_zero_mse": float((full_donor - native).square().mean()),
                        "candidate_locations": len(ov)})
    return out


def c4_score(records):
    n = len(records)
    idx = np.random.default_rng(fpn.SEED).integers(0, n, (BOOT, n))
    groups = defaultdict(list)
    for i, r in enumerate(records):
        for row in r["rows"]:
            groups[row["outcome"], row["dx"], row["dy"], row["side"], row["mode"]].append((i, row))
    results = []
    for key, rows in sorted(groups.items()):
        a = np.zeros((n, 6))
        for i, x in rows:
            a[i] += x["changed"], 1, x["logit_mse"], x["zero_mse"], x["native_mse"], x["native_zero_mse"]
        results.append({"outcome": key[0], "dx": key[1], "dy": key[2], "side": key[3], "mode": key[4],
                        "changed": int(a[:, 0].sum()), "n": int(a[:, 1].sum()),
                        "r2_vs_c5": estimate(a, lambda t: 1 - div(t[..., 2], t[..., 3]), idx),
                        "r2_vs_native": estimate(a, lambda t: 1 - div(t[..., 4], t[..., 5]), idx)})
    checks = Counter()
    for r in records:
        checks.update(r["checks"])
    return {"results": results, "checks": dict(checks)}


def c4_v1_compare(records):
    """At zero shift the C4 replay equals the fixed-canvas runner's rows for the same people (native index)."""
    side = {"small": "orig", "large": "zoom"}
    worst, n = 0.0, 0
    for r in records:
        v1 = zoom_v1_rows(r["image_id"])
        if not v1:
            continue
        old = {(x["ann_id"], x["side"], x["mode"]): x for x in v1["rows"]}
        for row in r["rows"]:
            o = old.get((row["ann_id"], side[row["side"]], row["mode"]))
            if (row["dx"], row["dy"]) != (0, 0) or o is None:
                continue
            n += 1
            worst = max(worst, abs(o["logit_mse"] - row["logit_mse"]), abs(o["zero_mse"] - row["zero_mse"]),
                        float(o["changed"] != row["changed"]))
    return {"rows_compared": n, "max_abs_diff": worst}


def run_c4(args, coco, model, device):
    src = OUT / args.source
    score = json.loads((src / "score.json").read_text())
    smoke = bool(args.force)
    if not score["c4_gate"]["sizeable"] and not args.force:
        raise SystemExit(f"C4 gate not met: {score['c4_gate']}; the replay is prespecified only after a sizeable "
                         "interaction (use --force only for smoke tests)")
    src_man = json.loads((src / "manifest.json").read_text())
    ids = src_man["image_ids"]
    out = OUT / args.tag
    man = {"stage": "c4", "source": pilot.rel(src), "source_score_sha256": pilot.sha(src / "score.json"),
           "forced_without_gate": smoke and not score["c4_gate"]["sizeable"], "image_ids": ids,
           "c4_shifts": [list(s) for s in C4_SHIFTS], "device": str(device), "code_sha256": code_hashes()}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            rec = pilot.read_gz(p)
        else:
            rec = c4_measure(model, coco, device, pilot.read_gz(src / "shards" / f"image_{iid}.json.gz"))
            pilot.write_gz(p, rec)
        records.append(rec)
        if i % 10 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] c4", flush=True)
    res = c4_score(records)
    res["v1_zero_shift"] = c4_v1_compare(records) if str(device) == json.loads(
        (ZOOM_V1 / "manifest.json").read_text())["device"] else "skipped: device differs from v1"
    L = ["# FCOS C4 replay across prespecified offsets", "",
         f"Source native run `{args.source}`. Gate met: {score['c4_gate']['sizeable']}"
         + (" (forced smoke; not interpretable)" if man["forced_without_gate"] else "") + ".",
         "Within each offset, 1.00x and 1.20x arms share the identical feature grid. Native-index swaps at the "
         "mapped 1.00x candidate cells; recipient GroupNorm, centerness and geometry fixed. `small` = 1.00x "
         "recipient with 1.20x donor; `large` the reverse. R² vs native = fit to the actual native logit "
         "difference between the scales on those cells.", "",
         "| Cohort | dx,dy | Recipient | Stage | Threshold changes | R² vs C5 | R² vs native |",
         "| --- | --- | --- | --- | ---: | ---: | ---: |"]
    for r in res["results"]:
        if r["mode"] not in ("b0_local", "c5_full"):
            continue
        L.append(f"| {r['outcome']} | {r['dx']:+d},{r['dy']:+d} | {r['side']} | {r['mode']} | "
                 f"{r['changed']}/{r['n']} | {fmt(r['r2_vs_c5'])} | {fmt(r['r2_vs_native'])} |")
    L += ["", f"Checks: `{json.dumps(res['checks'])}`; zero-shift v1 comparison: `{json.dumps(res['v1_zero_shift'])}`."]
    (out / "report.md").write_text("\n".join(L) + "\n")
    pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


# ------------------------------------------------------------------------------------------------ checks and main
def synthetic_checks():
    y, x = torch.meshgrid(torch.arange(32, dtype=torch.float64), torch.arange(40, dtype=torch.float64), indexing="ij")
    image = (x + 2 * y)[None]
    for center, scale in (((20.0, 16.0), fcz.SCALE), ((13.5, 9.25), 1.0)):
        a, va = warp(image, center, scale, (0.0, 0.0))
        b, vb = fcz.warp(image, center, scale)
        assert torch.equal(a, b) and torch.equal(va, vb)
    # Integer shift: pure re-indexing with border fill.
    s, valid = warp(image, (0.0, 0.0), 1.0, (3.0, -2.0))
    torch.testing.assert_close(s[0, 2:30, 3:], image[0, 4:, :37], atol=1e-12, rtol=0)
    assert not valid[:, :3].any() and valid[2:30, 3:].all()
    # Fractional shift of a linear ramp: exact bilinear value inside.
    s, _ = warp(image, (0.0, 0.0), 1.0, (1.25, 0.5))
    torch.testing.assert_close(s[0, 5:-5, 5:-5], (x - 1.25 + 2 * (y - 0.5))[5:-5, 5:-5], atol=1e-12, rtol=0)
    # Zoom plus shift of the ramp: sampled value equals the ramp at the inverse-mapped point.
    c, t = (20.0, 16.0), (2.5, -1.5)
    s, _ = warp(image, c, fcz.SCALE, t)
    xs = c[0] + (x + 0.5 - t[0] - c[0]) / fcz.SCALE - 0.5
    ys = c[1] + (y + 0.5 - t[1] - c[1]) / fcz.SCALE - 0.5
    torch.testing.assert_close(s[0, 4:-4, 4:-4], (xs + 2 * ys)[4:-4, 4:-4], atol=1e-12, rtol=0)
    # Geometry: boxes and cells follow the same map; inverse undoes forward.
    geo = Geometry.__new__(Geometry)
    geo.h, geo.w, geo.ry, geo.rx, geo.center = 480, 640, 0.6, 0.6, (300.0, 200.0)
    geo.shapes, geo.spacing, geo.input_hw = [(100, 134), (50, 67)], [(4.8, 4.8), (9.6, 9.6)], (800, 1067)
    geo.stride = [(8, 8), (16, 16)]
    for arm in ARMS:
        px, py = geo.inverse(arm, *geo.forward(arm, 123.4, 56.7))
        assert abs(px - 123.4) < 1e-9 and abs(py - 56.7) < 1e-9
        assert list(geo.box(arm, [100, 50, 200, 150])) == [*geo.forward(arm, 100, 50), *geo.forward(arm, 200, 150)]
    assert geo.mapped((1.0, 8, 0), 0, 10 * 134 + 20) == (10, 21)        # +8 input px = +1 P3 cell
    assert geo.mapped((1.0, 0, -8), 0, 10 * 134 + 20) == (9, 20)
    assert geo.mapped((1.0, 8, 0), 1, 10 * 67 + 20) == (10, 21)         # half P4 cell rounds up
    assert geo.mapped((1.0, -8, 0), 1, 10 * 67 + 20) == (10, 20)        # and stays for -8
    assert geo.mapped((1.0, 0, 0), 1, 10 * 67 + 20) == (10, 20)
    geo.center = (0.0, 0.0)
    z = geo.mapped((fcz.SCALE, 0, 0), 0, 10 * 134 + 20)
    assert z == (12, 24)
    # Annotation transform: zero-shift zoom equals the fixed-canvas runner; shift moves boxes in source px.
    anns = [{"ann": 1, "bbox": [100, 50, 200, 150], "crowd": 0}, {"ann": 2, "bbox": [0, 0, 5, 5], "crowd": 1}]
    geo.center = (150.0, 100.0)
    assert transform_anns(anns, geo, (fcz.SCALE, 0, 0)) == fcz.zoom_annotations(anns, geo.center, (480, 640))
    shifted = transform_anns(anns, geo, (1.0, -8, 0))
    assert shifted[0]["bbox"] == [100 - 4.8, 50, 200 - 4.8, 150]
    assert shifted[1]["bbox"] == [0, 0, 5 - 4.8, 5] and shifted[1]["crowd"] == 1     # crowd clipped, kept
    assert transform_anns(anns, geo, (1.0, 0, 0)) is anns
    # Tensor shift helper.
    t = torch.arange(20.0).view(1, 1, 4, 5)
    u = shift_tensor(t, 2, -1)
    assert torch.equal(u[0, 0, :3, 2:], t[0, 0, 1:, :3]) and not u[0, 0, 3].any() and not u[0, 0, :, :2].any()
    return "pass"


def code_hashes():
    return {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f)) for f in
                               (__file__, fcz.__file__, gn.__file__, tower.__file__, routing.__file__)}}


def guard(ids, pos):
    a, b = pilot.TUNING
    if any(not a <= pos[i] < b for i in ids):
        raise SystemExit("Development IDs must lie in the tuning slice")
    scored = set(json.loads((mech.SAVED_EVAL / "manifest.json").read_text())["image_ids"])
    if scored & set(ids):
        raise SystemExit("The 300-image retrospective cohort must stay out of this run")
    fit, test = fpn.registry()
    if set(ids) - set(test) or set(ids) & set(fit):
        raise SystemExit("Only the 93-image development split is allowed")
    return {"tuning_slice": list(pilot.TUNING), "sealed_slice": list(pilot.SEALED), "scored_cohort_overlap": 0,
            "scored_cohort_size": len(scored), "fit_split_overlap": 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", nargs="?", choices=("native", "c4"), default="native")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", type=int, nargs="+", help="explicit subset of the development split (smoke)")
    ap.add_argument("--source", help="native run tag for the c4 stage")
    ap.add_argument("--force", action="store_true", help="c4 smoke only: run without a sizeable interaction")
    args = ap.parse_args()
    synthetic = synthetic_checks()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(4)
    coco, _, pos, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    if args.stage == "c4":
        if not args.source:
            raise SystemExit("c4 requires --source")
        return run_c4(args, coco, model, device)
    _, ids = fpn.registry()
    v1_man = json.loads((ZOOM_V1 / "manifest.json").read_text())
    if v1_man["image_ids"] != ids:
        raise SystemExit("Development split differs from the fixed-canvas zoom run")
    if args.ids:
        if set(args.ids) - set(ids):
            raise SystemExit("--ids must come from the development split")
        ids = [i for i in ids if i in set(args.ids)]
    ids = ids[:args.limit]
    if not ids:
        raise SystemExit("No images selected")
    reserves = guard(ids, pos)
    out = OUT / args.tag
    path = out / "manifest.json"
    man = {"stage": "native", "image_ids": ids, "device": str(device), "scales": list(SCALES),
           "offsets_input_px": list(OFFSETS), "neighborhood_radius_cells": NBHD, "most_offsets": MOST,
           "c4_gate": {"cohort": GATE_COHORT, "measure": GATE_MEASURE, "threshold": GATE,
                       "shifts": [list(s) for s in C4_SHIFTS]},
           "stride_shift_input_px": list(STRIDE_SHIFT), "stride_margin_input_px": STRIDE_MARGIN,
           "rendering": "bilinear grid_sample, align_corners=False, padding_mode=border, one resampling from the "
                        "original; 1.00x zero shift is the untouched image",
           "reserves": reserves, "torch": torch.__version__, "torchvision": torchvision.__version__,
           "code_sha256": code_hashes(), "weights_sha256": pilot.sha(pilot.CHECKPOINT),
           "source_sha256": digest_of_shards(fpn.SOURCE), "zoom_v1_manifest_sha256": pilot.sha(ZOOM_V1 / "manifest.json")}
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    v1_device = str(device) == v1_man["device"]
    records = []
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            rec = pilot.read_gz(p)
        else:
            rec = measure(model, coco, device, iid, v1_device)
            pilot.write_gz(p, rec)
        records.append(rec)
        if i % 10 == 0 or i == len(ids):
            print(f"[{i}/{len(ids)}] native", flush=True)
    res = score_native(records)
    res["synthetic"] = synthetic
    res["v1_comparison"] = "same device" if v1_device else "skipped: device differs from v1"
    res["panel"] = stimulus_panel(out, coco, records, device)
    write_cases(out, records)
    write_native_report(out, ids, res, man)
    pilot.write_new(out / "score.json", {**res, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
