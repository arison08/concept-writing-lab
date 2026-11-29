"""Does channel 229 (source-0 regression head, features.0 cells) prefer object boundaries?

Gate: the pre-ReLU6 value, BatchNorm(depthwise(features.0)) at channel 229, on intact images.
The ReLU6 is NOT applied in place here: we read the pre-activation directly, and apply no activation.

Fresh slice: COCO val2017, sorted IDs then random.Random(0).shuffle, ids[2900:3000]. The script checks
this slice against every earlier slice used (tuning, test, reserve, anchor-tracing, occlusion pilots,
height-donor, and the gate pilot discovery and test IDs saved in research/audit) and stops if they overlap.

Geometry
  Cell (r, c) centre: ((c + 0.5) * 16, (r + 0.5) * 16) in the 320 x 320 input, rounded to a pixel.
  Object mask: union of all annotations (crowd included) for the image, resized to 320 x 320 (nearest).
  Signed distance d (pixels): distance to the nearest non-object pixel for object pixels (positive inside),
    minus distance to the nearest object pixel for non-object pixels (negative outside). The centre pixel
    of each cell is read from this map.
  Overlapping masks: union, so overlaps are not boundaries.
  Image edges: distances are computed inside the image only; the image edge is not an object boundary.
  Images without usable masks (no non-crowd or no non-empty annotation): every cell has d = NaN and is
    labelled "no_mask". Mask-free areas of images that do have masks are "annotated background", because
    COCO masks can omit objects.

Local coverage (same window as the earlier gate pilot): fg = mean of the union mask over the cell's 16 x 16 pixels.
Windows: a cell is "fully interior" if fg == 1, "fully background" if fg == 0, "crossing" if 0 < fg < 1.

Bands (fixed before the results, from the 16-pixel grid):
  near boundary : |d| <= 8   (half a cell on either side)
  deep interior : d >= 24
  far background: d <= -24   (annotated background)
  profile bins  : 8-pixel bins of d from -48 to +48 (outer bins collect the rest)

Reported: mean pre-activation, fraction with pre > 0, cell counts and image counts per band and per bin;
paired within-image contrasts (near vs deep interior, near vs far background) where both bands exist;
cluster bootstrap over images (2000 resamples); the crossing / interior / background window comparison.
Prediction: activation peaks near d = 0 and falls toward deep interior and far background. If far
background is as active or more active than the boundary, the boundary explanation loses support.

Crops: research/audit/boundary_crops/ (examples on each side of the boundary, and counterexamples).

Usage:
  .venv/bin/python research/boundary_preference.py --limit 3 --tag smoke      (smoke test)
  .venv/bin/python research/boundary_preference.py --limit 100 --tag pilot    (pilot)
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
from scipy import ndimage
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.utils import save_image

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
CROPS = AUDIT / "boundary_crops"
CHANNEL = 229
GRID = 20
CELL = 16
INPUT = 320
NEAR = 8
DEEP = 24
BIN_W = 8
BIN_EDGES = list(range(-48, 49, BIN_W))
SLICE = (2900, 3000)
SEED = 0


def check_fresh(ids_new, coco_all_ids):
    used = set()
    shuffled = sorted(coco_all_ids)
    random.Random(SEED).shuffle(shuffled)
    for lo, hi in [(0, 500), (500, 1500), (1500, 2500), (2500, 2600), (2600, 2700), (2700, 2800), (2800, 2900)]:
        used |= set(shuffled[lo:hi])
    for name in ["gate_visual_rule_pilot.json", "gate_visual_rule_smoke.json"]:
        p = AUDIT / name
        if p.exists():
            prev = json.loads(p.read_text())
            used |= set(prev.get("discovery_ids", [])) | set(prev.get("test_ids", []))
    overlap = used & set(ids_new)
    return sorted(overlap)


def signed_distance(mask_bool):
    """Positive inside the object, negative outside, in pixels. NaN if the mask is empty."""
    if not mask_bool.any():
        return None
    inside = ndimage.distance_transform_edt(mask_bool)
    outside = ndimage.distance_transform_edt(~mask_bool)
    return inside - outside


def band_of(d):
    if d is None or np.isnan(d):
        return "no_mask"
    if abs(d) <= NEAR:
        return "near_boundary"
    if d >= DEEP:
        return "deep_interior"
    if d <= -DEEP:
        return "far_background"
    return "transition"


TAIL_LOW, TAIL_HIGH = "tail_below_-48", "tail_at_or_above_48"


def bin_of(d):
    """8-pixel bin label for a signed distance. Values beyond the +/-48 px range are tail bins, not clipped
    into the nearest regular bin, so the regular bins hold only the distances they name."""
    if d is None or np.isnan(d):
        return None
    if d < BIN_EDGES[0]:
        return TAIL_LOW
    if d >= BIN_EDGES[-1]:
        return TAIL_HIGH
    for lo in BIN_EDGES[:-1]:
        if lo <= d < lo + BIN_W:
            return lo
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    CROPS.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    all_ids = coco.getImgIds()
    ids = sorted(all_ids)
    random.Random(SEED).shuffle(ids)
    slice_ids = ids[SLICE[0]:SLICE[1]][:args.limit]
    overlap = check_fresh(slice_ids, all_ids)
    if overlap:
        raise SystemExit(f"fresh-slice check failed: {len(overlap)} IDs overlap earlier use: {overlap[:5]}")
    print(f"fresh-slice check passed: {len(slice_ids)} images, no overlap with earlier IDs", flush=True)

    block = model.backbone.features[0]
    seq = model.head.regression_head.module_list[0]
    dw, bn = seq[0][0], seq[0][1]
    mean = torch.tensor(model.transform.image_mean).view(3, 1, 1)
    std = torch.tensor(model.transform.image_std).view(3, 1, 1)

    records = []
    crop_store = {}
    mask_store = {}
    for iid in slice_ids:
        info = coco.loadImgs(iid)[0]
        raw = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                         mode=ImageReadMode.RGB).float() / 255.0
        il, _ = model.transform([raw])
        img = (il.tensors[0] * std + mean).clamp(0, 1)
        with torch.no_grad():
            feat0 = block(il.tensors)
            pre = bn(dw(feat0))[0, CHANNEL].numpy()          # pre-ReLU6, NOT clamped
        mask = np.zeros((INPUT, INPUT), bool)
        usable = 0
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
            m = coco.annToMask(ann)
            if m.any():
                usable += 1
                mt = F.interpolate(torch.from_numpy(m).float()[None, None], size=(INPUT, INPUT), mode="nearest")[0, 0]
                mask |= mt.numpy() > 0.5
        d_map = signed_distance(mask) if usable else None
        for r in range(GRID):
            for c in range(GRID):
                cy = min(INPUT - 1, int(round(r * CELL + CELL / 2)))
                cx = min(INPUT - 1, int(round(c * CELL + CELL / 2)))
                d = None if d_map is None else float(d_map[cy, cx])
                win = mask[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
                fg = float(win.mean())
                window_type = "interior" if fg == 1 else ("background" if fg == 0 else "crossing")
                records.append({"image_id": iid, "cell": [r, c], "pre": float(pre[r, c]),
                                "active": bool(pre[r, c] > 0), "d": d, "band": band_of(d),
                                "bin": bin_of(d), "fg": fg, "window": window_type})
        crop_store[iid] = img
        mask_store[iid] = mask
        print(f"image {iid}: {usable} usable masks, {len(records)} cells so far", flush=True)

    # ---- analysis -------------------------------------------------------------
    def stats(rs):
        if not rs:
            return {"cells": 0, "images": 0, "mean_pre": None, "frac_pre_above_0": None}
        pre_v = np.array([q["pre"] for q in rs])
        return {"cells": len(rs), "images": len({q["image_id"] for q in rs}),
                "mean_pre": float(pre_v.mean()), "frac_pre_above_0": float((pre_v > 0).mean())}

    bands = ["near_boundary", "transition", "deep_interior", "far_background", "no_mask"]
    per_band = {b: stats([q for q in records if q["band"] == b]) for b in bands}
    per_bin = {}
    for lo in BIN_EDGES[:-1] + [TAIL_LOW, TAIL_HIGH]:
        rs = [q for q in records if q["bin"] == lo]
        per_bin[str(lo)] = stats(rs)
    windows = {w: stats([q for q in records if q["window"] == w]) for w in ["interior", "crossing", "background"]}

    def paired(band_a, band_b):
        by_img = {}
        for q in records:
            by_img.setdefault(q["image_id"], {"a": [], "b": []})
            if q["band"] == band_a:
                by_img[q["image_id"]]["a"].append(q["pre"])
            if q["band"] == band_b:
                by_img[q["image_id"]]["b"].append(q["pre"])
        diffs = {i: float(np.mean(v["a"]) - np.mean(v["b"])) for i, v in by_img.items() if v["a"] and v["b"]}
        if not diffs:
            return {"images_with_both": 0}
        rng = np.random.default_rng(1)
        keys = list(diffs)
        boots = [np.mean([diffs[keys[k]] for k in rng.choice(len(keys), len(keys), replace=True)])
                 for _ in range(2000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        return {"images_with_both": len(keys), "mean_diff_pre": float(np.mean(list(diffs.values()))),
                "ci95": [float(lo), float(hi)],
                "images_near_higher": int(sum(1 for v in diffs.values() if v > 0))}

    contrasts = {
        "near_minus_deep_interior": paired("near_boundary", "deep_interior"),
        "near_minus_far_background": paired("near_boundary", "far_background"),
        "deep_interior_minus_far_background": paired("deep_interior", "far_background"),
    }

    out = {"weights": str(weights), "channel": CHANNEL, "slice": list(SLICE), "images": slice_ids,
           "bands_px": {"near_boundary": f"|d|<={NEAR}", "deep_interior": f"d>={DEEP}",
                        "far_background": f"d<={-DEEP}"},
           "per_band": per_band, "per_bin_8px": per_bin, "window_types": windows,
           "paired_within_image": contrasts, "records": records}
    json_file = AUDIT / f"boundary_preference{tag}.json"
    json_file.write_text(json.dumps(out, indent=2))

    # crops: near-boundary active, near-boundary inactive, far-background active (counterexample)
    rng = np.random.default_rng(3)
    examples = {"near_active": [q for q in records if q["band"] == "near_boundary" and q["active"]],
                "near_inactive": [q for q in records if q["band"] == "near_boundary" and not q["active"]],
                "far_background_active": [q for q in records if q["band"] == "far_background" and q["active"]],
                "deep_interior_active": [q for q in records if q["band"] == "deep_interior" and q["active"]]}
    for name, pool in examples.items():
        if not pool:
            continue
        pick = [pool[i] for i in rng.choice(len(pool), min(4, len(pool)), replace=False)]
        tiles = []
        for q in pick:
            r, c = q["cell"]
            cy, cx = r * CELL + CELL // 2, c * CELL + CELL // 2
            y0 = max(0, min(INPUT - 64, cy - 32))
            x0 = max(0, min(INPUT - 64, cx - 32))
            tile = crop_store[q["image_id"]][:, y0:y0 + 64, x0:x0 + 64].clone()
            m = mask_store[q["image_id"]][y0:y0 + 64, x0:x0 + 64]
            edge = m & ~ndimage.binary_erosion(m) if m.any() else np.zeros_like(m)
            tile[:, torch.from_numpy(edge)] = torch.tensor([1.0, 0.0, 0.0]).view(3, 1)
            tiles.append(tile)
        save_image(torch.stack(tiles), CROPS / f"{name}{tag}.png", nrow=4, padding=2)

    md = [f"# Boundary preference of channel 229: {tag or 'run'}", "",
          f"Images: {len(slice_ids)} (val2017, ids[{SLICE[0]}:{SLICE[1]}], no overlap with earlier IDs).", "",
          "## Bands (pixels from the nearest annotated boundary)", "",
          "| band | cells | images | mean pre | fraction pre > 0 |", "|---|---|---|---|---|"]
    for b in bands:
        s = per_band[b]
        if s["cells"]:
            md.append(f"| {b} | {s['cells']} | {s['images']} | {s['mean_pre']:+.3f} | {s['frac_pre_above_0']:.3f} |")
        else:
            md.append(f"| {b} | 0 | 0 | n/a | n/a |")
    md += ["", "## Profile by 8-pixel bin of signed distance (positive = inside)", "",
           "| bin (px) | cells | images | mean pre | fraction pre > 0 |", "|---|---|---|---|---|"]
    for lo in BIN_EDGES[:-1] + [TAIL_LOW, TAIL_HIGH]:
        s = per_bin[str(lo)]
        if not s["cells"]:
            continue
        label = (f"{lo} to {lo + BIN_W}" if isinstance(lo, int) else
                 ("tail: d < -48 (clipped range)" if lo == TAIL_LOW else "tail: d >= 48 (clipped range)"))
        md.append(f"| {label} | {s['cells']} | {s['images']} | {s['mean_pre']:+.3f} | {s['frac_pre_above_0']:.3f} |")
    md += ["", "## Window types (cross-check)", "", "| window | cells | images | mean pre | fraction pre > 0 |", "|---|---|---|---|---|"]
    for w, s in windows.items():
        if s["cells"]:
            md.append(f"| {w} | {s['cells']} | {s['images']} | {s['mean_pre']:+.3f} | {s['frac_pre_above_0']:.3f} |")
    md += ["", "## Paired within-image contrasts (mean difference in pre, 95% cluster bootstrap)", ""]
    for name, c in contrasts.items():
        if c.get("images_with_both"):
            md.append(f"- {name}: {c['mean_diff_pre']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] "
                      f"over {c['images_with_both']} images ({c['images_near_higher']} with the first band higher)")
        else:
            md.append(f"- {name}: no image has both bands")
    md += ["", "## Sanity checks before scaling up", "",
           "- Crops: red outline = annotated mask edge; the cell is the centre of each 64 px tile.",
           "- Cells in the no-mask band should be the only ones with d = NaN.",
           "- Fully interior windows should have d > 0 at their centre; fully background windows d < 0.",
           "- Band counts per image: a band with very few cells makes its mean unreliable.",
           "- Crops: check that near-boundary crops straddle an edge, and that counterexamples are real.",
           "", f"Crops: {CROPS}"]
    md_file = AUDIT / f"boundary_preference{tag}_summary.md"
    md_file.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {json_file}\nsaved: {md_file}")


if __name__ == "__main__":
    main()
