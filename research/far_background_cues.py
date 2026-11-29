"""Among far-background cells, which visual property separates active from inactive channel-229 cells?

Input: per-cell records from research/boundary_preference.py (--source). Reused: cell pre-activation, signed
distance d, local mask coverage fg, image id, cell index. Images are read again only to compute visual cues
and crops.

Scope: far background = signed distance d <= -24 px AND local mask coverage fg == 0 (no annotated object in
the cell's 16 x 16 window). Cells with no usable mask (d is NaN) are excluded.

Split (before any cue is looked at): unique image IDs sorted, shuffled with random.Random(SEED = 0).
  Discovery = first ceil(n/2) images, validation = the rest. The split is written to the JSON.

Pairing (tolerances fixed here, before scoring):
  active cell  : pre > 0 ; inactive cell : pre <= 0 ; same image ; far background.
  match if |distance to nearest object (-d) difference| <= TOL_OBJ (8 px)
       and |distance to image border difference| <= TOL_BORDER (16 px)
       and grid (Chebyshev) distance <= MAX_GRID (4 cells).
  Each inactive cell is used at most once; the nearest candidate (by grid distance) is taken.
  Unmatched active cells are counted and reported.

Cues (16 x 16 window of the 320 input at the cell): contrast (std of gray), edge (mean gradient magnitude),
brightness (mean gray), saturation (mean of max - min over RGB). Each cue is a paired difference
active - inactive.

Selection (discovery only): the cue with the largest |balance| = |wins - losses| / (wins + losses), needing
at least MIN_PAIRS pairs and |balance| >= MIN_BALANCE. If no cue meets the bar, the result is "too weak to
pursue" and validation is not scored.
Validation (once): the chosen cue's paired effect (direction-adjusted), its wins/ties/losses, and a
cluster bootstrap over images (2000 resamples). Counterexamples: the validation pairs where the cue points
the other way most strongly.

Crops: for each split, a random sample of pairs and the strongest pairs (plus counterexamples) are saved as
side-by-side panels: a 16 px window (upscaled) and a 64 px context crop, for the active and the inactive cell,
with a red marker at the cell centre, the pre-activation printed, and the annotated mask outline in the
context crop. The two scales are labelled.

Usage (run one at a time):
  .venv/bin/python research/far_background_cues.py --source research/audit/boundary_preference_smoke2.json --tag smoke
  .venv/bin/python research/far_background_cues.py --source research/audit/boundary_preference_pilot.json --tag pilot
"""
import argparse
import contextlib
import io
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
CROPS = AUDIT / "far_background_crops"
CELL = 16
GRID = 20
INPUT = 320
SEED = 0
TOL_OBJ = 8.0
TOL_BORDER = 16.0
MAX_GRID = 4
MIN_PAIRS = 20
MIN_BALANCE = 0.2
CUES = ["contrast", "edge", "brightness", "saturation"]
N_RANDOM_CROPS = 6
N_STRONG_CROPS = 3


def image_tensor(model, coco, iid):
    info = coco.loadImgs(iid)[0]
    raw = read_image(str(COCO_ROOT / "val2017" / info["file_name"]),
                     mode=ImageReadMode.RGB).float() / 255.0
    il, _ = model.transform([raw])
    mean = torch.tensor(model.transform.image_mean).view(3, 1, 1)
    std = torch.tensor(model.transform.image_std).view(3, 1, 1)
    return (il.tensors[0] * std + mean).clamp(0, 1)


def mask_union(coco, iid):
    info = coco.loadImgs(iid)[0]
    mask = np.zeros((INPUT, INPUT), bool)
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
        m = coco.annToMask(ann).astype(np.uint8)
        if m.any():
            import torch.nn.functional as F
            mt = F.interpolate(torch.from_numpy(m).float()[None, None], size=(INPUT, INPUT), mode="nearest")[0, 0]
            mask |= mt.numpy() > 0.5
    return mask


def cell_cues(img):
    gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    gx = torch.zeros_like(gray)
    gy = torch.zeros_like(gray)
    gx[:, :-1] = (gray[:, 1:] - gray[:, :-1]).abs()
    gy[:-1, :] = (gray[1:, :] - gray[:-1, :]).abs()
    mag = gx + gy
    sat = img.max(dim=0).values - img.min(dim=0).values
    out = {}
    for r in range(GRID):
        for c in range(GRID):
            sl = (slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL))
            out[(r, c)] = {"contrast": float(gray[sl].std()), "edge": float(mag[sl].mean()),
                           "brightness": float(gray[sl].mean()), "saturation": float(sat[sl].mean())}
    return out


def match_pairs(active, inactive):
    """Greedy matching within one image. Returns (pairs, unmatched_active_count)."""
    used = set()
    pairs = []
    unmatched = 0
    for a in active:
        best, best_g = None, 1e9
        for j, b in enumerate(inactive):
            if j in used:
                continue
            if abs((-a["d"]) - (-b["d"])) > TOL_OBJ:
                continue
            if abs(a["border"] - b["border"]) > TOL_BORDER:
                continue
            g = max(abs(a["cell"][0] - b["cell"][0]), abs(a["cell"][1] - b["cell"][1]))
            if g <= MAX_GRID and g < best_g:
                best, best_g, best_j = b, g, j
        if best is None:
            unmatched += 1
        else:
            used.add(best_j)
            pairs.append((a, best))
    return pairs, unmatched


def outcome(pairs, cue, sign=1):
    wins = ties = losses = 0
    diffs = []
    for a, b in pairs:
        d = sign * (a["cues"][cue] - b["cues"][cue])
        diffs.append(d)
        if d > 0:
            wins += 1
        elif d == 0:
            ties += 1
        else:
            losses += 1
    n = len(pairs)
    bal = (wins - losses) / (wins + losses) if (wins + losses) else 0.0
    return {"pairs": n, "wins": wins, "ties": ties, "losses": losses, "balance": bal,
            "mean_diff": float(np.mean(diffs)) if diffs else None,
            "median_diff": float(np.median(diffs)) if diffs else None, "_diffs": diffs}


def image_cluster_ci(pairs, cue, sign, reps=2000, seed=1):
    by_img = {}
    for a, b in pairs:
        by_img.setdefault(a["image_id"], []).append(sign * (a["cues"][cue] - b["cues"][cue]))
    ids = list(by_img)
    if not ids:
        return None
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(reps):
        pick = rng.choice(len(ids), len(ids), replace=True)
        stats.append(np.mean([v for k in pick for v in by_img[ids[k]]]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {"ci95": [float(lo), float(hi)], "images": len(ids)}


def panel(img, mask, cell, pre, label):
    """Two-scale panel for one cell: 16 px window (x4) and 64 px context, with marker and mask outline."""
    r, c = cell
    cy, cx = r * CELL + CELL // 2, c * CELL + CELL // 2
    arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    edge = mask & ~np.roll(mask, 1, 0) | mask & ~np.roll(mask, -1, 0) | mask & ~np.roll(mask, 1, 1) | mask & ~np.roll(mask, -1, 1)
    ctx = arr.copy()
    ctx[edge] = [255, 0, 0]
    y0 = max(0, min(INPUT - 64, cy - 32))
    x0 = max(0, min(INPUT - 64, cx - 32))
    context = Image.fromarray(ctx[y0:y0 + 64, x0:x0 + 64]).resize((192, 192), Image.NEAREST)
    win = Image.fromarray(arr[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]).resize((192, 192), Image.NEAREST)
    canvas = Image.new("RGB", (400, 240), (255, 255, 255))
    canvas.paste(win, (4, 36))
    canvas.paste(context, (204, 36))
    dr = ImageDraw.Draw(canvas)
    dr.text((4, 4), f"{label}  pre={pre:+.2f}", fill=(0, 0, 0))
    dr.text((4, 20), "16 px cell window (x4)", fill=(0, 0, 0))
    dr.text((204, 20), "64 px context, red = mask edge", fill=(0, 0, 0))
    for px, py in [(4 + 96, 36 + 96), (204 + 96, 36 + 96)]:
        dr.ellipse([px - 3, py - 3, px + 3, py + 3], outline=(255, 0, 0), width=2)
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    crop_dir = CROPS / (args.tag or "run")
    crop_dir.mkdir(parents=True, exist_ok=True)

    src = json.loads(Path(args.source).read_text())
    recs = [r for r in src["records"] if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]
    img_ids = sorted({r["image_id"] for r in recs})
    rng_split = random.Random(SEED)
    shuffled = list(img_ids)
    rng_split.shuffle(shuffled)
    n_disc = math.ceil(len(shuffled) / 2)
    disc_ids, val_ids = set(shuffled[:n_disc]), set(shuffled[n_disc:])
    print(f"far-background cells: {len(recs)} in {len(img_ids)} images; discovery {len(disc_ids)} images, "
          f"validation {len(val_ids)} images", flush=True)

    weights = SAME_WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))

    by_img = {}
    for r in recs:
        by_img.setdefault(r["image_id"], []).append(r)

    cell_records = {}
    images = {}
    masks = {}
    for iid in img_ids:
        img = image_tensor(model, coco, iid)
        images[iid] = img
        masks[iid] = mask_union(coco, iid)
        cues = cell_cues(img)
        for r in by_img[iid]:
            rr, cc = r["cell"]
            cy = min(INPUT - 1, int(round(rr * CELL + CELL / 2)))
            cx = min(INPUT - 1, int(round(cc * CELL + CELL / 2)))
            border = float(min(cx, cy, INPUT - 1 - cx, INPUT - 1 - cy))
            cell_records[(iid, rr, cc)] = {"image_id": iid, "cell": [rr, cc], "pre": r["pre"],
                                           "active": r["active"], "d": r["d"], "border": border,
                                           "cues": cues[(rr, cc)]}

    def split_pairs(id_set):
        pairs, unmatched_active, contributing = [], 0, set()
        for iid in sorted(id_set):
            cells = [v for k, v in cell_records.items() if k[0] == iid]
            act = [c for c in cells if c["active"]]
            ina = [c for c in cells if not c["active"]]
            pr, um = match_pairs(act, ina)
            pairs.extend(pr)
            unmatched_active += um
            if pr:
                contributing.add(iid)
        return pairs, unmatched_active, contributing

    disc_pairs, disc_unm, disc_img = split_pairs(disc_ids)
    val_pairs, val_unm, val_img = split_pairs(val_ids)
    disc_stats = {c: {k: v for k, v in outcome(disc_pairs, c).items() if k != "_diffs"} for c in CUES}

    eligible = [(c, disc_stats[c]) for c in CUES
                if disc_stats[c]["pairs"] >= MIN_PAIRS and abs(disc_stats[c]["balance"]) >= MIN_BALANCE]
    chosen = None
    if eligible:
        chosen = max(eligible, key=lambda t: abs(t[1]["balance"]))[0]
    sign = 1 if (chosen and disc_stats[chosen]["balance"] >= 0) else -1
    val_result = None
    counterexamples = []
    if chosen:
        vs = outcome(val_pairs, chosen, sign)
        ci = image_cluster_ci(val_pairs, chosen, sign)
        val_result = {k: v for k, v in vs.items() if k != "_diffs"}
        val_result["ci95_images"] = ci
        ranked = sorted(val_pairs, key=lambda ab: sign * (ab[0]["cues"][chosen] - ab[1]["cues"][chosen]))
        counterexamples = ranked[:3]
        strong = ranked[::-1][:N_STRONG_CROPS]
    else:
        strong = []

    rng = random.Random(SEED)
    crop_jobs = []
    for label, pool in [("discovery", disc_pairs), ("validation", val_pairs)]:
        sample = rng.sample(pool, min(N_RANDOM_CROPS, len(pool)))
        for k, (a, b) in enumerate(sample):
            crop_jobs.append((label, f"random_{k}", a, b))
        if label == "validation":
            for k, (a, b) in enumerate(strong):
                crop_jobs.append((label, f"strong_{k}", a, b))
            for k, (a, b) in enumerate(counterexamples):
                crop_jobs.append((label, f"counterexample_{k}", a, b))
    for label, name, a, b in crop_jobs:
        pa = panel(images[a["image_id"]], masks[a["image_id"]], a["cell"], a["pre"], "active")
        pb = panel(images[b["image_id"]], masks[b["image_id"]], b["cell"], b["pre"], "inactive")
        sheet = Image.new("RGB", (pa.width * 2 + 10, pa.height), (255, 255, 255))
        sheet.paste(pa, (0, 0))
        sheet.paste(pb, (pa.width + 10, 0))
        sheet.save(crop_dir / f"{label}_{name}.png")

    out = {"source": args.source, "scope": "d <= -24 px and fg == 0", "seed": SEED,
           "tolerances": {"object_distance_px": TOL_OBJ, "border_px": TOL_BORDER, "grid_cells": MAX_GRID},
           "discovery_images": sorted(disc_ids), "validation_images": sorted(val_ids),
           "pairs": {"discovery": len(disc_pairs), "validation": len(val_pairs)},
           "contributing_images": {"discovery": len(disc_img), "validation": len(val_img)},
           "unmatched_active": {"discovery": disc_unm, "validation": val_unm},
           "discovery_cue_stats": disc_stats, "chosen_cue": chosen, "direction": sign if chosen else None,
           "validation_result": val_result, "counterexamples": [
               {"image_id": a["image_id"], "active_cell": a["cell"], "inactive_cell": b["cell"],
                "active_cue": a["cues"][chosen], "inactive_cue": b["cues"][chosen]}
               for a, b in counterexamples] if chosen else []}
    jf = AUDIT / f"far_background_cues{tag}.json"
    jf.write_text(json.dumps(out, indent=2))

    md = [f"# Far-background cues for channel 229: {args.tag or 'run'}", "",
          f"Scope: far background (d <= -24 px, no annotated mask in the 16 px window). Cells: {len(recs)} in {len(img_ids)} images.",
          f"Split (seed {SEED}): discovery {len(disc_ids)} images, validation {len(val_ids)} images.",
          f"Tolerances: |object distance diff| <= {TOL_OBJ:g} px, |border diff| <= {TOL_BORDER:g} px, grid <= {MAX_GRID} cells.",
          f"Pairs: discovery {len(disc_pairs)} (from {len(disc_img)} images; {disc_unm} active cells unmatched); "
          f"validation {len(val_pairs)} (from {len(val_img)} images; {val_unm} unmatched).", "",
          "## Discovery: active minus inactive, per cue", "",
          "| cue | pairs | wins | ties | losses | balance | mean diff |", "|---|---|---|---|---|---|---|"]
    for c in CUES:
        s = disc_stats[c]
        md.append(f"| {c} | {s['pairs']} | {s['wins']} | {s['ties']} | {s['losses']} | {s['balance']:+.2f} | "
                  f"{s['mean_diff'] if s['mean_diff'] is None else round(s['mean_diff'], 4)} |")
    if not chosen:
        md += ["", "No cue met the bar on discovery (>= 20 pairs and |balance| >= 0.2). Result: too weak to pursue; validation not scored."]
    else:
        v = val_result
        ci = v["ci95_images"]
        md += ["", f"Chosen on discovery: {chosen} ({'higher' if sign > 0 else 'lower'} in active cells).", "",
               "## Validation (scored once)", "",
               f"- pairs {v['pairs']}: wins {v['wins']}, ties {v['ties']}, losses {v['losses']}; balance {v['balance']:+.2f}",
               (f"- mean direction-adjusted difference: {v['mean_diff']:+.4f}" if v["mean_diff"] is not None else "- no pairs"),
               (f"- 95% CI (image cluster bootstrap): [{ci['ci95'][0]:+.4f}, {ci['ci95'][1]:+.4f}] over {ci['images']} images" if ci else "- no CI"),
               "", "Counterexamples (validation pairs where the cue points the other way most strongly):"]
        for ce in out["counterexamples"]:
            md.append(f"- image {ce['image_id']}: active cell {ce['active_cell']} ({chosen} {ce['active_cue']:.3f}) vs inactive {ce['inactive_cell']} ({ce['inactive_cue']:.3f})")
    md += ["", f"Crops: {crop_dir} (16 px window x4 and 64 px context; red marker at the cell centre; red mask edge in context)."]
    mf = AUDIT / f"far_background_cues{tag}_summary.md"
    mf.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


if __name__ == "__main__":
    main()
