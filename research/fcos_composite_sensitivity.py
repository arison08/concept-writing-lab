"""Compositing sensitivity for the FCOS person/context factorial.

Re-renders the eligible smoke cases of `fcos_person_context` under four compositing variants (removal ring 3 or 1 px ×
Gaussian feather or hard mask). Target, 1.20× scale, push-pull fill and eligibility are fixed. Each variant keeps its
own unscaled cut-and-paste identity composite. Within each feathered variant, the identity perturbation is split
into removal-ring fill, the feather tail outside the mask, and fill bleeding into the mask edge. The runner compares
each identity composite with the untouched image and each combined arm with native zoom, using the factorial
runner's discrepancy flags.
"""
import argparse
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import fcos_aug_pilot as pilot
import fcos_fixed_canvas_zoom as zoom
import fcos_fpn_direction as fpn
import fcos_mechanism as mech
import fcos_person_context as pc
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_composite_sensitivity"
SOURCE = pc.OUT / "smoke_v1"          # eligibility and reference 3-px results come from this finished smoke
SCALE = pc.SCALE

# (ring radius px, feathered). ring3_feather is the existing pipeline; ring1_feather and ring3_hard are the
# prespecified sensitivity arms; ring1_hard completes the ring × feather factorial.
VARIANTS = {"ring3_feather": (3, True), "ring1_feather": (1, True), "ring3_hard": (3, False), "ring1_hard": (1, False)}
REFERENCE = "ring3_feather"
REVISED = ("ring1_feather", "ring3_hard", "ring1_hard")
COMPOSITES = ("identity", "person", "context", "both")
DECOMP = ("ring_hard", "ring_feathered", "bleed_only")     # feathered variants only
SHARED = ("untouched", "native_zoom")
HALO_PX = 3               # band beyond the mask in which a 1-px ring leaves possible target halo
DIFF_GAIN = 4.0           # saved signed difference images: 128 + gain · 255 · Δ, clipped
TOL_DECOMP = 1e-6         # float32 reconstruction of the identity composite from its pixel components
COHORTS = pc.COHORTS


# ------------------------------------------------------------------------------------------------ rendering
def removal_region(mask, others, radius):
    ring = pc.dilate(mask, radius) & ~mask
    if others is not None:
        ring &= ~others
    return mask | ring


def alphas(mask, center, feather, dtype):
    if feather:
        a = pc.gaussian_blur(mask[None].to(dtype))[0].clamp(0, 1)
        return a, zoom.warp(a[None], center, SCALE)[0][0]
    hard = mask.to(dtype)
    return hard, (zoom.warp(hard[None], center, SCALE)[0][0] >= 0.5).to(dtype)


def render_variant(image, mask, center, others, radius, feather):
    removal = removal_region(mask, others, radius)
    alpha, alpha_s = alphas(mask, center, feather, image.dtype)
    plate = pc.fill(image, removal)
    hole = removal.to(image.dtype)
    big = lambda x: zoom.warp(x, center, SCALE)[0]
    fg_s, plate_s, hole_s = big(image), big(plate), big(hole[None])[0]
    arms = {"identity": pc.composite(image, alpha, plate), "person": pc.composite(fg_s, alpha_s, plate),
            "context": pc.composite(image, alpha, plate_s), "both": pc.composite(fg_s, alpha_s, plate_s)}
    ring = (removal & ~mask).to(image.dtype)
    inside = mask.to(image.dtype)
    delta = plate - image
    parts = {"ring": ring * delta, "tail": -ring * alpha * delta, "bleed": inside * (1 - alpha) * delta}
    if feather:
        arms["ring_hard"] = image + parts["ring"]
        arms["ring_feathered"] = image + parts["ring"] + parts["tail"]
        arms["bleed_only"] = image + parts["bleed"]
    recon = image + parts["ring"] + parts["tail"] + parts["bleed"]
    area = float(mask.sum())
    visible = {"identity": (1 - alpha) * hole, "person": (1 - alpha_s) * hole,
               "context": (1 - alpha) * hole_s, "both": (1 - alpha_s) * hole_s}
    # Possible halo: pixels just outside the mask that this ring keeps (protected neighbours excluded).
    band = pc.dilate(mask, HALO_PX) & ~removal
    if others is not None:
        band &= ~others
    band_s = big(band[None].to(image.dtype))[0]
    exposed = band_s * (1 - alpha)
    outside = ~removal & (alpha == 0)
    spill = ~removal & (alpha > 0)
    single = arms["context"] != plate_s
    meta = {
        "mask_px": area, "removal_px": float(removal.sum()), "ring_px": float(ring.sum()),
        "visible_fill_px": {k: float(v.sum()) for k, v in visible.items()},
        "visible_fill_frac": {k: float(v.sum()) / area for k, v in visible.items()},
        "fill_by_region_px": {"ring": float(((1 - alpha) * ring).sum()),
                              "inside_mask": float(((1 - alpha) * inside * hole).sum())},
        "decomposition_max_abs": float((recon - arms["identity"]).abs().max()),
        "target_pixels_left_in_plate": int((mask & ~removal).sum()),
        "context_differs_only_under_alpha": bool(not (single.any(0) & (alpha == 0)).any()),
        "identity_outside_edit_exact": bool(torch.equal(arms["identity"][:, outside], image[:, outside])),
        "identity_spill_max_abs": float((arms["identity"] - image)[:, spill].abs().max()) if bool(spill.any()) else 0.0,
        "halo_band_px": float(band.sum()),
        "halo_exposed_in_context_px": float(exposed.sum()),
    }
    aux = {"alpha": alpha, "alpha_s": alpha_s, "hole": hole, "hole_s": hole_s, "exposed": exposed, "plate_s": plate_s}
    return arms, aux, meta


# ------------------------------------------------------------------------------------------------ measurement
def run_arm(model, image, clean):
    run = mech.forward(model, image, "orig", 1.0, with_model_ref=False)
    trace = mech.replay(run)
    if not mech.exact_equal(trace.outputs(), run.native):
        raise RuntimeError("Replay differs from native detections")
    zoom.equal_grids(clean, run)
    return run, trace


def arm_metrics(run, trace, anns, aid, keys, anchor):
    box = pc.target_box(anns, aid)
    t = zoom.target(mech.match(trace, anns), aid)
    l, k = anchor
    return {"recovered": int(t["success"]), "matched": t["matched"], "score": t["score"], "key": t["key"],
            "iou": t["iou"], "anchor_logit": float(run.cls[l][k, pilot.PERSON]),
            "anchor_ctr": float(run.ctr[l][k, 0]), "anchor_score": trace.score(l, k),
            "anchor_iou": mech.iou1(trace.box_orig(l, k).double().cpu(),
                                    torch.as_tensor(box, dtype=torch.float64)),
            "logit": float(np.mean([float(run.cls[a][b, pilot.PERSON]) for a, b in keys]))}


def ann_key(arm):
    return arm if arm in ("person", "context", "both", "native_zoom") else "identity"


def measure(model, coco, device, iid, entries, reference, image_dir):
    saved, image = fpn.image_input(coco, iid, device)
    anns = saved["annotations"]
    shape = tuple(image.shape[-2:])
    clean_run = mech.forward(model, image, "orig", 1.0, with_model_ref=False)
    clean_trace = mech.replay(clean_run)
    if not mech.exact_equal(clean_trace.outputs(), clean_run.native):
        raise RuntimeError("Clean replay differs")
    clean_match = mech.match(clean_trace, anns)
    masks = pc.instance_masks(coco, iid, device)
    objects = {o["ann_id"]: o for o in saved["objects"]}
    out = {"image_id": iid, "cases": [], "checks": defaultdict(int)}
    for e in entries:
        aid, center = e["ann_id"], tuple(e["center"])
        mask = masks[aid]["mask"]
        protect = pc.others_union(masks, aid, mask)
        base = fpn.verify_base(clean_match, saved, "orig", clean_match["gt_ids"].index(aid), objects[aid])
        keys = mech.region_members(clean_trace, tuple(base["key"]))
        anchor = tuple(base["key"])
        by_arm = pc.arm_annotations(anns, aid, center, shape)
        case = {"image_id": iid, "ann_id": aid, "outcome": e["outcome"], "anchor": list(anchor),
                "keys": [list(k) for k in keys], "arms": {}, "render": {}}
        native = zoom.zoom_inputs(image, center)[0]
        for name, img in (("untouched", image), ("native_zoom", native)):
            run, trace = (clean_run, clean_trace) if name == "untouched" else run_arm(model, img, clean_run)
            case["arms"][name] = arm_metrics(run, trace, by_arm[ann_key(name)], aid, keys, anchor)
            out["checks"]["grid_equal"] += name != "untouched"
        crops = {}
        for variant, (radius, feather) in VARIANTS.items():
            arms, aux, meta = render_variant(image, mask, center, protect, radius, feather)
            again, _, _ = render_variant(image, mask, center, protect, radius, feather)
            if any(not torch.equal(arms[k], again[k]) for k in arms):
                raise RuntimeError("Rendering is not deterministic")
            if (meta["target_pixels_left_in_plate"] or not meta["context_differs_only_under_alpha"]
                    or not meta["identity_outside_edit_exact"] or meta["identity_spill_max_abs"] > pc.TOL_COMPOSITE
                    or meta["decomposition_max_abs"] > TOL_DECOMP):
                raise RuntimeError(f"Composite check failed for {variant}: {meta}")
            out["checks"]["render_checks"] += 1
            if variant == REFERENCE and meta["visible_fill_px"] != e["render"]["visible_fill_px"]:
                raise RuntimeError("3-px reference does not reproduce the factorial renderer")
            case["render"][variant] = meta
            for arm, img in arms.items():
                run, trace = run_arm(model, img, clean_run)
                out["checks"]["grid_equal"] += 1
                case["arms"][f"{variant}/{arm}"] = arm_metrics(run, trace, by_arm[ann_key(arm)], aid, keys, anchor)
            crops[variant] = (arms, aux)
        if not feather_hard_agree(case):
            raise RuntimeError("ring3_hard identity differs from the ring-only component of ring3_feather")
        out["checks"]["hard_equals_ring_component"] += 1
        if reference is not None:
            ref = reference[aid]["arms"]
            for arm in ("untouched", "native_zoom") + COMPOSITES:
                mine = case["arms"][arm if arm in SHARED else f"{REFERENCE}/{arm}"]
                if any(mine[k] != ref[arm][k] for k in ("score", "key", "matched", "anchor_logit", "logit")):
                    raise RuntimeError(f"Reference arm {arm} differs from the factorial smoke")
                out["checks"]["reference_arms_equal"] += 1
        save_images(image_dir, iid, aid, e, image, native, crops, case)
        out["cases"].append(case)
    out["checks"] = dict(out["checks"])
    return out


def feather_hard_agree(case):
    """The ring-only component of the feathered 3-px pipeline and the hard 3-px identity are the same image up to
    float32 rounding, so their detector readouts must agree closely."""
    a, b = case["arms"]["ring3_feather/ring_hard"], case["arms"]["ring3_hard/identity"]
    return a["key"] == b["key"] and abs(a["anchor_logit"] - b["anchor_logit"]) < 1e-3


# ------------------------------------------------------------------------------------------------ images
def crop_box(entry, shape):
    x1, y1, x2, y2 = entry["bbox"]
    cx, cy = entry["center"]
    h, w = shape
    half = 1.25 * max(x2 - x1, y2 - y1) * SCALE
    return max(0, int(cx - half)), min(w, int(cx + half) + 1), max(0, int(cy - half)), min(h, int(cy + half) + 1)


def to_png(x):
    arr = x.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
    arr = arr.transpose(1, 2, 0) if arr.ndim == 3 else arr
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def signed(d):
    return (0.5 + DIFF_GAIN * d).clamp(0, 1)


def save_images(root, iid, aid, entry, image, native, crops, case):
    a, b, c, d = crop_box(entry, image.shape[-2:])
    sl = lambda x: x[..., c:d, a:b]
    folder = root / f"image_{iid}_ann_{aid}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "untouched.png").write_bytes(to_png(sl(image)))
    (folder / "native_zoom.png").write_bytes(to_png(sl(native)))
    for variant, (arms, aux) in crops.items():
        files = {
            "identity": arms["identity"], "context": arms["context"], "both": arms["both"],
            "identity_minus_untouched": signed(arms["identity"] - image),
            "both_minus_native": signed(arms["both"] - native),
            "fill_identity": (1 - aux["alpha"]) * aux["hole"], "fill_context": (1 - aux["alpha"]) * aux["hole_s"],
            "fill_both": (1 - aux["alpha_s"]) * aux["hole_s"], "halo_exposed_context": aux["exposed"],
        }
        for k in DECOMP:
            if k in arms:
                files[f"{k}_minus_untouched"] = signed(arms[k] - image)
        for name, x in files.items():
            (folder / f"{variant}__{name}.png").write_bytes(to_png(sl(x)))
        sheet(folder / f"{variant}__sheet.jpg", {k: sl(v) for k, v in files.items()}, case, variant)


def sheet(path, tiles, case, variant, size=180):
    pics = []
    for name, t in tiles.items():
        arr = t.clamp(0, 1).mul(255).round().to(torch.uint8).cpu().numpy()
        arr = arr.transpose(1, 2, 0) if arr.ndim == 3 else np.repeat(arr[..., None], 3, -1)
        p = Image.fromarray(arr)
        p = p.resize((size, max(1, round(size * p.height / p.width))), Image.NEAREST)
        canvas = Image.new("RGB", (size, p.height + 28), "white")
        canvas.paste(p, (0, 28))
        arm = case["arms"].get(f"{variant}/{name}")
        label = name if arm is None else f"{name} {arm['anchor_score']:.2f} ({arm['anchor_logit']:+.2f})"
        ImageDraw.Draw(canvas).text((3, 7), label[:34], fill="black")
        pics.append(canvas)
    cols = 4
    th = max(p.height for p in pics)
    out = Image.new("RGB", (cols * size, th * ((len(pics) + cols - 1) // cols)), "white")
    for i, p in enumerate(pics):
        out.paste(p, ((i % cols) * size, (i // cols) * th))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=90)
    path.write_bytes(buf.getvalue())


# ------------------------------------------------------------------------------------------------ scoring
METRIC_KEYS = ("anchor_logit", "anchor_ctr", "anchor_iou", "anchor_score", "logit")


def paired(cases, a, b):
    rows = []
    for c in cases:
        x, y = c["arms"][a], c["arms"][b]
        rows.append({"image_id": c["image_id"], "ann_id": c["ann_id"], "outcome": c["outcome"],
                     "status": f"{y['recovered']}→{x['recovered']}",
                     **{k: x[k] - y[k] for k in METRIC_KEYS}})
    return rows


def summary(cases, a, b, joint_rms=None):
    rows = paired(cases, a, b)
    n = len(rows)
    if not n:
        return None
    out = {"n": n, "recovered_a": sum(c["arms"][a]["recovered"] for c in cases),
           "recovered_b": sum(c["arms"][b]["recovered"] for c in cases),
           "flips": sum(c["arms"][a]["recovered"] != c["arms"][b]["recovered"] for c in cases),
           **{f"mean_{k}": float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS},
           **{f"rms_{k}": float(np.sqrt(np.mean([r[k] ** 2 for r in rows]))) for k in ("anchor_logit", "logit")}}
    if joint_rms is not None:
        out["joint_rms"] = joint_rms
        out["large"] = bool(out["rms_logit"] >= pc.DISCREPANCY_RATIO * joint_rms
                            or out["flips"] >= pc.DISCREPANCY_FLIPS * n)
    return out


def score(records):
    cases = [c for r in records for c in r["cases"]]
    groups = {"all": cases, **{g: [c for c in cases if c["outcome"] == g] for g in COHORTS}}
    result = {"discrepancies": {}, "decomposition": {}, "contrasts": {}, "per_case": {}, "fill": {}}
    for g, cs in groups.items():
        if not cs:
            continue
        for v in VARIANTS:
            joint = summary(cs, f"{v}/both", f"{v}/identity")
            jr = joint["rms_logit"]
            result["discrepancies"][f"{g}/{v}"] = {
                "identity − untouched": summary(cs, f"{v}/identity", "untouched", jr),
                "both − native zoom": summary(cs, f"{v}/both", "native_zoom", jr)}
            result["contrasts"][f"{g}/{v}"] = {
                "person": summary(cs, f"{v}/person", f"{v}/identity"),
                "context": summary(cs, f"{v}/context", f"{v}/identity"), "joint": joint}
            if VARIANTS[v][1]:
                result["decomposition"][f"{g}/{v}"] = {
                    "ring fill, hard edge": summary(cs, f"{v}/ring_hard", "untouched"),
                    "feather tail outside mask": summary(cs, f"{v}/ring_feathered", f"{v}/ring_hard"),
                    "feather bleed, after ring": summary(cs, f"{v}/identity", f"{v}/ring_feathered"),
                    "feather bleed alone": summary(cs, f"{v}/bleed_only", "untouched"),
                    "total identity": summary(cs, f"{v}/identity", "untouched")}
            result["fill"][f"{g}/{v}"] = {
                "identity_fill_frac_median": float(np.median([c["render"][v]["visible_fill_frac"]["identity"] for c in cs])),
                "context_fill_frac_median": float(np.median([c["render"][v]["visible_fill_frac"]["context"] for c in cs])),
                "ring_fill_px_median": float(np.median([c["render"][v]["fill_by_region_px"]["ring"] for c in cs])),
                "inside_fill_px_median": float(np.median([c["render"][v]["fill_by_region_px"]["inside_mask"] for c in cs])),
                "halo_exposed_px_total": float(sum(c["render"][v]["halo_exposed_in_context_px"] for c in cs))}
    for v in VARIANTS:
        result["per_case"][v] = {"identity − untouched": paired(cases, f"{v}/identity", "untouched"),
                                 "both − native zoom": paired(cases, f"{v}/both", "native_zoom")}
    usable = [v for v in REVISED if not any(result["discrepancies"][f"all/{v}"][k]["large"]
                                            for k in ("identity − untouched", "both − native zoom"))]
    result["usable_variants"] = usable
    result["decision"] = (
        f"Unflagged revised variants: {', '.join(usable)}. A full factorial run with one of them is defensible."
        if usable else
        "Every revised variant still has a flagged identity or combined-versus-native discrepancy. Prioritise the "
        "native scale × translation result and treat person versus context as exploratory.")
    checks = defaultdict(int)
    for r in records:
        for k, v in r["checks"].items():
            checks[k] += v
    result["checks"] = dict(checks)
    return result


# ------------------------------------------------------------------------------------------------ report
def write_report(out, result, man):
    f = lambda x: f"{x:+.3f}"
    L = ["# FCOS compositing sensitivity", "",
         f"{len(man['image_ids'])} smoke images and their {man['cases']} eligible cases from "
         f"`{pilot.rel(SOURCE)}`. Target, {SCALE:.2f}× scale, push-pull fill and eligibility are unchanged. "
         "Variants cross the removal ring (3 or 1 px) with the paste edge (Gaussian feather σ = 1 px, radius 3, "
         "or a hard mask). `ring3_feather` is the existing pipeline; `ring1_feather` and `ring3_hard` are the "
         "prespecified sensitivity arms; `ring1_hard` completes the factorial. Every variant keeps its own "
         "unscaled cut-and-paste identity composite. The anchor is the candidate matched at baseline. Mean logit "
         "averages the region members fixed from the untouched run. Small sample, so no intervals; per-case "
         "rows are in score.json.", "",
         "## Identity versus untouched and combined versus native zoom", "",
         f"Flags use the factorial runner's rule: logit RMS ≥ {pc.DISCREPANCY_RATIO} × joint-effect RMS "
         f"(both − identity, same variant) or ≥ {pc.DISCREPANCY_FLIPS:.0%} threshold flips.", "",
         "| Cases | Variant | Comparison | Recovered (a / b) | Flips | Δ anchor logit | Anchor RMS | Δ mean logit | "
         "Mean-logit RMS | Joint RMS | Δ centerness | Δ IoU | Large |",
         "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for key, d in result["discrepancies"].items():
        g, v = key.split("/")
        for name, s in d.items():
            L.append(f"| {g} | {v} | {name} | {s['recovered_a']}/{s['n']} vs {s['recovered_b']}/{s['n']} | "
                     f"{s['flips']}/{s['n']} | {f(s['mean_anchor_logit'])} | {s['rms_anchor_logit']:.3f} | "
                     f"{f(s['mean_logit'])} | {s['rms_logit']:.3f} | {s['joint_rms']:.3f} | "
                     f"{f(s['mean_anchor_ctr'])} | {f(s['mean_anchor_iou'])} | {'yes' if s['large'] else 'no'} |")
    L += ["", "## What moves the identity composite", "",
          "Within each feathered variant the identity change is split into exact pixel components of "
          "identity − untouched: removal-ring fill with a hard edge, the feather tail that restores original "
          "pixels over that ring, and fill bleeding into the mask edge. Pixels outside these regions are "
          "unchanged, so the identity perturbation is visible fill and these rows locate it. The chain adds "
          "components in that order; 'bleed alone' adds only the inside-mask component.", "",
          "| Cases | Variant | Component | Status flips | Δ anchor logit | Δ centerness | Δ IoU | Δ mean logit |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, d in result["decomposition"].items():
        g, v = key.split("/")
        for name, s in d.items():
            L.append(f"| {g} | {v} | {name} | {s['flips']}/{s['n']} | {f(s['mean_anchor_logit'])} | "
                     f"{f(s['mean_anchor_ctr'])} | {f(s['mean_anchor_iou'])} | {f(s['mean_logit'])} |")
    L += ["", "## Visible fill and halo exposure (all cases)", "",
          "| Variant | Median identity fill / mask | Median context fill / mask | Median ring fill px | "
          "Median inside-mask fill px | Halo-band px exposed in context |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for v in VARIANTS:
        s = result["fill"][f"all/{v}"]
        L.append(f"| {v} | {s['identity_fill_frac_median']:.2f} | {s['context_fill_frac_median']:.2f} | "
                 f"{s['ring_fill_px_median']:.0f} | {s['inside_fill_px_median']:.0f} | {s['halo_exposed_px_total']:.0f} |")
    L += ["", f"Halo-band exposure counts pixels within {HALO_PX} px of the mask that the ring keeps (not protected "
          "neighbours) and that remain visible after the background zoom in the context arm. It is an upper bound "
          "on a possible partial outline from polygon underestimation, not a detected copy. Every variant passed "
          "the structural single-copy checks: no target-mask pixel survives in the plate and the context arm "
          "differs from the zoomed plate only under the original-scale alpha.", "",
          "## Person and context contrasts by variant (descriptive)", "",
          "| Cases | Variant | Contrast | Recovered (a / b) | Δ anchor logit | Δ mean logit |",
          "| --- | --- | --- | ---: | ---: | ---: |"]
    for key, d in result["contrasts"].items():
        g, v = key.split("/")
        if g != "all":
            continue
        for name, s in d.items():
            L.append(f"| {g} | {v} | {name} | {s['recovered_a']}/{s['n']} vs {s['recovered_b']}/{s['n']} | "
                     f"{f(s['mean_anchor_logit'])} | {f(s['mean_logit'])} |")
    L += ["", "## Per-case anchor-logit changes", "",
          "| Image | Annotation | Cohort | " + " | ".join(f"{v} id−untouched" for v in VARIANTS) + " | "
          + " | ".join(f"{v} both−native" for v in VARIANTS) + " |",
          "| --- | --- | --- |" + " ---: |" * (2 * len(VARIANTS))]
    first = result["per_case"][REFERENCE]["identity − untouched"]
    for i, row in enumerate(first):
        cells = [f"{f(result['per_case'][v]['identity − untouched'][i]['anchor_logit'])} "
                 f"({result['per_case'][v]['identity − untouched'][i]['status']})" for v in VARIANTS]
        cells += [f"{f(result['per_case'][v]['both − native zoom'][i]['anchor_logit'])} "
                  f"({result['per_case'][v]['both − native zoom'][i]['status']})" for v in VARIANTS]
        L.append(f"| {row['image_id']} | {row['ann_id']} | {row['outcome']} | " + " | ".join(cells) + " |")
    L += ["", "Status is untouched→identity (or native→both) recovery at 0.50.", "", "## Reading", "",
          result["decision"], "", f"Checks: `{json.dumps(result['checks'])}`. Failures abort."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ checks
def synthetic_checks():
    pc.synthetic_checks()
    d = torch.float64
    h, w = 64, 80
    y, x = torch.meshgrid(torch.arange(h, dtype=d), torch.arange(w, dtype=d), indexing="ij")
    image = torch.stack((0.1 + 0.002 * x, 0.2 + 0.003 * y, 0.5 + 0.001 * (x + y)))
    mask = torch.zeros(h, w, dtype=torch.bool)
    mask[22:42, 32:46] = True
    # The red person extends 2 px beyond its annotated mask, as an underestimated COCO polygon would.
    halo = pc.dilate(mask, 2)
    image[:, halo] = torch.tensor([1.0, 0.0, 0.0], dtype=d)[:, None]
    center = (39.0, 32.0)
    red_outside = {}
    for v, (radius, feather) in VARIANTS.items():
        arms, aux, meta = render_variant(image, mask, center, None, radius, feather)
        assert meta["target_pixels_left_in_plate"] == 0 and meta["context_differs_only_under_alpha"]
        assert meta["identity_outside_edit_exact"] and meta["decomposition_max_abs"] <= pc.TOL_SYNTHETIC
        if not feather:
            assert set(aux["alpha"].unique().tolist()) <= {0.0, 1.0}
            assert set(aux["alpha_s"].unique().tolist()) <= {0.0, 1.0}
            assert torch.equal(arms["identity"][:, mask], image[:, mask]), "hard paste changed the person"
        else:
            torch.testing.assert_close(arms["identity"], arms["ring_feathered"] + (arms["bleed_only"] - image),
                                       atol=pc.TOL_SYNTHETIC, rtol=0)
        red = (arms["context"][0] > 0.6) & (arms["context"][1] < 0.3) & (aux["alpha"] == 0)
        red_outside[v] = int(red.sum())
        assert (meta["halo_exposed_in_context_px"] > 0) == (radius < 2)
    # A 3-px ring removes the 2-px halo; a 1-px ring leaves a detectable outline that the exposure metric flags.
    assert red_outside["ring3_feather"] == red_outside["ring3_hard"] == 0, red_outside
    assert red_outside["ring1_feather"] > 0 and red_outside["ring1_hard"] > 0, red_outside
    # Radius-3 hard ring equals the hard-ring component of the feathered pipeline.
    a, _, _ = render_variant(image, mask, center, None, 3, True)
    b, _, _ = render_variant(image, mask, center, None, 3, False)
    torch.testing.assert_close(a["ring_hard"], b["identity"], atol=pc.TOL_SYNTHETIC, rtol=0)
    return {"halo_red_pixels_outside_alpha": red_outside, "tolerance_decomposition_real": TOL_DECOMP,
            "tolerance_synthetic": pc.TOL_SYNTHETIC, "passed": True}


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--test", action="store_true", help="run synthetic checks only")
    args = ap.parse_args()
    synth = synthetic_checks()
    print("Synthetic checks passed", flush=True)
    if args.test:
        return
    if not args.tag:
        raise SystemExit("--tag is required for a run")
    src_man = json.loads((SOURCE / "manifest.json").read_text())
    if not (SOURCE / "score.json").exists():
        raise SystemExit("The factorial smoke is not finished")
    cohort = json.loads((SOURCE / "cohort.json").read_text())["cases"]
    ids = pc.guard(src_man["image_ids"])
    eligible = defaultdict(list)
    for r in cohort:
        if not r["excluded"]:
            eligible[r["image_id"]].append(r)
    reference = {}
    for iid in ids:
        for c in pilot.read_gz(SOURCE / "shards" / f"image_{iid}.json.gz")["cases"]:
            reference[c["ann_id"]] = c
    device = torch.device(args.device)
    if str(device) != src_man["device"]:
        print(f"Device differs from {src_man['device']}: reference equality is not required", flush=True)
        reference = None
    out = OUT / args.tag
    files = (__file__, pc.__file__, zoom.__file__)
    man = {"image_ids": ids, "cases": sum(map(len, eligible.values())), "device": str(device), "scale": SCALE,
           "variants": {k: {"ring_px": r, "feather": f} for k, (r, f) in VARIANTS.items()},
           "reference": REFERENCE, "revised": list(REVISED), "feather": {"sigma": pc.FEATHER_SIGMA,
           "radius": pc.FEATHER_RADIUS}, "hard_scaled_alpha": "bilinear-warped mask ≥ 0.5",
           "fill": pc.FILL_RULE, "halo_band_px": HALO_PX, "diff_gain": DIFF_GAIN,
           "flags": {"ratio": pc.DISCREPANCY_RATIO, "flips": pc.DISCREPANCY_FLIPS}, "synthetic": synth,
           "source": pilot.rel(SOURCE), "source_manifest_sha256": pilot.sha(SOURCE / "manifest.json"),
           "source_cohort_sha256": pilot.sha(SOURCE / "cohort.json"),
           "source_shards_sha256": digest_of_shards(SOURCE),
           "code_sha256": {**fpn.hashes(), **{pilot.rel(Path(f)): pilot.sha(Path(f)) for f in files}},
           "weights_sha256": pilot.sha(pilot.CHECKPOINT), "torch": torch.__version__}
    path = out / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != man or (out / "score.json").exists():
            raise SystemExit("Use a fresh tag")
    else:
        pilot.write_new(path, man)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    shards = out / "shards"
    shards.mkdir(exist_ok=True)
    records, start = [], time.time()
    for i, iid in enumerate(ids, 1):
        p = shards / f"image_{iid}.json.gz"
        if p.exists():
            r = pilot.read_gz(p)
        else:
            with torch.inference_mode():
                r = measure(model, coco, device, iid, eligible.get(iid, []), reference, out / "images")
            pilot.write_gz(p, r)
        records.append(r)
        print(f"[{i}/{len(ids)}] image {iid}: {len(r['cases'])} cases, {time.time() - start:.0f}s", flush=True)
    result = score(records)
    write_report(out, result, man)
    pilot.write_new(out / "score.json", {**result, "manifest_sha256": pilot.sha(path)})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    main()
