"""Measurement loop (resumable, per image) and replay checks against saved runs."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from visual_runner import store
from visual_runner.families import FAMILIES, lum
from visual_runner.features import FeatureBank
from visual_runner.measure import Detector

GRAY_ID = 0


def route_channels(spec, n=112):
    if spec == "all":
        return list(range(n))
    if isinstance(spec, str) and spec.startswith("complement:"):
        ex = {int(c) for c in spec.split(":", 1)[1].split(",")}
        return [c for c in range(n) if c not in ex]
    return [int(c) for c in spec]


def families_for(proto, smoke):
    fams = []
    for f in proto["family"]:
        cfg = dict(f)
        if smoke and "smoke" in f:
            cfg.update(f["smoke"])
        fams.append(FAMILIES[f["name"]](cfg, proto["protocol"]["seed"]))
    return fams


def measure_image(det, bank, proto, image_id, fams, cells, anchors, smoke):
    from natural_orientation_attenuation import HEADROOM
    upstream = proto["measure"]["upstream_channels"]
    capture = set(proto["measure"].get("capture", []))
    routes = proto["measure"]["patch_routes"]
    batch = proto["measure"]["batch"]
    gray = image_id == GRAY_ID
    raw = torch.full((3, 320, 320), 0.5) if gray else det.hinge.fb.image_tensor(det.model, det.coco, image_id)
    ctx = {"image_id": image_id, "raw": raw, "headroom": HEADROOM + (1 - 2 * HEADROOM) * raw, "cache": {}}
    rows, caps = [], {}

    def row(cell, family, condition, role, route, out, b, classes, img=None, extra=None):
        rid = store.row_id(image_id, cell[0], cell[1], family, condition, route)
        vals = det.readouts(out, b, cell, anchors, classes, upstream)
        r = {"row": rid, "image_id": image_id, "cell": list(cell), "unit": f"{image_id}:r{cell[0]}c{cell[1]}",
             "family": family, "condition": condition, "role": role, "route": route,
             "r": [store.f32(vals[k]) for k in store.readout_keys(anchors, upstream)]}
        if img is not None:
            f = bank(lum(img.clamp(0, 1)).numpy(), cell)
            r["features"] = {k: [store.f32(x) for x in v] if isinstance(v, list) else store.f32(v) for k, v in f.items()}
        if extra:
            r.update(extra)
        if capture and route == "full":
            caps[rid] = det.capture(out, b, cell, capture)
        rows.append(r)

    if not gray and proto["measure"].get("photos", True):
        out = det.forward([raw], batch)
        for cell in cells:
            cl = det.fixed_classes(out, 0, cell, anchors)
            row(cell, "photo", "unedited", "photo", "full", out, 0, cl, raw, {"classes": cl})
    for fam in fams:
        if (fam.canvas == "gray") != gray:
            continue
        fcells = [tuple(c) for c in fam.cfg.get("cells", cells)]
        conds = fam.conditions()
        for cell in fcells:
            ctrl_ids = sorted({c["control"] for c in conds})
            ctrl_imgs = [fam.control_image(ctx, cell, k) for k in ctrl_ids]
            rendered = [fam.render(ctx, cell, c) for c in conds]
            imgs = ctrl_imgs + [im.clamp(0, 1) for im, _ in rendered]
            out = det.forward(imgs, batch)
            cls = {}
            for k, (cid_, im) in enumerate(zip(ctrl_ids, ctrl_imgs)):
                cls[cid_] = det.fixed_classes(out, k, cell, anchors)
                row(cell, fam.name, cid_, "control", "full", out, k, cls[cid_], im, {"classes": cls[cid_]})
            for i, (c, (im, st)) in enumerate(zip(conds, rendered)):
                b = len(ctrl_ids) + i
                row(cell, fam.name, c["id"], "edit", "full", out, b, cls[c["control"]], im,
                    {"params": c["params"], "control": c["control"], "pixel": st})
            pr = fam.cfg.get("patch_routes", [])
            where = fam.cfg.get("patch_where", {})
            if pr:
                xs, meta = [], []
                for i, c in enumerate(conds):
                    if any(c["params"].get(k) not in v for k, v in where.items()):
                        continue
                    rb, db = ctrl_ids.index(c["control"]), len(ctrl_ids) + i
                    for route in pr:
                        xs.append(det.patch(out["x"][rb], out["x"][db], cell, route_channels(routes[route])))
                        meta.append((c, route))
                pout = det.forward_x(xs, batch)
                for j, (c, route) in enumerate(meta):
                    row(cell, fam.name, c["id"], "patch", route, pout, j, cls[c["control"]], None,
                        {"control": c["control"]})
    return rows, caps


def manifest(proto, split, ids, prov, smoke, anchors):
    return {"protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
            "code_sha256": store.code_hashes(), "split": split, "split_provenance": prov, "image_ids": ids,
            "smoke": smoke, "anchors": [list(a) for a in anchors], "cells": proto["units"]["cells"],
            "seed": proto["protocol"]["seed"], "families": [f["name"] for f in proto["family"]],
            "readout_keys": store.readout_keys(anchors, proto["measure"]["upstream_channels"])}


def expected_manifest(proto, split, smoke=False):
    ids, provenance = store.split_ids(proto, split)
    if smoke:
        ids = ids[:proto["smoke"][f"images_{split}"]]
    gray_needed = any(FAMILIES[f["name"]].canvas == "gray" for f in proto["family"])
    order = ([GRAY_ID] if gray_needed else []) + ids
    return manifest(proto, split, order, provenance, smoke, store.anchors(proto))


def run_measure(proto, split, tag, images=0, hours=0.0, smoke=False):
    cells = [tuple(c) for c in (proto["units"]["smoke_cells"] if smoke else proto["units"]["cells"])]
    anchors = store.anchors(proto)
    spec = expected_manifest(proto, split, smoke)
    st = store.RunStore(proto, split, tag)
    st.open(spec)
    order = spec["image_ids"]
    if images:
        order = order[:images + (GRAY_ID in order)]
    det = Detector(proto["measure"]["threads"])
    bank = FeatureBank(proto["features"])
    fams = families_for(proto, smoke)
    deadline = time.monotonic() + hours * 3600 if hours else None
    done = sum(st.done(i) for i in order)
    print(f"{store.rel(st.dir)}: {done}/{len(order)} images of this call already complete", flush=True)
    for iid in order:
        if st.done(iid):
            continue
        if deadline and time.monotonic() >= deadline:
            print("time budget reached; rerun the same command to resume", flush=True)
            break
        t0 = time.monotonic()
        rows, caps = measure_image(det, bank, proto, iid, fams, cells, anchors, smoke)
        st.write(iid, rows, caps)
        done += 1
        print(f"[{done}/{len(order)}] image {iid}: {len(rows)} rows in {time.monotonic() - t0:.1f}s", flush=True)
    return st.dir, done == len(order)


# ------------------------------------------------------------------------------------------------ replay checks
def replay(proto):
    """Reproduce saved conditions through the shared path. Returns a dict of max abs differences and pass flags."""
    import channel229_hinge_fresh as hinge
    cfg = proto["replay"]
    det = Detector(proto["measure"]["threads"])
    tol = cfg["tolerance"]
    out = {}
    anchors_all = [(l, t) for l in range(6) for t in range(6)]

    # 0. anchor indexing and full-forward equivalence
    raw = det.hinge.fb.image_tensor(det.model, det.coco, cfg["natural_image"])
    o = det.forward([raw])
    il, _ = det.model.transform([raw])
    feats = list(det.model.backbone(il.tensors).values())
    ref = det.model.head(feats)
    out["full_forward_vs_model"] = float(max((o["cls"] - ref["cls_logits"]).abs().max(),
                                             (o["reg"] - ref["bbox_regression"]).abs().max()))
    worst = 0.0
    for l, f in enumerate(feats):
        cm = det.model.head.classification_head.module_list[l](f)[0]
        rm = det.model.head.regression_head.module_list[l](f)[0]
        h, w = f.shape[-2:]
        for (r, c) in ((0, 0), (h - 1, w - 1), (h // 2, w // 3)):
            for a in range(6):
                idx = det.offsets[l] + (r * w + c) * 6 + a
                worst = max(worst, float((o["cls"][0, idx] - cm[a * 91:(a + 1) * 91, r, c]).abs().max()),
                            float((o["reg"][0, idx] - rm[a * 4:(a + 1) * 4, r, c]).abs().max()))
    out["anchor_index_max_abs"] = worst

    # 1. full-field gratings (upstream_visual_tuning_v1)
    saved = json.loads((hinge.AUDIT / "upstream_visual_tuning_v1.json").read_text())
    pick = [saved["rows"][i] for i in cfg["grating_rows"]]
    from visual_runner.families import GratingFull
    fam = GratingFull({}, 0)
    imgs = [torch.full((3, 320, 320), 0.5)] + [
        fam.render(None, (10, 10), {"params": {"angle": s["angle"], "period": s["period"], "contrast": s["contrast"],
                                               "phase8": s["phase"]}})[0] for s in pick]
    o = det.forward(imgs)
    cl = det.fixed_classes(o, 0, (10, 10), [(0, 5)])
    base = det.readouts(o, 0, (10, 10), [(0, 5)], cl, (53, 72))
    d = 0.0
    for i, s in enumerate(pick, 1):
        v = det.readouts(o, i, (10, 10), [(0, 5)], cl, (53, 72))
        d = max(d, abs(v["x53"] - base["x53"] - s["responses"]["53"]), abs(v["x72"] - base["x72"] - s["responses"]["72"]),
                abs(v["g229_pre"] - base["g229_pre"] - s["whole_stimulus"][0]),
                abs(v["route229_dw"] - base["route229_dw"] - s["whole_stimulus"][1]),
                abs(v["L0t5:dw"] - base["L0t5:dw"] - s["whole_stimulus"][2]))
    out["grating_full_max_abs"] = d
    out["grating_rows_checked"] = len(pick)

    # 2. natural signed texture (attenuation removal 1x, signed addition 1x, dose removal 2x)
    from natural_orientation_attenuation import HEADROOM
    from visual_runner.families import NaturalSignedTexture
    att = json.loads((hinge.AUDIT / "natural_orientation_attenuation_v1.json").read_text())
    signed = json.loads((hinge.AUDIT / "natural_orientation_signed_v1.json").read_text())
    dose = json.loads((hinge.AUDIT / "natural_orientation_dose_v1.json").read_text())
    iid = cfg["natural_image"]
    ctx = {"image_id": iid, "raw": raw, "headroom": HEADROOM + (1 - 2 * HEADROOM) * raw, "cache": {}}
    nst = NaturalSignedTexture({}, 0)
    refs = []
    for r in att["rows"]:
        if r["image_id"] == iid:
            for arm in ("horizontal", "vertical"):
                refs.append((tuple(r["cell"]), arm, "remove", 1.0, r["arms"][arm]))
    for r in signed["doses"]["1.0"]["addition_rows"]:
        if r["image_id"] == iid:
            for arm in ("horizontal", "vertical"):
                refs.append((tuple(r["cell"]), arm, "add", 1.0, r["arms"][arm]))
    for r in dose["doses"]["2.0"]["rows"]:
        if r["image_id"] == iid:
            for arm in ("horizontal", "vertical"):
                refs.append((tuple(r["cell"]), arm, "remove", 2.0, r["arms"][arm]))
    d_x, d_head, d_rms, opp = 0.0, 0.0, 0.0, 0.0
    for cell in sorted({x[0] for x in refs}):
        group = [x for x in refs if x[0] == cell]
        rend = [nst.render(ctx, cell, {"params": {"arm": a, "sign": s, "dose": dz}}) for _, a, s, dz, _ in group]
        o = det.forward([ctx["headroom"]] + [im for im, _ in rend])
        cl = det.fixed_classes(o, 0, cell, [(0, 5)])
        b0 = det.readouts(o, 0, cell, [(0, 5)], cl, (53,))
        for i, ((_, a, s, dz, sv), (_, st)) in enumerate(zip(group, rend), 1):
            v = det.readouts(o, i, cell, [(0, 5)], cl, (53,))
            d_x = max(d_x, abs(v["x53"] - b0["x53"] - sv["values"][0]))
            d_head = max(d_head, abs(v["L0t5:dw"] - b0["L0t5:dw"] - sv["values"][4]))
            d_rms = max(d_rms, abs(st["perturbation_rms"] - sv["rms"]))
            opp = max(opp, st["opposite_pair_max_abs_sum"])
    out.update({"natural_signed_input53_max_abs": d_x, "natural_signed_head_dw_max_abs": d_head,
                "natural_signed_rms_max_abs": d_rms, "natural_signed_opposite_max_abs": opp,
                "natural_signed_arms_checked": len(refs)})

    # 3. orientation context sweep smoke (one image, one cell, all 40 conditions, both orientations)
    from visual_runner.families import ApertureGrating
    sw = Path(hinge.AUDIT / cfg["context_sweep_dir"])
    man = json.loads((sw / "manifest.json").read_text())
    data = json.loads(next(sw.glob("image_*.json")).read_text())
    sweep_cell = tuple(man["cells"][0])
    raw_s = det.hinge.fb.image_tensor(det.model, det.coco, data["image_id"])
    ctx = {"image_id": data["image_id"], "raw": raw_s, "cache": {}}
    ag = ApertureGrating({"radius": 64, "fill": 0.75}, 0)
    act = np.zeros((len(man["periods"]), len(man["contrast"]), 2, 2))
    heads = np.zeros((len(man["periods"]), len(man["contrast"]), 2, 3, 6, 6))
    gates = np.zeros((len(man["periods"]), len(man["contrast"]), 2, 3, 2))
    base_img = ag.control_image(ctx, sweep_cell, None)
    conds = [(i, j, k, ph, ang) for i, p in enumerate(man["periods"]) for j, ct in enumerate(man["contrast"])
             for k, ang in enumerate((90, 0)) for ph in man["phases"]]
    imgs = [base_img] + [ag.render(ctx, sweep_cell, {"params": {"angle": ang, "period": man["periods"][i],
                                                               "contrast": man["contrast"][j], "phase4": ph}})[0]
                         for i, j, k, ph, ang in conds]
    o = det.forward(imgs)
    six = [(0, t) for t in range(6)]
    cl = det.fixed_classes(o, 0, sweep_cell, six)
    b0 = det.readouts(o, 0, sweep_cell, six, cl, (53, 72))
    xs = []
    for n in range(len(conds)):
        xs += [det.patch(o["x"][0], o["x"][n + 1], sweep_cell, [53]), det.patch(o["x"][0], o["x"][n + 1], sweep_cell, [72])]
    po = det.forward_x(xs)
    lab = ("dx", "dy", "dw", "dh", "person_margin", "top_fg_margin")
    for n, (i, j, k, ph, ang) in enumerate(conds):
        modes = [(o, n + 1), (po, 2 * n), (po, 2 * n + 1)]
        v = det.readouts(o, n + 1, sweep_cell, six, cl, (53, 72))
        act[i, j, k] += [v["x53"] - b0["x53"], v["x72"] - b0["x72"]]
        for m, (src, b) in enumerate(modes):
            vv = det.readouts(src, b, sweep_cell, six, cl, (53, 72))
            heads[i, j, k, m] += [[vv[f"L0t{t}:{l}"] - b0[f"L0t{t}:{l}"] for l in lab] for t in range(6)]
            gates[i, j, k, m] += [vv["g229_pre"] - b0["g229_pre"], vv["route229_dw"] - b0["route229_dw"]]
    nph = len(man["phases"])
    out["context_sweep_activation_max_abs"] = float(np.abs(act / nph - np.array(data["activations"])).max())
    out["context_sweep_heads_max_abs"] = float(np.abs(heads / nph - np.array(data["heads"])).max())
    out["context_sweep_gate_route_max_abs"] = float(np.abs(gates / nph - np.array(data["gate_and_route"])).max())
    keys = [k for k in out if k.endswith("max_abs")]
    out["tolerance"] = tol
    out["pass"] = all(out[k] <= tol for k in keys) and out["natural_signed_opposite_max_abs"] == 0.0
    return out
