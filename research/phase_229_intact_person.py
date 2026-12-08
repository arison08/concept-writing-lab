"""Intact-person surround edit for SSDLite channel 229: does the c2 low-pass result transfer to person-adjacent cells
of native person images (no cutout, no background replacement)?

Protocol: research/phase_protocols/phase_229_intact_person.md.
Outputs:  research/audit/phase_runs/phase_229_intact_person/ (nothing is written anywhere else).

Reused unchanged: channel229_patch_capture (Capture.records, hybrid restoration, frozen split sets, pixel helpers),
phase_229_person_background.edit_pair (the simulator's sigma = 4 px low-pass and energy-matched coarse control on a
region weight, built on phase_229_case_simulator.edit_at / energy / match_scale), mask320 and the pool definition,
phase_gate_predict.Boot (paired whole-image intervals).

Protection: every annotated person mask in the image plus a fixed buffer. Edit weight m = 0 within 16 px of any person,
cosine ramp to 1 at 24 px, 1 beyond. Protected pixels must be bit-identical in every edited image.

Stages (each tag is written once)
  smoke --tag T              4 eligible person images from the 75 development images (already excluded from the run
                             cohort): registration from native forwards, edits, identity replay, restorations, all
                             checks, planted scoring on a multi-image synthetic table, gallery, cohort preview
  run   --smoke S --tag T    cohort (first 200 eligible pool images) -> native forwards -> registration.json (cells,
                             groups, yields; written before any edited forward) -> edits -> score -> report, gallery
"""
import argparse
import base64
import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).parent))
import channel229_patch_capture as pc  # noqa: E402
import phase_229_case_simulator as sim  # noqa: E402
import phase_229_person_background as pb  # noqa: E402
import phase_229_polysemantic_split as ps  # noqa: E402
import phase_gate_predict as gp  # noqa: E402
import run_lock  # noqa: E402
import shortlist_fresh_test as sft  # noqa: E402

STUDY = "phase_229_intact_person"
REPO = ps.REPO
OUT = REPO / "research" / "audit" / "phase_runs" / STUDY
PROTOCOL = REPO / "research" / "phase_protocols" / f"{STUDY}.md"
RUNS = REPO / "research" / "audit" / "phase_runs"
LP_FROZEN = RUNS / "phase_229_lowpass_prediction" / "frozen__v1.json"
PB_SMOKE = RUNS / "phase_229_person_background" / "smoke__v1.json"
PB_REG = RUNS / "phase_229_person_background" / "run__v1" / "registration.json"
REUSED = ["channel229_patch_capture.py", "phase_229_case_simulator.py", "phase_229_person_background.py",
          "phase_229_polysemantic_split.py", "phase_gate_predict.py", "shortlist_fresh_test.py", "run_lock.py"]
CH = pc.CH

# ---- frozen design constants (protocol)
PROTECT, RAMP = 16, 8
MIN_TARGET_AREA, MAX_TARGET_FRAC = 1500, 0.5
MIN_EDIT_FRAC = 0.30                      # image: share of the canvas fully edited (m == 1)
CELL_EDIT_COVER = 0.25                    # cell: share of its 40-120 px annulus fully edited
ADJ_DIST, SURR_DIST = 32, (32, 96)
CLASSES = ("inside", "boundary", "adjacent", "surround")
PERSON_ADJACENT = ("boundary", "adjacent")
DOMINANCE = sim.DOMINANCE                 # E72 - E8 >= 0.30 g
N_SMOKE, N_RUN = 4, 200
MIN_PRIMARY_CELLS, MIN_PRIMARY_IMAGES = 30, 10
BOOT_REPS, BOOT_SEED = 5000, 20261218
REVERSAL_BAR, MIN_DG = 0.5, sim.MIN_DG
TOL = {"real": 1e-4, "decomp": 1e-9, "identity": 1e-12, "energy": 1e-3, "restore_all": 1e-9}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    here = Path(__file__).parent
    return {"runner": sha256(__file__), "protocol": sha256(PROTOCOL) if PROTOCOL.exists() else None,
            **{n: sha256(here / n) for n in REUSED}}


def setup():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)


# ================================================================================================ cohort
def excluded():
    lp = json.loads(LP_FROZEN.read_text())
    sm, reg = json.loads(PB_SMOKE.read_text()), json.loads(PB_REG.read_text())
    pbimg = ({p["image_id"] for p in sm["persons"]} | set(sm["backgrounds"]) | {p["image_id"] for p in reg["persons"]}
             | set(reg["backgrounds"]))
    return {"development_nomination": sorted(ps.cohorts()["development"]),
            "lowpass_gallery": sorted({c["image_id"] for c in lp["cells"]}),
            "person_background": sorted(pbimg)}


def image_geometry(coco, iid):
    """Annotations only. Returns None if ineligible, else the target mask, the union of person masks, distances, m."""
    anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None))
    people = [a for a in anns if a["category_id"] == 1]
    if not people or any(a["iscrowd"] for a in anns):
        return None
    masks = [(a, pb.mask320(coco, a)) for a in people if a.get("segmentation")]
    if len(masks) != len(people):
        return None
    t_ann, t_mask = max(masks, key=lambda am: (int(am[1].sum()), -am[0]["id"]))
    area = int(t_mask.sum())
    if not MIN_TARGET_AREA <= area <= MAX_TARGET_FRAC * 320 * 320:
        return None
    union = np.zeros((320, 320), bool)
    for _, m in masks:
        union |= m.numpy()
    d_all = distance_transform_edt(~union)
    m = np.where(d_all <= PROTECT, 0.0, (1 - np.cos(math.pi * np.clip((d_all - PROTECT) / RAMP, 0, 1))) / 2)
    if (m >= 1.0).mean() < MIN_EDIT_FRAC:
        return None
    return {"image_id": int(iid), "target_ann": int(t_ann["id"]), "target_area": area, "n_people": len(people),
            "target": t_mask.numpy(), "union": union, "m": m, "protected": d_all <= PROTECT,
            "edit_frac": float((m >= 1.0).mean())}


def cohort(coco, ids, n):
    out = []
    for iid in ids:
        g = image_geometry(coco, iid)
        if g is not None:
            out.append(g)
        if len(out) == n:
            break
    return out


def run_pool(coco):
    ex = excluded()
    drop = set().union(*map(set, ex.values()))
    order = sft.shuffled_val_ids(coco)
    ids = [i for a, b in pb.POOL_SLICES for i in order[a:b] if i not in drop]
    ps.sealed_check(coco, ids)
    return ids, ex


# ================================================================================================ cells
def cell_table(geo):
    """Every interior cell with a location class (mask geometry only) and its annulus edit coverage."""
    t, u, m = geo["target"], geo["union"], geo["m"]
    cov = t.reshape(20, 16, 20, 16).mean((1, 3))
    cov_all = u.reshape(20, 16, 20, 16).mean((1, 3))
    dmin = distance_transform_edt(~t).reshape(20, 16, 20, 16).min((1, 3))
    full = m >= 1.0
    rows = []
    for r in range(1, 19):
        for c in range(1, 19):
            if cov[r, c] >= 0.9:
                cls = "inside"
            elif cov[r, c] >= 0.1:
                cls = "boundary"
            elif dmin[r, c] <= ADJ_DIST:
                cls = "adjacent"
            elif SURR_DIST[0] < dmin[r, c] <= SURR_DIST[1] and cov_all[r, c] == 0:
                cls = "surround"
            else:
                continue
            rho, _, _ = pc.geometry((r, c))
            ann = ((rho > pc.R_C) & (rho <= pc.R_OUT)).numpy()
            rows.append({"cell": [r, c], "class": cls, "coverage": float(cov[r, c]), "min_dist_px": float(dmin[r, c]),
                         "annulus_edit_cover": float(full[ann].mean())})
    return rows


def gate_kind(s):
    g = s["g"]
    if g <= 0:
        return "closed"
    if g >= 6:
        return "saturated"
    if s["E72"] > 0 and s["E72"] - s["E8"] >= DOMINANCE * g:
        return "open_72_dominant"
    if s["E8"] > 0 and s["E8"] - s["E72"] >= DOMINANCE * g:
        return "open_8_dominant"
    return "open_other"


def register(cap, img, geo):
    """Native forward and cell registration (before any edited forward)."""
    x0 = cap.tap([img])[0]
    cells = cell_table(geo)
    rec = cap.records(x0, [tuple(c["cell"]) for c in cells])
    nat = pb.cellview(rec, cap)
    for c, s in zip(cells, nat):
        c["native"] = s
        c["gate_kind"] = gate_kind(s)
        c["primary"] = bool(c["class"] in PERSON_ADJACENT and c["gate_kind"] == "open_72_dominant"
                            and c["annulus_edit_cover"] >= CELL_EDIT_COVER)
    return x0, cells, cap.checks(rec)


# ================================================================================================ edits and forwards
def edit_image(cap, img, x0, geo, cells):
    m = torch.from_numpy(geo["m"]).double()
    ims, meta = pb.edit_pair(img, m)
    tap = lambda im: cap.tap([im])[0]
    x = {"target": tap(ims["target"]), "control": tap(ims["control"])}
    x_id = tap(meta["noedit"])                                  # identity replay: dose 0 through the edit path
    cl = [tuple(c["cell"]) for c in cells]
    R = {"native": cap.records(x0, cl), "identity": cap.records(x_id, cl),
         "identity_hybrid": cap.records(x0, cl, x_orig=x0, spec={CH: [72]}),
         "target": cap.records(x["target"], cl), "control": cap.records(x["control"], cl),
         "target_r72": cap.records(x["target"], cl, x_orig=x0, spec={CH: [72]}),
         "control_r72": cap.records(x["control"], cl, x_orig=x0, spec={CH: [72]}),
         "target_rall": cap.records(x["target"], cl, x_orig=x0, spec={CH: list(range(pc.NIN))})}
    rc = pc.merge_checks([cap.checks(R[k]) for k in R])
    prot = torch.from_numpy(geo["protected"])
    em = meta["energy_matched"]
    ident = max(float(np.abs(R[k][q] - R["native"][q]).max()) for k in ("identity", "identity_hybrid")
                for q in ("g", "g_real", "Y", "Y_real", "E72", "E8"))
    rall = max(float(np.abs(R["target_rall"]["g"] - R["native"]["g"]).max()),
               float(np.abs(R["target_rall"]["Y"] - (R["target"]["Y"] - R["target"]["w229"] + R["native"]["w229"])).max()))
    chk = {"records": rc, "protected_changed_max_abs": max(float((ims[a] - img)[:, prot].abs().max()) for a in ims),
           "identity_image_exact": bool(torch.equal(meta["noedit"], img)), "identity_replay_max_abs": ident,
           "restore_all_inputs_max_abs": rall,
           "energy_match_rel": abs(em["target"] - em["control"]) / max(em["control"], 1e-300),
           "pixel_range_ok": bool(all(float(i.min()) >= 0 and float(i.max()) <= 1 for i in ims.values())),
           "edit_frac": geo["edit_frac"]}
    chk["pass"] = bool(rc["pass"] and chk["protected_changed_max_abs"] == 0.0 and chk["identity_image_exact"]
                       and ident <= TOL["identity"] and rall <= TOL["restore_all"] and chk["energy_match_rel"] <= TOL["energy"]
                       and chk["pixel_range_ok"] and chk["edit_frac"] >= MIN_EDIT_FRAC)
    full = geo["m"] >= 1.0
    fine = {k: pb.region_fine_rms(v, m) for k, v in (("native", img), ("target", ims["target"]), ("control", ims["control"]))}
    traces = {k: pb.cellview(R[k], cap) for k in ("native", "target", "control", "target_r72", "control_r72")}
    return traces, ims, chk, {"scale": meta["scale"], "energy_matched": em, "fine_rms_edited_region": fine,
                              "edited_px": int(full.sum())}


def run_images(cap, coco, guard, geos, log=True):
    images, checks, pics = [], [], {}
    t0 = time.time()
    for n, geo in enumerate(geos):
        iid = geo["image_id"]
        guard(iid)
        img = pc.fb.image_tensor(cap.circ.model, coco, iid)
        x0, cells, nchk = register(cap, img, geo)
        images.append({"image_id": iid, "geometry": {k: geo[k] for k in ("target_ann", "target_area", "n_people", "edit_frac")},
                       "cells": cells, "native_checks": nchk, "_img": img, "_x0": x0, "_geo": geo})
        if log and (n + 1) % 20 == 0:
            print(f"  registered {n + 1}/{len(geos)}, {time.time() - t0:.0f}s", flush=True)
    return images


def edit_all(cap, images, log=True, keep=None):
    """keep: image ids whose pictures are kept for the gallery (None = all). Tensors are dropped after editing."""
    checks, pics = [], {}
    t0 = time.time()
    for n, im in enumerate(images):
        traces, ims, chk, meta = edit_image(cap, im["_img"], im["_x0"], im["_geo"], im["cells"])
        for k, c in enumerate(im["cells"]):
            c["arms"] = {a: traces[a][k] for a in traces}
        im["edit"] = meta
        checks.append(chk)
        if keep is None or im["image_id"] in keep:
            pics[im["image_id"]] = (im["_img"], ims["target"], ims["control"], im["_geo"])
        for k in ("_img", "_x0", "_geo"):
            im.pop(k)
        if log and (n + 1) % 20 == 0:
            print(f"  edited {n + 1}/{len(images)}, {time.time() - t0:.0f}s", flush=True)
    return checks, pics


def merge_checks(checks, native_checks):
    nopass = lambda d: {k: v for k, v in d.items() if k != "pass"}
    out = {"records": pc.merge_checks([nopass(c["records"]) for c in checks] + [nopass(c) for c in native_checks])}
    for k in ("protected_changed_max_abs", "identity_replay_max_abs", "restore_all_inputs_max_abs", "energy_match_rel"):
        out[k] = max(c[k] for c in checks)
    out["identity_image_exact"] = all(c["identity_image_exact"] for c in checks)
    out["pixel_range_ok"] = all(c["pixel_range_ok"] for c in checks)
    out["min_edit_frac"] = min(c["edit_frac"] for c in checks)
    out["pass"] = bool(all(c["pass"] for c in checks) and out["records"]["pass"])
    return out


def registration_view(images):
    return [{"image_id": im["image_id"], "geometry": im["geometry"],
             "cells": [{k: c[k] for k in ("cell", "class", "coverage", "min_dist_px", "annulus_edit_cover", "native",
                                          "gate_kind", "primary")} for c in im["cells"]]} for im in images]


def yields(images):
    kinds = ("closed", "open_72_dominant", "open_8_dominant", "open_other", "saturated")
    tab = {cls: {k: 0 for k in kinds} for cls in CLASSES}
    low_cover = {cls: 0 for cls in CLASSES}
    for im in images:
        for c in im["cells"]:
            tab[c["class"]][c["gate_kind"]] += 1
            low_cover[c["class"]] += int(c["annulus_edit_cover"] < CELL_EDIT_COVER)
    prim = [(im["image_id"], c["cell"]) for im in images for c in im["cells"] if c["primary"]]
    adj72 = sum(1 for im in images for c in im["cells"] if c["class"] in PERSON_ADJACENT and c["gate_kind"] == "open_72_dominant")
    return {"by_class_and_gate": tab, "low_annulus_edit_cover": low_cover, "primary_cells": len(prim),
            "primary_images": len({p[0] for p in prim}), "person_adjacent_open_72_before_cover_rule": adj72,
            "images": len(images), "cells": sum(len(im["cells"]) for im in images)}


# ================================================================================================ scoring
def long_rows(images):
    rows = []
    for im in images:
        for c in im["cells"]:
            A = c["arms"]
            n, t, k, r = A["native"], A["target"], A["control"], A["target_r72"]
            bal = lambda z: z["E72"] - z["E8"]
            rows.append({"image_id": im["image_id"], "cell": c["cell"], "class": c["class"], "gate_kind": c["gate_kind"],
                         "primary": c["primary"], "D72": t["E72"] - k["E72"], "dE72_t": t["E72"] - n["E72"],
                         "dE72_c": k["E72"] - n["E72"], "Dbal": bal(t) - bal(k), "dE8_t": t["E8"] - n["E8"],
                         "dE8_c": k["E8"] - n["E8"], "dg": t["g"] - n["g"], "U": t["g"] - r["g"],
                         "dpost": t["post"] - n["post"], "post_U": t["post"] - r["post"],
                         "dw229_t": t["w229"] - n["w229"], "dw229_c": k["w229"] - n["w229"], "dw229_tc": t["w229"] - k["w229"],
                         "w229_restore": r["w229"] - t["w229"], "dY_t": t["Y"] - n["Y"], "dY_c": k["Y"] - n["Y"],
                         "dY_tc": t["Y"] - k["Y"], "Y_remaining": r["Y"] - n["Y"],
                         "gate_native": n["gate_state"], "gate_t": t["gate_state"], "gate_c": k["gate_state"]})
    return rows


def transitions(rows, arm):
    key = {"target": "gate_t", "control": "gate_c"}[arm]
    name = {-1: "closed", 0: "open", 1: "saturated"}
    out = {}
    for r in rows:
        k = f"{name[r['gate_native']]}->{name[r[key]]}"
        out[k] = out.get(k, 0) + 1
    return out


def block(rows, reps, seed):
    """Paired whole-image summaries for one cell group."""
    if not rows:
        return None
    a = lambda k: np.array([r[k] for r in rows], dtype=float)
    img = np.array([r["image_id"] for r in rows])
    B = gp.Boot(img, reps, seed)
    out = {"cells": len(rows), "images": int(B.m)}
    for k in ("D72", "dE72_t", "dE72_c", "Dbal", "dE8_t", "dE8_c", "dg", "U", "dpost", "post_U", "dw229_t", "dw229_c",
              "dw229_tc", "w229_restore", "dY_t", "dY_c", "dY_tc", "Y_remaining"):
        out[k] = B.mean(a(k))
    dg = out["dg"]
    est = bool(dg["ci95"][0] > 0 or dg["ci95"][1] < 0)
    out["fraction_F"] = B.ratio(a("U"), a("dg")) if est else {"value": None, "ci95": [None, None]}
    out["denominator_established"] = est
    out["cells_small_denominator"] = int((np.abs(a("dg")) < MIN_DG).sum())
    out["image_share_D72_negative"] = float((B.per(a("D72")) < 0).mean())
    out["transitions"] = {"lowpass": transitions(rows, "target"), "coarse": transitions(rows, "control")}
    return out


def score(rows, reps=BOOT_REPS, seed=BOOT_SEED):
    prim_rows = [r for r in rows if r["primary"]]
    n_img = len({r["image_id"] for r in prim_rows})
    P = block(prim_rows, reps, seed)
    sparse = len(prim_rows) < MIN_PRIMARY_CELLS or n_img < MIN_PRIMARY_IMAGES
    if P is None:
        label = "too_sparse"
    elif sparse:
        label = "too_sparse"
    else:
        label = "supported" if P["D72"]["ci95"][1] < 0 else "not_supported"
    if P is not None:
        rl = ("denominator_not_established" if not P["denominator_established"] else
              "supported" if P["fraction_F"]["ci95"][0] >= REVERSAL_BAR else "not_supported")
    else:
        rl = "too_sparse"
    geo = {}
    for cls in CLASSES:
        for gk in ("all", "open", "closed"):
            sub = [r for r in rows if r["class"] == cls and (gk == "all" or (gk == "closed") == (r["gate_native"] < 0))]
            geo[f"{cls}|{gk}"] = block(sub, reps, seed)
    return {"primary": {"label": label, "predicted_sign": -1, "too_sparse": bool(sparse or P is None),
                        "rule": f">= {MIN_PRIMARY_CELLS} cells in >= {MIN_PRIMARY_IMAGES} images", "summary": P},
            "restoration": {"label": rl if label != "too_sparse" else "too_sparse", "bar": REVERSAL_BAR},
            "geometry_cohort": geo, "all_cells": block(rows, reps, seed)}


def synthetic_rows(kind, n_img=10, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_img):
        for j in range(1 + (i % 3) * 3):
            prim = kind != "sparse" or (i == 0 and j == 0)
            D = {"supported": -0.2, "opposite": 0.2, "sparse": -0.2, "nodenom": -0.2}[kind] + rng.normal(0, 0.02)
            dg = {"supported": -0.5, "opposite": -0.5, "sparse": -0.5, "nodenom": 0.0}[kind] + rng.normal(0, 0.02)
            U = {"supported": -0.4, "opposite": -0.05, "sparse": -0.4, "nodenom": -0.1}[kind] + rng.normal(0, 0.02)
            r = {"image_id": 1000 + i, "cell": [j, 0], "class": "boundary" if j % 2 else "adjacent", "gate_kind": "open_72_dominant",
                 "primary": prim, "D72": D, "dE72_t": D, "dE72_c": 0.0, "Dbal": D, "dE8_t": 0.0, "dE8_c": 0.0, "dg": dg, "U": U,
                 "dpost": dg, "post_U": U, "dw229_t": 0.1, "dw229_c": 0.0, "dw229_tc": 0.1, "w229_restore": -0.05, "dY_t": 0.2,
                 "dY_c": 0.0, "dY_tc": 0.2, "Y_remaining": 0.1, "gate_native": 0, "gate_t": -1 if j == 0 else 0, "gate_c": 0}
            rows.append(r)
    return rows


def planted():
    s = {k: score(synthetic_rows(k), reps=300) for k in ("supported", "opposite", "sparse", "nodenom")}
    rows = synthetic_rows("supported")
    D = np.array([r["D72"] for r in rows])
    img = np.array([r["image_id"] for r in rows])
    hand = float(np.mean([D[img == i].mean() for i in np.unique(img)]))
    out = {"supported_branch": s["supported"]["primary"]["label"] == "supported",
           "opposite_branch": s["opposite"]["primary"]["label"] == "not_supported",
           "too_sparse_branch": s["sparse"]["primary"]["label"] == "too_sparse",
           "restoration_supported": s["supported"]["restoration"]["label"] == "supported",
           "restoration_not_supported": s["opposite"]["restoration"]["label"] == "not_supported",
           "restoration_denominator_branch": s["nodenom"]["restoration"]["label"] == "denominator_not_established",
           "equal_image_weighting": abs(s["supported"]["primary"]["summary"]["D72"]["mean"] - hand) < 1e-12,
           "transitions_counted": s["supported"]["primary"]["summary"]["transitions"]["lowpass"].get("open->closed", 0) == 10,
           "multi_image_bootstrap": s["supported"]["primary"]["summary"]["images"] == 10}
    out["pass"] = bool(all(out.values()))
    return out


# ================================================================================================ gallery
COL = {"inside": (255, 0, 255), "boundary": (255, 220, 0), "adjacent": (255, 140, 0), "surround": (0, 230, 255)}


def canvas(img, geo, cells, outline=True):
    arr = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    if outline:
        z = geo["protected"]
        inner = np.zeros_like(z)
        inner[1:-1, 1:-1] = z[:-2, 1:-1] & z[2:, 1:-1] & z[1:-1, :-2] & z[1:-1, 2:]
        for y, x in zip(*np.nonzero(z & ~inner)):
            d.point((x, y), fill=(255, 255, 255))
    for c in cells:
        r, cc = c["cell"]
        d.rectangle([cc * 16, r * 16, cc * 16 + 15, r * 16 + 15], outline=COL[c["class"]], width=3 if c["primary"] else 1)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def f3(v):
    return "n/a" if v is None else f"{v:+.3f}"


def trace_rows(c):
    arms = (("native", "native"), ("target", "low-pass"), ("control", "coarse"), ("target_r72", "low-pass, 72 restored"))
    h = (f"<h4 style='color:rgb{COL[c['class']]}'>{c['class']} ({c['cell'][0]}, {c['cell'][1]}) · {c['gate_kind']}"
         f"{' · PRIMARY' if c['primary'] else ''} · annulus edit cover {c['annulus_edit_cover']:.2f}</h4><table><tr><th></th>"
         + "".join(f"<th>{n}</th>" for _, n in arms) + "</tr>")
    for q, n in (("E72", "E72"), ("E8", "E8"), ("Erest", "Erest"), ("B", "B"), ("g", "g (pre)"), ("gate_state", "gate"),
                 ("w229", "w229"), ("Y", "Y full head")):
        vals = [c["arms"][a][q] for a, _ in arms]
        txt = [("closed" if v < 0 else "saturated" if v > 0 else "open") if q == "gate_state" else f3(v) for v in vals]
        h += f"<tr><td>{n}</td>" + "".join(f"<td>{t}</td>" for t in txt) + "</tr>"
    bal = [c["arms"][a]["E72"] - c["arms"][a]["E8"] for a, _ in arms]
    h += "<tr><td>E72 − E8</td>" + "".join(f"<td>{f3(v)}</td>" for v in bal) + "</tr></table>"
    return h


def build_gallery(path, title, images, pics, sc, yl, chk, show_cells=8):
    css = ("body{font:13px/1.4 system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:16px}table{border-collapse:collapse;"
           "font-variant-numeric:tabular-nums;margin-bottom:6px}td,th{padding:2px 7px;border-bottom:1px solid #eee;text-align:right}"
           "td:first-child,th:first-child{text-align:left}th{color:#666}img{width:320px;height:320px}.row{display:flex;gap:10px;"
           "flex-wrap:wrap}.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:8px 0}figure{margin:0}"
           "figcaption{font-size:12px;color:#666}.unit{display:none}button{margin:0 4px 4px 0}")
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head><body><h1>{title}</h1>",
         "<div class='card'><b>Frozen primary:</b> at initially open, input-72-dominant person-adjacent cells (boundary or within "
         f"{ADJ_DIST} px, annulus edit cover ≥ {CELL_EDIT_COVER}), low-pass (σ 4 px) lowers E72 more than the energy-matched "
         f"coarse control: D72 = E72(low-pass) − E72(coarse) < 0. Primary cells: thick boxes. Classes: magenta inside, yellow "
         f"boundary, orange adjacent, cyan surround. White outline: protected zone (≤ {PROTECT} px from any person). Restored "
         "column: low-pass pixels with input 72's projection into channel 229 taken from the native image.</div>",
         f"<h2>Eligibility by location and native gate</h2><pre>{json.dumps(yl, indent=1)}</pre><div>"]
    for i, im in enumerate(images):
        h.append(f"<button onclick='show({i})'>image {im['image_id']} ({sum(c['primary'] for c in im['cells'])} primary)</button>")
    h.append("</div>")
    for i, im in enumerate(images):
        img, T, C, geo = pics[im["image_id"]]
        e = im["edit"]
        cells = sorted(im["cells"], key=lambda c: (not c["primary"], CLASSES.index(c["class"])))[:show_cells]
        h.append(f"<div class='unit' id='u{i}'><div class='row'>"
                 f"<figure><img src='{canvas(img, geo, im['cells'])}'><figcaption>native (protected outline)</figcaption></figure>"
                 f"<figure><img src='{canvas(T, geo, im['cells'], False)}'><figcaption>low-pass (edited-region fine RMS "
                 f"{e['fine_rms_edited_region']['native']:.3f} → {e['fine_rms_edited_region']['target']:.3f})</figcaption></figure>"
                 f"<figure><img src='{canvas(C, geo, im['cells'], False)}'><figcaption>coarse control (→ {e['fine_rms_edited_region']['control']:.3f}; "
                 f"energy {e['energy_matched']['control']:.1f} vs {e['energy_matched']['target']:.1f})</figcaption></figure>"
                 f"<figure><img src='{canvas(T, geo, im['cells'], False)}'><figcaption>restored (low-pass pixels, input 72 restored)</figcaption></figure>"
                 f"</div><div class='card'>{''.join(trace_rows(c) for c in cells)}</div></div>")
    h.append(f"<h2>Score</h2><pre>{json.dumps(sc, indent=1, default=float)}</pre><h2>Checks</h2><pre>{json.dumps(chk, indent=1, default=float)}</pre>")
    h.append("<script>function show(i){document.querySelectorAll('.unit').forEach((e,j)=>e.style.display=i==j?'block':'none')}show(0)</script></body></html>")
    Path(path).write_text("\n".join(h))
    return Path(path).stat().st_size


# ================================================================================================ stages
def strip_images(images):
    return [{k: v for k, v in im.items() if not k.startswith("_")} for im in images]


def stage_smoke(args):
    setup()
    folder = ps.fresh(OUT / f"smoke__{args.tag}")
    jpath = ps.fresh(OUT / f"smoke__{args.tag}.json")
    run_lock.lock_output_dir(OUT, tag=f"smoke__{args.tag}")
    t0 = time.time()
    coco, cap = sim.common()
    dev = ps.cohorts()["development"]
    ps.sealed_check(coco, dev)
    geos = cohort(coco, dev, N_SMOKE)
    smoke_ids = [g["image_id"] for g in geos]
    ids, ex = run_pool(coco)
    guard = pc.Guard(smoke_ids[:1])
    try:
        guard(ids[0])
        guard_ok = False
    except SystemExit:
        guard_ok = True
    guard = pc.Guard(smoke_ids)
    print(f"smoke: development person images {smoke_ids}", flush=True)
    images = run_images(cap, coco, guard, geos, log=False)
    yl = yields(images)
    checks, pics = edit_all(cap, images, log=False)
    chk = merge_checks(checks, [im["native_checks"] for im in images])
    rows = long_rows(images)
    sc = score(rows, reps=200)
    pl = planted()
    preview = cohort(coco, ids, N_RUN)
    folder.mkdir(parents=True)
    ps.dump_new(folder / "images.json", {"images": strip_images(images), "rows": rows, "yields": yl, "score_not_interpreted": sc})
    size = build_gallery(folder / "gallery.html", f"{STUDY}: smoke {args.tag} (development images; plumbing, not interpreted)",
                         images, pics, sc, yl, chk)
    try:
        ps.fresh(folder / "images.json")
        overwrite_ok = False
    except SystemExit:
        overwrite_ok = True
    crit = {"checks": chk["pass"], "planted_scoring": pl["pass"], "smoke_images_found": len(geos) == N_SMOKE,
            "smoke_images_outside_run_pool": not (set(smoke_ids) & set(ids)),
            "run_cohort_preview_complete": len(preview) == N_RUN, "image_guard": guard_ok, "overwrite_refused": overwrite_ok,
            "loaded_only_smoke_images": sorted(guard.loaded) == sorted(smoke_ids), "gallery_built": size > 50000,
            "every_class_registered": all(sum(yl["by_class_and_gate"][c].values()) > 0 for c in CLASSES)}
    out = {"study": STUDY, "tag": args.tag, "code": code_hashes(), "frozen_capture": cap.fr["hashes"], "criteria": crit,
           "pass": bool(all(crit.values())), "checks": chk, "yields": yl, "planted": pl, "smoke_images": smoke_ids,
           "excluded": {k: len(v) for k, v in ex.items()}, "pool_size": len(ids),
           "run_cohort_preview": [g["image_id"] for g in preview], "loaded_images": sorted(guard.loaded),
           "seconds": round(time.time() - t0, 1), "note": "development smoke; values are plumbing only"}
    ps.dump_new(jpath, out)
    print(json.dumps(crit, indent=1))
    print(json.dumps(yl, indent=1))
    print(json.dumps({k: v for k, v in chk.items() if k != "records"}, default=float))
    print(f"smoke {'PASSED' if out['pass'] else 'FAILED'} -> {jpath}")
    if not out["pass"]:
        raise SystemExit(1)


def stage_run(args):
    setup()
    sm = json.loads(Path(args.smoke).read_text())
    if not sm.get("pass") or sm["code"] != code_hashes():
        raise SystemExit("the named smoke did not pass with this exact code")
    folder = ps.fresh(OUT / f"run__{args.tag}")
    run_lock.lock_output_dir(OUT, tag=f"run__{args.tag}")
    t0 = time.time()
    coco, cap = sim.common()
    if cap.fr["hashes"] != sm["frozen_capture"]:
        raise SystemExit("split or graph artifacts changed since the smoke")
    ids, ex = run_pool(coco)
    geos = cohort(coco, ids, N_RUN)
    if [g["image_id"] for g in geos] != sm["run_cohort_preview"]:
        raise SystemExit("cohort differs from the smoke preview")
    guard = pc.Guard([g["image_id"] for g in geos])
    folder.mkdir(parents=True)
    print(f"run: native registration on {len(geos)} images", flush=True)
    images = run_images(cap, coco, guard, geos)
    yl = yields(images)
    ps.dump_new(folder / "registration.json", {"images": registration_view(images), "yields": yl, "excluded": ex,
                                              "written_before_any_edited_forward": True, "code": code_hashes(),
                                              "written": time.strftime("%Y-%m-%d %H:%M:%S")})
    reg_sha = sha256(folder / "registration.json")
    print(f"registered: {yl['primary_cells']} primary cells in {yl['primary_images']} images", flush=True)
    gal_ids = [im["image_id"] for im in images if any(c["primary"] for c in im["cells"])][:24] or [im["image_id"] for im in images[:12]]
    checks, pics = edit_all(cap, images, keep=set(gal_ids))
    chk = merge_checks(checks, [im["native_checks"] for im in images])
    rows = long_rows(images)
    sc = score(rows)
    ps.dump_new(folder / "rows.json", {"rows": rows, "per_image_checks": checks})
    res = {"study": STUDY, "tag": args.tag, "valid": chk["pass"], "registration_sha256": reg_sha, "yields": yl, "score": sc,
           "checks": chk, "code": code_hashes(), "loaded_images": len(guard.loaded), "seconds": round(time.time() - t0, 1)}
    ps.dump_new(folder / "score.json", res)
    gal = [im for im in images if im["image_id"] in pics]
    build_gallery(folder / "gallery.html", f"{STUDY}: run {args.tag}", gal, pics, sc, yl, chk)
    print(json.dumps({"valid": chk["pass"], "primary": sc["primary"]["label"], "restoration": sc["restoration"]["label"],
                      "primary_cells": yl["primary_cells"], "primary_images": yl["primary_images"]}))
    print(f"saved: {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--tag", required=True)
    s = sub.add_parser("run")
    s.add_argument("--smoke", required=True)
    s.add_argument("--tag", required=True)
    args = ap.parse_args()
    {"smoke": stage_smoke, "run": stage_run}[args.stage](args)


if __name__ == "__main__":
    main()
