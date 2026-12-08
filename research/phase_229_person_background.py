"""Crossed person x background experiment for SSDLite channel 229: does a measurable surround property change which
inputs drive channel 229 while the foreground person stays pixel-identical, and does the change reach type-5 width?

Protocol: research/phase_protocols/phase_229_person_background.md.
Outputs:  research/audit/phase_runs/phase_229_person_background/ (nothing is written anywhere else).

Reused unchanged: channel229_patch_capture (Capture.records, hybrid restorations, pixel helpers), the case
simulator's energy matching (edit_at / energy / match_scale) and low-pass / coarse recipe, fcos_person_context's
compositing (gaussian_blur feather, dilate, removal_region, push-pull fill, composite), phase_gate_predict.Boot
(nomination intervals).

Stages (each tag is written once)
  nominate --tag T                      records only (simulator select__v1, 75 development images): compare
                                        input-72-dominant, activation-matched eight-input-dominant and centre-matched
                                        weak patches on the saved surround fine-structure descriptors; freeze one cue,
                                        one signed prediction for the route balance E72 - E8, and the restoration set;
                                        crops of representatives and counterexamples
  smoke    --nomination N --tag T       2 persons x 2 person-free surrounds from the previously exposed pool, every arm,
                                        every check, crossed synthetic scoring, gallery; registration preview only
  run      --nomination N --smoke S --tag T
                                        registration (written before any forward; excludes nomination and smoke
                                        images) -> crossed forwards -> two-way (person x background) score -> gallery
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
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import channel229_patch_capture as pc  # noqa: E402
import fcos_person_context as fpc  # noqa: E402
import phase_229_case_simulator as sim  # noqa: E402
import phase_229_polysemantic_split as ps  # noqa: E402
import phase_gate_predict as gp  # noqa: E402
import run_lock  # noqa: E402
import shortlist_fresh_test as sft  # noqa: E402

STUDY = "phase_229_person_background"
REPO = ps.REPO
OUT = REPO / "research" / "audit" / "phase_runs" / STUDY
PROTOCOL = REPO / "research" / "phase_protocols" / f"{STUDY}.md"
SIMDIR = REPO / "research" / "audit" / "phase_runs" / "phase_229_case_simulator"
NOM_RECORDS = SIMDIR / "select__v1" / "records.npz"
NOM_SELECTION = SIMDIR / "select__v1" / "selection.json"
LP_FROZEN = REPO / "research" / "audit" / "phase_runs" / "phase_229_lowpass_prediction" / "frozen__v1.json"
REUSED = ["channel229_patch_capture.py", "phase_229_case_simulator.py", "fcos_person_context.py",
          "phase_229_polysemantic_split.py", "phase_gate_predict.py", "shortlist_fresh_test.py", "run_lock.py"]
CH = pc.CH

# ---- nomination (frozen before any new edit)
STRATA = (0.367634857749641, 0.6178608594964584, 1.047900806778512, 6.0)   # split strength strata 3-5
DOMINANCE = sim.DOMINANCE
CUES = ("px_annulus_fine_rms", "px_annulus_fine_share")
NOM_BOOT, NOM_SEED = 5000, 20261216
N_SHOW = 4
# ---- pool, persons, backgrounds, cells (masks and grid geometry only)
POOL_SLICES = ((0, 500), (2500, 2900), (3000, 4000))   # previously exposed slices, in this order; minus exclusions
AREA = (3000, 30000)                        # person mask area in the 320 x 320 canvas
MAX_H, MAX_W, MARGIN = 256, 192, 16
ISOLATION_PX = 10                           # another instance touching the dilated person mask by this many px
COVER_IN, COVER_BD = 0.90, (0.30, 0.70)
SURR_DIST = (32, 80)                        # min distance (px) of every surround-cell pixel from the person mask
PROTECT, RAMP = 16, 8                       # edit weight 0 within 16 px of the mask, cosine ramp to 1 at 24 px
CELL_CLASSES = ("inside", "boundary", "surround")
N_SMOKE = (2, 2)                            # persons, backgrounds in the smoke
N_RUN = (10, 10)                            # persons, backgrounds in the full run
# ---- scoring
BOOT_REPS, BOOT_SEED = 5000, 20261217
SEAM_G, SEAM_Y = 0.10, 0.10                 # own-background reconstruction vs untouched source: seam failure above
REVERSAL_BAR = 0.5
CONSISTENT_SHARE = 0.75
TOL = {"real": 1e-4, "decomp": 1e-9, "no_edit": 1e-12, "energy": 1e-3}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    here = Path(__file__).parent
    return {"runner": sha256(__file__), "protocol": sha256(PROTOCOL) if PROTOCOL.exists() else None,
            **{n: sha256(here / n) for n in REUSED}}


def setup():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)


def png(img_u8):
    buf = io.BytesIO()
    img_u8.save(buf, format="PNG")
    return buf.getvalue()


def b64(data, kind="png"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


# ================================================================================================ 1. nomination
def nomination_inputs():
    sel = json.loads(NOM_SELECTION.read_text())
    if sel["records"]["records_sha256"] != sha256(NOM_RECORDS):
        raise SystemExit("select__v1 records changed")
    z = np.load(NOM_RECORDS)
    return {k: z[k] for k in z.files}, sel


def groups(rec):
    g, E72, E8 = rec["g"], rec["E72"], rec["E8"]
    act = (g >= STRATA[0]) & (g < STRATA[-1])
    A72 = act & (E72 > 0) & (E72 - E8 >= DOMINANCE * g)
    A8 = act & (E8 > 0) & (E8 - E72 >= DOMINANCE * g)
    stratum = np.digitize(g, STRATA[1:-1])                 # 0, 1, 2 within the active range
    return A72, A8, act, stratum


def weak_matches(rec, A72):
    """Closed (g <= 0) cells matched one-to-one to A72 cells on standardized centre luminance mean and RMS."""
    W = np.where(rec["g"] <= 0)[0]
    X = np.stack([rec["px_centre_mean"], rec["px_centre_rms"]], 1)
    mu, sd = X[W].mean(0), X[W].std(0)
    Z = (X - mu) / sd
    used, pairs = set(), []
    for a in np.where(A72)[0]:
        d = np.linalg.norm(Z[W] - Z[a], axis=1)
        for j in np.argsort(d, kind="stable"):
            if W[j] not in used:
                used.add(W[j])
                pairs.append((a, W[j]))
                break
    return pairs


def stratified_diff(v, A, Bm, stratum, img, K=None):
    """Stratum-weighted difference of cell means (A - B); weights = pooled cell count per stratum. K: image weights."""
    ids, inv = np.unique(img, return_inverse=True)
    w = np.ones(len(v)) if K is None else K[inv]
    num, den = 0.0, 0.0
    for s in np.unique(stratum[A | Bm]):
        a, b = A & (stratum == s), Bm & (stratum == s)
        if a.sum() == 0 or b.sum() == 0:
            continue
        n = a.sum() + b.sum()
        wa, wb = w[a].sum(), w[b].sum()
        if wa == 0 or wb == 0:
            continue
        num += n * ((w[a] * v[a]).sum() / wa - (w[b] * v[b]).sum() / wb)
        den += n
    return num / den if den else np.nan


def nominate(rec):
    A72, A8, act, stratum = groups(rec)
    img = rec["image_id"]
    ids = np.unique(img)
    rng = np.random.default_rng(NOM_SEED)
    draws = rng.integers(0, len(ids), size=(NOM_BOOT, len(ids)))
    Ks = np.stack([np.bincount(d, minlength=len(ids)) for d in draws]).astype(float)
    pairs = weak_matches(rec, A72)
    wa = np.array([p[0] for p in pairs])
    ww = np.array([p[1] for p in pairs])
    bal = rec["E72"] - rec["E8"]
    out = {}
    for cue in CUES:
        v = rec[cue]
        sd = np.sqrt(0.5 * (v[A72].var() + v[A8].var()))
        d = stratified_diff(v, A72, A8, stratum, img)
        boot = np.array([stratified_diff(v, A72, A8, stratum, img, K) for K in Ks])
        rho = spearmanr(v[act], bal[act]).correlation
        weak_diff = float((v[wa] - v[ww]).mean())
        out[cue] = {"A72_minus_A8": float(d), "smd": float(d / sd), "ci95": [float(np.nanpercentile(boot, 2.5)),
                    float(np.nanpercentile(boot, 97.5))], "spearman_active_with_E72_minus_E8": float(rho),
                    "A72_minus_matched_weak": weak_diff,
                    "medians": {"A72": float(np.median(v[A72])), "A8": float(np.median(v[A8])),
                                "weak_matched": float(np.median(v[ww]))}}
    cue = max(CUES, key=lambda c: abs(out[c]["smd"]))
    s = np.sign(out[cue]["smd"])
    sign = int(-s)                                          # low-pass removes the cue
    agree = bool(np.sign(out[cue]["spearman_active_with_E72_minus_E8"]) == s and np.sign(out[cue]["A72_minus_matched_weak"]) == s)
    return {"groups": {"A72": int(A72.sum()), "A8": int(A8.sum()), "active": int(act.sum()), "weak_matched": len(pairs),
                       "A72_images": int(len(np.unique(img[A72]))), "A8_images": int(len(np.unique(img[A8])))},
            "candidates": out, "cue": cue, "cue_sign_A72_vs_A8": int(s),
            "prediction": {"statistic": "D = [E72 - E8](low-pass) - [E72 - E8](coarse), each minus the composite",
                           "predicted_sign": sign,
                           "restore_set": "72" if sign < 0 else "eight",
                           "text": ("Removing fine surround structure (low-pass, sigma 4 px, outside the protected zone) "
                                    "moves channel 229's route balance E72 - E8 " + ("down" if sign < 0 else "up") +
                                    " more than the energy-matched coarse control.")},
            "signs_agree_with_spearman_and_weak": agree,
            "consistent_with_c2": bool(sign == -1),
            "_A72": A72, "_A8": A8, "_pairs": pairs}


def nomination_gallery(nom, rec, cap, coco, guard, folder):
    """Representative and counterexample crops (nomination images only)."""
    cue = nom["cue"]
    v = rec[cue]
    img = rec["image_id"]

    def pick(mask, order):
        idx = np.where(mask)[0]
        idx = idx[np.argsort(v[idx] * (1 if order == "low" else -1), kind="stable")]
        seen, out = set(), []
        for j in idx:
            if img[j] not in seen:
                seen.add(img[j])
                out.append(int(j))
            if len(out) == N_SHOW:
                break
        return out
    A72, A8 = nom["_A72"], nom["_A8"]
    sets = {"representative_72_dominant_high_cue": pick(A72, "high"),
            "representative_eight_dominant_low_cue": pick(A8, "low"),
            "counterexample_72_dominant_low_cue": pick(A72, "low"),
            "counterexample_eight_dominant_high_cue": pick(A8, "high")}
    pmap = dict(nom["_pairs"])
    sets["weak_matched_to_representatives"] = [int(pmap[j]) for j in sets["representative_72_dominant_high_cue"]]
    cache, rows = {}, {}
    for name, js in sets.items():
        tiles = []
        rows[name] = []
        for j in js:
            iid = int(img[j])
            guard(iid)
            if iid not in cache:
                cache[iid] = pc.fb.image_tensor(cap.circ.model, coco, iid)
            cell = (int(rec["r"][j]), int(rec["c"][j]))
            tiles.append(Image.open(io.BytesIO(sim.crop_png(cache[iid], cell, scale=1, fmt="PNG"))))
            rows[name].append({"image_id": iid, "cell": list(cell), cue: float(v[j]), "g": float(rec["g"][j]),
                               "E72": float(rec["E72"][j]), "E8": float(rec["E8"][j]), "category": str(rec["category"][j])})
        sheet = Image.new("RGB", (240 * max(1, len(tiles)), 240), "white")
        for k, t in enumerate(tiles):
            sheet.paste(t, (240 * k, 0))
        (folder / f"{name}.png").write_bytes(png(sheet))
    return rows


# ================================================================================================ 2. pool and design
def nomination_images():
    return sorted(int(i) for i in np.unique(np.load(NOM_RECORDS)["image_id"]))


def excluded_images():
    lp = json.loads(LP_FROZEN.read_text()) if LP_FROZEN.exists() else {"cells": []}
    return {"nomination_development": nomination_images(),
            "lowpass_gallery": sorted({c["image_id"] for c in lp["cells"]})}


def pool(coco, exclude):
    order = sft.shuffled_val_ids(coco)
    ids = [i for a, b in POOL_SLICES for i in order[a:b] if i not in exclude]
    ps.sealed_check(coco, ids)
    return ids


def mask320(coco, ann):
    m = torch.from_numpy(coco.annToMask(ann)).float()[None, None]
    return F.interpolate(m, size=(320, 320), mode="bilinear", align_corners=False)[0, 0] >= 0.5


def cell_geometry(mask):
    """Coverage and minimum pixel distance to the mask for every 16 px cell."""
    m = mask.numpy()
    cov = m.reshape(20, 16, 20, 16).mean((1, 3))
    dist = distance_transform_edt(~m)
    dmin = dist.reshape(20, 16, 20, 16).min((1, 3))
    return cov, dmin, dist


def pick_cells(mask):
    cov, dmin, _ = cell_geometry(mask)
    ys, xs = np.nonzero(mask.numpy())
    cy, cx = ys.mean(), xs.mean()
    interior = np.zeros((20, 20), bool)
    interior[1:19, 1:19] = True
    rc = np.stack(np.meshgrid(np.arange(20), np.arange(20), indexing="ij"), -1)
    cdist = np.hypot(rc[..., 0] * 16 + 7.5 - cy, rc[..., 1] * 16 + 7.5 - cx)

    def best(sel, key):
        idx = np.argwhere(sel & interior)
        if len(idx) == 0:
            return None
        k = sorted(idx.tolist(), key=lambda t: (key(t), cdist[t[0], t[1]], t[0], t[1]))[0]
        return [int(k[0]), int(k[1])]
    out = {"inside": best(cov >= COVER_IN, lambda t: -cov[t[0], t[1]]),
           "boundary": best((cov >= COVER_BD[0]) & (cov <= COVER_BD[1]), lambda t: abs(cov[t[0], t[1]] - 0.5)),
           "surround": best((dmin >= SURR_DIST[0]) & (dmin <= SURR_DIST[1]) & (cov == 0), lambda t: 0)}
    return out, {k: (None if v is None else {"coverage": float(cov[v[0], v[1]]), "min_dist_px": float(dmin[v[0], v[1]])})
                 for k, v in out.items()}


def person_of(coco, iid):
    """The largest eligible person in an image (annotations only; no pixels are read)."""
    anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None))
    if any(a["iscrowd"] for a in anns):
        return None
    best = None
    for a in sorted(anns, key=lambda a: -a["area"]):
        if a["category_id"] != 1 or not a.get("segmentation"):
            continue
        m = mask320(coco, a)
        area = int(m.sum())
        if not AREA[0] <= area <= AREA[1]:
            continue
        ys, xs = np.nonzero(m.numpy())
        y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
        if y1 - y0 + 1 > MAX_H or x1 - x0 + 1 > MAX_W or min(y0, x0) < MARGIN or max(y1, x1) > 319 - MARGIN:
            continue
        near = fpc.dilate(m, fpc.DILATE_PX)
        others = [o for o in anns if o["id"] != a["id"] and o.get("segmentation")]
        if any(int((mask320(coco, o) & near).sum()) >= ISOLATION_PX for o in others):
            continue
        cells, geo = pick_cells(m)
        if any(v is None for v in cells.values()):
            continue
        best = {"image_id": int(iid), "ann_id": int(a["id"]), "area_px": area, "bbox320": [int(x0), int(y0), int(x1), int(y1)],
                "cells": cells, "cell_geometry": geo}
        break
    return best


def background_ok(coco, iid):
    anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None))
    return not any(a["category_id"] == 1 or a["iscrowd"] for a in anns)


def design(coco, ids, n_persons, n_bgs, skip=()):
    """First eligible persons and person-free backgrounds in pool order, skipping `skip` images."""
    persons, bgs = [], []
    for iid in ids:
        if iid in skip:
            continue
        if len(bgs) < n_bgs and background_ok(coco, iid):
            bgs.append(int(iid))
            continue
        if len(persons) < n_persons:
            p = person_of(coco, iid)
            if p is not None:
                persons.append(p)
        if len(persons) >= n_persons and len(bgs) >= n_bgs:
            break
    return persons, bgs


# ================================================================================================ 3. compositing and edits
class Person:
    def __init__(self, coco, cap, entry, guard):
        iid = entry["image_id"]
        guard(iid)
        self.entry = entry
        self.src = pc.fb.image_tensor(cap.circ.model, coco, iid)
        ann = coco.loadAnns([entry["ann_id"]])[0]
        self.mask = mask320(coco, ann)
        others = torch.zeros_like(self.mask)
        for o in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None)):
            if o["id"] != ann["id"] and o.get("segmentation") and not o["iscrowd"]:
                others |= mask320(coco, o)
        self.removal = fpc.removal_region(self.mask, others)
        alpha = fpc.gaussian_blur(self.mask[None].float())[0].clamp(0, 1)
        self.core = ~fpc.dilate(~self.mask, fpc.DILATE_PX)            # mask eroded by the feather radius
        alpha[self.core] = 1.0                                        # exact foreground pixels
        self.alpha = alpha
        _, _, dist = cell_geometry(self.mask)
        d = torch.from_numpy(dist)
        self.m = torch.where(d <= PROTECT, torch.zeros_like(d),
                             (1 - torch.cos(math.pi * ((d - PROTECT) / RAMP).clamp(0, 1))) / 2).double()
        self.protected = d <= PROTECT
        self.cells = [tuple(entry["cells"][k]) for k in CELL_CLASSES]

    def compose(self, bg):
        plate = fpc.fill(bg, self.removal)
        return fpc.composite(self.src, self.alpha, plate)


def region_fine_rms(img, m):
    L = pc.lum(img)
    fine = L - pc.gauss_blur(L[None])[0]
    sel = m >= 1.0
    return float((fine[sel] ** 2).mean().sqrt())


def edit_pair(X, m):
    """Low-pass (sigma 4 px) and coarse control on the m-weighted region, energy-matched (simulator helpers)."""
    Xd = X.double()
    blur = pc.gauss_blur(Xd)
    mean = (Xd * m).sum((1, 2)) / m.sum()
    dt = m * (blur - Xd)
    dc = m * (Xd - blur + mean[:, None, None] - Xd)
    et, ec = sim.energy(X, dt, 1.0), sim.energy(X, dc, 1.0)
    st, sc = (sim.match_scale(X, dt, ec), 1.0) if et > ec else (1.0, sim.match_scale(X, dc, et))
    ims = {"target": sim.edit_at(X, dt, st).float(), "control": sim.edit_at(X, dc, sc).float()}
    em = {"target": sim.energy(X, dt, st), "control": sim.energy(X, dc, sc)}
    return ims, {"scale": {"target": st, "control": sc}, "energy_matched": em,
                 "noedit": sim.edit_at(X, dt, 0.0).float()}


# ================================================================================================ 4. forwards
Q = ("E72", "E8", "Erest", "B", "g", "g_real", "gate_state", "post", "w229", "Y", "Y_real")


def cellview(rec, cap):
    out = []
    for j in range(len(rec["g"])):
        sub = {k: rec[k][j:j + 1] for k in rec}
        s = sim.summary(sub, cap)
        out.append({q: s[q] for q in Q})
    return out


def forward_unit(cap, P, X, restore_set):
    """All arms for one composite X of person P. Returns per-arm per-cell traces, images and checks."""
    ims, meta = edit_pair(X, P.m)
    tap = lambda im: cap.tap([im])[0]
    x = {"composite": tap(X), "target": tap(ims["target"]), "control": tap(ims["control"])}
    x_ne = tap(meta["noedit"])
    S = {"72": cap.fr["S72"], "eight": cap.fr["S8"]}
    R = {k: cap.records(v, P.cells) for k, v in x.items()}
    R["noedit"] = cap.records(x_ne, P.cells)
    R["target_restored"] = cap.records(x["target"], P.cells, x_orig=x["composite"], spec={CH: S[restore_set]})
    other = "eight" if restore_set == "72" else "72"
    R["target_restored_other"] = cap.records(x["target"], P.cells, x_orig=x["composite"], spec={CH: S[other]})
    R["control_restored"] = cap.records(x["control"], P.cells, x_orig=x["composite"], spec={CH: S[restore_set]})
    rc = pc.merge_checks([cap.checks(R[k]) for k in R])
    fg = max(float((ims[a] - P.src)[:, P.core].abs().max()) for a in ims)
    fg = max(fg, float((X - P.src)[:, P.core].abs().max()))
    prot = max(float((ims[a] - X)[:, P.protected].abs().max()) for a in ims)
    em = meta["energy_matched"]
    chk = {"records": rc, "foreground_core_vs_source_max_abs": fg, "protected_zone_changed_max_abs": prot,
           "energy_match_rel": abs(em["target"] - em["control"]) / max(em["control"], 1e-300),
           "no_edit_max_abs": float(max(np.abs(R["noedit"][k] - R["composite"][k]).max() for k in ("g", "g_real", "Y", "Y_real", "E72"))),
           "pixel_range_ok": bool(all(float(i.min()) >= 0 and float(i.max()) <= 1 for i in ims.values()))}
    chk["pass"] = bool(rc["pass"] and fg == 0.0 and prot == 0.0 and chk["energy_match_rel"] <= TOL["energy"]
                       and chk["no_edit_max_abs"] <= TOL["no_edit"] and chk["pixel_range_ok"])
    traces = {k: cellview(v, cap) for k, v in R.items() if k != "noedit"}
    props = {"fine_rms": {"composite": region_fine_rms(X, P.m), "target": region_fine_rms(ims["target"], P.m),
                          "control": region_fine_rms(ims["control"], P.m)}}
    return traces, ims, chk, meta | props


def seam_unit(cap, P):
    """Untouched source vs own-background reconstruction through the same compositing pipeline."""
    recon = P.compose(P.src)
    xr, xu = cap.tap([recon])[0], cap.tap([P.src])[0]
    Ru, Rr = cap.records(xu, P.cells), cap.records(xr, P.cells)
    tu, tr = cellview(Ru, cap), cellview(Rr, cap)
    rows = []
    for k, (a, b) in enumerate(zip(tu, tr)):
        dg, dY = b["g"] - a["g"], b["Y"] - a["Y"]
        rows.append({"cell_class": CELL_CLASSES[k], "dg": dg, "dY": dY, "dbal": (b["E72"] - b["E8"]) - (a["E72"] - a["E8"]),
                     "gate_untouched": a["gate_state"], "gate_recon": b["gate_state"],
                     "seam_fail": bool(abs(dg) > SEAM_G or abs(dY) > SEAM_Y or a["gate_state"] != b["gate_state"])})
    chk = pc.merge_checks([cap.checks(Ru), cap.checks(Rr)])
    fg = float((recon - P.src)[:, P.core].abs().max())
    outside = (P.alpha == 0) & ~P.removal
    out_exact = bool(torch.equal(recon[:, outside], P.src[:, outside]))
    return {"untouched": tu, "reconstruction": tr, "rows": rows, "checks": chk, "foreground_core_max_abs": fg,
            "outside_removal_exact": out_exact}, recon


def run_design(cap, coco, guard, persons, bgs, nom, log=True):
    restore = nom["prediction"]["restore_set"]
    Ps = [Person(coco, cap, p, guard) for p in persons]
    BG = {}
    for b in bgs:
        guard(b)
        BG[b] = pc.fb.image_tensor(cap.circ.model, coco, b)
    units, checks, seams, pics = [], [], [], {}
    t0 = time.time()
    for P in Ps:
        s, recon = seam_unit(cap, P)
        s["person"] = P.entry["image_id"]
        seams.append(s)
        pics[("seam", P.entry["image_id"])] = (P.src, recon)
        for b in bgs:
            X = P.compose(BG[b])
            traces, ims, chk, meta = forward_unit(cap, P, X, restore)
            units.append({"person": P.entry["image_id"], "background": b, "cells": P.entry["cells"], "traces": traces,
                          "edit": {"scale": meta["scale"], "energy_matched": meta["energy_matched"],
                                   "fine_rms": meta["fine_rms"]}})
            checks.append(chk)
            pics[(P.entry["image_id"], b)] = (X, ims["target"], ims["control"], P)
        if log:
            print(f"  person {P.entry['image_id']}: {len(bgs)} backgrounds, {time.time() - t0:.0f}s", flush=True)
    # crossed foreground identity: the core pixels of one person are bit-identical in every composite and edit
    cross = 0.0
    for P in Ps:
        ref = P.src[:, P.core]
        for b in bgs:
            X, T, C, _ = pics[(P.entry["image_id"], b)]
            for im in (X, T, C):
                cross = max(cross, float((im[:, P.core] - ref).abs().max()))
    return units, checks, seams, pics, cross


def merge_unit_checks(checks, seams, cross):
    out = {"records": pc.merge_checks([c["records"] for c in checks] + [s["checks"] for s in seams])}
    for k in ("foreground_core_vs_source_max_abs", "protected_zone_changed_max_abs", "energy_match_rel", "no_edit_max_abs"):
        out[k] = max(c[k] for c in checks)
    out["pixel_range_ok"] = all(c["pixel_range_ok"] for c in checks)
    out["crossed_foreground_core_max_abs"] = cross
    out["seam_reconstruction_core_max_abs"] = max(s["foreground_core_max_abs"] for s in seams)
    out["seam_outside_removal_exact"] = all(s["outside_removal_exact"] for s in seams)
    out["pass"] = bool(all(c["pass"] for c in checks) and out["records"]["pass"] and cross == 0.0
                       and out["seam_reconstruction_core_max_abs"] == 0.0 and out["seam_outside_removal_exact"])
    return out


# ================================================================================================ 5. scoring
def unit_table(units, seams, sign):
    """Long table: one row per (person, background, cell class)."""
    fail = {(s["person"], r["cell_class"]): r["seam_fail"] for s in seams for r in s["rows"]}
    rows = []
    for u in units:
        T = u["traces"]
        for k, cls in enumerate(CELL_CLASSES):
            n, t, c, r = T["composite"][k], T["target"][k], T["control"][k], T["target_restored"][k]
            bal = lambda z: z["E72"] - z["E8"]
            rows.append({"person": u["person"], "background": u["background"], "cell_class": cls,
                         "seam_fail": fail[(u["person"], cls)], "closed": n["gate_state"] < 0,
                         "D": (bal(t) - bal(n)) - (bal(c) - bal(n)), "dbal_target": bal(t) - bal(n), "dbal_control": bal(c) - bal(n),
                         "dg": t["g"] - n["g"], "U": t["g"] - r["g"], "dw229_tc": t["w229"] - c["w229"], "dY_tc": t["Y"] - c["Y"],
                         "dw229_t": t["w229"] - n["w229"], "dY_t": t["Y"] - n["Y"], "w229_restore": r["w229"] - t["w229"],
                         "Y_remaining": r["Y"] - n["Y"], "bal_composite": bal(n), "bg_fine_rms": u["edit"]["fine_rms"]["composite"]})
    return rows


class Crossed:
    """Two-way (person x background) pigeonhole bootstrap over a complete crossed grid of unit means."""

    def __init__(self, persons, bgs, reps, seed):
        self.p, self.b = list(persons), list(bgs)
        rng = np.random.default_rng(seed)
        P, B = len(self.p), len(self.b)
        self.wp = np.stack([np.bincount(rng.integers(0, P, P), minlength=P) for _ in range(reps)]).astype(float)
        self.wb = np.stack([np.bincount(rng.integers(0, B, B), minlength=B) for _ in range(reps)]).astype(float)

    def grid(self, rows, key, keep):
        V = np.full((len(self.p), len(self.b)), np.nan)
        for i, p in enumerate(self.p):
            for j, b in enumerate(self.b):
                vals = [r[key] for r in rows if r["person"] == p and r["background"] == b and keep(r)]
                if vals:
                    V[i, j] = float(np.mean(vals))
        return V

    def mean(self, V):
        M = ~np.isnan(V)
        Z = np.where(M, V, 0.0)
        num = np.einsum("rp,pb,rb->r", self.wp, Z, self.wb)
        den = np.einsum("rp,pb,rb->r", self.wp, M.astype(float), self.wb)
        boot = num[den > 0] / den[den > 0]
        return {"mean": float(Z.sum() / max(M.sum(), 1)) if M.any() else None,
                "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))] if len(boot) else [None, None],
                "units": int(M.sum())}

    def ratio(self, A, Bv):
        M = ~np.isnan(A) & ~np.isnan(Bv)
        za, zb = np.where(M, A, 0.0), np.where(M, Bv, 0.0)
        na = np.einsum("rp,pb,rb->r", self.wp, za, self.wb)
        nb = np.einsum("rp,pb,rb->r", self.wp, zb, self.wb)
        ok = np.abs(nb) > 0
        return {"value": float(za.sum() / zb.sum()) if zb.sum() else None,
                "ci95": [float(np.percentile(na[ok] / nb[ok], 2.5)), float(np.percentile(na[ok] / nb[ok], 97.5))]}


def anova(V):
    """Two-way decomposition without replication on the complete grid: person, background, residual (pairing)."""
    if np.isnan(V).any() or min(V.shape) < 2:
        return None
    gm = V.mean()
    pe, be = V.mean(1) - gm, V.mean(0) - gm
    res = V - gm - pe[:, None] - be[None, :]
    P, B = V.shape
    ms = {"person": B * (pe ** 2).sum() / (P - 1), "background": P * (be ** 2).sum() / (B - 1),
          "pairing_residual": (res ** 2).sum() / ((P - 1) * (B - 1))}
    return {k: float(v) for k, v in ms.items()} | {"grand_mean_squared": float(gm ** 2)}


def score(rows, persons, bgs, sign, reps=BOOT_REPS, seed=BOOT_SEED):
    X = Crossed(persons, bgs, reps, seed)
    keep = lambda r: True                                  # D compares two edits of one composite: seams are shared
    clean = lambda r: not r["seam_fail"]
    out = {"persons": len(persons), "backgrounds": len(bgs), "rows": len(rows),
           "seam_failures": sorted({(r["person"], r["cell_class"]) for r in rows if r["seam_fail"]}),
           "initially_closed": int(sum(r["closed"] for r in rows)),
           "initially_closed_by_class": {c: int(sum(r["closed"] for r in rows if r["cell_class"] == c)) for c in CELL_CLASSES}}
    VD = X.grid(rows, "D", keep)
    prim = X.mean(VD)
    lo, hi = prim["ci95"]
    prim["label"] = ("supported" if (lo is not None and ((sign < 0 and hi < 0) or (sign > 0 and lo > 0))) else "not_supported")
    prim["predicted_sign"] = sign
    prim["by_class"] = {c: X.mean(X.grid(rows, "D", lambda r, c=c: keep(r) and r["cell_class"] == c)) for c in CELL_CLASSES}
    prim["open_only"] = X.mean(X.grid(rows, "D", lambda r: not r["closed"]))
    prim["excluding_seam_failures"] = X.mean(X.grid(rows, "D", clean))
    prim["dbal_target"] = X.mean(X.grid(rows, "dbal_target", keep))
    prim["dbal_control"] = X.mean(X.grid(rows, "dbal_control", keep))
    pm, bm = np.nanmean(VD, 1), np.nanmean(VD, 0)
    ps_, bs_ = float(np.mean(np.sign(pm) == sign)), float(np.mean(np.sign(bm) == sign))
    av = anova(VD)
    pair_dominates = bool(av and av["pairing_residual"] > av["grand_mean_squared"])
    label = ("consistent" if ps_ >= CONSISTENT_SHARE and bs_ >= CONSISTENT_SHARE and not pair_dominates else
             "varies_with_pairing" if pair_dominates and av["pairing_residual"] > max(av["person"], av["background"])
             else "mixed")
    out["consistency"] = {"person_means": dict(zip(map(str, persons), pm.tolist())),
                          "background_means": dict(zip(map(str, bgs), bm.tolist())),
                          "person_share_predicted_sign": ps_, "background_share_predicted_sign": bs_,
                          "mean_squares": av, "label": label}
    Vg, VU = X.grid(rows, "dg", keep), X.grid(rows, "U", keep)
    dg = X.mean(Vg)
    est = dg["ci95"][0] is not None and (dg["ci95"][0] > 0 or dg["ci95"][1] < 0)
    F = X.ratio(VU, Vg) if est else {"value": None, "ci95": [None, None]}
    out["restoration"] = {"dg_target": dg, "undone_U": X.mean(VU), "fraction_F": F, "denominator_established": bool(est),
                          "label": "denominator_not_established" if not est else
                          ("supported" if F["ci95"][0] >= REVERSAL_BAR else "not_supported"),
                          "cells_small_denominator": int(sum(abs(r["dg"]) < sim.MIN_DG for r in rows if keep(r)))}
    out["width"] = {k: X.mean(X.grid(rows, k, keep)) for k in ("dw229_tc", "dY_tc", "dw229_t", "dY_t", "w229_restore", "Y_remaining")}
    # background-swap generalization: within person x cell, across backgrounds, balance vs background fine structure
    rhos = []
    for p in persons:
        for c in CELL_CLASSES:
            sub = [r for r in rows if r["person"] == p and r["cell_class"] == c and keep(r)]
            if len(sub) >= 2 and len({r["bg_fine_rms"] for r in sub}) > 1:
                rh = spearmanr([r["bg_fine_rms"] for r in sub], [r["bal_composite"] for r in sub]).correlation
                if not np.isnan(rh):
                    rhos.append(float(rh))
    out["background_swap"] = {"mean_within_person_cell_spearman": float(np.mean(rhos)) if rhos else None,
                              "n": len(rhos), "predicted_sign": -sign,
                              "share_predicted_sign": float(np.mean(np.sign(rhos) == -sign)) if rhos else None}
    out["primary"] = prim
    return out


def synthetic_rows(kind, P=6, B=6, seed=0):
    rng = np.random.default_rng(seed)
    pe, be = rng.normal(0, 0.05, P), rng.normal(0, 0.05, B)
    rows = []
    for i in range(P):
        for j in range(B):
            for c in CELL_CLASSES:
                if kind == "supported":
                    D = -0.3 + pe[i] + be[j] + rng.normal(0, 0.02)
                elif kind == "opposite":
                    D = 0.3 + pe[i] + be[j] + rng.normal(0, 0.02)
                else:                                        # pairing: sign set by the person-background parity
                    D = (0.4 if (i + j) % 2 else -0.4) + rng.normal(0, 0.02)
                dg = -0.5 + rng.normal(0, 0.02)
                U = {"supported": -0.4, "opposite": -0.1, "pairing": -0.4}[kind] + rng.normal(0, 0.02)
                rows.append({"person": 100 + i, "background": 200 + j, "cell_class": c, "seam_fail": (i == 0 and c == "boundary"),
                             "closed": c == "surround" and j == 0, "D": D, "dbal_target": D, "dbal_control": 0.0, "dg": dg, "U": U,
                             "dw229_tc": 0.1, "dY_tc": 0.2, "dw229_t": 0.1, "dY_t": 0.2, "w229_restore": -0.05, "Y_remaining": 0.1,
                             "bal_composite": be[j] * 3 + pe[i], "bg_fine_rms": be[j]})
    return rows, [100 + i for i in range(P)], [200 + j for j in range(B)]


def planted():
    res = {}
    for k in ("supported", "opposite", "pairing"):
        rows, P, B = synthetic_rows(k)
        res[k] = score(rows, P, B, -1, reps=400)
    rows, P, B = synthetic_rows("supported")
    keep = [r for r in rows if not r["seam_fail"]]
    grid = {(r["person"], r["background"]): [] for r in keep}
    for r in keep:
        grid[(r["person"], r["background"])].append(r["D"])
    hand = float(np.mean([np.mean(v) for v in grid.values()]))
    out = {"supported_branch": res["supported"]["primary"]["label"] == "supported",
           "opposite_branch": res["opposite"]["primary"]["label"] == "not_supported",
           "pairing_branch": res["pairing"]["consistency"]["label"] == "varies_with_pairing",
           "consistent_branch": res["supported"]["consistency"]["label"] == "consistent",
           "restoration_supported": res["supported"]["restoration"]["label"] == "supported",
           "restoration_not_supported": res["opposite"]["restoration"]["label"] == "not_supported",
           "seam_failures_reported": len(res["supported"]["seam_failures"]) == 1,
           "seam_sensitivity_excludes": abs(res["supported"]["primary"]["excluding_seam_failures"]["mean"] - hand) < 1e-12,
           "closed_gates_reported": res["supported"]["initially_closed"] == 6,     # surround cells on background 0
           "two_way_bootstrap_exercised": res["supported"]["primary"]["ci95"][0] is not None
           and res["supported"]["primary"]["ci95"][0] < res["supported"]["primary"]["ci95"][1],
           "background_swap_computed": res["supported"]["background_swap"]["n"] > 0}
    out["pass"] = bool(all(out.values()))
    return out


# ================================================================================================ 6. gallery
COLORS = {"inside": (255, 0, 255), "boundary": (255, 220, 0), "surround": (0, 230, 255)}


def canvas_png(img, P=None, scale=1, protect=False):
    """Full 320 x 320 canvas as JPEG, with the three cells and optionally the protected-zone outline."""
    arr = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    im = Image.fromarray(arr).resize((320 * scale, 320 * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    if P is not None:
        if protect:
            z = P.protected.numpy()
            inner = np.zeros_like(z)
            inner[1:-1, 1:-1] = z[:-2, 1:-1] & z[2:, 1:-1] & z[1:-1, :-2] & z[1:-1, 2:]
            for y, x in zip(*np.nonzero(z & ~inner)):
                d.point((x * scale, y * scale), fill=(255, 255, 255))
        for cls, (r, c) in zip(CELL_CLASSES, P.cells):
            d.rectangle([c * 16 * scale, r * 16 * scale, (c + 1) * 16 * scale - 1, (r + 1) * 16 * scale - 1],
                        outline=COLORS[cls], width=2)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def fmt(v, d=3):
    return "n/a" if v is None else f"{v:+.{d}f}"


def trace_table(u):
    arms = [("composite", "original composite"), ("target", "low-pass edit"), ("control", "coarse control"),
            ("target_restored", "low-pass, set restored"), ("target_restored_other", "low-pass, other set restored")]
    q = [("E72", "E72"), ("E8", "E8"), ("Erest", "Erest"), ("B", "B"), ("g", "g (pre)"), ("gate_state", "gate"),
         ("w229", "w229"), ("Y", "Y full head")]
    h = ""
    for k, cls in enumerate(CELL_CLASSES):
        r, c = u["cells"][cls]
        h += (f"<h4 style='color:rgb{COLORS[cls]}'>{cls} cell ({r}, {c})</h4><table><tr><th></th>" +
              "".join(f"<th>{n}</th>" for _, n in arms) + "</tr>")
        for key, name in q:
            cells = []
            for a, _ in arms:
                v = u["traces"][a][k][key]
                cells.append(("closed" if v < 0 else "saturated" if v > 0 else "open") if key == "gate_state" else fmt(v))
            h += f"<tr><td>{name}</td>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"
        h += "</table>"
    return h


def build_gallery(path, title, nom, units, seams, pics, sc, checks, nom_dir=None):
    css = ("body{font:13px/1.4 system-ui,sans-serif;max-width:1500px;margin:0 auto;padding:16px;color:#1d1d1f}"
           "table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin-bottom:6px}td,th{padding:2px 7px;border-bottom:1px solid #eee;text-align:right}"
           "td:first-child,th:first-child{text-align:left}th{color:#666}img{width:320px;height:320px;image-rendering:pixelated}"
           ".row{display:flex;gap:10px;flex-wrap:wrap}.card{border:1px solid #ddd;border-radius:8px;padding:10px;margin:8px 0}"
           "figure{margin:0}figcaption{font-size:12px;color:#666}.unit{display:none}button{margin:0 4px 4px 0}")
    P = nom["prediction"]
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{css}</style></head><body>",
         f"<h1>{title}</h1>",
         f"<div class='card'><b>Frozen cue:</b> {nom['cue']}. <b>Prediction:</b> {P['text']} (sign {P['predicted_sign']:+d}; "
         f"restored set: {P['restore_set']}). Cells: magenta inside, yellow boundary, cyan surround. White outline: protected zone "
         f"(≤ {PROTECT} px from the person; pixels unchanged by every edit). Restored columns use the low-pass pixels with the set's "
         f"projection into channel 229 taken from the composite.</div>"]
    if nom_dir is not None:
        h.append("<h2>Nomination patches (75 development images)</h2>")
        for name in ("representative_72_dominant_high_cue", "representative_eight_dominant_low_cue",
                     "weak_matched_to_representatives", "counterexample_72_dominant_low_cue", "counterexample_eight_dominant_high_cue"):
            f = Path(nom_dir) / f"{name}.png"
            if f.exists():
                h.append(f"<div><b>{name}</b><br><img style='width:{240 * N_SHOW}px;height:240px' src='{b64(f.read_bytes())}'></div>")
    h.append("<h2>Crossed composites</h2><div>")
    for i, u in enumerate(units):
        h.append(f"<button onclick='show({i})'>person {u['person']} × bg {u['background']}</button>")
    h.append("</div>")
    for i, u in enumerate(units):
        X, T, C, Pp = pics[(u["person"], u["background"])]
        e = u["edit"]
        h.append(f"<div class='unit' id='u{i}'><div class='row'>"
                 f"<figure><img src='{b64(canvas_png(X, Pp, protect=True), "jpeg")}'><figcaption>original composite</figcaption></figure>"
                 f"<figure><img src='{b64(canvas_png(T, Pp), "jpeg")}'><figcaption>low-pass edit (fine RMS {e['fine_rms']['composite']:.3f} → {e['fine_rms']['target']:.3f})</figcaption></figure>"
                 f"<figure><img src='{b64(canvas_png(C, Pp), "jpeg")}'><figcaption>coarse control (fine RMS → {e['fine_rms']['control']:.3f}; energy {e['energy_matched']['control']:.1f} vs {e['energy_matched']['target']:.1f})</figcaption></figure>"
                 f"<figure><img src='{b64(canvas_png(T, Pp), "jpeg")}'><figcaption>restored (low-pass pixels; {P['restore_set']} restored into 229)</figcaption></figure>"
                 f"</div><div class='card'>{trace_table(u)}</div></div>")
    h.append("<h2>Seam control (own-background reconstruction vs untouched source)</h2>")
    for s in seams:
        src, recon = pics[("seam", s["person"])]
        rows = "".join(f"<tr><td>{r['cell_class']}</td><td>{fmt(r['dg'])}</td><td>{fmt(r['dY'])}</td><td>{fmt(r['dbal'])}</td>"
                       f"<td>{r['gate_untouched']}→{r['gate_recon']}</td><td>{'FAIL' if r['seam_fail'] else 'ok'}</td></tr>" for r in s["rows"])
        h.append(f"<div class='card'><b>person {s['person']}</b><div class='row'><figure><img src='{b64(canvas_png(src), "jpeg")}'><figcaption>untouched</figcaption></figure>"
                 f"<figure><img src='{b64(canvas_png(recon), "jpeg")}'><figcaption>reconstruction</figcaption></figure>"
                 f"<table><tr><th>cell</th><th>Δg</th><th>ΔY</th><th>Δ(E72−E8)</th><th>gate</th><th>seam</th></tr>{rows}</table></div></div>")
    h.append(f"<h2>Score</h2><pre>{json.dumps(sc, indent=1, default=float)}</pre><h2>Checks</h2><pre>{json.dumps(checks, indent=1, default=float)}</pre>")
    h.append("<script>function show(i){document.querySelectorAll('.unit').forEach((e,j)=>e.style.display=i==j?'block':'none')}show(0)</script></body></html>")
    Path(path).write_text("\n".join(h))
    return Path(path).stat().st_size


# ================================================================================================ stages
def strip(nom):
    return {k: v for k, v in nom.items() if not k.startswith("_")}


def stage_nominate(args):
    setup()
    folder = ps.fresh(OUT / f"nomination__{args.tag}")
    run_lock.lock_output_dir(OUT, tag=f"nomination__{args.tag}")
    rec, sel = nomination_inputs()
    nom = nominate(rec)
    coco, cap = sim.common()
    ids = nomination_images()
    guard = pc.Guard(ids)
    folder.mkdir(parents=True)
    rows = nomination_gallery(nom, rec, cap, coco, guard, folder)
    out = strip(nom) | {"study": STUDY, "tag": args.tag, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "source": {"records": str(NOM_RECORDS.relative_to(REPO)), "records_sha256": sha256(NOM_RECORDS),
                                   "selection_sha256": sha256(NOM_SELECTION)},
                        "c2_reference": "phase_229_case_simulator cases__v1 c2: low-pass lowered E72 by 0.43 vs 0.01 for the coarse control",
                        "nomination_images": ids, "nomination_images_note": "all 75 informed the nomination; excluded from every later cohort",
                        "gallery": rows, "frozen_before_any_new_edit": True, "code": code_hashes(),
                        "loaded_images": sorted(guard.loaded)}
    ps.dump_new(folder / "nomination.json", out)
    print(json.dumps({k: out[k] for k in ("groups", "cue", "prediction", "signs_agree_with_spearman_and_weak")}, indent=1))
    print(json.dumps({c: {k: v for k, v in out["candidates"][c].items() if k != "medians"} for c in CUES}, indent=1))
    print(f"-> {folder}")


def load_nomination(path):
    nom = json.loads((Path(path) / "nomination.json").read_text())
    if nom["code"]["runner"] != sha256(__file__):
        raise SystemExit("nomination was written by another runner version")
    return nom


def stage_smoke(args):
    setup()
    nom = load_nomination(args.nomination)
    folder = ps.fresh(OUT / f"smoke__{args.tag}")
    jpath = ps.fresh(OUT / f"smoke__{args.tag}.json")
    run_lock.lock_output_dir(OUT, tag=f"smoke__{args.tag}")
    t0 = time.time()
    coco, cap = sim.common()
    ex = excluded_images()
    exclude = set(ex["nomination_development"]) | set(ex["lowpass_gallery"])
    ids = pool(coco, exclude)
    persons, bgs = design(coco, ids, *N_SMOKE)
    smoke_imgs = [p["image_id"] for p in persons] + bgs
    guard = pc.Guard(ex["nomination_development"][:1])
    try:
        guard(smoke_imgs[0])
        guard_ok = False
    except SystemExit:
        guard_ok = True
    guard = pc.Guard(smoke_imgs)
    print(f"smoke: persons {[p['image_id'] for p in persons]} x backgrounds {bgs}", flush=True)
    units, checks, seams, pics, cross = run_design(cap, coco, guard, persons, bgs, nom, log=False)
    chk = merge_unit_checks(checks, seams, cross)
    rows = unit_table(units, seams, nom["prediction"]["predicted_sign"])
    sc = score(rows, [p["image_id"] for p in persons], bgs, nom["prediction"]["predicted_sign"], reps=200)
    pl = planted()
    preview_p, preview_b = design(coco, ids, *N_RUN, skip=set(smoke_imgs))
    folder.mkdir(parents=True)
    ps.dump_new(folder / "units.json", {"persons": persons, "backgrounds": bgs, "units": units, "seams": seams,
                                       "rows": rows, "score_not_interpreted": sc})
    size = build_gallery(folder / "gallery.html", f"{STUDY}: smoke {args.tag} (plumbing; not interpreted)", nom, units,
                         seams, pics, sc, chk, nom_dir=args.nomination)
    try:
        ps.fresh(folder / "units.json")
        overwrite_ok = False
    except SystemExit:
        overwrite_ok = True
    crit = {"unit_checks": chk["pass"], "crossed_foreground_identical": cross == 0.0, "planted_scoring": pl["pass"],
            "design_complete": len(persons) == N_SMOKE[0] and len(bgs) == N_SMOKE[1],
            "no_nomination_image_in_design": not (set(smoke_imgs) & exclude),
            "registration_preview_complete": len(preview_p) == N_RUN[0] and len(preview_b) == N_RUN[1],
            "image_guard": guard_ok, "overwrite_refused": overwrite_ok,
            "loaded_only_smoke_images": sorted(guard.loaded) == sorted(smoke_imgs), "gallery_built": size > 50000}
    out = {"study": STUDY, "tag": args.tag, "nomination": str(Path(args.nomination).resolve().relative_to(REPO)),
           "nomination_sha256": sha256(Path(args.nomination) / "nomination.json"), "code": code_hashes(),
           "frozen_capture": cap.fr["hashes"], "excluded": {k: len(v) for k, v in ex.items()}, "pool_size": len(ids),
           "persons": persons, "backgrounds": bgs, "criteria": crit, "pass": bool(all(crit.values())), "checks": chk,
           "seam_rows": [dict(person=s["person"], **r) for s in seams for r in s["rows"]], "planted": pl,
           "registration_preview": {"persons": [p["image_id"] for p in preview_p], "backgrounds": preview_b},
           "loaded_images": sorted(guard.loaded), "seconds": round(time.time() - t0, 1),
           "note": "smoke outcomes are plumbing only; smoke images are excluded from the full-run registration"}
    ps.dump_new(jpath, out)
    print(json.dumps(crit, indent=1))
    print(json.dumps({k: v for k, v in chk.items() if k != "records"}, default=float))
    print(f"smoke {'PASSED' if out['pass'] else 'FAILED'} -> {jpath}")
    if not out["pass"]:
        raise SystemExit(1)


def stage_run(args):
    setup()
    nom = load_nomination(args.nomination)
    sm = json.loads(Path(args.smoke).read_text())
    if not sm.get("pass") or sm["code"] != code_hashes() or sm["nomination_sha256"] != sha256(Path(args.nomination) / "nomination.json"):
        raise SystemExit("the named smoke did not pass with this exact code and nomination")
    folder = ps.fresh(OUT / f"run__{args.tag}")
    run_lock.lock_output_dir(OUT, tag=f"run__{args.tag}")
    t0 = time.time()
    coco, cap = sim.common()
    if cap.fr["hashes"] != sm["frozen_capture"]:
        raise SystemExit("split or graph artifacts changed since the smoke")
    ex = excluded_images()
    exclude = set(ex["nomination_development"]) | set(ex["lowpass_gallery"])
    ids = pool(coco, exclude)
    smoke_imgs = set([p["image_id"] for p in sm["persons"]] + sm["backgrounds"])
    persons, bgs = design(coco, ids, *N_RUN, skip=smoke_imgs)
    if [p["image_id"] for p in persons] != sm["registration_preview"]["persons"] or bgs != sm["registration_preview"]["backgrounds"]:
        raise SystemExit("registration differs from the smoke preview")
    folder.mkdir(parents=True)
    ps.dump_new(folder / "registration.json", {"persons": persons, "backgrounds": bgs, "excluded": ex,
                                              "smoke_images_excluded": sorted(smoke_imgs), "prediction": nom["prediction"],
                                              "written_before_any_forward": True, "code": code_hashes()})
    guard = pc.Guard([p["image_id"] for p in persons] + bgs)
    units, checks, seams, pics, cross = run_design(cap, coco, guard, persons, bgs, nom)
    chk = merge_unit_checks(checks, seams, cross)
    rows = unit_table(units, seams, nom["prediction"]["predicted_sign"])
    sc = score(rows, [p["image_id"] for p in persons], bgs, nom["prediction"]["predicted_sign"])
    ps.dump_new(folder / "units.json", {"units": units, "seams": seams, "rows": rows})
    res = {"study": STUDY, "tag": args.tag, "valid": chk["pass"], "score": sc, "checks": chk,
           "prediction": nom["prediction"], "cue": nom["cue"], "code": code_hashes(),
           "loaded_images": sorted(guard.loaded), "seconds": round(time.time() - t0, 1)}
    ps.dump_new(folder / "score.json", res)
    build_gallery(folder / "gallery.html", f"{STUDY}: run {args.tag}", nom, units, seams, pics, sc, chk, nom_dir=args.nomination)
    print(json.dumps({"valid": chk["pass"], "primary": sc["primary"]["label"], "consistency": sc["consistency"]["label"],
                      "restoration": sc["restoration"]["label"]}))
    print(f"saved: {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("nominate")
    s.add_argument("--tag", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--nomination", required=True)
    s.add_argument("--tag", required=True)
    s = sub.add_parser("run")
    s.add_argument("--nomination", required=True)
    s.add_argument("--smoke", required=True)
    s.add_argument("--tag", required=True)
    args = ap.parse_args()
    {"nominate": stage_nominate, "smoke": stage_smoke, "run": stage_run}[args.stage](args)


if __name__ == "__main__":
    main()
