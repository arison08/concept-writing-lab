"""Bounded iterative cue study for SSDLite channel 229 (input-72 route, fixed type-5 readout).

Protocol: research/phase_protocols/phase_229_cue_rounds.md. Round specs (frozen before each run):
research/phase_protocols/phase_229_cue_rounds/round<k>.json. Outputs: research/audit/phase_runs/phase_229_cue_rounds/.

Cells: intact-person run__v1 registration (development) or, for `test`, fresh image-disjoint pool images registered
with the same rules. Edits act on a ring around each cell (protected centre r <= 40 px, ramp to 48, ring to 112-120)
times the intact-person person weight (every person + 16 px protected). Arms remove a named spatial-frequency band
(optionally one orientation, optionally a sub-ring); all arms in a cell are energy-matched to the smallest.
Stages: smoke --spec S --tag T | round --spec S --smoke M --tag T | test --spec S --smoke M --tag T
"""
import argparse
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

sys.path.insert(0, str(Path(__file__).parent))
import channel229_patch_capture as pc  # noqa: E402
import phase_229_case_simulator as sim  # noqa: E402
import phase_229_intact_person as ip  # noqa: E402
import phase_229_polysemantic_split as ps  # noqa: E402
import phase_gate_predict as gp  # noqa: E402
import run_lock  # noqa: E402

STUDY = "phase_229_cue_rounds"
REPO = ps.REPO
OUT = REPO / "research" / "audit" / "phase_runs" / STUDY
PROTOCOL = REPO / "research" / "phase_protocols" / f"{STUDY}.md"
REG = REPO / "research" / "audit" / "phase_runs" / "phase_229_intact_person" / "run__v1" / "registration.json"
REUSED = ["channel229_patch_capture.py", "phase_229_case_simulator.py", "phase_229_intact_person.py",
          "phase_229_person_background.py", "phase_gate_predict.py", "run_lock.py"]
CH = pc.CH
TOL = {"energy": 1e-3, "identity": 1e-12}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def code_hashes():
    here = Path(__file__).parent
    return {"runner": sha256(__file__), "protocol": sha256(PROTOCOL) if PROTOCOL.exists() else None,
            **{n: sha256(here / n) for n in REUSED}}


# ------------------------------------------------------------------------------------------------ stimuli
def blur(x, s):
    return x if s == 0 else pc.gauss_blur(x, s)


def orient_part(band, orient):
    """Component of `band` (C, H, W) whose stripes are vertical (|fx| > |fy|) or horizontal (|fy| > |fx|)."""
    F = torch.fft.fft2(band)
    fy = torch.fft.fftfreq(band.shape[-2], dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(band.shape[-1], dtype=torch.float64)[None, :]
    keep = (fx.abs() > fy.abs()) if orient == "vertical" else (fy.abs() > fx.abs())
    return torch.fft.ifft2(F * keep).real


def ring_weight(cell, r_in=pc.R_C, r_out=pc.R_OUT):
    rho, _, _ = pc.geometry(cell)
    up = (1 - torch.cos(math.pi * ((rho - r_in) / pc.RAMP).clamp(0, 1))) / 2
    down = (1 + torch.cos(math.pi * ((rho - (r_out - pc.RAMP)) / pc.RAMP).clamp(0, 1))) / 2
    return torch.where(rho <= r_in, torch.zeros_like(rho), up * down)


def arm_delta(X, cell, person_m, arm):
    """Full-strength perturbation for one arm. arm: {kind: band|coarse, lo, hi, orient?, ring?}."""
    Xd = X.double()
    m = ring_weight(cell, *arm.get("ring", (pc.R_C, pc.R_OUT))) * person_m
    if arm["kind"] == "band":                       # remove G_lo(X) - G_hi(X) (lo = 0: X itself)
        band = blur(Xd, arm["lo"]) - blur(Xd, arm["hi"])
        if arm.get("orient"):
            band = orient_part(band, arm["orient"])
        T = Xd - band
    elif arm["kind"] == "coarse":                   # remove variation coarser than hi, keep finer + region mean
        mean = (Xd * m).sum((1, 2)) / m.sum()
        T = Xd - blur(Xd, arm["hi"]) + mean[:, None, None]
    else:
        raise ValueError(arm["kind"])
    return m * (T - Xd), m


def spectrum(img, base, m):
    """Luminance perturbation power by period band and stripe orientation inside the m-weighted ring."""
    d = (pc.lum(img) - pc.lum(base)) * m
    P = torch.fft.fft2(d).abs() ** 2
    fy = torch.fft.fftfreq(320, dtype=torch.float64)[:, None]
    fx = torch.fft.fftfreq(320, dtype=torch.float64)[None, :]
    f = torch.hypot(fx, fy)
    tot = float(P.sum()) or 1e-300
    bands = {"<8px": f > 1 / 8, "8-16px": (f <= 1 / 8) & (f > 1 / 16), "16-32px": (f <= 1 / 16) & (f > 1 / 32), ">32px": f <= 1 / 32}
    out = {k: float(P[v].sum()) / tot for k, v in bands.items()}
    out["vertical_share"] = float(P[fx.abs() > fy.abs()].sum()) / tot
    out["rms_ring"] = float(((pc.lum(img) - pc.lum(base))[m >= 1]).pow(2).mean().sqrt())
    return out


# ------------------------------------------------------------------------------------------------ forwards
def run_cell(cap, img, x0, geo, cell, arms, restore):
    person_m = torch.from_numpy(geo["m"]).double()
    D = {a: arm_delta(img, cell, person_m, spec) for a, spec in arms.items()}
    E = {a: sim.energy(img, d, 1.0) for a, (d, _) in D.items()}
    e0 = min(E.values())
    ims, scale = {}, {}
    for a, (d, _) in D.items():
        scale[a] = 1.0 if E[a] <= e0 * (1 + 1e-12) else sim.match_scale(img, d, e0)
        ims[a] = sim.edit_at(img, d, scale[a]).float()
    tap = lambda im: cap.tap([im])[0]
    cl = [tuple(cell)]
    R = {"native": cap.records(x0, cl)}
    xs = {a: tap(im) for a, im in ims.items()}
    for a in ims:
        R[a] = cap.records(xs[a], cl)
    for a in restore:
        R[f"{a}_r72"] = cap.records(xs[a], cl, x_orig=x0, spec={CH: [72]})
    ident = cap.records(tap(sim.edit_at(img, D[next(iter(D))][0], 0.0).float()), cl)
    rc = pc.merge_checks([cap.checks(R[k]) for k in R])
    rho, _, _ = pc.geometry(tuple(cell))
    prot = (rho <= pc.R_C) | torch.from_numpy(geo["protected"])
    em = {a: sim.energy(img, D[a][0], scale[a]) for a in D}
    chk = {"records": rc, "protected_changed_max_abs": max(float((im - img)[:, prot].abs().max()) for im in ims.values()),
           "energy_spread_rel": (max(em.values()) - min(em.values())) / max(min(em.values()), 1e-300),
           "identity_max_abs": max(abs(ident[q][0] - R["native"][q][0]) for q in ("g", "Y", "E72", "E8"))}
    chk["pass"] = bool(rc["pass"] and chk["protected_changed_max_abs"] == 0.0 and chk["energy_spread_rel"] <= TOL["energy"]
                       and chk["identity_max_abs"] <= TOL["identity"])
    tr = {k: sim.summary(v, cap) for k, v in R.items()}
    sp = {a: spectrum(ims[a], img, D[a][1]) for a in ims}
    cm = ring_weight(tuple(cell)) * person_m
    L = pc.lum(img)
    cue = float((L - pc.gauss_blur(L[None], 4)[0])[cm >= 1].pow(2).mean().sqrt()) if bool((cm >= 1).any()) else float("nan")
    return {k: {q: tr[k][q] for q in ("E72", "E8", "Erest", "B", "g", "gate_state", "post", "w229", "Y")} for k in tr}, \
        chk, sp, ims, {"scale": scale, "energy": em, "cue_ring_fine_rms": cue}


def dev_cells(spec):
    """Cells from the intact-person registration under the spec's frozen rule, capped per image with a seed."""
    reg = json.loads(REG.read_text())
    rng = np.random.default_rng(spec["cells"]["seed"])
    out = []
    for im in reg["images"]:
        c = [x for x in im["cells"] if x["primary"]] if spec["cells"]["rule"] == "intact_primary" else []
        if not c:
            continue
        k = min(spec["cells"]["per_image"], len(c))
        for j in sorted(rng.choice(len(c), k, replace=False)):
            out.append({"image_id": im["image_id"], "cell": c[j]["cell"], "class": c[j]["class"], "native_reg": c[j]["native"]})
    return out


def run_cells(cap, coco, cells, spec, guard, log=True):
    rows, checks, spectra, keep = [], [], [], {}
    by = {}
    for c in cells:
        by.setdefault(c["image_id"], []).append(c)
    t0 = time.time()
    for n, (iid, cs) in enumerate(by.items()):
        guard(iid)
        geo = ip.image_geometry(coco, iid)
        img = pc.fb.image_tensor(cap.circ.model, coco, iid)
        x0 = cap.tap([img])[0]
        for c in cs:
            tr, chk, sp, ims, meta = run_cell(cap, img, x0, geo, c["cell"], spec["arms"], spec.get("restore", []))
            if "native_reg" in c:
                chk["native_vs_registration"] = abs(tr["native"]["g"] - c["native_reg"]["g"])
                chk["pass"] = bool(chk["pass"] and chk["native_vs_registration"] <= 1e-9)
            rows.append({"image_id": iid, "cell": c["cell"], "class": c.get("class"), "traces": tr, "meta": meta})
            checks.append(chk)
            spectra.append(sp)
            if len(keep) < 6:
                keep[(iid, tuple(c["cell"]))] = (img, ims, tr)
        if log and (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(by)} images, {len(rows)} cells, {time.time() - t0:.0f}s", flush=True)
    return rows, checks, spectra, keep


def merge(checks):
    out = {"records": pc.merge_checks([{k: v for k, v in c["records"].items() if k != "pass"} for c in checks]),
           "protected_changed_max_abs": max(c["protected_changed_max_abs"] for c in checks),
           "energy_spread_rel": max(c["energy_spread_rel"] for c in checks),
           "identity_max_abs": max(c["identity_max_abs"] for c in checks), "cells": len(checks)}
    out["pass"] = bool(all(c["pass"] for c in checks))
    return out


# ------------------------------------------------------------------------------------------------ scoring
def score(rows, spec, reps=5000, seed=20261219):
    img = np.array([r["image_id"] for r in rows])
    B = gp.Boot(img, reps, seed)
    T = lambda a, q: np.array([r["traces"][a][q] for r in rows])
    d = lambda a, q: T(a, q) - T("native", q)
    st = spec["statistic"]
    q = st["quantity"]
    val = (lambda a: d(a, "E72") - d(a, "E8")) if q == "bal" else (lambda a: d(a, q))
    D = val(st["a"]) - val(st["b"])
    prim = B.mean(D)
    s, m = spec["predicted_sign"], spec["useful_effect"]
    lo, hi = prim["ci95"]
    prim["label"] = ("supported" if (s * prim["mean"] >= m and ((s < 0 and hi < 0) or (s > 0 and lo > 0)))
                     else "opposite" if ((s < 0 and lo > 0) or (s > 0 and hi < 0)) else "unresolved")
    prim["image_share_predicted_sign"] = float((np.sign(B.per(D)) == s).mean())
    out = {"cells": len(rows), "images": int(B.m), "primary": prim, "arms": {}}
    for a in spec["arms"]:
        out["arms"][a] = {k: B.mean(d(a, k)) for k in ("E72", "E8", "g", "w229", "Y")}
        out["arms"][a]["bal"] = B.mean(d(a, "E72") - d(a, "E8"))
        out["arms"][a]["open_to_closed"] = int(((T("native", "gate_state") >= 0) & (T(a, "gate_state") < 0)).sum())
    for a, c in spec.get("versus_control", []):
        out[f"{a}_minus_{c}"] = {k: B.mean(d(a, k) - d(c, k)) for k in ("E72", "E8", "g", "w229", "Y")}
    for a in spec.get("restore", []):
        dg, U = d(a, "g"), T(a, "g") - T(f"{a}_r72", "g")
        dgm = B.mean(dg)
        est = dgm["ci95"][0] > 0 or dgm["ci95"][1] < 0
        out[f"restore_{a}"] = {"dg": dgm, "undone_U": B.mean(U), "F": B.ratio(U, dg) if est else None,
                               "w229_returned": B.mean(T(f"{a}_r72", "w229") - T(a, "w229")),
                               "Y_returned": B.mean(T(f"{a}_r72", "Y") - T(a, "Y")), "dY": B.mean(d(a, "Y")),
                               "small_denominators": int((np.abs(dg) < sim.MIN_DG).sum())}
    return out


def group_mean(B, img, x, mask):
    """Image-weighted mean over cells in mask, with bootstrap replicates (images lacking such cells drop out)."""
    p = np.full(B.m, np.nan)
    for k in range(B.m):
        sel = mask & (B.g == k)
        if sel.any():
            p[k] = x[sel].mean()
    ok = ~np.isnan(p)
    pt = float(p[ok].mean())
    reps = (B.K[:, ok] @ p[ok]) / np.maximum(B.K[:, ok].sum(1), 1e-300)
    return pt, reps


def score_checks(rows, spec, reps=5000, seed=20261220):
    """The three frozen checks of the held-out test (protocol, spec "checks")."""
    C = spec["checks"]
    img = np.array([r["image_id"] for r in rows])
    B = gp.Boot(img, reps, seed)
    T = lambda a, q: np.array([r["traces"][a][q] for r in rows])
    d = lambda a, q: T(a, q) - T("native", q)
    tgt, ctl = C["target"], C["control"]
    cue = np.array([r["meta"]["cue_ring_fine_rms"] for r in rows])
    hi = cue >= C["cue_threshold"]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"contributing_images": int(B.m), "cells": len(rows), "high_cue_cells": int(hi.sum())}
    g72h, r72h = group_mean(B, img, d(tgt, "E72"), hi)
    g72l, r72l = group_mean(B, img, d(tgt, "E72"), ~hi)
    g8h, r8h = group_mean(B, img, d(tgt, "E8"), hi)
    g8l, r8l = group_mean(B, img, d(tgt, "E8"), ~hi)
    gap72, gap8 = g72h - g72l, g8h - g8l
    c1 = {"gap72": {"mean": gap72, "ci95": ci(r72h - r72l)}, "gap8": {"mean": gap8, "ci95": ci(r8h - r8l)},
          "gap72_minus_gap8": {"mean": gap72 - gap8, "ci95": ci((r72h - r72l) - (r8h - r8l))}}
    c1["pass"] = bool(gap72 <= -C["useful_effect"] and c1["gap72"]["ci95"][1] < 0 and c1["gap72_minus_gap8"]["ci95"][1] < 0)
    D72 = B.mean(d(tgt, "E72") - d(ctl, "E72"))
    c2 = {"D72": D72, "Dbal": B.mean((d(tgt, "E72") - d(tgt, "E8")) - (d(ctl, "E72") - d(ctl, "E8")))}
    c2["pass"] = bool(D72["mean"] <= -C["useful_effect"] and D72["ci95"][1] < 0)
    dg, U = d(tgt, "g"), T(tgt, "g") - T(f"{tgt}_r72", "g")
    dgm, Um = B.mean(dg), B.mean(U)
    est = dgm["ci95"][0] > 0 or dgm["ci95"][1] < 0
    F = B.ratio(U, dg) if est else None
    c3 = {"dg": dgm, "undone_U": Um, "F": F, "denominator_established": bool(est),
          "w229_returned": B.mean(T(f"{tgt}_r72", "w229") - T(tgt, "w229")), "Y_returned": B.mean(T(f"{tgt}_r72", "Y") - T(tgt, "Y")),
          "small_denominators": int((np.abs(dg) < sim.MIN_DG).sum())}
    c3["label"] = ("pass" if est and F["ci95"][0] >= C["restoration_bar"] else
                   "fraction_unresolved" if not est else "fail")
    width = {"w229_target_minus_control": B.mean(d(tgt, "w229") - d(ctl, "w229")), "w229_target": B.mean(d(tgt, "w229")),
             "Y_target_minus_control": B.mean(d(tgt, "Y") - d(ctl, "Y")), "Y_target": B.mean(d(tgt, "Y"))}
    sparse = B.m < C["min_images"]
    overall = ("too_sparse" if sparse else "supported" if (c1["pass"] and c2["pass"] and c3["label"] == "pass")
               else "partial" if (c1["pass"] or c2["pass"]) else "not_supported")
    return {"overall": overall, "check1_cue_predicts_route": c1, "check2_beats_control": c2, "check3_restoration": c3,
            "width_readouts": width} | out


def planted_checks(spec):
    rng = np.random.default_rng(1)
    res = {}
    for kind in ("pass", "fail"):
        rows = []
        for i in range(70):
            for j in range(2):
                cue = 0.03 if j == 0 else 0.10
                e72 = (-0.15 if j else -0.03) if kind == "pass" else 0.0
                tr = {a: {k: 0.0 for k in ("E72", "E8", "g", "w229", "Y", "gate_state")} for a in
                      ["native", spec["checks"]["target"], spec["checks"]["control"], spec["checks"]["target"] + "_r72"]}
                tr[spec["checks"]["target"]].update(E72=e72 + rng.normal(0, 0.01), g=-0.3 + rng.normal(0, 0.01))
                tr[spec["checks"]["target"] + "_r72"].update(g=-0.05 if kind == "pass" else -0.3)
                rows.append({"image_id": i, "traces": tr, "meta": {"cue_ring_fine_rms": cue}})
        res[kind] = score_checks(rows, spec, reps=300)["overall"]
    return {"labels": res, "pass": res == {"pass": "supported", "fail": "not_supported"}}


def planted(spec):
    rng = np.random.default_rng(0)
    sgn = spec["predicted_sign"]
    out = {}
    for kind in ("supported", "opposite", "null"):
        rows = []
        for i in range(8):
            for j in range(1 + i % 3):
                arms = list(spec["arms"]) + ["native"] + [f"{a}_r72" for a in spec.get("restore", [])]
                tr = {a: {k: 0.0 for k in ("E72", "E8", "g", "w229", "Y", "gate_state")} for a in arms}
                v = {"supported": sgn * 0.1, "opposite": -sgn * 0.1, "null": 0.0}[kind]
                tr[spec["statistic"]["a"]]["E72"] = v + rng.normal(0, 0.005 if kind != "null" else 0.05)
                rows.append({"image_id": i, "traces": tr})
        sp = dict(spec, statistic={"quantity": "E72", "a": spec["statistic"]["a"], "b": spec["statistic"]["b"]})
        out[kind] = score(rows, sp, reps=300)["primary"]["label"]
    return {"labels": out, "pass": out == {"supported": "supported", "opposite": "opposite", "null": "unresolved"}}


# ------------------------------------------------------------------------------------------------ panel
def panel(path, keep, spec, title, counter=None):
    """Case panel: original patch, each arm, restoration trace text; optional counterexample patch."""
    items = list(keep.items())[:1]
    if not items:
        return
    (iid, cell), (img, ims, tr) = items[0]
    tiles = [("original", img)] + [(a, ims[a]) for a in spec["arms"]]
    if counter is not None:
        tiles.insert(1, (f"counterexample {counter['image_id']} {tuple(counter['cell'])}", counter["img"]))
    W = 240
    sheet = Image.new("RGB", (W * len(tiles), W + 150), "white")
    d = ImageDraw.Draw(sheet)
    for k, (name, im) in enumerate(tiles):
        c = counter["cell"] if name.startswith("counterexample") else cell
        sheet.paste(Image.open(io.BytesIO(sim.crop_png(im, tuple(c), scale=1, fmt="PNG"))), (W * k, 0))
        d.text((W * k + 4, W + 4), name[:38], fill="black")
    y = W + 22
    for a in ["native"] + list(spec["arms"]) + [f"{a}_r72" for a in spec.get("restore", [])]:
        t = tr[a]
        d.text((4, y), f"{a:>14}: E72 {t['E72']:+.3f}  E8 {t['E8']:+.3f}  g {t['g']:+.3f}  gate {t['gate_state']:+d}  w229 {t['w229']:+.3f}  Y {t['Y']:+.3f}", fill="black")
        y += 14
    d.text((W * 2, W + 4), f"{title}: image {iid} cell {tuple(cell)}", fill="black")
    sheet.save(path)


# ------------------------------------------------------------------------------------------------ stages
def load_spec(path):
    sp = json.loads(Path(path).read_text())
    for k in ("round", "question", "explanations", "arms", "statistic", "predicted_sign", "useful_effect", "cells"):
        if k not in sp:
            raise SystemExit(f"spec misses {k}")
    return sp


def stage_smoke(args):
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    spec = load_spec(args.spec)
    folder = ps.fresh(OUT / f"smoke__{args.tag}")
    run_lock.lock_output_dir(OUT, tag=f"smoke__{args.tag}")
    coco, cap = sim.common()
    ids = json.loads((REPO / "research/audit/phase_runs/phase_229_intact_person/smoke__v1.json").read_text())["smoke_images"][:2]
    guard = pc.Guard(ids)
    cells = []
    for iid in ids:
        geo = ip.image_geometry(coco, iid)
        cells += [{"image_id": iid, "cell": c["cell"]} for c in ip.cell_table(geo) if c["class"] in ("boundary", "adjacent")][:2]
    rows, checks, spectra, keep = run_cells(cap, coco, cells, spec, guard, log=False)
    chk = merge(checks)
    sc = score(rows, spec, reps=200)
    pl = planted(spec)
    if spec.get("checks"):
        pc_ = planted_checks(spec)
        pl = {"labels": pl["labels"], "checks": pc_, "pass": bool(pl["pass"] and pc_["pass"])}
        score_checks(rows, spec, reps=200)
    folder.mkdir(parents=True)
    panel(folder / "panel.png", keep, spec, "smoke")
    crit = {"checks": chk["pass"], "planted": pl["pass"], "loaded_only_smoke": sorted(guard.loaded) == sorted(ids),
            "spectra": len(spectra) == len(rows)}
    out = {"tag": args.tag, "spec_sha256": sha256(args.spec), "code": code_hashes(), "criteria": crit, "pass": all(crit.values()),
           "checks": chk, "planted": pl, "spectra_mean": {a: {k: float(np.mean([s[a][k] for s in spectra])) for k in spectra[0][a]}
                                                       for a in spec["arms"]}, "score_not_interpreted": sc}
    ps.dump_new(OUT / f"smoke__{args.tag}.json", out)
    print(json.dumps(crit), json.dumps(out["spectra_mean"]))
    if not out["pass"]:
        raise SystemExit(1)


def stage_round(args, test=False):
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    spec = load_spec(args.spec)
    sm = json.loads(Path(args.smoke).read_text())
    if not sm["pass"] or sm["code"]["runner"] != sha256(__file__):
        raise SystemExit("smoke did not pass with this runner")
    name = f"{'test' if test else 'round' + str(spec['round'])}__{args.tag}"
    folder = ps.fresh(OUT / name)
    run_lock.lock_output_dir(OUT, tag=name)
    folder.mkdir(parents=True)
    ps.dump_new(folder / "spec.json", spec | {"spec_sha256": sha256(args.spec), "copied_before_any_edited_forward": True,
                                             "copied": time.strftime("%Y-%m-%d %H:%M:%S")})
    coco, cap = sim.common()
    if test:
        ids, _ = ip.run_pool(coco)
        used = {im["image_id"] for im in json.loads(REG.read_text())["images"]}
        geos = ip.cohort(coco, [i for i in ids if i not in used], spec["cells"]["n_images"])
        guard = pc.Guard([g["image_id"] for g in geos])
        cells = []
        rng = np.random.default_rng(spec["cells"]["seed"])
        for g in geos:
            img = pc.fb.image_tensor(cap.circ.model, coco, g["image_id"])
            guard(g["image_id"])
            _, cs, _ = ip.register(cap, img, g)
            cs = [c for c in cs if c["primary"]]
            if cs:
                k = min(spec["cells"]["per_image"], len(cs))
                for j in sorted(rng.choice(len(cs), k, replace=False)):
                    cells.append({"image_id": g["image_id"], "cell": cs[j]["cell"], "class": cs[j]["class"], "native_reg": cs[j]["native"]})
        ps.dump_new(folder / "registration.json", {"cells": cells, "images": [g["image_id"] for g in geos],
                                                  "written_before_any_edited_forward": True})
    else:
        cells = dev_cells(spec)
        guard = pc.Guard(sorted({c["image_id"] for c in cells}))
    print(f"{name}: {len(cells)} cells in {len({c['image_id'] for c in cells})} images", flush=True)
    rows, checks, spectra, keep = run_cells(cap, coco, cells, spec, guard)
    chk = merge(checks)
    sc = score(rows, spec)
    if spec.get("checks"):
        sc["checks"] = score_checks(rows, spec)
    spm = {a: {k: float(np.mean([s[a][k] for s in spectra])) for k in spectra[0][a]} for a in spec["arms"]}
    ps.dump_new(folder / "rows.json", {"rows": rows})
    res = {"study": STUDY, "name": name, "valid": chk["pass"], "score": sc, "spectra_mean": spm, "checks": chk,
           "code": code_hashes(), "loaded_images": len(guard.loaded)}
    ps.dump_new(folder / "score.json", res)
    counter = None
    if spec.get("counterexample"):
        ce = spec["counterexample"]
        g2 = pc.Guard([ce["image_id"]])
        g2(ce["image_id"])
        counter = ce | {"img": pc.fb.image_tensor(cap.circ.model, coco, ce["image_id"])}
    panel(folder / "panel.png", keep, spec, name, counter)
    p = sc["primary"]
    print(json.dumps({"valid": chk["pass"], "label": p["label"], "mean": p["mean"], "ci95": p["ci95"], "cells": sc["cells"],
                      "images": sc["images"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    for n in ("smoke", "round", "test"):
        s = sub.add_parser(n)
        s.add_argument("--spec", required=True)
        s.add_argument("--tag", required=True)
        if n != "smoke":
            s.add_argument("--smoke", required=True)
    a = ap.parse_args()
    {"smoke": stage_smoke, "round": stage_round, "test": lambda x: stage_round(x, test=True)}[a.stage](a)


if __name__ == "__main__":
    main()
