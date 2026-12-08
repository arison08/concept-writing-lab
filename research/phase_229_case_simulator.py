"""Per-image causal simulator for SSDLite channel 229 and the fixed type-5 width output (exploratory cases).

Protocol: research/phase_protocols/phase_229_case_simulator.md.
Outputs:  research/audit/phase_runs/phase_229_case_simulator/ (nothing is written anywhere else).

Per-patch capture, exact decomposition and hybrid (restored) forwards come from research/channel229_patch_capture.py,
which wraps the frozen split engine (phase_229_polysemantic_split.Head229), the frozen split sets (S_B = [72], S_A =
the eight inputs), the surround geometry of phase_229_surround (centre disk r <= 40 px, annulus to 120 px) and the
frozen 31-edge width graph (phase_width_edge_circuit frozen__v1).

Each case is one natural cell on a previously exposed development image. Edits change the 40-120 px surround only
(centre pixels bit-identical), as a targeted edit and an energy-matched control that preserves the tested property:
  flatten  (surround contrast removed: annulus -> its mean colour)   vs  rot180 (point reflection of the annulus)
  rot90    (surround orientation rotated by 90 degrees)              vs  rot180 (orientation preserved)
  lowpass  (surround fine structure removed: Gaussian sigma 4 px)    vs  coarse (coarse variation removed, fine kept)
The larger of the two perturbations is scaled down until the pixel energies match. Doses 0.25 .. 1 scale both.

Stages (each tag is written once)
  smoke   --tag T                         instrument checks on 2 discovery images (no case is read), planted decision
                                          branches, guards, scan plumbing, HTML build
  select  --smoke S --tag T               native-only scan of the 75 development images (central cells), frozen
                                          case-selection rules, crops and native traces; no edited forward
  cases   --smoke S --select D --predictions P --tag T
                                          copies P (hypotheses and signed predictions) into the run before any edited
                                          forward, then edits, restorations, doses, forecasts, decisions, report.html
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

sys.path.insert(0, str(Path(__file__).parent))
import channel229_patch_capture as pc  # noqa: E402
import phase_229_polysemantic_split as ps  # noqa: E402
import run_lock  # noqa: E402
import shortlist_fresh_test as sft  # noqa: E402

STUDY = "phase_229_case_simulator"
REPO = ps.REPO
OUT = REPO / "research" / "audit" / "phase_runs" / STUDY
PROTOCOL = REPO / "research" / "phase_protocols" / f"{STUDY}.md"
REUSED = ["channel229_patch_capture.py", "phase_229_polysemantic_split.py", "phase_229_cue_gratings.py",
          "far_background_cues.py", "shortlist_fresh_test.py", "run_lock.py"]

CH = pc.CH
FAMILIES = {"flatten": "rot180", "rot90": "rot180", "lowpass": "coarse"}
PROPERTY = {"flatten": "px_annulus_rms", "rot90": "px_annulus_vertical_dominance", "lowpass": "px_annulus_fine_rms"}
DOSES = (0.25, 0.5, 0.75, 1.0)
SETS = ("72", "eight", "rest")
# ---- frozen decision constants (protocol §Decision rule)
REVERSAL_BAR = 0.5           # restoring the predicted set must undo >= half of the edited pre-ReLU6 change
MIN_DG = 0.01                # an edited pre-ReLU6 change smaller than this has nothing to reverse
# ---- frozen case-selection constants (protocol §Case selection)
MID = (0.6178608594964584, 1.047900806778512)      # split strength stratum 4 (discovery quantile edges)
HIGH = (1.047900806778512, 6.0)                     # split strength stratum 5, unsaturated
DOMINANCE = 0.30             # A-dominant: E8 - E72 >= 0.30 g; B-dominant: E72 - E8 >= 0.30 g
MATCH_G = 0.05               # |g_a - g_b| for a matched pair
ZERO_BAND, ZERO_MATCH = 0.10, 0.02
TOL = {"real": 1e-4, "decomp": 1e-9, "no_edit": 1e-12, "restore_all": 1e-9, "energy": 1e-3, "replay_real": 1e-4}
SMOKE_CELLS = ((10, 10), (8, 11))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    here = Path(__file__).parent
    return {"runner": sha256(__file__), "protocol": sha256(PROTOCOL) if PROTOCOL.exists() else None,
            **{n: sha256(here / n) for n in REUSED}}


def setup():
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)


# ------------------------------------------------------------------------------------------------ edits
def transform(img, cell, family):
    """Full-strength replacement image T(img) for the annulus (only m-weighted pixels are ever used)."""
    img = img.double()
    rho, m, (cy, cx) = pc.geometry(cell)
    if family == "flatten":
        w = m / m.sum()
        return (img * w).sum((1, 2))[:, None, None].expand_as(img).clone()
    if family in ("rot90", "rot180"):
        p = torch.arange(320, dtype=torch.float64)
        yy, xx = torch.meshgrid(p, p, indexing="ij")
        if family == "rot180":
            sy, sx = 2 * cy - yy, 2 * cx - xx
        else:                                            # 90 degrees about the cell centre
            sy, sx = cy + (xx - cx), cx - (yy - cy)
        sy, sx = sy.round().long().clamp(0, 319), sx.round().long().clamp(0, 319)
        return img[:, sy, sx]
    if family == "lowpass":
        return pc.gauss_blur(img)
    if family == "coarse":
        w = m / m.sum()
        mean = (img * w).sum((1, 2))[:, None, None]
        return img - pc.gauss_blur(img) + mean
    raise ValueError(family)


def edit_at(img, delta, s):
    return (img.double() + s * delta).clamp(0, 1)


def energy(img, delta, s):
    return float(((edit_at(img, delta, s) - img.double()) ** 2).sum())


def match_scale(img, delta, target_energy):
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if energy(img, delta, mid) < target_energy:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def edit_pair(img, cell, family):
    """Targeted and control perturbations with matched pixel energy at dose 1. Returns dict with deltas and scales."""
    _, m, _ = pc.geometry(cell)
    ctrl = FAMILIES[family]
    dt = m * (transform(img, cell, family) - img.double())
    dc = m * (transform(img, cell, ctrl) - img.double())
    et, ec = energy(img, dt, 1.0), energy(img, dc, 1.0)
    st, sc = (match_scale(img, dt, ec), 1.0) if et > ec else (1.0, match_scale(img, dc, et))
    return {"family": family, "control": ctrl, "delta": {"target": dt, "control": dc}, "scale": {"target": st, "control": sc},
            "energy_full": {"target": et, "control": ec},
            "energy_matched": {"target": energy(img, dt, st), "control": energy(img, dc, sc)}}


def edited_images(img, pair):
    out = {}
    for arm in ("target", "control"):
        for d in DOSES:
            out[arm, d] = edit_at(img, pair["delta"][arm], d * pair["scale"][arm]).float()
    return out


def centre_unchanged(img, ims, cell):
    rho, _, _ = pc.geometry(cell)
    core = rho <= pc.R_C
    return max(float((e.double() - img.double())[:, core].abs().max()) for e in ims.values())


# ------------------------------------------------------------------------------------------------ one case
def first(rec, k):
    v = rec[k][0]
    return v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else v)


def summary(rec, cap):
    """Scalar view of a one-cell record (what the report shows)."""
    gt = rec["graph_terms"][0]
    i229 = cap.gch.index(CH)
    return {"E72": first(rec, "E72"), "E8": first(rec, "E8"), "Erest": first(rec, "Erest"), "B": first(rec, "B"),
            "g": first(rec, "g"), "g_real": first(rec, "g_real"), "gate_state": int(rec["gate_state"][0]),
            "post": first(rec, "post"), "w229": first(rec, "w229"), "Y": first(rec, "Y"), "Y_real": first(rec, "Y_real"),
            "Y_graph_other": float(gt.sum() - gt[i229]), "Y_rest": first(rec, "Y_rest"), "b_out": cap.bout,
            "graph_terms": {str(c): float(v) for c, v in zip(cap.gch, gt)}}


def set_inputs(cap, name):
    return {"72": cap.fr["S72"], "eight": cap.fr["S8"], "rest": cap.fr["rest"]}[name]


def set_value(s, name):
    return {"72": s["E72"], "eight": s["E8"], "rest": s["Erest"]}[name]


def run_case(cap, img, x0, cell, case):
    """All forwards for one case. case: dict with family and predicted_set. Returns (result dict, checks dict, images)."""
    pair = edit_pair(img, cell, case["family"])
    ims = edited_images(img, pair)
    keys = list(ims)
    tap1 = lambda im: cap.tap([im])[0]                     # one image per tap, the same path as the native scan
    xs = {k: tap1(ims[k]) for k in keys}
    x_noedit = tap1(edit_at(img, pair["delta"]["target"], 0.0).float())   # dose 0 through the edit path
    cells = [cell]
    nat = cap.records(x0, cells)
    res = {"cell": list(cell), "native": summary(nat, cap), "pair": {k: pair[k] for k in
           ("family", "control", "scale", "energy_full", "energy_matched")}}
    chk = [cap.checks(nat)]
    # no-edit parity: same image through the edit path, and hybrids with x_edit = x_orig
    ne = cap.records(x_noedit, cells)
    ne_h = cap.records(x0, cells, x_orig=x0, spec={CH: set_inputs(cap, case["predicted_set"])} | pc.graph_spec(cap.fr["graph"]))
    noedit = max(abs(ne[k][0] - nat[k][0]) for k in ("g", "g_real", "Y", "Y_real", "B"))
    noedit_h = max(abs(ne_h[k][0] - nat[k][0]) for k in ("g", "Y"))
    dose_rows = {}
    for arm in ("target", "control"):
        x1 = xs[arm, 1.0]
        rows = []
        for d in DOSES:
            real = cap.records(xs[arm, d], cells)
            chk.append(cap.checks(real))
            fc = cap.records(x0 + d * (x1 - x0), cells, real=False)
            rows.append({"dose": d, "real": summary(real, cap), "forecast": {k: first(fc, k) for k in ("g", "w229", "Y")}})
        dose_rows[arm] = rows
        res[arm] = rows[-1]["real"]
        res[f"{arm}_restored"] = {}
        for sname in SETS:                                  # restoring each split set into 229 only
            rr = cap.records(x1, cells, x_orig=x0, spec={CH: set_inputs(cap, sname)})
            chk.append(cap.checks(rr))
            res[f"{arm}_restored"][sname] = summary(rr, cap)
        if arm == "target":
            gr = cap.records(x1, cells, x_orig=x0, spec=pc.graph_spec(cap.fr["graph"]))
            chk.append(cap.checks(gr))
            res["target_graph_restored"] = summary(gr, cap)
            ra = cap.records(x1, cells, x_orig=x0, spec={CH: list(range(pc.NIN))})
            restore_all = max(abs(ra["g"][0] - nat["g"][0]),
                              abs(ra["Y"][0] - (res["target"]["Y"] - res["target"]["w229"] + res["native"]["w229"])))
            rn = cap.records(x1, cells, x_orig=x0, spec={CH: []})
            restore_none = max(abs(rn["g"][0] - res["target"]["g"]), abs(rn["Y"][0] - res["target"]["Y"]))
    res["doses"] = dose_rows
    res["properties"] = {"native": pc.pixel_descriptors(img, cell),
                         "target": pc.pixel_descriptors(ims["target", 1.0], cell),
                         "control": pc.pixel_descriptors(ims["control", 1.0], cell)}
    fc_err = max(abs(r["forecast"][k] - r["real"][k]) for a in dose_rows for r in dose_rows[a] for k in ("g", "Y"))
    cm = pc.merge_checks(chk)
    case_chk = {"records": cm, "centre_pixels_changed_max_abs": centre_unchanged(img, ims, cell),
                "no_edit_forward_max_abs": float(noedit), "no_edit_hybrid_max_abs": float(noedit_h),
                "restore_all_inputs_into_229_max_abs": float(restore_all),
                "restore_no_inputs_max_abs": float(restore_none),
                "energy_match_rel": abs(pair["energy_matched"]["target"] - pair["energy_matched"]["control"])
                / max(pair["energy_matched"]["control"], 1e-300),
                "pixel_range_ok": bool(all(float(e.min()) >= 0 and float(e.max()) <= 1 for e in ims.values())),
                "forecast_vs_real_max_abs_descriptive": float(fc_err)}
    case_chk["pass"] = bool(cm["pass"] and case_chk["centre_pixels_changed_max_abs"] == 0.0
                            and case_chk["no_edit_forward_max_abs"] <= TOL["no_edit"]
                            and case_chk["no_edit_hybrid_max_abs"] <= TOL["no_edit"]
                            and case_chk["restore_all_inputs_into_229_max_abs"] <= TOL["restore_all"]
                            and case_chk["restore_no_inputs_max_abs"] <= TOL["no_edit"]
                            and case_chk["energy_match_rel"] <= TOL["energy"] and case_chk["pixel_range_ok"])
    return res, case_chk, ims


def frac(num, den, eps):
    return None if abs(den) < eps else float(num / den)


def decide(res, case):
    """Frozen decision for one case (protocol §Decision rule)."""
    S = case["predicted_set"]
    n, t, c = res["native"], res["target"], res["control"]
    rt, rc = res["target_restored"][S], res["control_restored"][S]
    dS_t, dS_c = set_value(t, S) - set_value(n, S), set_value(c, S) - set_value(n, S)
    dg = t["g"] - n["g"]
    rev = frac(t["g"] - rt["g"], dg, MIN_DG)
    other = {s: set_value(t, s) - set_value(n, s) for s in SETS}
    out = {"predicted_set": S, "dS_target": dS_t, "dS_control": dS_c, "set_changes_target": other,
           "dB_target": t["B"] - n["B"], "dg_target": dg, "dg_control": c["g"] - n["g"],
           "reversal_pre": rev,
           "reversal_post": frac(t["post"] - rt["post"], t["post"] - n["post"], 1e-6),
           "reversal_w229": frac(t["w229"] - rt["w229"], t["w229"] - n["w229"], 1e-6),
           "dY_target": t["Y"] - n["Y"], "dw229_target": t["w229"] - n["w229"],
           "Y_remaining_after_restore": frac(rt["Y"] - n["Y"], t["Y"] - n["Y"], 1e-6),
           "Y_remaining_after_graph_restore": frac(res["target_graph_restored"]["Y"] - n["Y"], t["Y"] - n["Y"], 1e-6),
           "largest_changed_set": max(other, key=lambda s: abs(other[s]))}
    crit = {"targeted_beats_control": bool(abs(dS_t) > abs(dS_c)),
            "activation_changed": bool(abs(dg) >= MIN_DG),
            "restoration_reverses": bool(rev is not None and rev >= REVERSAL_BAR)}
    out["criteria"] = crit
    out["label"] = "supported" if all(crit.values()) else "not_supported"
    sgn = lambda v, eps=1e-9: 0 if abs(v) <= eps else (1 if v > 0 else -1)
    out["direction"] = {"set": {"predicted": case["sign_set"], "observed": sgn(dS_t)},
                        "g": {"predicted": case["sign_g"], "observed": sgn(dg)},
                        "w229": {"predicted": case["sign_w229"], "observed": sgn(out["dw229_target"], 1e-6)},
                        "Y": {"predicted": case.get("sign_Y"), "observed": sgn(out["dY_target"], 1e-6)}}
    for v in out["direction"].values():
        v["match"] = None if v["predicted"] is None else bool(v["predicted"] == v["observed"])
    return out


def planted_decisions():
    """Synthetic case results exercise every branch of decide()."""
    def mk(n8, t8, c8, g0, gt, grest):
        z = lambda e8, g: {"E72": 0.1, "E8": e8, "Erest": 0.0, "B": g - 0.1 - e8, "g": g, "post": max(g, 0), "w229": max(g, 0), "Y": g}
        R = {"native": z(n8, g0), "target": z(t8, gt), "control": z(c8, g0 + 0.001),
             "target_restored": {"eight": z(n8, grest)}, "control_restored": {"eight": z(n8, g0)},
             "target_graph_restored": z(t8, gt)}
        return R
    case = {"predicted_set": "eight", "sign_set": -1, "sign_g": -1, "sign_w229": -1}
    a = decide(mk(0.5, 0.2, 0.45, 0.8, 0.5, 0.78), case)["label"] == "supported"
    b = decide(mk(0.5, 0.2, 0.0, 0.8, 0.5, 0.78), case)["label"] == "not_supported"       # control moves the set more
    c = decide(mk(0.5, 0.2, 0.45, 0.8, 0.5, 0.6), case)["label"] == "not_supported"       # restoration undoes 1/3
    d = decide(mk(0.5, 0.2, 0.45, 0.8, 0.805, 0.8), case)["label"] == "not_supported"     # no activation change
    return {"supported_branch": a, "control_branch": b, "reversal_branch": c, "no_change_branch": d,
            "pass": bool(a and b and c and d)}


# ------------------------------------------------------------------------------------------------ selection
def select_cases(rec):
    """Frozen rules (protocol §Case selection) on native records of central cells. Returns list of case dicts."""
    g, E72, E8 = rec["g"], rec["E72"], rec["E8"]
    img = rec["image_id"]
    used = set()

    def matched(lo, hi, tag):
        inband = (g >= lo) & (g < hi)
        A = np.where(inband & (E8 > 0) & (E8 - E72 >= DOMINANCE * g))[0]
        Bi = np.where(inband & (E72 > 0) & (E72 - E8 >= DOMINANCE * g))[0]
        best, bv = None, -np.inf
        for a in A:
            if img[a] in used:
                continue
            for b in Bi:
                if img[b] in used or img[b] == img[a] or abs(g[a] - g[b]) > MATCH_G:
                    continue
                v = min(E8[a] - E72[a], E72[b] - E8[b])
                if v > bv:
                    best, bv = (a, b), v
        if best is None:
            raise SystemExit(f"no {tag} pair under the frozen rule")
        used.update({img[best[0]], img[best[1]]})
        return [(best[0], f"{tag}_eight_dominant"), (best[1], f"{tag}_72_dominant")]

    def zero_pair():
        up = np.where((g > 0) & (g <= ZERO_BAND))[0]
        dn = np.where((g < 0) & (g >= -ZERO_BAND))[0]
        best, bv = None, -np.inf
        for a in up:
            if img[a] in used:
                continue
            for b in dn:
                if img[b] in used or img[b] == img[a] or abs(abs(g[a]) - abs(g[b])) > ZERO_MATCH:
                    continue
                v = min(E8[a], E8[b])
                if v > bv:
                    best, bv = (a, b), v
        if best is None:
            raise SystemExit("no zero-boundary pair under the frozen rule")
        used.update({img[best[0]], img[best[1]]})
        return [(best[0], "zero_above"), (best[1], "zero_below")]

    picks = matched(*MID, "mid") + zero_pair() + matched(*HIGH, "high")
    out = []
    for n, (j, role) in enumerate(picks):
        out.append({"case": f"c{n + 1}", "role": role, "image_id": int(img[j]), "cell": [int(rec["r"][j]), int(rec["c"][j])],
                    "category": str(rec["category"][j]),
                    "native": {k: float(rec[k][j]) for k in ("g", "E72", "E8", "Erest", "B", "post", "w229", "Y")}
                    | {"gate_state": int(rec["gate_state"][j])}})
    return out


# ------------------------------------------------------------------------------------------------ pictures
def crop_png(img, cell, scale=2, fmt="JPEG"):
    """240 x 240 window around the cell centre with the centre disk, annulus core and outer edge, and the cell."""
    r, c = cell
    cy, cx = r * 16 + 8, c * 16 + 8
    arr = (img.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    pad = np.pad(arr, ((120, 120), (120, 120), (0, 0)), constant_values=40)
    win = pad[cy:cy + 240, cx:cx + 240]
    im = Image.fromarray(win).resize((240 * scale, 240 * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    o = 120 * scale
    for rad, col in ((pc.R_C, (255, 255, 0)), (pc.R_OUT, (0, 255, 255))):
        d.ellipse([o - rad * scale, o - rad * scale, o + rad * scale, o + rad * scale], outline=col, width=1)
    h = 8 * scale
    d.rectangle([o - h, o - h, o + h, o + h], outline=(255, 0, 255), width=1)
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=90)
    return buf.getvalue()


def b64(data, kind="jpeg"):
    return f"data:image/{kind};base64," + base64.b64encode(data).decode()


# ------------------------------------------------------------------------------------------------ report
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
:root{--fg:#1d1d1f;--mut:#6b6b70;--bd:#d9d9de;--bg:#fafafa;--pos:#2a6fdb;--neg:#d4553a;--fc:#8a5cf6}
body{font:14px/1.45 system-ui,sans-serif;color:var(--fg);background:var(--bg);margin:0;padding:20px 28px;max-width:1500px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:22px 0 8px}h3{font-size:14px;margin:14px 0 6px}
.mut{color:var(--mut)}.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
.card{background:#fff;border:1px solid var(--bd);border-radius:8px;padding:12px 14px}
button.case{border:1px solid var(--bd);background:#fff;border-radius:6px;padding:6px 10px;margin:0 6px 6px 0;cursor:pointer}
button.case.on{background:var(--fg);color:#fff}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:3px 8px;border-bottom:1px solid #eee;text-align:right}
th{font-weight:600;color:var(--mut)}td:first-child,th:first-child{text-align:left}
.fc{color:var(--fc);font-style:italic}.tag{display:inline-block;padding:1px 7px;border-radius:10px;font-size:12px;border:1px solid var(--bd)}
.ok{background:#e6f4ea;border-color:#b7dfc2}.no{background:#fdecea;border-color:#f3c1b9}
figure{margin:0}figcaption{font-size:12px;color:var(--mut);margin-top:3px}img.crop{width:300px;height:300px;image-rendering:pixelated;border-radius:4px}
.legend span{margin-right:12px}
</style></head><body>
<h1>__TITLE__</h1>
<div class="mut">Exploratory cases on previously exposed development images. All values below come from saved real forwards except rows marked <span class="fc">forecast</span>. Pre-ReLU6 values are exact recombinations (E72 + E8 + Erest + B = g). Yellow circle: centre disk r = 40 px (pixels unchanged). Cyan circle: annulus outer edge r = 120 px. Magenta square: the 16 px cell.</div>
<div class="card" style="margin-top:10px"><b>Decision rule (frozen).</b> A visual cue is <i>supported</i> for a case only if (1) the targeted edit changes the predicted input set more than the energy-matched control, (2) the edited pre-ReLU6 change is at least __MINDG__, and (3) restoring the predicted set into channel 229 undoes at least __REV__ of that change. Direction predictions are scored separately. The channel-229 split (input sets 72 / eight / rest) decomposes g. The 31-edge width graph (11 channels and their 20 S53/S72 input edges) decomposes the full-head width Y. They are shown separately.</div>
<h2>Cases</h2><div id="sel"></div>
<div id="view"></div>
<h2>Parity checks</h2><div class="card" id="parity"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const f=(v,d=3)=>v===null||v===undefined?'n/a':(v>=0?'+':'')+Number(v).toFixed(d);
const pct=v=>v===null||v===undefined?'n/a':(100*v).toFixed(0)+'%';
const gate=s=>s<0?'closed':(s>0?'saturated':'open');
const SN={'72':'input 72 (S_B)','eight':'eight-input set (S_A)','rest':'remaining 103 inputs'};
function bars(cols){ // grouped signed bars: rows E72,E8,Erest,B per column
  const keys=['E72','E8','Erest','B'],lab=['72','eight','rest','bias'];
  let mx=0;cols.forEach(c=>keys.forEach(k=>mx=Math.max(mx,Math.abs(c.v[k]))));mx=mx||1;
  const W=150,H=16,G=4,L=44;let s='';
  cols.forEach((c,ci)=>{const x0=ci*(W+L+18);s+=`<text x="${x0+L}" y="12" font-size="11" fill="#6b6b70">${c.name}</text>`;
    keys.forEach((k,ki)=>{const y=20+ki*(H+G),v=c.v[k],w=Math.abs(v)/mx*W/2,mid=x0+L+W/2;
      s+=`<text x="${x0}" y="${y+12}" font-size="11">${lab[ki]}</text><line x1="${mid}" y1="${y-2}" x2="${mid}" y2="${y+H+2}" stroke="#bbb"/>`+
      `<rect x="${v>=0?mid:mid-w}" y="${y}" width="${w}" height="${H}" fill="${v>=0?'var(--pos)':'var(--neg)'}"/>`+
      `<text x="${x0+L+W+2}" y="${y+12}" font-size="10" fill="#6b6b70">${f(v,2)}</text>`;});});
  return `<svg width="${cols.length*(W+L+18)}" height="${20+4*(H+G)}">${s}</svg>`;}
function traceTable(c){
  const S=c.prediction.predicted_set,R=c.result;
  const cols=[['original',R.native],['target edited',R.target],[`target, ${S} restored`,R.target_restored[S]],
    ['control edited',R.control],[`control, ${S} restored`,R.control_restored[S]],['target, graph edges restored',R.target_graph_restored]];
  const rows=[['E72 (input 72)','E72'],['E8 (eight-input set)','E8'],['Erest (other 103 inputs)','Erest'],['B (bias term)','B'],
   ['g = pre-ReLU6 (exact sum)','g'],['g, real modules','g_real'],['gate','gate_state'],['post = ReLU6(g)','post'],
   ['w229 = W_out[22,229]·post','w229'],['Y full-head width (explicit)','Y'],['Y, real modules','Y_real'],
   ['  of which 229','w229'],['  other 10 graph channels','Y_graph_other'],['  remaining 661 channels','Y_rest'],['  bias b_out','b_out']];
  let h='<table><tr><th></th>'+cols.map(x=>`<th>${x[0]}</th>`).join('')+'</tr>';
  rows.forEach(([n,k],i)=>{if(i==11)h+='<tr><td colspan=7 class="mut" style="text-align:left">Width graph view (31-edge graph channels)</td></tr>';
    if(i==0)h+='<tr><td colspan=7 class="mut" style="text-align:left">Channel-229 split view</td></tr>';
    h+=`<tr><td>${n}</td>`+cols.map(x=>`<td>${k=='gate_state'?gate(x[1][k]):f(x[1][k])}</td>`).join('')+'</tr>';});
  return h+'</table>';}
function restoreTable(c){const R=c.result,n=R.native,t=R.target;let h='<table><tr><th>restored into 229 (target edit)</th><th>g</th><th>undoes Δg</th><th>w229</th><th>Y</th><th>Y change remaining</th></tr>';
  ['72','eight','rest'].forEach(s=>{const r=R.target_restored[s],dg=t.g-n.g,dy=t.Y-n.Y;
    h+=`<tr><td>${SN[s]}${s==c.prediction.predicted_set?' (predicted)':''}</td><td>${f(r.g)}</td><td>${Math.abs(dg)<1e-2?'n/a':pct((t.g-r.g)/dg)}</td><td>${f(r.w229)}</td><td>${f(r.Y)}</td><td>${Math.abs(dy)<1e-6?'n/a':pct((r.Y-n.Y)/dy)}</td></tr>`;});
  const gr=R.target_graph_restored,dy=t.Y-n.Y;
  h+=`<tr><td>graph input edges (S53/S72 into 11 channels)</td><td>${f(gr.g)}</td><td>${Math.abs(t.g-n.g)<1e-2?'n/a':pct((t.g-gr.g)/(t.g-n.g))}</td><td>${f(gr.w229)}</td><td>${f(gr.Y)}</td><td>${Math.abs(dy)<1e-6?'n/a':pct((gr.Y-n.Y)/dy)}</td></tr>`;
  return h+'</table>';}
function doseView(c,arm,di){const r=c.result.doses[arm][di],n=c.result.native;
  return `<table><tr><th>${arm} dose ${r.dose}</th><th>real</th><th class="fc">forecast</th><th>|error|</th></tr>`+
   ['g','w229','Y'].map(k=>`<tr><td>${k}</td><td>${f(r.real[k])}</td><td class="fc">${f(r.forecast[k])}</td><td>${Math.abs(r.real[k]-r.forecast[k]).toExponential(1)}</td></tr>`).join('')+
   `<tr><td>Δg vs original</td><td>${f(r.real.g-n.g)}</td><td class="fc">${f(r.forecast.g-n.g)}</td><td></td></tr></table>`;}
function show(i){document.querySelectorAll('button.case').forEach((b,j)=>b.classList.toggle('on',i==j));
  const c=D.cases[i],R=c.result,dc=c.decision,P=c.prediction,pr=R.properties,prop=D.property[R.pair.family];
  const dirs=Object.entries(dc.direction).map(([k,v])=>`${k}: predicted ${v.predicted===null?'none':f(v.predicted,0)}, observed ${f(v.observed,0)} ${v.match===null?'':(v.match?'✓':'✗')}`).join(' · ');
  let h=`<div class="card"><h3>${c.case} · ${c.role} · image ${c.image_id} · cell (${c.cell}) · ${c.category}</h3>
  <div><b>Visual hypothesis.</b> ${P.hypothesis}</div>
  <div><b>Controlled test.</b> target <code>${R.pair.family}</code> vs energy-matched control <code>${R.pair.control}</code> (scales ${R.pair.scale.target.toFixed(3)} / ${R.pair.scale.control.toFixed(3)}; energy ${R.pair.energy_matched.target.toFixed(2)} / ${R.pair.energy_matched.control.toFixed(2)}). Tested property <code>${prop}</code>: original ${f(pr.native[prop])}, target ${f(pr.target[prop])}, control ${f(pr.control[prop])}.</div>
  <div><b>Recorded before the edited forward</b> (${D.predictions_written}): predicted set <b>${SN[P.predicted_set]}</b>, sign of its change ${f(P.sign_set,0)}, Δg ${f(P.sign_g,0)}, Δw229 ${f(P.sign_w229,0)}, ΔY ${P.sign_Y===null?'no prediction':f(P.sign_Y,0)}.</div>
  <div style="margin-top:6px"><b>Result:</b> <span class="tag ${dc.label=='supported'?'ok':'no'}">${dc.label}</span>
   ΔS target ${f(dc.dS_target)} vs control ${f(dc.dS_control)} · Δg ${f(dc.dg_target)} · restoring ${P.predicted_set} undoes ${pct(dc.reversal_pre)} of Δg (post ${pct(dc.reversal_post)}, w229 ${pct(dc.reversal_w229)}) · full width ΔY ${f(dc.dY_target)}, remaining after restore ${pct(dc.Y_remaining_after_restore)}, after graph-edge restore ${pct(dc.Y_remaining_after_graph_restore)}</div>
  <div class="mut">Directions: ${dirs}. Largest changed set under the target edit: ${SN[dc.largest_changed_set]}.</div></div>
  <h3>Pixels (dose slider moves both edits; restored forwards use the edited pixels)</h3>
  <div>dose <input type="range" min="0" max="${D.doses.length-1}" step="1" value="${D.doses.length-1}" id="dose"> <span id="dv"></span></div>
  <div class="row" style="margin-top:6px"><figure><img class="crop" src="${c.img.native}"><figcaption>original</figcaption></figure>
   <figure><img class="crop" id="imt"><figcaption>targeted edit (${R.pair.family})</figcaption></figure>
   <figure><img class="crop" id="imc"><figcaption>control edit (${R.pair.control})</figcaption></figure></div>
  <div class="row" style="margin-top:8px"><div class="card" id="dt"></div><div class="card" id="dcn"></div></div>
  <h3>Signed contributions to channel 229 (pre-ReLU6)</h3><div class="card">${bars([{name:'original',v:R.native},{name:'target edited',v:R.target},{name:'target, '+P.predicted_set+' restored',v:R.target_restored[P.predicted_set]},{name:'control edited',v:R.control}])}</div>
  <h3>Side-by-side traces (saved real forwards, dose 1)</h3><div class="card">${traceTable(c)}</div>
  <h3>Restoration</h3><div class="card">${restoreTable(c)}</div>
  <div class="mut" style="margin-top:6px">Case checks: ${Object.entries(c.checks).filter(([k])=>k!='records').map(([k,v])=>k+' '+(typeof v=='number'?v.toExponential(1):v)).join(' · ')}</div>`;
  document.getElementById('view').innerHTML=h;
  const upd=()=>{const di=+document.getElementById('dose').value;document.getElementById('dv').textContent=D.doses[di];
    document.getElementById('imt').src=c.img.target[di];document.getElementById('imc').src=c.img.control[di];
    document.getElementById('dt').innerHTML=doseView(c,'target',di);document.getElementById('dcn').innerHTML=doseView(c,'control',di);};
  document.getElementById('dose').oninput=upd;upd();}
document.getElementById('sel').innerHTML=D.cases.map((c,i)=>`<button class="case" onclick="show(${i})">${c.case} · ${c.role} · <span class="tag ${c.decision.label=='supported'?'ok':'no'}">${c.decision.label}</span></button>`).join('');
document.getElementById('parity').innerHTML='<pre style="margin:0;font-size:12px">'+JSON.stringify(D.parity,null,1)+'</pre><div class="mut">The forecast is the exact head applied to a block-12 tap linearly interpolated between the original and the dose-1 edit. It is labelled separately and checked against real forwards at every dose.</div>';
show(0);
</script></body></html>"""


def build_html(path, title, cases, parity, predictions_written):
    data = {"cases": cases, "parity": parity, "doses": list(DOSES), "property": PROPERTY,
            "predictions_written": predictions_written}
    html = (HTML_TEMPLATE.replace("__TITLE__", title).replace("__MINDG__", str(MIN_DG))
            .replace("__REV__", f"{int(REVERSAL_BAR * 100)}%")
            .replace("__DATA__", json.dumps(data, default=float).replace("</", "<\\/")))
    Path(path).write_text(html)
    return {"bytes": len(html), "cases": len(cases)}


def case_images(img, ims, cell):
    return {"native": b64(crop_png(img, cell)),
            "target": [b64(crop_png(ims["target", d], cell)) for d in DOSES],
            "control": [b64(crop_png(ims["control", d], cell)) for d in DOSES]}


# ------------------------------------------------------------------------------------------------ predictions
REQUIRED = ("case", "image_id", "cell", "hypothesis", "family", "predicted_set", "sign_set", "sign_g", "sign_w229", "sign_Y")


def load_predictions(path, sel_cases):
    P = json.loads(Path(path).read_text())
    rows = P["cases"]
    if len(rows) != len(sel_cases):
        raise SystemExit("predictions do not cover the selected cases")
    for row, sc in zip(rows, sel_cases):
        miss = [k for k in REQUIRED if k not in row]
        if miss:
            raise SystemExit(f"prediction {row.get('case')} misses {miss}")
        if row["case"] != sc["case"] or row["image_id"] != sc["image_id"] or list(row["cell"]) != sc["cell"]:
            raise SystemExit(f"prediction {row['case']} does not match the selected case")
        if row["family"] not in FAMILIES or row["predicted_set"] not in SETS:
            raise SystemExit(f"prediction {row['case']}: unknown family or set")
        for k in ("sign_set", "sign_g", "sign_w229"):
            if row[k] not in (-1, 0, 1):
                raise SystemExit(f"prediction {row['case']}: {k} must be -1, 0 or +1")
        if row["sign_Y"] not in (-1, 0, 1, None):
            raise SystemExit(f"prediction {row['case']}: sign_Y must be -1, 0, +1 or null")
    return P


# ------------------------------------------------------------------------------------------------ stages
def common():
    coco = sft.load_coco()
    cap = pc.Capture()
    return coco, cap


def run_cases(cap, coco, guard, rows, folder, log=True):
    """Shared by smoke (synthetic rows on discovery images) and cases (frozen predictions on development images)."""
    out, checks = [], []
    for row in rows:
        guard(row["image_id"])
        rec, img, x0 = pc.scan_image(cap, coco, row["image_id"], [tuple(row["cell"])], guard, keep=True)
        res, chk, ims = run_case(cap, img, x0, tuple(row["cell"]), row)
        dec = decide(res, row)
        checks.append(chk)
        out.append({"case": row["case"], "role": row.get("role", ""), "image_id": row["image_id"], "cell": row["cell"],
                    "category": str(rec["category"][0]), "prediction": {k: row[k] for k in REQUIRED if k in row},
                    "result": res, "decision": dec, "checks": {k: v for k, v in chk.items()},
                    "img": case_images(img, ims, tuple(row["cell"]))})
        if log:
            print(f"  {row['case']}: checks {'pass' if chk['pass'] else 'FAIL'}", flush=True)
    return out, checks


def parity_summary(checks):
    rec = pc.merge_checks([c["records"] for c in checks])
    keys = [k for k in checks[0] if k not in ("records", "pass", "pixel_range_ok")]
    out = {"records": rec, **{k: max(c[k] for c in checks) for k in keys},
           "pixel_range_ok": all(c["pixel_range_ok"] for c in checks)}
    out["pass"] = bool(all(c["pass"] for c in checks))
    return out


def stage_smoke(args):
    setup()
    folder = ps.fresh(OUT / f"smoke__{args.tag}")
    jpath = ps.fresh(OUT / f"smoke__{args.tag}.json")
    run_lock.lock_output_dir(OUT, tag=f"smoke__{args.tag}")
    t0 = time.time()
    coco, cap = common()
    disc = pc.cohort_ids("discovery", coco)[:2]
    dev1 = pc.cohort_ids("development", coco)[:1]
    guard = pc.Guard(disc[:1])
    try:
        guard(disc[1])
        guard_ok = False
    except SystemExit:
        guard_ok = True
    guard = pc.Guard(disc + dev1)
    # scan plumbing and split parity on one development image (native only, no edit)
    rec, sc_chk = pc.scan(cap, coco, dev1, pc.cell_list("interior"), guard, log=False)
    par = pc.split_parity(rec)
    folder.mkdir(parents=True)
    meta = pc.save_records(folder / "scan_records.npz", rec, {"images": dev1})
    z = np.load(folder / "scan_records.npz")
    fields_ok = sorted(z.files) == sorted(pc.FIELDS)
    sel_ok = True
    try:
        select_cases({k: z[k] for k in z.files})          # one image cannot satisfy the distinct-image rules
        sel_ok = False
    except SystemExit:
        pass
    # synthetic case rows: every edit family on the two discovery images (not read for any decision)
    fams = list(FAMILIES)
    rows = []
    for n, (iid, cell) in enumerate([(disc[0], SMOKE_CELLS[0]), (disc[1], SMOKE_CELLS[1]), (disc[0], SMOKE_CELLS[1])]):
        rows.append({"case": f"s{n + 1}", "role": "smoke", "image_id": iid, "cell": list(cell), "hypothesis": "smoke plumbing",
                     "family": fams[n], "predicted_set": SETS[n], "sign_set": 0, "sign_g": 0, "sign_w229": 0, "sign_Y": None})
    cases, checks = run_cases(cap, coco, guard, rows, folder, log=False)
    parity = parity_summary(checks)
    html = build_html(folder / "report.html", f"{STUDY}: smoke {args.tag} (plumbing only, not interpreted)", cases,
                      parity, "smoke")
    planted = planted_decisions()
    try:
        ps.fresh(folder / "report.html")
        overwrite_ok = False
    except SystemExit:
        overwrite_ok = True
    crit = {"scan_checks": sc_chk["pass"], "split_archive_parity": par["pass"], "scan_fields": fields_ok,
            "case_checks": parity["pass"], "planted_decisions": planted["pass"], "image_guard": guard_ok,
            "overwrite_refused": overwrite_ok, "selection_refuses_insufficient_pool": sel_ok,
            "html_built": html["cases"] == len(rows) and (folder / "report.html").stat().st_size > 10000,
            "loaded_only_smoke_images": sorted(guard.loaded) == sorted(disc + dev1),
            "all_families_exercised": sorted(r["family"] for r in rows) == sorted(FAMILIES)}
    out = {"study": STUDY, "tag": args.tag, "code": code_hashes(), "frozen": cap.fr["hashes"], "criteria": crit,
           "pass": bool(all(crit.values())), "scan_checks": sc_chk, "split_parity": par, "scan_meta": meta,
           "case_parity": parity, "planted": planted, "loaded_images": sorted(guard.loaded),
           "seconds": round(time.time() - t0, 1),
           "note": "plumbing only; discovery-image edit outcomes are not read and do not inform the case predictions"}
    ps.dump_new(jpath, out)
    print(json.dumps(crit, indent=1))
    print(f"smoke {'PASSED' if out['pass'] else 'FAILED'} -> {jpath}")
    if not out["pass"]:
        raise SystemExit(1)


def check_smoke(path):
    sm = json.loads(Path(path).read_text())
    here = code_hashes()
    if not sm.get("pass") or sm["code"]["runner"] != here["runner"] or sm["code"]["channel229_patch_capture.py"] != here["channel229_patch_capture.py"]:
        raise SystemExit("the named smoke did not pass with this exact runner and capture library; run a fresh smoke")
    return sm


def stage_select(args):
    setup()
    sm = check_smoke(args.smoke)
    folder = ps.fresh(OUT / f"select__{args.tag}")
    run_lock.lock_output_dir(OUT, tag=f"select__{args.tag}")
    t0 = time.time()
    coco, cap = common()
    if cap.fr["hashes"] != sm["frozen"]:
        raise SystemExit("frozen inputs changed since the smoke")
    ids = pc.cohort_ids("development", coco)
    guard = pc.Guard(ids)
    print(f"select: native scan of {len(ids)} development images (central cells)", flush=True)
    rec, chk = pc.scan(cap, coco, ids, pc.cell_list("central"), guard)
    par = pc.split_parity(rec)
    cases = select_cases(rec)
    folder.mkdir(parents=True)
    meta = pc.save_records(folder / "records.npz", rec, {"cohort": "development", "cells": "central", "images": ids})
    for cs in cases:
        img = pc.fb.image_tensor(cap.circ.model, coco, cs["image_id"])
        (folder / f"{cs['case']}_native.png").write_bytes(crop_png(img, tuple(cs["cell"]), fmt="PNG"))
    res = {"study": STUDY, "tag": args.tag, "smoke": str(Path(args.smoke).resolve().relative_to(REPO)),
           "rules": {"mid": MID, "high": HIGH, "dominance": DOMINANCE, "match_g": MATCH_G, "zero_band": ZERO_BAND,
                     "zero_match": ZERO_MATCH, "cells": "central rows/cols 7-12"},
           "cases": cases, "checks": chk, "split_parity": par, "records": meta, "code": code_hashes(),
           "frozen": cap.fr["hashes"], "loaded_images": len(guard.loaded), "seconds": round(time.time() - t0, 1),
           "note": "native forwards only; no edited forward was run"}
    ps.dump_new(folder / "selection.json", res)
    print(json.dumps(cases, indent=1))
    print(f"checks {'pass' if chk['pass'] and par['pass'] else 'FAIL'} -> {folder}")


def stage_cases(args):
    setup()
    sm = check_smoke(args.smoke)
    sel_dir = Path(args.select)
    sel = json.loads((sel_dir / "selection.json").read_text())
    if sel["code"]["runner"] != sm["code"]["runner"]:
        raise SystemExit("selection was written by another runner version")
    P = load_predictions(args.predictions, sel["cases"])
    folder = ps.fresh(OUT / f"cases__{args.tag}")
    run_lock.lock_output_dir(OUT, tag=f"cases__{args.tag}")
    t0 = time.time()
    folder.mkdir(parents=True)
    written = time.strftime("%Y-%m-%d %H:%M:%S")
    ps.dump_new(folder / "predictions.json", P | {"source": str(Path(args.predictions).resolve().relative_to(REPO)),
                                                   "source_sha256": sha256(args.predictions), "copied": written,
                                                   "copied_before_any_edited_forward": True})
    pred_sha = sha256(folder / "predictions.json")
    coco, cap = common()
    if cap.fr["hashes"] != sm["frozen"]:
        raise SystemExit("frozen inputs changed since the smoke")
    ids = sorted({c["image_id"] for c in sel["cases"]})
    guard = pc.Guard(ids)
    rows = [row | {"role": sc["role"]} for row, sc in zip(P["cases"], sel["cases"])]
    print(f"cases: {len(rows)} cases on {len(ids)} development images", flush=True)
    cases, checks = run_cases(cap, coco, guard, rows, folder)
    for cs, sc in zip(cases, sel["cases"]):
        drift = max(abs(cs["result"]["native"][k] - sc["native"][k]) for k in ("g", "E72", "E8", "Y"))
        cs["checks"]["native_vs_selection_max_abs"] = float(drift)
        if drift > TOL["decomp"]:
            raise SystemExit(f"{cs['case']}: native forward differs from the selection record")
    if sha256(folder / "predictions.json") != pred_sha:
        raise SystemExit("predictions.json changed during the run")
    parity = parity_summary(checks)
    summary = [{"case": c["case"], "role": c["role"], "label": c["decision"]["label"], **c["decision"]["criteria"],
                "dS_target": c["decision"]["dS_target"], "dS_control": c["decision"]["dS_control"],
                "dg": c["decision"]["dg_target"], "reversal_pre": c["decision"]["reversal_pre"],
                "dY": c["decision"]["dY_target"], "Y_remaining": c["decision"]["Y_remaining_after_restore"],
                "direction": {k: v["match"] for k, v in c["decision"]["direction"].items()}} for c in cases]
    slim = [{k: v for k, v in c.items() if k != "img"} for c in cases]
    ps.dump_new(folder / "cases.json", {"study": STUDY, "tag": args.tag, "label": "exploratory (selected cases)",
                                        "predictions_sha256": pred_sha, "summary": summary, "cases": slim,
                                        "parity": parity, "code": code_hashes(), "frozen": cap.fr["hashes"],
                                        "selection": str(sel_dir.resolve().relative_to(REPO)),
                                        "loaded_images": sorted(guard.loaded), "seconds": round(time.time() - t0, 1)})
    build_html(folder / "report.html", f"{STUDY}: cases {args.tag}", cases, parity, written)
    print(json.dumps(summary, indent=1, default=float))
    print(f"parity {'pass' if parity['pass'] else 'FAIL'} -> {folder / 'report.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--tag", required=True)
    s = sub.add_parser("select")
    s.add_argument("--smoke", required=True)
    s.add_argument("--tag", required=True)
    s = sub.add_parser("cases")
    s.add_argument("--smoke", required=True)
    s.add_argument("--select", required=True)
    s.add_argument("--predictions", required=True)
    s.add_argument("--tag", required=True)
    args = ap.parse_args()
    {"smoke": stage_smoke, "select": stage_select, "cases": stage_cases}[args.stage](args)


if __name__ == "__main__":
    main()
