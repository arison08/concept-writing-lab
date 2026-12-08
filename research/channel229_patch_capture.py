"""Reusable per-patch capture for SSDLite channel 229 and the fixed type-5 width output (level-0 head row 22).

Library first, CLI second. The case simulator (research/phase_229_case_simulator.py) imports this module unchanged.
The `scan` CLI writes the same per-cell records for a whole previously exposed cohort, so later matched galleries can
be selected from saved fields without rerunning the detector.

What one cell record holds (all float64 unless noted; the field names are the npz keys written by `scan`):
  image_id, r, c                 int; cell on the 20 x 20 level-0 grid
  g, g_real                      channel 229 pre-ReLU6 gate (explicit float64 / real torchvision modules)
  g_head                         the same gate from the explicit full-head path (agreement check with g)
  C (112), B                     frozen-gate signed input contributions and gate-factor-dependent bias term
                                 (phase_229_polysemantic_split.Head229.decompose; sum(C) + B = g exactly)
  E72, E8, Erest                 C summed over the frozen split sets: input 72 (S_B), the eight-input set (S_A),
                                 and the remaining 103 inputs; g = E72 + E8 + Erest + B
  z_win (9)                      229's expansion preactivation at the 3 x 3 head window (Hardswish input)
  post, gate_state               ReLU6(g); gate_state int8: -1 closed (g <= 0), 0 open, +1 saturated (g >= 6)
  w229                           W_out[22, 229] * post, channel 229's encoded type-5 width contribution
  Y, Y_real                      full-head encoded type-5 width output (row 22) at the cell, explicit / real
  graph_terms (11)               W_out[22, c] * post_c for the 11 channels of the frozen 31-edge width graph
                                 (phase_width_edge_circuit frozen__v1, order GRAPH_CHANNELS; 229 is one of them)
  Y_rest                         the other 661 channels' summed width terms; Y = sum(graph_terms) + Y_rest + b_out
  px_* (descriptive pixels)      centre (r <= 40 px) luminance mean / RMS, annulus (48..112 px) luminance mean / RMS,
                                 annulus vertical-edge dominance (structure tensor), annulus fine-scale (Gaussian
                                 sigma 4 px residual) energy share and RMS
  category (str)                 dominant COCO category covering > 0.5 of the 16 px cell, else 'background'

The channel-229 split (input sets) and the 31-edge width graph (channel set and its 20 S53/S72 input edges) are kept
as separate fields: the split decomposes g, the graph decomposes Y.

Hybrid ("restored") forwards. `hybrid(x_edit, x_orig, spec)` recomputes the head on the edited block-12 tap x_edit
with, for each channel c in spec, the inputs spec[c] taken from x_orig in that channel's 1 x 1 projection only. All
other channels and inputs stay edited. `hybrid_real` does the same with real modules by splicing channels from
projections of hybrid taps. Restoring the split set S into 229 is spec = {229: S}; restoring the graph's input edges is
graph_spec().

CLI (writes only under research/audit/phase_runs/channel229_patch_capture/):
  .venv/bin/python research/run_lock.py --out research/audit/phase_runs/channel229_patch_capture \
      --log research/audit/phase_runs/channel229_patch_capture/scan__<cohort>__<tag>.log -- \
      .venv/bin/python research/channel229_patch_capture.py scan --cohort <cohort> --tag <tag> [--cells interior|central]
Cohorts: development (75 edge-circuit evaluation images), discovery (46), far_bg_validation (46). All previously
exposed; the sealed reserves [500:1500], [1500:2500], [4000:5000] are refused.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402
import phase_229_cue_gratings as cg  # noqa: E402
import phase_229_polysemantic_split as ps  # noqa: E402
import run_lock  # noqa: E402
import shortlist_fresh_test as sft  # noqa: E402

REPO = ps.REPO
OUT = REPO / "research" / "audit" / "phase_runs" / "channel229_patch_capture"
EDGE_FROZEN = REPO / "research" / "audit" / "phase_runs" / "phase_width_edge_circuit" / "frozen__v1.json"
EDGE_FROZEN_SHA = None                                   # recorded at load; checked against the edge runner prefix
CH, ROW, NIN, NCH, GRID = ps.CH, ps.ROW, ps.NIN, 672, ps.GRID
R_C, R_IN, R_OUT, RAMP = 40, 48, 120, 8                  # centre disk, annulus core start, annulus outer edge, ramps
CENTRAL = range(7, 13)                                   # cells whose 120 px disk lies inside the 320 px image
BLUR_SIGMA = 4.0                                         # fine-scale split used by the descriptors and edits
FIELDS = ("image_id", "r", "c", "g", "g_real", "g_head", "B", "C", "E72", "E8", "Erest", "z_win", "post", "gate_state", "w229",
          "Y", "Y_real", "graph_terms", "Y_rest", "px_centre_mean", "px_centre_rms", "px_annulus_mean",
          "px_annulus_rms", "px_annulus_vertical_dominance", "px_annulus_fine_share", "px_annulus_fine_rms", "category")
TOL = {"real": 1e-4, "decomp": 1e-9, "width_sum": 1e-9, "parity_split": 1e-9}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ frozen inputs
def load_frozen():
    """Split sets (hash-checked by the cue runner's loader) and the 31-edge graph channel set."""
    fz, _, split_hashes = cg.load_split()
    S8, S72 = list(fz["sets"][0]), list(fz["sets"][1])
    if S72 != [72] or len(S8) != 8:
        raise SystemExit("unexpected frozen split sets")
    rest = sorted(set(range(NIN)) - set(S8) - set(S72))
    eg = json.loads(EDGE_FROZEN.read_text())
    if not eg["env"]["runner_sha256"].startswith(ps.EDGE_RUNNER_SHA):
        raise SystemExit("edge-circuit frozen__v1 was written by another runner version")
    graph = {int(c): t for c, t in eg["graph"]["channels"].items()}
    if len(graph) != 11 or eg["graph"]["size"]["edges"] != 31 or CH not in graph:
        raise SystemExit("unexpected 31-edge graph")
    hashes = split_hashes | {"edge_frozen_sha256": sha256(EDGE_FROZEN)}
    return {"S8": S8, "S72": S72, "rest": rest, "graph": graph, "graph_channels": sorted(graph), "hashes": hashes}


def graph_spec(graph):
    """Restore the graph's input edges: S53 and/or S72 into each graph channel (frozen edge types)."""
    m = {"both": [53, 72], "S53": [53], "S72": [72]}
    return {c: m[t] for c, t in graph.items()}


# ------------------------------------------------------------------------------------------------ engines
class Capture:
    """Explicit float64 head plus real-module forwards, for channel 229 and full-head row 22."""

    def __init__(self, circ=None, frozen=None):
        self.circ = circ or sft.Circuit()
        self.head = ps.Head229(self.circ)
        self.fr = frozen or load_frozen()
        d = lambda t: t.detach().to(torch.float64)
        c = self.circ
        self.Wf, self.bf = d(c.Wf), d(c.bf)
        self.k = d(c.dw_w) * d(c.s_h)[:, None, None]          # (672, 3, 3) folded depthwise kernel
        self.bh = d(c.dw_b)
        self.wout = d(c.W_out[ROW])                            # (672,)
        self.bout = float(c.b_out[ROW])
        self.gch = self.fr["graph_channels"]
        self.rest_mask = torch.ones(NCH, dtype=torch.bool)
        self.rest_mask[self.gch] = False

    # ---- block-12 tap
    def tap(self, images):
        """images: list/tensor of (3, 320, 320) in [0, 1] -> x (n, 112, 20, 20) float32 (real modules)."""
        return cg.extract_batch(self.circ, list(images))

    # ---- explicit head
    def head_from_z(self, z):
        """z (672, 20, 20) float64 -> h (pre-ReLU6) and per-channel width terms (672, 20, 20)."""
        f = z * (z + 3).clamp(0, 6) / 6                          # Hardswish, same formula as ps.hswish
        h = F.conv2d(f[None], self.k[:, None], padding=1, groups=NCH)[0] + self.bh[:, None, None]
        terms = self.wout[:, None, None] * h.clamp(0, 6)
        return h, terms

    def z_of(self, x):
        return torch.einsum("oi,ihw->ohw", self.Wf, x.double()) + self.bf[:, None, None]

    def hybrid(self, x_edit, x_orig, spec=None):
        """Explicit head on x_edit with spec {channel: inputs} restored from x_orig in that channel's projection."""
        z = self.z_of(x_edit)
        for c, S in (spec or {}).items():
            S = list(S)
            z[c] += torch.einsum("i,ihw->hw", self.Wf[c, S], x_orig[S].double() - x_edit[S].double())
        return self.head_from_z(z)

    def x229(self, x_edit, x_orig, S):
        """The block-12 tap channel 229 sees under spec {229: S} (for the exact split decomposition)."""
        xh = x_edit.clone()
        if S:
            xh[list(S)] = x_orig[list(S)]
        return xh

    # ---- real modules
    def real(self, x):
        feat = self.circ.block[-1](x[None])
        return self._real_head(feat)

    def _real_head(self, feat):
        g = self.circ.gate_bn(self.circ.gate_dw(feat))[0, CH].double()
        Y = self.circ.head_seq(feat.clone())[0, ROW].double()
        return g, Y

    def hybrid_real(self, x_edit, x_orig, spec=None):
        """Real modules: channels in spec take their projection from a hybrid tap; one projection per distinct set."""
        feat = self.circ.block[-1](x_edit[None]).clone()
        groups = {}
        for c, S in (spec or {}).items():
            groups.setdefault(tuple(sorted(S)), []).append(c)
        for S, chans in groups.items():
            xh = x_edit.clone()
            xh[list(S)] = x_orig[list(S)]
            fh = self.circ.block[-1](xh[None])
            feat[:, chans] = fh[:, chans]
        return self._real_head(feat)

    # ---- one forward, all requested cells
    def records(self, x_edit, cells, x_orig=None, spec=None, real=True, image_id=-1):
        """Per-cell records (dict of arrays) for one (possibly hybrid) forward. x_orig/spec None = plain forward."""
        x_orig = x_edit if x_orig is None else x_orig
        h, terms = self.hybrid(x_edit, x_orig, spec)
        S229 = list((spec or {}).get(CH, []))
        zc, inside = self.head.windows(self.x229(x_edit, x_orig, S229))
        if real:
            g_real, Y_real = (self.hybrid_real(x_edit, x_orig, spec) if spec else self.real(x_edit))
        out = {k: [] for k in ("image_id", "r", "c", "g", "g_real", "g_head", "B", "C", "z_win", "post", "gate_state",
                               "w229", "Y", "Y_real", "graph_terms", "Y_rest")}
        for r, c in cells:
            C, B, g, z = self.head.decompose(zc[r, c], inside[r, c])
            Y = float(terms[:, r, c].sum()) + self.bout
            post = float(ps.relu6(g))
            out["image_id"].append(image_id)
            out["r"].append(r)
            out["c"].append(c)
            out["g"].append(float(g))
            out["g_head"].append(float(h[CH, r, c]))
            out["g_real"].append(float(g_real[r, c]) if real else np.nan)
            out["B"].append(float(B))
            out["C"].append(C)
            out["z_win"].append(z)
            out["post"].append(post)
            out["gate_state"].append(-1 if g <= 0 else (1 if g >= 6 else 0))
            out["w229"].append(float(self.wout[CH]) * post)
            out["Y"].append(Y)
            out["Y_real"].append(float(Y_real[r, c]) if real else np.nan)
            out["graph_terms"].append(terms[self.gch, r, c].numpy())
            out["Y_rest"].append(float(terms[self.rest_mask, r, c].sum()))
        out = {k: np.array(v) for k, v in out.items()}
        out["gate_state"] = out["gate_state"].astype(np.int8)
        out["E72"] = out["C"][:, self.fr["S72"]].sum(-1)
        out["E8"] = out["C"][:, self.fr["S8"]].sum(-1)
        out["Erest"] = out["C"][:, self.fr["rest"]].sum(-1)
        return out

    def checks(self, rec):
        """Exactness of one record set: explicit vs real, decomposition, set recombination, width partition."""
        return {"explicit_vs_real_g": float(np.nanmax(np.abs(rec["g"] - rec["g_real"]))),
                "explicit_vs_real_Y": float(np.nanmax(np.abs(rec["Y"] - rec["Y_real"]))),
                "head229_vs_full_head_g": float(np.abs(rec["g"] - rec["g_head"]).max()),
                "decomposition": float(np.abs(rec["C"].sum(-1) + rec["B"] - rec["g"]).max()),
                "set_recombination": float(np.abs(rec["E72"] + rec["E8"] + rec["Erest"] + rec["B"] - rec["g"]).max()),
                "width_partition": float(np.abs(rec["graph_terms"].sum(-1) + rec["Y_rest"] + self.bout - rec["Y"]).max()),
                "w229_in_graph_terms": float(np.abs(rec["graph_terms"][:, self.gch.index(CH)] - rec["w229"]).max())}


def checks_pass(ch):
    return bool(ch["explicit_vs_real_g"] <= TOL["real"] and ch["explicit_vs_real_Y"] <= TOL["real"]
                and ch["head229_vs_full_head_g"] <= TOL["decomp"] and ch["decomposition"] <= TOL["decomp"]
                and ch["set_recombination"] <= TOL["decomp"] and ch["width_partition"] <= TOL["width_sum"]
                and ch["w229_in_graph_terms"] <= TOL["width_sum"])


def merge_checks(rows):
    out = {k: max(r[k] for r in rows) for k in rows[0]}
    out["pass"] = checks_pass(out)
    return out


# ------------------------------------------------------------------------------------------------ pixels
def geometry(cell):
    """Radius map from the cell centre (r * 16 + 7.5, c * 16 + 7.5) and the annulus weight m (exactly 0 for r <= 40)."""
    r, c = cell
    cy, cx = r * 16 + 7.5, c * 16 + 7.5
    p = torch.arange(320, dtype=torch.float64)
    yy, xx = torch.meshgrid(p - cy, p - cx, indexing="ij")
    rho = torch.hypot(yy, xx)
    up = ((1 - torch.cos(math.pi * ((rho - R_C) / RAMP).clamp(0, 1))) / 2)
    down = ((1 + torch.cos(math.pi * ((rho - (R_OUT - RAMP)) / RAMP).clamp(0, 1))) / 2)
    m = torch.where(rho <= R_C, torch.zeros_like(rho), up * down)
    return rho, m, (cy, cx)


def lum(img):
    return (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]).double()


def gauss_blur(img, sigma=BLUR_SIGMA):
    """Separable Gaussian with reflect padding; img (C, H, W)."""
    rad = int(math.ceil(3 * sigma))
    t = torch.arange(-rad, rad + 1, dtype=img.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k = k / k.sum()
    x = F.pad(img[None], (rad, rad, rad, rad), mode="reflect")
    C = img.shape[0]
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x[0]


def pixel_descriptors(img, cell):
    """Descriptive pixel statistics of the centre disk and the annulus core (m == 1)."""
    rho, m, _ = geometry(cell)
    L = lum(img)
    core = rho <= R_C
    ann = m >= 1.0
    gy, gx = torch.gradient(L)
    jxx, jyy = float((gx[ann] ** 2).sum()), float((gy[ann] ** 2).sum())
    fine = L - gauss_blur(L[None])[0]
    dev = L[ann] - L[ann].mean()
    return {"px_centre_mean": float(L[core].mean()), "px_centre_rms": float(L[core].std(unbiased=False)),
            "px_annulus_mean": float(L[ann].mean()), "px_annulus_rms": float(L[ann].std(unbiased=False)),
            "px_annulus_vertical_dominance": (jxx - jyy) / max(jxx + jyy, 1e-300),
            "px_annulus_fine_share": float((fine[ann] ** 2).sum()) / max(float((dev ** 2).sum()), 1e-300),
            "px_annulus_fine_rms": float((fine[ann] ** 2).mean().sqrt())}


def cell_categories(coco, iid):
    """Dominant COCO category covering > 0.5 of each 16 px cell, else background (descriptive)."""
    cov = {}
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
        mk = coco.annToMask(ann)
        if not mk.any():
            continue
        mt = F.interpolate(torch.from_numpy(mk).float()[None, None], size=(320, 320), mode="nearest")[0, 0]
        cv = F.avg_pool2d(mt[None, None], 16)[0, 0].numpy()
        cat = coco.loadCats(ann["category_id"])[0]["name"]
        cov[cat] = np.maximum(cov.get(cat, np.zeros((GRID, GRID))), cv)
    lab = np.full((GRID, GRID), "background", dtype=object)
    if cov:
        cats = sorted(cov)
        st = np.stack([cov[c] for c in cats])
        best = st.argmax(0)
        for r in range(GRID):
            for c in range(GRID):
                if st[best[r, c], r, c] > 0.5:
                    lab[r, c] = cats[best[r, c]]
    return lab


# ------------------------------------------------------------------------------------------------ cohorts and scan
class Guard:
    def __init__(self, allowed):
        self.allowed, self.loaded = set(allowed), set()

    def __call__(self, iid):
        if iid not in self.allowed:
            raise SystemExit(f"image {iid} is outside the cohort allowed for this stage; stopping")
        self.loaded.add(iid)


def cohort_ids(name, coco):
    if name in ("development", "discovery"):
        ids = ps.cohorts()[name]
    elif name == "far_bg_validation":
        ids = cg.background_ids()
    else:
        raise SystemExit(f"unknown cohort {name}")
    ps.sealed_check(coco, ids)
    return ids


def cell_list(which):
    rng = CENTRAL if which == "central" else ps.INTERIOR
    return [(r, c) for r in rng for c in rng]


def scan_image(cap, coco, iid, cells, guard, keep=False):
    """All records for one natural image (the per-patch capture entry point). keep=True also returns image and tap."""
    guard(iid)
    img = fb.image_tensor(cap.circ.model, coco, iid)
    x = cap.tap([img])[0]
    rec = cap.records(x, cells, image_id=iid)
    lab = cell_categories(coco, iid)
    px = [pixel_descriptors(img, cell) for cell in cells]
    for k in px[0]:
        rec[k] = np.array([p[k] for p in px])
    rec["category"] = np.array([lab[r, c] for r, c in cells]).astype("U24")
    return (rec, img, x) if keep else rec


def concat(recs):
    return {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}


def scan(cap, coco, ids, cells, guard, log=True):
    recs, chk = [], []
    t0 = time.time()
    for n, iid in enumerate(ids):
        rec = scan_image(cap, coco, iid, cells, guard)
        chk.append(cap.checks(rec))
        recs.append(rec)
        if log and (n + 1) % 10 == 0:
            print(f"  {n + 1}/{len(ids)} images, {time.time() - t0:.0f}s", flush=True)
    return concat(recs), merge_checks(chk)


def split_parity(rec):
    """Reproduce the split run__v1 development archive (patches.npz) at every shared active cell."""
    z = np.load(ps.REPO / "research" / "audit" / "phase_runs" / "phase_229_polysemantic_split" / "run__v1" / "patches.npz")
    key = {(int(i), int(r), int(c)): j for j, (i, r, c) in enumerate(zip(z["image_id"], z["r"], z["c"]))}
    err, n = 0.0, 0
    for j, (i, r, c) in enumerate(zip(rec["image_id"], rec["r"], rec["c"])):
        k = key.get((int(i), int(r), int(c)))
        if k is None:
            continue
        err = max(err, abs(rec["g"][j] - z["g"][k]), float(np.abs(rec["C"][j] - z["C"][k]).max()), abs(rec["B"][j] - z["B"][k]))
        n += 1
    return {"cells_compared": n, "max_abs": float(err), "pass": bool(n > 0 and err <= TOL["parity_split"])}


def save_records(path, rec, meta):
    np.savez_compressed(path, **rec)
    return meta | {"records_sha256": sha256(path), "fields": list(rec.keys()), "n_cells": int(len(rec["g"]))}


def code_hashes():
    here = Path(__file__).parent
    return {"capture": sha256(__file__), **{n: sha256(here / n) for n in
            ("phase_229_polysemantic_split.py", "phase_229_cue_gratings.py", "far_background_cues.py",
             "shortlist_fresh_test.py", "run_lock.py")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--cohort", required=True, choices=["development", "discovery", "far_bg_validation"])
    s.add_argument("--tag", required=True)
    s.add_argument("--cells", default="interior", choices=["interior", "central"])
    s.add_argument("--limit", type=int, default=0, help="first N images only (plumbing)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    name = f"scan__{args.cohort}__{args.tag}"
    folder = ps.fresh(OUT / name)
    run_lock.lock_output_dir(OUT, tag=name)
    coco = sft.load_coco()
    cap = Capture()
    ids = cohort_ids(args.cohort, coco)
    if args.limit:
        ids = ids[:args.limit]
    guard = Guard(ids)
    t0 = time.time()
    rec, chk = scan(cap, coco, ids, cell_list(args.cells), guard)
    par = split_parity(rec) if args.cohort == "development" else None
    folder.mkdir(parents=True)
    meta = save_records(folder / "records.npz", rec, {
        "cohort": args.cohort, "cells": args.cells, "images": ids, "frozen": cap.fr["hashes"],
        "split_sets": {"S72": cap.fr["S72"], "S8": cap.fr["S8"]}, "graph_channels": cap.gch, "checks": chk,
        "split_parity": par, "code": code_hashes(), "loaded_images": sorted(guard.loaded),
        "seconds": round(time.time() - t0, 1), "b_out_row22": cap.bout})
    meta["pass"] = bool(chk["pass"] and (par is None or par["pass"]))
    ps.dump_new(folder / "manifest.json", meta)
    print(json.dumps({"checks": chk, "split_parity": par}, indent=1))
    print(f"{'PASSED' if meta['pass'] else 'FAILED'} -> {folder}")


if __name__ == "__main__":
    main()
