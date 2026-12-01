"""Per-image measurement: four matched arms, the all-five SE clamp, block-boundary traces, and reciprocal window patches.

Per cell (unit), at the protocol's primary surround setting only:
  N  natural batch [ctrl, C, S, CS] with gain capture hooks: the matched control's natural SE gains are the clamp
     source (gain provenance "ctrl natural forward, this run, same batch"). Also checked against the unhooked forward.
  T  clamped batch [ctrl, C, S, CS]: every arm (ctrl included) gets ctrl's gains at all five SE blocks; every tap is
     captured in this one forward, and the fixed-anchor readouts come from it.
  patch batches (when a candidate is given), all under the same clamp and with the same batch layout as T:
     identity      each arm patched with its own window                          (must equal T exactly)
     removal       CS <- C window,  S <- ctrl window;  ctrl, C unpatched
     recreation    C  <- CS window, ctrl <- S window;  S, CS unpatched
     off_removal / off_recreation   the same at an equal-size adjacent off-centre window, if the geometry allows
     Donor windows come from T. Unpatched elements of a patch batch must equal T exactly.
  sentinel  the natural batch again after all hooked forwards (must equal N exactly; no hooks left).
"""
import hashlib
import math

import numpy as np
import torch

from se_gain_runner.detector import CONTROL, condition_ids
from se_gain_runner.gains import GainHooks, fingerprint, hooks_left
from spatial_trace_runner import geometry as G
from spatial_trace_runner.hooks import Taps

ANCHORS = [(0, 5)]
UPSTREAM = (53, 72)
ARMS = ("ctrl", "C", "S", "CS")
FULL = ("x", "feat0", "gate", "cls", "reg")
PATCH_LAYOUT = {
    "identity": {"ctrl": "ctrl", "C": "C", "S": "S", "CS": "CS"},
    "removal": {"S": "ctrl", "CS": "C"},
    "recreation": {"C": "CS", "ctrl": "S"},
}


def tensor_sha(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


class Ctx:
    """Everything a measurement needs that is fixed for a run."""

    def __init__(self, det, mods, fam, setting, taps, tol):
        self.det, self.mods, self.fam, self.tol = det, mods, fam, tol
        self.names = [n for n, _ in mods]
        self.f0 = det.model.backbone.features[0]
        self.geom = G.Geometry(self.f0)
        self.taps = list(taps)
        center, settings = condition_ids(fam)
        s = [x for x in settings if x["surround_angle"] == setting["surround_angle"]
             and x["surround_contrast"] == setting["surround_contrast"]]
        if len(s) != 1:
            raise SystemExit(f"primary setting {setting} not among the surround family's settings")
        self.cond = {"ctrl": {"id": CONTROL}, "C": center, "S": s[0]["S"], "CS": s[0]["CS"]}
        self.cond_ids = {a: c["id"] for a, c in self.cond.items()}


def render(ctx, image_ctx, cell):
    images, pixel = {}, {}
    images["ctrl"] = ctx.fam.control_image(image_ctx, cell, CONTROL)
    for a in ("C", "S", "CS"):
        im, st = ctx.fam.render(image_ctx, cell, ctx.cond[a])
        images[a], pixel[a] = im.clamp(0, 1), st
    return images, pixel


def forward(ctx, imgs, gain_specs, capture=(), patches=None):
    """One hooked forward of a batch. Returns outputs, GainHooks, Taps; raises if any hook survives."""
    det = ctx.det
    with GainHooks(ctx.mods, gain_specs) as gh, Taps(ctx.f0, capture, patches) as th:
        out = det.forward(list(imgs), batch=len(imgs))
    left = hooks_left(det.model)
    if left:
        raise RuntimeError(f"{left} hooks remain after a hooked forward")
    return out, gh, th


def readouts(ctx, out, cell, classes):
    return [ctx.det.readouts(out, b, cell, ANCHORS, classes, UPSTREAM) for b in range(out["x"].shape[0])]


def full_diff(a, b, idx_a=None, idx_b=None):
    worst = 0.0
    for k in FULL:
        x = a[k] if idx_a is None else a[k][idx_a]
        y = b[k] if idx_b is None else b[k][idx_b]
        worst = max(worst, float((x - y).abs().max()))
    return worst


# ------------------------------------------------------------------------------------------------ trace statistics
def trace_stats(maps, g):
    """maps: (4, C, H, W) for ctrl, C, S, CS at one tap. Interaction and main effects in float64."""
    A = maps.double()
    I = A[3] - A[2] - A[1] + A[0]
    dC, dS = A[1] - A[0], A[2] - A[0]
    C, H, W = I.shape
    y0, y1, x0, x1 = g["core"]
    ry0, ry1, rx0, rx1 = g["rf"]
    core = (slice(None), slice(y0, y1 + 1), slice(x0, x1 + 1))
    rf = (slice(None), slice(ry0, ry1 + 1), slice(rx0, rx1 + 1))
    rms = lambda t: float(t.square().mean().sqrt())
    rms_I, rms_dC, rms_dS = rms(I[core]), rms(dC[core]), rms(dS[core])
    # Chebyshev rings around the core, restricted to rf
    e2 = I.square().sum(0)
    rfmask = torch.zeros(H, W, dtype=torch.bool)
    rfmask[ry0:ry1 + 1, rx0:rx1 + 1] = True
    rings, prev, k = [], torch.zeros(H, W, dtype=torch.bool), 0
    while True:
        w = G.expand(g["core"], k, H, W)
        cur = torch.zeros(H, W, dtype=torch.bool)
        cur[w[0]:w[1] + 1, w[2]:w[3] + 1] = True
        cur &= rfmask
        rings.append(float(e2[cur & ~prev].sum()))
        prev = cur
        if bool((prev == rfmask).all()):
            break
        k += 1
    total = sum(rings)
    out = {"rms_I_core": rms_I, "rms_dC_core": rms_dC, "rms_dS_core": rms_dS, "rms_I_rf": rms(I[rf]),
           "rms_I_map": rms(I), "rho_core": rms_I / (rms_dC + rms_dS) if rms_dC + rms_dS > 0 else None,
           "core_energy_fraction": rings[0] / total if total > 0 else None, "ring_energy": rings,
           "outside_rf_energy": float(e2[~rfmask].sum())}
    per_channel = {"I_core_mean": I[core].mean((1, 2)).float().numpy(),
                   "I_core_absmean": I[core].abs().mean((1, 2)).float().numpy(),
                   "I_rf_absmean": I[rf].abs().mean((1, 2)).float().numpy(),
                   "arms_core_mean": A[(slice(None),) + core].mean((2, 3)).float().numpy()}
    return out, per_channel, I[core].half().numpy()


# ------------------------------------------------------------------------------------------------ patches
def window_values(maps, arm, channels, win):
    y0, y1, x0, x1 = win
    src = maps[ARMS.index(arm)]
    src = src if channels is None else src[torch.as_tensor(channels)]
    return src[:, y0:y1 + 1, x0:x1 + 1].clone()


def patch_specs(maps, layout, channels, win):
    """layout: recipient arm -> donor arm. Returns per-batch-element specs in ARMS order."""
    return [None if a not in layout else
            {"channels": channels, "win": list(win), "values": window_values(maps, layout[a], channels, win),
             "recipient": a, "donor": layout[a]} for a in ARMS]


def candidate_channels(spec, C):
    ch = spec["channels"]
    if ch == "all":
        return None
    ch = [int(c) for c in ch]
    if not ch or min(ch) < 0 or max(ch) >= C or len(set(ch)) != len(ch):
        raise SystemExit(f"candidate channels {ch} invalid for a {C}-channel tap")
    return ch


# ------------------------------------------------------------------------------------------------ one image
@torch.no_grad()
def measure_image(ctx, image_id, cells, candidate=None, smoke_checks=False, seed=0):
    det = ctx.det
    raw = det.hinge.fb.image_tensor(det.model, det.coco, image_id)
    image_ctx = {"image_id": image_id, "raw": raw, "cache": {}}
    units, arrays = [], {}
    for cell in cells:
        cell = tuple(cell)
        key = f"r{cell[0]}c{cell[1]}"
        images, pixel = render(ctx, image_ctx, cell)
        imgs = [images[a] for a in ARMS]
        chk = {"cell": list(cell)}

        # N: natural batch with gain capture
        N, gN, _ = forward(ctx, imgs, [{} for _ in ARMS])
        plain = det.forward(imgs, batch=len(imgs))
        chk["capture_vs_unhooked_full_max_abs"] = full_diff(N, plain)
        nat_gain = {a: {n: gN.computed[n][b].clone() for n in ctx.names} for b, a in enumerate(ARMS)}
        classes = det.fixed_classes(N, 0, cell, ANCHORS)
        nat_r = readouts(ctx, N, cell, classes)

        # T: clamped batch, all taps captured in this one forward
        clamp = [{n: nat_gain["ctrl"][n] for n in ctx.names} for _ in ARMS]
        capture = list(ctx.taps)
        if candidate is not None and candidate["tap"] not in capture:
            capture.append(candidate["tap"])
        T, gT, tT = forward(ctx, imgs, clamp, capture=capture)
        cl_r = readouts(ctx, T, cell, classes)
        prov, dev_src = {}, 0.0
        for b, a in enumerate(ARMS):
            prov[a] = {}
            for n in ctx.names:
                applied, src, own = gT.applied[n][b], nat_gain["ctrl"][n], nat_gain[a][n]
                d = float((applied - src).abs().max())
                dev_src = max(dev_src, d)
                prov[a][n] = {"src": "ctrl", "src_forward": "N (natural batch, this run)", "fp": fingerprint(applied),
                              "src_fp": fingerprint(src), "dev_src": d, "dev_own": float((applied - own).abs().max())}
        chk["applied_vs_ctrl_gain_max_abs"] = dev_src
        for n in ctx.names:
            arrays[f"{key}|gain|ctrl|{n}"] = nat_gain["ctrl"][n].numpy().astype(np.float32)
        chk["clamped_ctrl_vs_natural_ctrl_full_max_abs"] = full_diff(T, N, 0, 0)
        chk["image_sha256"] = {a: tensor_sha(images[a]) for a in ARMS}

        # trace statistics at every tap from T
        trace, geo = {}, {}
        for t in ctx.taps:
            g = ctx.geom.window(t, cell)
            geo[t] = g
            maps = tT.maps[t]
            if list(maps.shape[1:]) != g["shape"]:
                raise RuntimeError(f"{t}: captured {tuple(maps.shape)} vs geometry {g['shape']}")
            st, pc, win = trace_stats(maps, g)
            trace[t] = st
            for k, v in pc.items():
                arrays[f"{key}|{t}|{k}"] = v
            arrays[f"{key}|{t}|I_core_window"] = win
        if "b12" in trace:
            i53 = float(arrays[f"{key}|b12|I_core_mean"][53])
            I_read = cl_r[3]["x53"] - cl_r[2]["x53"] - cl_r[1]["x53"] + cl_r[0]["x53"]
            chk["tap_b12_ch53_vs_readout_I_abs"] = abs(i53 - I_read)

        unit = {"image_id": image_id, "cell": list(cell), "conditions": ctx.cond_ids,
                "pixel": pixel, "natural": dict(zip(ARMS, nat_r)), "clamped": dict(zip(ARMS, cl_r)),
                "classes": classes, "gain_provenance": prov, "geometry": geo, "trace": trace}

        # patches
        if candidate is not None:
            unit["patch"], unit["candidate"] = run_patches(ctx, imgs, clamp, T, tT.maps[candidate["tap"]], cell,
                                                           candidate, classes, chk)
        if smoke_checks:
            unit["smoke_checks"] = run_smoke_checks(ctx, imgs, clamp, T, tT, cell, classes, seed, chk)

        # sentinel: the natural batch again, after every hooked forward of this cell
        N2, _, _ = forward(ctx, imgs, [{} for _ in ARMS])
        chk["sentinel_natural_full_max_abs"] = full_diff(N2, N)
        chk["hooks_left_after_cell"] = hooks_left(det.model)
        chk["pass"] = check_pass(chk, ctx.tol)
        unit["checks"] = chk
        units.append(unit)
    return units, arrays


def run_patches(ctx, imgs, clamp, T, maps, cell, candidate, classes, chk):
    g, win = G.realize(ctx.geom, candidate, cell)
    C = g["shape"][0]
    ch = candidate_channels(candidate, C)
    off = G.off_centre(g, win)
    cand = {"tap": candidate["tap"], "channels": "all" if ch is None else ch, "window": win,
            "window_rule": candidate["window"], "geometry": g, "off_centre": off,
            "off_centre_window": off.get("window") if off["available"] else None}
    batches = {name: (layout, win) for name, layout in PATCH_LAYOUT.items()}
    if off["available"]:
        batches["off_removal"] = (PATCH_LAYOUT["removal"], off["window"])
        batches["off_recreation"] = (PATCH_LAYOUT["recreation"], off["window"])
    out, audits = {}, []
    worst_unpatched, worst_identity, worst_inside, worst_outside = 0.0, 0.0, 0.0, 0.0
    for name, (layout, w) in batches.items():
        specs = patch_specs(maps, layout, ch, w)
        P, _, tP = forward(ctx, imgs, clamp, patches={candidate["tap"]: specs})
        r = readouts(ctx, P, cell, classes)
        out[name] = {a: r[b] for b, a in enumerate(ARMS)}
        for b, a in enumerate(ARMS):
            if a not in layout:
                worst_unpatched = max(worst_unpatched, full_diff(P, T, b, b))
        if name == "identity":
            worst_identity = full_diff(P, T)
        if len(tP.audit) != sum(s is not None for s in specs):
            raise RuntimeError(f"{name}: {len(tP.audit)} patches applied, expected {sum(s is not None for s in specs)}")
        for au in tP.audit:
            au["batch"], au["recipient"], au["donor"] = name, ARMS[au["b"]], layout[ARMS[au["b"]]]
            if au["win"] != list(w):
                raise RuntimeError(f"{name}: realized window {au['win']} differs from requested {w}")
            worst_inside = max(worst_inside, au["inside_vs_donor_max_abs"])
            worst_outside = max(worst_outside, au["outside_vs_original_max_abs"])
            audits.append(au)
    chk["identity_patch_full_max_abs"] = worst_identity
    chk["unpatched_vs_clamped_full_max_abs"] = worst_unpatched
    chk["patch_inside_vs_donor_max_abs"] = worst_inside
    chk["patch_outside_vs_original_max_abs"] = worst_outside
    chk["patch_window_inside_map"] = G.contains([0, g["shape"][1] - 1, 0, g["shape"][2] - 1], win)
    chk["off_centre_available"] = off["available"]
    chk["off_centre_overlaps_candidate"] = off.get("overlaps_candidate")
    cand["audit"] = audits
    return out, cand


def run_smoke_checks(ctx, imgs, clamp, T, tT, cell, classes, seed, chk):
    """Geometry (outside-rf and outer-ring perturbations) and identity-patch parity at every tap."""
    res = {}
    gen = torch.Generator().manual_seed(seed + 1000 * cell[0] + cell[1])
    base = readouts(ctx, T, cell, classes)
    worst_id, worst_out, min_ring = 0.0, 0.0, math.inf
    for t in ctx.taps:
        g = ctx.geom.window(t, cell)
        maps = tT.maps[t]
        C, H, W = g["shape"]
        # identity patch over the core, all channels, every arm: must equal T exactly
        specs = patch_specs(maps, PATCH_LAYOUT["identity"], None, g["core"])
        P, _, _ = forward(ctx, imgs, clamp, patches={t: specs})
        d_id = full_diff(P, T)
        # perturb everything outside rf, and only the outer ring of rf, on all four arms
        rf = torch.zeros(H, W, dtype=torch.bool)
        ry0, ry1, rx0, rx1 = g["rf"]
        rf[ry0:ry1 + 1, rx0:rx1 + 1] = True
        inner = torch.zeros(H, W, dtype=torch.bool)
        inner[ry0 + 1:ry1, rx0 + 1:rx1] = True
        ring = rf & ~inner
        noise = maps.std() * torch.randn(maps.shape, generator=gen)
        pert = maps + noise
        d_out = d_ring = None
        if (~rf).any():
            P, _, _ = forward(ctx, imgs, clamp, patches={t: [{"mask": ~rf, "values": pert[b]} for b in range(4)]})
            r = readouts(ctx, P, cell, classes)
            d_out = max(abs(r[b]["x53"] - base[b]["x53"]) for b in range(4))
            worst_out = max(worst_out, d_out)
        P, _, _ = forward(ctx, imgs, clamp, patches={t: [{"mask": ring, "values": pert[b]} for b in range(4)]})
        r = readouts(ctx, P, cell, classes)
        d_ring = max(abs(r[b]["x53"] - base[b]["x53"]) for b in range(4))
        min_ring = min(min_ring, d_ring)
        worst_id = max(worst_id, d_id)
        res[t] = {"identity_core_patch_full_max_abs": d_id, "outside_rf_x53_max_abs": d_out,
                  "outer_ring_x53_max_abs": d_ring, "rf": g["rf"], "core": g["core"], "map": [H, W]}
    chk["identity_patch_all_taps_full_max_abs"] = worst_id
    chk["outside_rf_perturbation_x53_max_abs"] = worst_out
    chk["outer_ring_perturbation_x53_min_abs"] = min_ring
    return res


def check_pass(chk, tol):
    ok = (chk["capture_vs_unhooked_full_max_abs"] == 0.0 and chk["applied_vs_ctrl_gain_max_abs"] == 0.0
          and chk["clamped_ctrl_vs_natural_ctrl_full_max_abs"] <= tol
          and chk["sentinel_natural_full_max_abs"] == 0.0 and chk["hooks_left_after_cell"] == 0)
    if "tap_b12_ch53_vs_readout_I_abs" in chk:
        ok &= chk["tap_b12_ch53_vs_readout_I_abs"] <= tol
    if "identity_patch_full_max_abs" in chk:
        ok &= (chk["identity_patch_full_max_abs"] == 0.0 and chk["unpatched_vs_clamped_full_max_abs"] == 0.0
               and chk["patch_inside_vs_donor_max_abs"] == 0.0 and chk["patch_outside_vs_original_max_abs"] == 0.0
               and chk["patch_window_inside_map"])
    if "identity_patch_all_taps_full_max_abs" in chk:
        ok &= (chk["identity_patch_all_taps_full_max_abs"] == 0.0
               and chk["outside_rf_perturbation_x53_max_abs"] <= 1e-6
               and chk["outer_ring_perturbation_x53_min_abs"] > 1e-6)
    return bool(ok)
