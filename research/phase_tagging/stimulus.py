"""Stimulus-domain checks: the spatial FFT of rendered inputs, clipping, additivity after preprocessing, stride lattice.

The spatial transform here is over pixels of a single rendered image. It verifies the stimulus: each carrier's
rendered phase and amplitude, that the joint image's carrier magnitudes and power do not depend on the phase setting
(the phase information lives in the spatial FFT's phase, not its magnitude), and that the pixel four-arm residual
J - A - B + C is zero, so the stimulus itself contains no intermodulation. When an arm clips, the residual is
nonzero and its spectrum shows power at f_A +/- f_B. For the f + 2f pair the difference frequency equals f_A, so
intermodulation cannot be read from the joint image's spectrum. The four-arm residual is the right stimulus check.

Preprocessing: the four fed arms go through the detector's own model.transform. The tensor identity
T(J) - T(A) - T(B) + T(C) must sit at the float floor for unclipped arms, and T must equal (x - 0.5) / 0.5 exactly
(no resampling shift).

Stride lattice: receptive-field centres of every tap follow from the convolutions' kernel, stride and padding. The
aperture centre's offset from each lattice is reported and must be the same for every cell and arm, so a phase change
moves only the carrier inside a fixed window, never the window across the lattice. Each carrier, and the spatial
intermodulation frequencies, are folded at each tap's stride.
"""
import math

import numpy as np
import torch

from phase_engine.stimuli import TwoGrating, conditions
from visual_runner.families import lum

TWO_PI = 2 * math.pi


def freq_vector(spec):
    """Spatial frequency (fy, fx) in cycles/px of an ApertureGrating component (arg = x cos(a) + y sin(a))."""
    th = math.radians(spec["angle"])
    if spec["angle"] == 90:
        return (1.0 / spec["period"], 0.0)
    if spec["angle"] == 0:
        return (0.0, 1.0 / spec["period"])
    return (math.sin(th) / spec["period"], math.cos(th) / spec["period"])


def dtft(field, f, R):
    """Coefficient at spatial frequency f on the aperture square, in centred coordinates (pixel j at j - R + 0.5),
    so a component cos(2 pi f.r + phi) returns a value whose angle is phi (plus small leakage)."""
    c = np.arange(2 * R) - R + 0.5
    y, x = np.meshgrid(c, c, indexing="ij")
    return complex((np.asarray(field, np.float64) * np.exp(-2j * math.pi * (f[0] * y + f[1] * x))).sum())


def angdiff(a, b):
    return abs((a - b + math.pi) % TWO_PI - math.pi)


# ------------------------------------------------------------------------------------------------ pixel-only
def field_checks(stim, phases):
    """No photo: fields on a uniform 0.5 base. Rendered phase accuracy, magnitude/power invariance, four-arm
    residual of the unclamped arms."""
    fam = TwoGrating(stim)
    R = stim["radius"]
    base = torch.full((3, 320, 320), 0.5)
    out = {}
    for c in conditions(stim, phases):
        key = f"{c['params']['pair']}, {c['params']['contrast']}"
        fa, fb = fam.field(c["a"]), fam.field(c["b"])
        cell = (10, 10)
        C = base
        A, B, J = (fam.compose(C, cell, [fa]), fam.compose(C, cell, [fb]), fam.compose(C, cell, [fa, fb]))
        _, ys, xs = fam._geom(cell)
        resid = float(lum(J - A - B + C)[ys, xs].abs().max())
        vA, vB = freq_vector(c["a"]), freq_vector(c["b"])
        jf = (fa + fb).numpy()
        e = out.setdefault(key, {"points": 0, "phase_err_A_alone": 0.0, "phase_err_B_alone": 0.0,
                                 "phase_err_A_in_joint": 0.0, "phase_err_B_in_joint": 0.0, "pixel_four_arm_max": 0.0,
                                 "carrier_A_joint_abs": [], "carrier_B_joint_abs": [], "joint_power": [],
                                 "isolated_power_sum": [], "fA": list(vA), "fB": list(vB)})
        pa, pb = TWO_PI * c["a"]["phase8"] / 8, TWO_PI * c["b"]["phase8"] / 8
        e["points"] += 1
        e["phase_err_A_alone"] = max(e["phase_err_A_alone"], angdiff(math.atan2(*_im_re(dtft(fa, vA, R))), pa))
        e["phase_err_B_alone"] = max(e["phase_err_B_alone"], angdiff(math.atan2(*_im_re(dtft(fb, vB, R))), pb))
        cja, cjb = dtft(jf, vA, R), dtft(jf, vB, R)
        e["phase_err_A_in_joint"] = max(e["phase_err_A_in_joint"], angdiff(math.atan2(*_im_re(cja)), pa))
        e["phase_err_B_in_joint"] = max(e["phase_err_B_in_joint"], angdiff(math.atan2(*_im_re(cjb)), pb))
        e["carrier_A_joint_abs"].append(abs(cja))
        e["carrier_B_joint_abs"].append(abs(cjb))
        e["joint_power"].append(float((jf.astype(np.float64) ** 2).mean()))
        e["isolated_power_sum"].append(float((fa.double() ** 2).mean() + (fb.double() ** 2).mean()))
        e["pixel_four_arm_max"] = max(e["pixel_four_arm_max"], resid)
    for e in out.values():
        for k in ("carrier_A_joint_abs", "carrier_B_joint_abs"):
            v = np.array(e.pop(k))
            e[k + "_relative_range"] = float((v.max() - v.min()) / v.mean())
        jp, ip = np.array(e.pop("joint_power")), np.array(e.pop("isolated_power_sum"))
        e["joint_power_relative_range"] = float((jp.max() - jp.min()) / jp.mean())
        e["taper_cross_fraction_max_abs"] = float(np.abs(jp / ip - 1).max())
    return out


def _im_re(z):
    return (z.imag, z.real)


# ------------------------------------------------------------------------------------------------ with photos
def photo_checks(det, stim, phases, image_ids, cells):
    """Fed (clamped) arms on real controls: clipping, pixel four-arm residual and its spectrum at the spatial
    intermodulation frequencies, and the tensor identity after the detector's own preprocessing."""
    fam = TwoGrating(stim)
    R = stim["radius"]
    conds = conditions(stim, phases)
    rows = []
    for iid in image_ids:
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        ctx = {"image_id": iid, "raw": raw, "cache": {}}
        for cell in [tuple(c) for c in cells]:
            C = fam.control_image(ctx, cell, None)
            _, ys, xs = fam._geom(cell)
            il, _ = det.model.transform([C])
            affine_err = float((il.tensors[0] - (C - 0.5) / 0.5).abs().max())
            for c in conds:
                fa, fb = fam.field(c["a"]), fam.field(c["b"])
                arms = [fam.compose(C, cell, f) for f in ([fa], [fb], [fa, fb])]
                fed = [C] + [a.clamp(0, 1) for a in arms]
                clipped = [float(((a < 0) | (a > 1)).float().mean()) for a in arms]
                t, _ = det.model.transform(fed)
                T = t.tensors
                pix = fed[3] - fed[1] - fed[2] + fed[0]
                pre = T[3] - T[1] - T[2] + T[0]
                vA, vB = np.array(freq_vector(c["a"])), np.array(freq_vector(c["b"]))
                r = lum(pix)[ys, xs].numpy()
                carrier = abs(dtft(lum(fed[3] - C)[ys, xs].numpy(), tuple(vA), R))
                im = {k: abs(dtft(r, tuple(v), R)) / carrier for k, v in (("fA+fB", vA + vB), ("fA-fB", vA - vB))}
                rows.append({"image_id": iid, "cell": list(cell), "condition": c["id"], "clipped_fraction": clipped,
                             "any_clipped": any(x > 0 for x in clipped),
                             "pixel_four_arm_max": float(pix.abs().max()),
                             "preprocessed_four_arm_max": float(pre.abs().max()),
                             "transform_affine_max": affine_err,
                             "residual_intermod_relative_to_carrier_A": im, "carrier_A_joint_abs": carrier})
    return rows


# ------------------------------------------------------------------------------------------------ stride lattice
def lattice(block):
    """Receptive-field centre arithmetic through backbone.features[0]: centre(i) = start + jump * i in input pixel
    coordinates (pixel n centred at n). Returns {tap: (jump, start)} for the engine's tap names."""
    jump, start = 1.0, 0.0
    out = {"input": (1.0, 0.0)}

    def step(conv):
        nonlocal jump, start
        k, s, p = conv.kernel_size[0], conv.stride[0], conv.padding[0]
        start = start + ((k - 1) / 2 - p) * jump
        jump = jump * s

    for i, blk in enumerate(block):
        convs = [m for n, m in blk.named_modules() if isinstance(m, torch.nn.Conv2d) and "fc" not in n]
        for j, conv in enumerate(convs):
            step(conv)
            if i == 0 and j == 0:
                out["stem_bn"] = (jump, start)
        if i < 13:
            out[f"b{i}"] = (jump, start)
        else:
            out["proj_bn"] = (jump, start)
    return out


def fold(f, s):
    """Fold a frequency (cycles/px) sampled every s px into [-1/(2s), 1/(2s)]."""
    return f - round(f * s) / s


def stride_table(block, stim, grids_by_pair, cells):
    """grids_by_pair: {pair: [(phi_A, phi_B), ...]} (any one contrast; phases do not depend on contrast)."""
    from phase_tagging import grid as G
    lat = lattice(block)
    pairs = {p["name"]: p for p in stim["pairs"]}
    centres = sorted({(16 * r + 8 - 0.5, 16 * c + 8 - 0.5) for r, c in cells})
    taps = {}
    for t, (jump, start) in lat.items():
        offs = sorted({((y - start) % jump, (x - start) % jump) for y, x in centres})
        taps[t] = {"stride_px": jump, "lattice_start_px": start, "aperture_centre_offset_px": [list(o) for o in offs],
                   "offset_same_for_all_cells": len(offs) == 1, "nyquist_cycles_per_px": 1 / (2 * jump)}
    out = {}
    for name, p in pairs.items():
        vA, vB = np.array(freq_vector(p["a"])), np.array(freq_vector(p["b"]))
        freqs = {"A": vA, "B": vB, "A+B": vA + vB, "A-B": vA - vB}
        by_tap = {}
        for t, (jump, _) in lat.items():
            by_tap[t] = {}
            for k, v in freqs.items():
                folded = [fold(float(x), jump) for x in v]
                rel = max(abs(x) for x in v) * 2 * jump
                state = ("below Nyquist" if rel < 1 - 1e-12 else "at Nyquist" if abs(rel - 1) < 1e-12 else
                         "folds to DC" if max(abs(x) for x in folded) < 1e-12 else "aliased")
                by_tap[t][k] = {"folded_cycles_per_px": folded, "state": state}
        g = G.grid_of(grids_by_pair[name])
        trans = {}
        for lbl, spec in (("A", p["a"]), ("B", p["b"])):
            ax = g[lbl]
            px = ax["step"] / (2 * math.pi) * spec["period"] if ax["step"] else None
            trans[lbl] = {"settings": ax["n"], "carrier_shift_px_per_step": px,
                          "shift_in_strides": {t: px / j for t, (j, _) in lat.items()} if px else None}
        out[name] = {"frequencies": {k: [float(x) for x in v] for k, v in freqs.items()}, "by_tap": by_tap,
                     "phase_step_translation": trans}
    return {"taps": taps, "pairs": out,
            "note": "Aperture centre at pixel coordinate 16r + 7.5 (between pixels). The engine never translates the "
                    "aperture, so a phase setting shifts only the carrier inside a fixed window. A linear stage can "
                    "move energy by aliasing without producing any four-arm interaction."}
