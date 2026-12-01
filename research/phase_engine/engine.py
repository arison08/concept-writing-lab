"""Per-image measurement with predictions sealed before the joint arms are forwarded.

For each cell:
  1. Render the control, every distinct isolated component, and every joint arm (pixels only), with accounting.
  2. Forward the control and isolated arms once, capturing full maps at every tap (hooks removed afterwards).
  3. Checks on those forwards: no hook left, hooked = unhooked, identity propagation from every tap, the explicit
     saved-weight gate formula, and Detector.from_x = taps.finish.
  4. Predict every joint arm without forwarding it:
       tap:<t>   superpose A_t + B_t - C_t at tap t and run the saved detector from there (primary: protocol's tap)
       additive  A + B - C at each readout (phase-specific, no nonlinearity)
       power     phase-blind energy summation: C + s * (mean_phase dA + mean_phase dB), with s the joint arm's
                 final pixel power over the mean isolated powers of its two component specs (pixel-only)
     Seal the cell's predictions to disk and read them back.
  5. Forward the joint arms with the same taps. Record readouts, per-tap superposition residuals, pixel-affine
     additivity, input-tap propagation versus the real joint forward, and b12-versus-proj_bn agreement.
"""
import time

import numpy as np

import torch

from phase_engine import store
from phase_engine.stimuli import TwoGrating, any_clipped, arm_pixels, band, joint_mismatch
from phase_engine.taps import AFFINE_IN_PIXELS, Capture, downstream, finish, hooks_left, max_abs
from visual_runner import store as vstore

REQUIRED_TAPS = ("input", "stem_bn", "b12", "proj_bn")


def readout_keys(proto):
    m = proto["measure"]
    ch = m["filter_channel"]
    return (vstore.readout_keys(vstore.anchors(proto), m["upstream_channels"])
            + [f"z{ch}_center", f"f{ch}_center", f"f{ch}_mean3"])


def readouts(det, out, b, cell, anchors, classes, upstream, ch):
    v = det.readouts(out, b, cell, anchors, classes, upstream)
    r, c = cell
    ys, xs = det.window(cell)
    f = out["feat0"][b, ch]
    v[f"z{ch}_center"] = float(out["z"][b, ch, r, c])
    v[f"f{ch}_center"] = float(f[r, c])
    v[f"f{ch}_mean3"] = float(f[ys, xs].mean())
    return v


def spec_key(comp):
    return (comp["angle"], comp["period"], comp["contrast"])


def measure_image(det, proto, image_id, cells, conds, run):
    m, eng = proto["measure"], proto["engine"]
    stim = proto["stimulus"]
    anchors, upstream, ch = vstore.anchors(proto), m["upstream_channels"], m["filter_channel"]
    taps, batch, R = eng["taps"], m["batch"], stim["radius"]
    keys = readout_keys(proto)
    gi = keys.index("g229_pre")
    block = det.circ.block
    fam = TwoGrating(stim)
    raw = det.hinge.fb.image_tensor(det.model, det.coco, image_id)
    ctx = {"image_id": image_id, "raw": raw, "cache": {}}
    def values(out, n):
        if hasattr(det, "phase_readouts"):
            return det.phase_readouts(out, cell, anchors, classes, upstream, ch).astype(np.float64)
        return np.array([[readouts(det, out, j, cell, anchors, classes, upstream, ch)[k] for k in keys]
                         for j in range(n)])

    sentinel_img = fam.control_image(ctx, tuple(cells[0]), None)
    sentinel0 = det.forward([sentinel_img], 1)
    cell_records = []

    for cell in [tuple(c) for c in cells]:
        t0 = time.monotonic()
        control = fam.control_image(ctx, cell, None)
        comps = {}
        for c in conds:
            comps[c["a_key"]], comps[c["b_key"]] = c["a"], c["b"]
        ckeys = sorted(comps)
        fields = {k: fam.field(comps[k]) for k in ckeys}
        iso_imgs = [fam.compose(control, cell, [fields[k]]) for k in ckeys]
        iso_pix = {k: arm_pixels(im, control, cell, R, {"own": band(comps[k]["period"])})
                   for k, im in zip(ckeys, iso_imgs)}
        joint_imgs = [fam.compose(control, cell, [fields[c["a_key"]], fields[c["b_key"]]]) for c in conds]
        joint_pix = []
        for c, im in zip(conds, joint_imgs):
            st = arm_pixels(im, control, cell, R, {"a": band(c["a"]["period"]), "b": band(c["b"]["period"])})
            st["mismatch"] = joint_mismatch(st, iso_pix[c["a_key"]], iso_pix[c["b_key"]],
                                            fields[c["a_key"]], fields[c["b_key"]])
            joint_pix.append(st)

        # ---- control + isolated arms, with full-map capture
        fed_iso = [control] + [im.clamp(0, 1) for im in iso_imgs]
        with Capture(block, taps) as cap:
            out_iso = det.forward(fed_iso, batch)
        left_iso = hooks_left(det.model)
        maps = cap.stacked()
        del cap
        out_iso["z"] = maps["proj_bn"]
        n0 = min(batch, len(fed_iso))
        plain = det.forward(fed_iso[:n0], batch)
        hooked_vs_plain = max_abs({k: v[:n0] for k, v in out_iso.items()}, plain)
        classes = det.fixed_classes(out_iso, 0, cell, anchors)
        iso_vals = values(out_iso, len(fed_iso))
        zc = maps["proj_bn"][:1]
        fin = finish(det, out_iso["x"][:1], zc, block[-1][2](zc.clone()))
        finish_vs_from_x = max_abs(fin, {k: v[:1] for k, v in out_iso.items()}, ("cls", "reg", "gate", "feat0"))
        _, h_exp, _, _ = det.circ.explicit(out_iso["x"][0])
        explicit_gate = float((h_exp[det.trace] - out_iso["gate"][0]).abs().max())
        identity = {}
        for t in taps:
            o = downstream(det, t, maps[t][:1], x_for_proj=maps["b12"][:1], batch=batch)
            identity[t] = max_abs(o, {k: v[:1] for k, v in out_iso.items()})
        left_after_identity = hooks_left(det.model)

        # ---- predictions (no joint forward yet)
        idx = {k: i + 1 for i, k in enumerate(ckeys)}
        ia = [idx[c["a_key"]] for c in conds]
        ib = [idx[c["b_key"]] for c in conds]
        S = {t: maps[t][ia] + maps[t][ib] - maps[t][:1] for t in taps}
        tap_vals = {}
        for t in taps:
            o = downstream(det, t, S[t], x_for_proj=S["b12"], batch=batch)
            tap_vals[t] = values(o, len(conds))
        additive = iso_vals[ia] + iso_vals[ib] - iso_vals[0]
        by_spec = {}
        for k in ckeys:
            by_spec.setdefault(spec_key(comps[k]), []).append(k)
        mean_delta = {s: np.mean([iso_vals[idx[k]] - iso_vals[0] for k in ks], 0) for s, ks in by_spec.items()}
        mean_power = {s: float(np.mean([iso_pix[k]["power"] for k in ks])) for s, ks in by_spec.items()}
        power, scales = [], []
        for c, st in zip(conds, joint_pix):
            sa, sb = spec_key(c["a"]), spec_key(c["b"])
            denom = mean_power[sa] + mean_power[sb]
            s = st["power"] / denom if denom > 0 else 1.0
            scales.append(s)
            power.append(iso_vals[0] + s * (mean_delta[sa] + mean_delta[sb]))
        power = np.array(power)
        primary = tap_vals[eng["primary_tap"]]
        joints_pred = []
        for j, c in enumerate(conds):
            informative = max(iso_vals[0, gi], iso_vals[ia[j], gi], iso_vals[ib[j], gi], primary[j, gi]) > 0
            pred = {f"tap:{t}": [store.f32(v) for v in tap_vals[t][j]] for t in taps}
            pred["additive"] = [store.f32(v) for v in additive[j]]
            pred["power"] = [store.f32(v) for v in power[j]]
            joints_pred.append({"id": c["id"], "params": c["params"], "a_key": c["a_key"], "b_key": c["b_key"],
                                "power_scale": scales[j], "gate_informative": bool(informative), "pred": pred})
        payload = {"image_id": image_id, "cell": list(cell), "readout_keys": keys, "classes": classes,
                   "primary_tap": eng["primary_tap"], "joints": joints_pred,
                   "inputs": "control, isolated arms, saved weights, joint pixels only; no joint forward"}
        pfile, psha = run.seal_predictions(image_id, cell, payload)
        t_sealed = time.monotonic()

        # ---- joint arms
        t_joint = time.monotonic()
        fed_joint = [im.clamp(0, 1) for im in joint_imgs]
        with Capture(block, taps) as capj:
            out_j = det.forward(fed_joint, batch)
        left_joint = hooks_left(det.model)
        mj = capj.stacked()
        del capj
        out_j["z"] = mj["proj_bn"]
        joint_vals = values(out_j, len(conds))
        residuals = {}
        for t in taps:
            residuals[t] = []
            for start in range(0, len(conds), batch):
                sl = slice(start, start + batch)
                d = (mj[t][sl] - S[t][sl]).flatten(1).double()
                change = (mj[t][sl] - maps[t][:1]).flatten(1).double()
                residuals[t].extend(torch.stack((d.abs().amax(1), d.norm(dim=1), change.norm(dim=1)), 1).tolist())
        rows_joint = []
        for j, c in enumerate(conds):
            resid = {}
            for t in taps:
                peak, diff_norm, change_norm = residuals[t][j]
                resid[t] = [peak, diff_norm / change_norm if change_norm > 0 else None]
            clipped = any_clipped(iso_pix[c["a_key"]], iso_pix[c["b_key"]], joint_pix[j])
            rows_joint.append({
                "id": c["id"], "params": c["params"], "a_key": c["a_key"], "b_key": c["b_key"], "clipped": clipped,
                "pixel": joint_pix[j], "r": [store.f32(v) for v in joint_vals[j]], "tap_residual": resid,
                "input_tap_vs_joint_max_abs": float(np.abs(tap_vals["input"][j] - joint_vals[j]).max()),
                "b12_vs_proj_bn_max_abs": float(np.abs(tap_vals["b12"][j] - tap_vals["proj_bn"][j]).max()),
            })
        rows_iso = [{"arm": "control", "key": "control", "r": [store.f32(v) for v in iso_vals[0]]}]
        rows_iso += [{"arm": "component", "key": k, "comp": comps[k], "pixel": iso_pix[k],
                      "r": [store.f32(v) for v in iso_vals[idx[k]]]} for k in ckeys]
        unclipped = [r for r in rows_joint if not r["clipped"]]
        checks = {
            "hooks_left_after_isolated": left_iso, "hooks_left_after_identity": left_after_identity,
            "hooks_left_after_joint": left_joint,
            "hooked_vs_unhooked_max_abs": hooked_vs_plain, "finish_vs_from_x_max_abs": finish_vs_from_x,
            "explicit_gate_max_abs": explicit_gate, "identity_max_abs": identity,
            "affine_additivity_max_abs": {t: max([r["tap_residual"][t][0] for r in unclipped], default=None)
                                          for t in AFFINE_IN_PIXELS},
            "affine_additivity_clipped_max_abs": {     # descriptive: clamping breaks pixel additivity
                t: max([r["tap_residual"][t][0] for r in rows_joint if r["clipped"]], default=None)
                for t in AFFINE_IN_PIXELS},
            "input_tap_vs_joint_max_abs": max([r["input_tap_vs_joint_max_abs"] for r in unclipped], default=None),
            "b12_vs_proj_bn_max_abs": max(r["b12_vs_proj_bn_max_abs"] for r in rows_joint),
            "joints": len(rows_joint), "unclipped_joints": len(unclipped),
            "sealed_before_joint_forward": t_sealed <= t_joint,
        }
        cell_records.append({"cell": list(cell), "classes": classes, "isolated": rows_iso, "joint": rows_joint,
                             "checks": checks, "predictions_file": pfile, "predictions_sha256": psha,
                             "seconds": time.monotonic() - t0})
        del maps, S, mj

    sentinel1 = det.forward([sentinel_img], 1)
    return {"image_id": image_id, "readout_keys": keys, "cells": cell_records,
            "image_checks": {"sentinel_max_abs": max_abs(sentinel0, sentinel1),
                             "hooks_left_at_end": hooks_left(det.model)}}


def check_failures(shard, tol):
    """Return a list of failed checks for one image shard (empty when all pass)."""
    bad = []
    ic = shard["image_checks"]
    if ic["sentinel_max_abs"] != 0.0:
        bad.append(f"sentinel {ic['sentinel_max_abs']:.3g}")
    if ic["hooks_left_at_end"]:
        bad.append("hooks left at end")
    for c in shard["cells"]:
        k, tag = c["checks"], f"cell {c['cell']}"
        for h in ("hooks_left_after_isolated", "hooks_left_after_identity", "hooks_left_after_joint"):
            if k[h]:
                bad.append(f"{tag}: {h}={k[h]}")
        for name in ("hooked_vs_unhooked_max_abs", "finish_vs_from_x_max_abs", "explicit_gate_max_abs",
                     "b12_vs_proj_bn_max_abs"):
            if k[name] > tol:
                bad.append(f"{tag}: {name} {k[name]:.3g}")
        for t, v in k["identity_max_abs"].items():
            if v > tol:
                bad.append(f"{tag}: identity at {t} {v:.3g}")
        for t, v in k["affine_additivity_max_abs"].items():
            if v is not None and v > tol:
                bad.append(f"{tag}: additivity at {t} {v:.3g}")
        if k["input_tap_vs_joint_max_abs"] is not None and k["input_tap_vs_joint_max_abs"] > tol:
            bad.append(f"{tag}: input-tap propagation {k['input_tap_vs_joint_max_abs']:.3g}")
        if not k["sealed_before_joint_forward"]:
            bad.append(f"{tag}: predictions not sealed before the joint forward")
    return bad

