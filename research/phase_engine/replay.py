"""Replay on already-used discovery inputs: the engine's single-component arms must reproduce the visual pilot.

For each listed discovery image and cell, the saved `aperture_grating` control and edit rows of
research/audit/visual_runs/input53_pixel_hypotheses__discovery__pilot_v1 are re-rendered through TwoGrating and
re-measured through the engine's readout path. Checked:
  - pixels: TwoGrating single component == ApertureGrating.render, and adding an all-zero second grating changes nothing
  - fixed classes of the control equal the saved ones
  - every saved readout (inputs 53/72, channel 229 gate and route, all saved anchors) within tolerance
  - saved pixel accounting (RMS, band power, clipping) within tolerance
"""
import json

import torch

from phase_engine import store
from phase_engine.engine import readouts
from phase_engine.stimuli import TwoGrating, arm_pixels, band, component
from phase_engine.taps import TAPS, Capture, hooks_left
from visual_runner import store as vstore
from visual_runner.families import ApertureGrating
from visual_runner.measure import Detector

PIXEL_FIELDS = ("rms_aperture", "rms_square", "band_power_per_pixel", "band_power_fraction", "clipped_fraction",
                "clip_excursion")


def replay(proto):
    cfg, stim, m = proto["replay"], proto["stimulus"], proto["measure"]
    pilot = store.AUDIT / cfg["pilot_run"]
    pman = json.loads((pilot / "manifest.json").read_text())
    pproto = vstore.load_protocol(store.REPO / pman["protocol_path"])
    pag = next(f for f in pproto["family"] if f["name"] == "aperture_grating")
    if (pag["radius"], pag["fill"]) != (stim["radius"], stim["fill"]):
        raise SystemExit("stimulus radius/fill differ from the pilot's aperture_grating; replay is not applicable")
    anchors = [tuple(a) for a in pman["anchors"]]
    keys = pman["readout_keys"]
    upstream = [int(k[1:]) for k in keys if k.startswith("x") and not k.endswith("_center")]
    rows = [r for r in vstore.read_rows(pilot) if r["family"] == "aperture_grating" and r["image_id"] in cfg["images"]]
    det = Detector(m["threads"])
    fam = TwoGrating(stim)
    ag = ApertureGrating({"radius": stim["radius"], "fill": stim["fill"]}, 0)
    wanted = [(c["angle"], c["period"], c["contrast"]) for c in cfg["conditions"]]
    res = {"pilot_run": store.rel(pilot), "pilot_manifest_sha256": store.sha256(pilot / "manifest.json"),
           "images": cfg["images"], "cells": cfg["cells"], "conditions": cfg["conditions"]}
    worst = {"pixels_vs_aperture_grating": 0.0, "zero_second_grating": 0.0, "readouts": 0.0, "pixel_stats": 0.0}
    n_rows, class_mismatch = 0, 0
    for iid in cfg["images"]:
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        ctx = {"image_id": iid, "raw": raw, "cache": {}}
        for cell in [tuple(c) for c in cfg["cells"]]:
            unit = f"{iid}:r{cell[0]}c{cell[1]}"
            ctrl_row = next(r for r in rows if r["unit"] == unit and r["role"] == "control")
            edits = [r for r in rows if r["unit"] == unit and r["role"] == "edit"
                     and (r["params"]["angle"], r["params"]["period"], r["params"]["contrast"]) in wanted]
            if len(edits) != len(wanted) * 4:
                raise SystemExit(f"{unit}: expected {len(wanted) * 4} saved edit rows, found {len(edits)}")
            control = fam.control_image(ctx, cell, None)
            imgs = [control]
            for r in edits:
                p = r["params"]
                f = fam.field(component(p, p["contrast"], 2 * p["phase4"]))
                img = fam.compose(control, cell, [f])
                ref, _ = ag.render(ctx, cell, {"params": p})
                worst["pixels_vs_aperture_grating"] = max(worst["pixels_vs_aperture_grating"],
                                                          float((img - ref).abs().max()))
                z = fam.compose(control, cell, [f, torch.zeros_like(f)])
                worst["zero_second_grating"] = max(worst["zero_second_grating"], float((z - img).abs().max()))
                st = arm_pixels(img, control, cell, stim["radius"], {"own": band(p["period"])})
                for k in PIXEL_FIELDS:
                    worst["pixel_stats"] = max(worst["pixel_stats"], abs(st[k] - r["pixel"][k]))
                imgs.append(img.clamp(0, 1))
            out = det.forward(imgs, m["batch"])
            out["z"] = torch.zeros(len(imgs), 672, 20, 20)        # z is not a pilot readout
            classes = det.fixed_classes(out, 0, cell, anchors)
            class_mismatch += int(classes != ctrl_row["classes"])
            for b, r in enumerate([ctrl_row] + edits):
                v = readouts(det, out, b, cell, anchors, classes, upstream, m["filter_channel"])
                worst["readouts"] = max(worst["readouts"], max(abs(v[k] - r["readouts"][k]) for k in keys))
                n_rows += 1
    # hook cleanup on the exception path: every tap hooked, an error raised inside the context
    before = hooks_left(det.model)
    try:
        with Capture(det.circ.block, TAPS):
            det.forward([imgs[0]], 1)
            raise RuntimeError("deliberate")
    except RuntimeError:
        pass
    res["hooks_before_exception_test"], res["hooks_after_exception_test"] = before, hooks_left(det.model)
    tol = cfg["tolerance"]
    res.update({"max_abs": worst, "rows_compared": n_rows, "readout_keys_compared": len(keys),
                "class_mismatches": class_mismatch, "tolerance": tol, "hooks_left": hooks_left(det.model),
                "pass": (worst["pixels_vs_aperture_grating"] == 0.0 and worst["zero_second_grating"] == 0.0
                         and worst["readouts"] <= tol and worst["pixel_stats"] <= tol and class_mismatch == 0
                         and hooks_left(det.model) == 0 and res["hooks_after_exception_test"] == 0)})
    return res

