"""SSDLite side: verify the SE modules upstream of the projection inputs, and measure one image.

Reuses (read-only) visual_runner.measure.Detector for the model, transform, readouts and anchor addressing, and
visual_runner.families.Surround with the pilot protocol's surround parameters for the stimuli. Projection inputs
(the site of inputs 53 and 72) are backbone.features[0][:-1](transform(images)); everything after them recomputes
through Detector.from_x, including the three downstream SE modules in features[1], which are never hooked.
"""
import torch
from torch import nn
from torchvision.ops.misc import SqueezeExcitation

from se_gain_runner import engine
from se_gain_runner.gains import GainHooks, hooks_left, se_modules

ANCHORS = [(0, 5)]
UPSTREAM = (53, 72)
CONTROL = "gray_surround_aperture"


def verify_se(det, expected_paths, image):
    """Structural and causal checks that exactly the listed SE modules sit upstream of inputs 53/72."""
    block = det.circ.block
    out = {"features0_is_circuit_block": block is det.model.backbone.features[0]}
    last = block[-1]
    out["last_layer"] = f"{type(last).__name__} {last[0].in_channels}->{last[0].out_channels}"
    out["last_layer_is_112_to_672_expansion"] = last[0].in_channels == 112 and last[0].out_channels == 672
    ups = se_modules(block[:-1])
    out["upstream_se"] = [{"path": n, "channels": m.fc2.out_channels, "squeeze": m.fc1.out_channels,
                           "scale_activation": type(m.scale_activation).__name__} for n, m in ups]
    out["upstream_paths_match_protocol"] = [n for n, _ in ups] == list(expected_paths)
    out["upstream_all_hardsigmoid"] = all(isinstance(m.scale_activation, nn.Hardsigmoid) for _, m in ups)
    out["upstream_global_pools"] = sum(isinstance(m, nn.AdaptiveAvgPool2d) for m in block[:-1].modules())
    downs = se_modules(det.model.backbone.features[1])
    out["downstream_se_features1"] = [n for n, _ in downs]
    out["se_elsewhere"] = sum(isinstance(m, SqueezeExcitation) for m in det.model.modules()) - len(ups) - len(downs)
    # causal: forcing each upstream gain to 1 moves the projection inputs; forcing a downstream gain does not
    il, _ = det.model.transform([image])
    with torch.no_grad():
        x0 = block[:-1](il.tensors)
        o0 = det.from_x(x0)
        eff = {}
        for n, m in ups:
            with GainHooks([(n, m)], [{n: torch.ones(m.fc2.out_channels)}]):
                x = block[:-1](il.tensors)
            eff[n] = {"x_max_abs": float((x - x0).abs().max()),
                      "x53_mean_abs": float((x[0, 53] - x0[0, 53]).abs().mean()),
                      "x72_mean_abs": float((x[0, 72] - x0[0, 72]).abs().mean())}
        out["upstream_gain_to_one_effect"] = eff
        n, m = downs[0]
        with GainHooks([(n, m)], [{n: torch.ones(m.fc2.out_channels)}]):
            x = block[:-1](il.tensors)
            o = det.from_x(x)
        out["downstream_gain_to_one"] = {"path": f"features[1].{n}", "x_max_abs": float((x - x0).abs().max()),
                                         "reg_max_abs": float((o["reg"] - o0["reg"]).abs().max())}
    out["hooks_left"] = hooks_left(det.model)
    out["pass"] = bool(out["features0_is_circuit_block"] and out["last_layer_is_112_to_672_expansion"]
                       and out["upstream_paths_match_protocol"] and out["upstream_all_hardsigmoid"]
                       and out["upstream_global_pools"] == len(ups) == len(expected_paths)
                       and out["se_elsewhere"] == 0 and all(v["x_max_abs"] > 0 for v in eff.values())
                       and out["downstream_gain_to_one"]["x_max_abs"] == 0.0
                       and out["downstream_gain_to_one"]["reg_max_abs"] > 0 and out["hooks_left"] == 0)
    return out


def condition_ids(fam):
    """The pilot's condition ids: control, centre, and per surround setting (S, CS)."""
    conds = fam.conditions()
    center = next(c for c in conds if c["params"]["arm"] == "center")
    settings = []
    for c in conds:
        if c["params"]["arm"] == "surround":
            a, s = c["params"]["surround_angle"], c["params"]["surround_contrast"]
            cs = next(d for d in conds if d["params"]["arm"] == "center+surround"
                      and d["params"]["surround_angle"] == a and d["params"]["surround_contrast"] == s)
            settings.append({"surround_angle": a, "surround_contrast": s, "S": c, "CS": cs})
    return center, settings


@torch.no_grad()
def measure_image(det, mods, fam, image_id, cells, sets, batch, tol):
    raw = det.hinge.fb.image_tensor(det.model, det.coco, image_id)
    ctx = {"image_id": image_id, "raw": raw, "cache": {}}
    center, settings = condition_ids(fam)
    set_names = [s for s, _ in sets]
    rows, units, gains, cell_checks = [], [], {}, []
    for cell in cells:
        cell = tuple(cell)
        images, pixel = {CONTROL: fam.control_image(ctx, cell, CONTROL)}, {}
        for c in [center] + [s[k] for s in settings for k in ("S", "CS")]:
            if c["id"] not in images:
                im, st = fam.render(ctx, cell, c)
                images[c["id"]], pixel[c["id"]] = im.clamp(0, 1), st
        base = det.forward([images[CONTROL]])               # unhooked reference forward
        classes = det.fixed_classes(base, 0, cell, ANCHORS)
        base_r = det.readouts(base, 0, cell, ANCHORS, classes, UPSTREAM)

        def fwd(imgs):
            o = det.forward(list(imgs), batch=len(imgs))
            rs = [det.readouts(o, b, cell, ANCHORS, classes, UPSTREAM) for b in range(len(imgs))]
            return {"readouts": {k: torch.tensor([r[k] for r in rs], dtype=torch.float64) for k in rs[0]},
                    "full": {k: o[k] for k in ("x", "feat0", "gate", "cls", "reg")}}

        arms = []
        for s in settings:
            arms += engine.unit_arms(CONTROL, center["id"], s["S"]["id"], s["CS"]["id"], set_names)
        arms = engine.dedupe(arms)
        rec, nat, nat_full, chk = engine.run_arms(fwd, det.model, mods, images, arms, sets, batch)
        # hooked-but-unreplaced natural forwards equal unhooked forwards of the same batches (same chunking as
        # engine.run_arms, so float32 accumulation order is identical)
        natural = [a[0] for a in arms if a[1] is None]
        worst = 0.0
        for i in range(0, len(natural), batch):
            chunk = natural[i:i + batch]
            ref = det.forward([images[c] for c in chunk], batch=len(chunk))
            for b, c in enumerate(chunk):
                worst = max(worst, max(float((nat_full[c][k] - ref[k][b]).abs().max())
                                       for k in ("x", "feat0", "gate", "cls", "reg")))
        chk["capture_vs_unhooked_full_max_abs"] = worst
        # informational: batch-of-one reference versus the batched pass (float32 batch-size effect, not a hook effect)
        chk["batch_size_effect_full_max_abs"] = max(float((nat_full[CONTROL][k] - base[k][0]).abs().max())
                                                    for k in ("x", "feat0", "gate", "cls", "reg"))
        chk["batch_size_effect_readouts_max_abs"] = max(abs(rec[CONTROL]["readouts"][k] - base_r[k]) for k in base_r)
        after = det.forward([images[CONTROL]])              # sentinel: no state left behind by the hooked arms
        chk["sentinel_after_arms_max_abs"] = max(float((after[k] - base[k]).abs().max())
                                                 for k in ("x", "feat0", "gate", "cls", "reg"))
        chk["hooks_left_after_cell"] = hooks_left(det.model)
        recompute = [g["dev_own"] for r in rec.values() if r["set"] not in (None, engine.IDENTITY)
                     for g in r["gains"].values() if g["src"] == "computed"]
        chk["downstream_recomputed_gain_shift_max"] = max(recompute) if recompute else 0.0
        chk["pass"] = (chk["identity_full_max_abs"] <= tol and chk["applied_vs_donor_max_abs"] == 0.0
                       and chk["hooks_left_max"] == 0 and chk["hooks_left_after_cell"] == 0
                       and chk["capture_vs_unhooked_full_max_abs"] <= tol and chk["sentinel_after_arms_max_abs"] <= tol)
        chk["cell"] = list(cell)
        cell_checks.append(chk)
        for key, r in rec.items():
            rows.append({"image_id": image_id, "cell": list(cell), "key": key, **r,
                         **({"pixel": pixel[r["image"]]} if r["set"] is None and r["image"] in pixel else {})})
        for cond, g in nat.items():
            for n, v in g.items():
                gains[f"r{cell[0]}c{cell[1]}|{cond}|{n}"] = v.numpy().astype("float32")
        for s in settings:
            S, CS = s["S"]["id"], s["CS"]["id"]
            values = {k: engine.unit_values(rec, CONTROL, center["id"], S, CS, set_names, k) for k in base_r}
            units.append({"image_id": image_id, "cell": list(cell), "surround_angle": s["surround_angle"],
                          "surround_contrast": s["surround_contrast"], "values": values,
                          "gain_summary": engine.gain_summary(nat, CONTROL, center["id"], S, CS)})
    return rows, units, gains, cell_checks
