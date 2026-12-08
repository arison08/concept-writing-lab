"""v0 acceptance tests, run on the real model. Any failure makes ``check`` exit non-zero.

1. Head reconstruction <= 1e-4 for every cell, anchor and level of the 4 smoke images (the first 4 tuning images),
   the flattened anchor order, real post = clamp(pre, 0, 6), and this tool's forward against
   ``head_channel_map.forward_image``.
2. Post-processing with anchor indices equals ``model.postprocess_detections``.
3. Zero-ablation changes the output by exactly the predicted head term (<= 1e-4), at the head post-ReLU6 site and
   the same-level feature site, for the top 3 channels of each output at two anchors per level per image.
4. Level-0 receptive fields equal ``spatial_trace_runner.geometry.Geometry.window('input', cell)['rf']``.
5. Randomization (Adebayo-style cascade): the readouts, then the head depthwise convs, then the conv producing the
   level's features are re-drawn. Head terms and occlusion maps must change (|Spearman| < 0.5 against the trained
   model at every step). Gradient maps are reported, not gated.
6. Worked example: channel 229 at a level-0 type-5 matched-person cell where its reg ReLU6 is open, checked
   against the numbers recorded in STATUS.md, against ``shortlist_fresh_test.Circuit.explicit`` and by ablation.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.ops.misc import SqueezeExcitation

import head_channel_map as hcm
from microscope import head as head_mod
from microscope import intervene, pixels, report
from microscope.explain import TOL, explain, git_state
from microscope.forward import OUTPUTS, PERSON, model_input, postprocess, readouts, run
from microscope.images import from_coco

N_SMOKE = 4
RAND_STEPS = ("readout", "head_depthwise", "producer")
RAND_BAR = 0.5
RAND_SEED = 20261208
STATUS_229 = {"coeffs": (-0.109, -0.079, 1.165, 0.863), "coeff_tol": 6e-4, "anchor_wh": (37.0, 111.0), "wh_tol": 1.0}
CHANNEL = 229


def check(name: str, value: float, tol: float, **extra) -> dict:
    """Return one check record."""
    return {"name": name, "value": float(value), "tol": tol, "pass": bool(value <= tol), **extra}


def smoke_images(model, preprocess, device, coco, weights) -> list[dict]:
    """Run checks 1-3 on the smoke images."""
    out = []
    ids = hcm.tuning_ids(coco)[:N_SMOKE]
    worst = {"recon": 0.0, "post": 0.0, "vs_hcm": 0.0, "order": 0.0, "postprocess": 0.0, "ablation": 0.0,
             "hooks": 0.0}
    for iid in ids:
        src = from_coco(coco, image_id=iid)
        with torch.no_grad():
            cap = run(model, model_input(model, preprocess, src.image, device))
            errs = head_mod.image_errors(cap, weights)
            ref = hcm.forward_image(model, preprocess, coco, iid, device)
            vs = max(float(np.abs(cap.levels[l][h]["post"].double().cpu().numpy() - ref["levels"][l]["post"][h]).max())
                     for l in range(len(cap.levels)) for h in ("reg", "cls"))
            pp = postprocess(model, cap)
            tv = model.postprocess_detections(cap.head, [cap.anchors], cap.images.image_sizes)[0]
            pp_bad = 0.0 if all(torch.equal(pp[k], tv[k]) for k in ("boxes", "scores", "labels")) else 1.0
            abl = 0.0
            hooks = 0
            for lvl, (h, w) in enumerate(cap.shapes):
                lo = cap.offsets[lvl]
                n = h * w * cap.n_anchor[lvl]
                best = lo + int(pp["scores_all"][lo:lo + n, PERSON].argmax())
                rem = (best - lo) // cap.n_anchor[lvl]
                cells = {(rem // w, rem % w, (best - lo) % cap.n_anchor[lvl]), (h // 2, w // 2, 5)}
                for r, c, a in sorted(cells):
                    dec = head_mod.decompose(cap, weights, lvl, r, c, a)
                    rows = intervene.verify_top(model, cap, dec, lvl, r, c)
                    abl = max(abl, max(x["error"] for x in rows))
                    hooks = max(hooks, max(x["hooks_left"] for x in rows))
        for k, v in (("recon", errs["recon"]), ("post", errs["post"]), ("vs_hcm", vs), ("order", ref["order_err"]),
                     ("postprocess", pp_bad), ("ablation", abl), ("hooks", hooks)):
            worst[k] = max(worst[k], float(v))
        print(f"smoke image {iid}: recon {errs['recon']:.2e}, ablation {abl:.2e}", flush=True)
    return [check("head reconstruction, every cell/anchor/level, 4 smoke images", worst["recon"], TOL["recon"]),
            check("real post-ReLU6 equals clamp(pre, 0, 6)", worst["post"], TOL["post"]),
            check("this forward's post equals head_channel_map.forward_image's", worst["vs_hcm"], 1e-5),
            check("head_channel_map ordering error (per-level vs model.head)", worst["order"], hcm.TOL["order"]),
            check("post-processing with anchor indices equals torchvision's", worst["postprocess"], 0.0),
            check("zero-ablation real change minus predicted head term", worst["ablation"], TOL["ablation"]),
            check("hooks left after interventions", worst["hooks"], 0.0)]


def receptive_fields(model, device) -> dict:
    """Run check 4 on corner, edge and interior level-0 cells."""
    from spatial_trace_runner.geometry import Geometry
    geom = Geometry(copy.deepcopy(model.backbone.features[0]).cpu())
    worst, cells = 0, [(0, 0), (0, 19), (19, 0), (19, 19), (10, 10), (3, 15)]
    for r, c in cells:
        mine = pixels.receptive_field(model, 0, r, c, device)
        theirs = geom.window("input", (r, c))["rf"]
        worst = max(worst, max(abs(a - b) for a, b in zip(mine, theirs)))
    return check("level-0 receptive field equals spatial_trace_runner Geometry", worst, 0.0, cells=cells)


def producer_conv(model, level: int) -> nn.Conv2d:
    """Return the last spatial-path conv of the module that produces ``level``'s features."""
    bb = model.backbone
    part = bb.features[level] if level < 2 else bb.extra[level - 2]
    se = [n for n, m in part.named_modules() if isinstance(m, SqueezeExcitation)]
    convs = [m for n, m in part.named_modules()
             if isinstance(m, nn.Conv2d) and not any(n.startswith(p + ".") for p in se)]
    return convs[-1]


def randomized(model, level: int, step: int):
    """Return a copy with the first ``step + 1`` cascade stages re-drawn at their weights' own scale."""
    m = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(RAND_SEED + step)
    mods = [hcm.head_blocks(m)[h][level][1] for h in ("reg", "cls")]
    if step >= 1:
        mods += [hcm.head_blocks(m)[h][level][0][0] for h in ("reg", "cls")]
    if step >= 2:
        mods.append(producer_conv(m, level))
    with torch.no_grad():
        for mod in mods:
            for p in (mod.weight, mod.bias):
                if p is not None:
                    p.copy_(torch.randn(p.shape, generator=gen).to(p) * p.std())
    return m


def explanation_views(model, preprocess, device, src, level, r, c, a) -> dict:
    """Return the head terms, coarse occlusion grid and gradient maps for dw and the person logit."""
    weights = readouts(model, len(model.head.regression_head.module_list))
    images = model_input(model, preprocess, src.image, device)
    with torch.no_grad():
        cap = run(model, images)
        dec = head_mod.decompose(cap, weights, level, r, c, a)
        occ = pixels.occlusion(model, images.tensors, dec["idx"], "mean", 32, 32, 0.0)
    grad = pixels.gradient_x_input(model, images.tensors, dec["idx"])
    return {n: {"terms": dec[n]["terms"], "occ": occ["grid"][k].ravel(), "grad": grad[k].ravel()}
            for k, n in enumerate(OUTPUTS) if n in ("dw", "person_logit")}


def rho_terms(a: np.ndarray, b: np.ndarray) -> float:
    """Return Spearman of two term vectors over channels nonzero in either (shared closed gates are excluded)."""
    keep = (a != 0) | (b != 0)
    return hcm.spearman(a[keep], b[keep])


def randomization(model, preprocess, device, src, level, r, c, a) -> list[dict]:
    """Run check 5 at one anchor."""
    base = explanation_views(model, preprocess, device, src, level, r, c, a)
    out = []
    for step, name in enumerate(RAND_STEPS):
        rnd = explanation_views(randomized(model, level, step), preprocess, device, src, level, r, c, a)
        for o in base:
            rt = rho_terms(base[o]["terms"], rnd[o]["terms"])
            ro = hcm.spearman(base[o]["occ"], rnd[o]["occ"])
            rg = hcm.spearman(base[o]["grad"], rnd[o]["grad"])
            out.append(check(f"randomize up to {name}: {o} head terms |Spearman|", abs(rt), RAND_BAR))
            out.append(check(f"randomize up to {name}: {o} occlusion |Spearman|", abs(ro), RAND_BAR))
            out.append({"name": f"randomize up to {name}: {o} gradient x input |Spearman| (descriptive)",
                        "value": abs(rg), "tol": None, "pass": True, "gated": False})
        print(f"randomization step {name} done", flush=True)
    return out


def find_person_cell(model, preprocess, device, coco) -> tuple[int, int, int]:
    """Return (image id, row, col) of the first tuning image's level-0 type-5 matched-person cell with channel 229's
    reg ReLU6 open, choosing the cell with the largest post value."""
    for iid in hcm.tuning_ids(coco):
        with torch.no_grad():
            res = hcm.forward_image(model, preprocess, coco, iid, device)
        lv = res["levels"][0]
        post = lv["post"]["reg"][CHANNEL]
        cand = lv["masks"]["matched_person"][5] & (post > 0)
        if cand.any():
            r, c = np.unravel_index(np.where(cand, post, -np.inf).argmax(), post.shape)
            return iid, int(r), int(c)
    raise RuntimeError("no tuning image has an open channel-229 matched-person type-5 cell")


def worked_example(model, preprocess, device, coco, weights, out_dir: Path) -> tuple[list[dict], dict]:
    """Run check 6 and write the worked-example report."""
    from shortlist_fresh_test import Circuit
    iid, r, c = find_person_cell(model, preprocess, device, coco)
    src = from_coco(coco, image_id=iid)
    data = explain(model, preprocess, device, src, 0, r, c, 5)
    report.save(data, out_dir / "worked_example")
    dec = data["decomposition"]
    w = weights[("reg", 0)][0][5, :, CHANNEL]
    coeff_err = float(np.abs(w - np.array(STATUS_229["coeffs"])).max())
    images = model_input(model, preprocess, src.image, device)
    with torch.no_grad():
        cap = run(model, images)
        ai = cap.anchors[cap.index(0, 10, 10, 5)].double().cpu().numpy()
        wh_err = max(abs(ai[2] - ai[0] - STATUS_229["anchor_wh"][0]), abs(ai[3] - ai[1] - STATUS_229["anchor_wh"][1]))
        circ = Circuit()
        x112 = circ.block[:-1](images.tensors.cpu())
        _, _, post_c, out_c = circ.explicit(x112[0])
        circ_out = float(max(abs(float(out_c[20 + k, r, c]) - dec[n]["real"]) for k, n in enumerate(OUTPUTS[:4])))
        circ_post = abs(float(post_c[CHANNEL, r, c]) - dec["dw"]["post"][CHANNEL])
        abl = [intervene.ablate(model, cap, dec, 0, r, c, CHANNEL, site, head="reg")
               for site in ("head_post", "feature")]
    summary = {"image_id": iid, "tuning_index": src.tuning_index, "cell": [r, c], "anchor": 5,
               "post_229": dec["dw"]["post"][CHANNEL], "pre_229": dec["dw"]["pre"][CHANNEL],
               "terms_229": {n: dec[n]["terms"][CHANNEL] for n in OUTPUTS[:4]},
               "rank_229_by_abs_term": {n: int((np.abs(dec[n]["terms"]) > abs(dec[n]["terms"][CHANNEL])).sum() + 1)
                                        for n in OUTPUTS[:4]},
               "readout_229_type5": w.tolist(), "status_readout": STATUS_229["coeffs"],
               "anchor_type5_interior_wh": [ai[2] - ai[0], ai[3] - ai[1]],
               "ablation_229": [{k: a[k] for k in ("site", "predicted", "real", "error")} for a in abl],
               "report_pass": data["pass"]}
    checks = [check("worked example: type-5 readout of 229 matches STATUS (-0.109, -0.079, +1.165, +0.863)",
                    coeff_err, STATUS_229["coeff_tol"]),
              check("worked example: interior type-5 anchor is ~37 x 111 px (STATUS)", wh_err, STATUS_229["wh_tol"]),
              check("worked example: Circuit.explicit offsets equal the real head", circ_out, TOL["recon"]),
              check("worked example: Circuit.explicit post_229 equals this tool's", circ_post, TOL["recon"]),
              check("worked example: zero-ablating 229 changes outputs by the predicted term",
                    max(a["error"] for a in abl), TOL["ablation"]),
              check("worked example: every check in its report passes", 0.0 if data["pass"] else 1.0, 0.0)]
    return checks, summary


def run_checks(model, preprocess, device, coco, out_dir: Path) -> dict:
    """Run every v0 acceptance test and write ``checks.json`` and the worked-example report to ``out_dir``."""
    t0 = time.time()
    weights = readouts(model, len(model.head.regression_head.module_list))
    results = smoke_images(model, preprocess, device, coco, weights)
    results.append(receptive_fields(model, device))
    wchecks, summary = worked_example(model, preprocess, device, coco, weights, out_dir)
    src = from_coco(coco, image_id=summary["image_id"])
    results += randomization(model, preprocess, device, src, 0, *summary["cell"], 5)
    results += wchecks
    out = {"stage": "v0", "git": git_state(), "device": str(device), "smoke_ids": hcm.tuning_ids(coco)[:N_SMOKE],
           "seconds": round(time.time() - t0, 1), "pass": all(r["pass"] for r in results), "checks": results,
           "worked_example": summary}
    (out_dir / "checks.json").write_text(json.dumps(report.to_jsonable(out), indent=1))
    return out
