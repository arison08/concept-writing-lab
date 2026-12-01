"""Upstream, route and head outcomes from raw rows (no fitting).

For each edit, relative to its matched control at the same cell:
  full         the full pixel edit (whole-image forward)
  p53, p72, p53_72, comp, window   activation patches of those projection inputs' 3x3 window into the control
  interaction  window - p53_72 - comp   (at level 0 the window patch equals the full edit; deeper levels also see
               pixels outside the window, so full and window can differ there)
Readouts: inputs 53/72, channel 229 before/after ReLU6, its route into the four raw type-5 offsets, and for every
recorded anchor the four raw offsets, person - background, and baseline-fixed top foreground - background.
Agreement: per unit, does channel 229's dw route have the same sign as the full type-5 dw change at the cell?
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from visual_runner import store

KEYS = ("x53", "x72", "g229_pre", "g229_post", "route229_dw", "L0t5:dw", "L0t5:dh", "L0t5:person_margin",
        "L0t5:top_fg_margin")
GROUP_PARAMS = {"natural_signed_texture": ("arm", "sign", "dose"), "phase_shuffle": ("arm", "kind", "sign"),
                "aperture_grating": ("angle", "period", "contrast"), "surround": ("arm", "surround_angle", "surround_contrast"),
                "grating_full": ("angle", "period", "contrast")}


def outcomes(rows, reps=2000, seed=20261130):
    ctrl = {(r["unit"], r["family"], r["condition"]): r for r in rows if r["role"] == "control"}
    patch = {(r["unit"], r["family"], r["condition"], r["route"]): r for r in rows if r["role"] == "patch"}
    acc = defaultdict(lambda: defaultdict(list))
    agree = defaultdict(list)
    for r in rows:
        if r["role"] != "edit":
            continue
        c = ctrl[(r["unit"], r["family"], r["control"])]
        g = (r["family"],) + tuple(r["params"].get(k) for k in GROUP_PARAMS.get(r["family"], ()))
        d = {"full": {k: r["readouts"][k] - c["readouts"][k] for k in r["readouts"]}}
        for route in ("p53", "p72", "p53_72", "comp", "window"):
            p = patch.get((r["unit"], r["family"], r["condition"], route))
            if p:
                d[route] = {k: p["readouts"][k] - c["readouts"][k] for k in p["readouts"]}
        if all(x in d for x in ("window", "p53_72", "comp")):
            d["interaction"] = {k: d["window"][k] - d["p53_72"][k] - d["comp"][k] for k in d["window"]}
        for route, vals in d.items():
            for k, v in vals.items():
                acc[(g, route)][k].append((r["image_id"], v))
        rd, hd = d["full"]["route229_dw"], d["full"]["L0t5:dw"]
        agree[g].append((r["image_id"], rd, hd))
    rng = np.random.default_rng(seed)

    def boot(vals):
        per = defaultdict(list)
        for i, v in vals:
            per[i].append(v)
        ids = sorted(per)
        a = np.array([np.mean(per[i]) for i in ids])
        if len(ids) < 2:
            return {"mean": float(a.mean()), "ci95": None, "images": len(ids)}
        b = a[rng.integers(0, len(ids), size=(reps, len(ids)))].mean(1)
        return {"mean": float(a.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
                "images": len(ids)}
    table = {}
    for (g, route), by_k in acc.items():
        table.setdefault(" | ".join(map(str, g)), {})[route] = {k: boot(v) for k, v in by_k.items()}
    agreement = {}
    for g, v in agree.items():
        rd = np.array([x[1] for x in v])
        hd = np.array([x[2] for x in v])
        nz = (np.abs(rd) >= 0.05) & (np.abs(hd) >= 0.05)
        agreement[" | ".join(map(str, g))] = {
            "units": len(v), "both_nonzero": int(nz.sum()),
            "same_sign_fraction": float((np.sign(rd[nz]) == np.sign(hd[nz])).mean()) if nz.any() else None,
            "mean_route_dw": float(rd.mean()), "mean_head_dw": float(hd.mean()),
            "mean_remainder_head_minus_route": float((hd - rd).mean()),
            "corr_route_head": float(np.corrcoef(rd, hd)[0, 1]) if rd.std() > 0 and hd.std() > 0 else None}
    return table, agreement


def write(run_dir, reps, seed):
    rows = store.read_rows(run_dir)
    table, agreement = outcomes(rows, reps, seed)
    run_dir = Path(run_dir)
    (run_dir / "heads.json").write_text(json.dumps({"outcomes": table, "agreement": agreement}, indent=1) + "\n")
    f = lambda x: "–" if x is None else (f"{x['mean']:+.4f}" + (f" [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"
                                                                 if x.get("ci95") else ""))
    L = ["# Upstream, route and head outcomes", "", f"Run `{store.rel(run_dir)}`: {len(rows)} raw rows. Changes are "
         "edit − matched control at the same cell; image-weighted means with image-bootstrap intervals.", "",
         "## Does channel 229's width route agree with the full type-5 width change?", "",
         "| condition group | units | both |Δ| ≥ 0.05 | same sign | mean route dw | mean head dw | head − route | r |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g, a in agreement.items():
        ss = "–" if a["same_sign_fraction"] is None else f"{a['same_sign_fraction']:.2f}"
        rr = "–" if a["corr_route_head"] is None else f"{a['corr_route_head']:+.2f}"
        L.append(f"| {g} | {a['units']} | {a['both_nonzero']} | {ss} | {a['mean_route_dw']:+.4f} | {a['mean_head_dw']:+.4f} | "
                 f"{a['mean_remainder_head_minus_route']:+.4f} | {rr} |")
    L += ["", "## Full edit, isolated patches, complement and interaction", ""]
    for g, routes in table.items():
        L += [f"### {g}", "", "| route | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
        for route in ("full", "p53", "p72", "p53_72", "comp", "window", "interaction"):
            if route in routes:
                L.append(f"| {route} | " + " | ".join(f(routes[route].get(k)) for k in KEYS) + " |")
        L.append("")
    (run_dir / "heads.md").write_text("\n".join(L) + "\n")
    return run_dir / "heads.md"
