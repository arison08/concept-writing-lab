"""Planted-fault repair test (idea from Fan et al., 2026: a damaged copy with a known fix).

We plant faults in features.0 on purpose, so the cause and a valid repair are known. Three fault types:

  outlier   : gamma of 8 channels multiplied by 50 (an extreme weight).
              repairs: clip gamma of those channels to k x median |gamma| of healthy channels (k = 1, 2, 5)
  dead      : gamma and beta of 8 channels set to 0 (dead channels).
              repairs: revive gamma to k x median |gamma| of healthy channels, beta = 0 (k = 1, 2, 5)
  direction : a random unit direction u (in the 672-channel space) added to the beta vector with a large
              strength. repairs: remove the component along u, alpha = 1.0 and 0.5.

Controls (all fault types): random values written into the same parameters (3 draws).
Oracle (not selectable): restore the original parameters.

Recovery = (AP_repaired - AP_damaged) / (AP_base - AP_damaged). Each fault type runs over 3 seeds.
Selection is by tuning AP among non-oracle candidates only. Tuning split only.

Usage:
  .venv/bin/python research/planted_fault_repair.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from pycocotools.coco import COCO

DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402
from ablate_layers import run_eval, ROOT  # noqa: E402

OUT = Path(__file__).parent / "results"
N_FAULT = 32
SEEDS = [3, 4, 5]
KINDS = ["outlier", "dead", "direction"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    tune = make_split(coco, 500, 1000, 0)["tune"]

    bn = model.backbone.features[0][-1][1]
    C = bn.num_features
    orig_w = bn.weight.detach().clone()
    orig_b = bn.bias.detach().clone()

    def ap(w, b):
        with torch.no_grad():
            bn.weight.copy_(w)
            bn.bias.copy_(b)
        return run_eval(model, preprocess, coco, tune, device)[0]

    base = ap(orig_w, orig_b)
    print(f"base tune AP {base:.4f}", flush=True)

    results = {}
    for kind in KINDS:
        results[kind] = {}
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            faulty = sorted(rng.choice(C, size=N_FAULT, replace=False).tolist())
            healthy = [c for c in range(C) if c not in faulty]
            med = float(orig_w[healthy].abs().median())
            ft = torch.tensor(faulty, device=device)

            # ---- plant the fault -----------------------------------------------
            dw, db = orig_w.clone(), orig_b.clone()
            u = None
            if kind == "outlier":
                dw[ft] *= 3.0
            elif kind == "dead":
                dw[ft] = 0.0
                db[ft] = 0.0
            elif kind == "direction":
                v = rng.normal(size=C)
                u_np = v / np.linalg.norm(v)
                u = torch.tensor(u_np, dtype=torch.float32, device=device)
                scale = 3.0 * float(orig_b.abs().max())
                db = db + scale * u
            damaged = ap(dw, db)

            # ---- candidate repairs (weight edits) -----------------------------
            cands = {}
            if kind == "outlier":
                for k in (1, 2, 5):
                    w = dw.clone()
                    w[ft] = torch.clamp(w[ft], -k * med, k * med)
                    cands[f"clip_{k}x"] = (w, db)
                for r in range(3):
                    w = dw.clone()
                    w[ft] = torch.tensor(rng.normal(0, med, size=N_FAULT), dtype=w.dtype, device=device)
                    cands[f"random_{r}"] = (w, db)
            elif kind == "dead":
                for k in (1, 2, 5):
                    w = dw.clone()
                    w[ft] = k * med
                    b2 = db.clone()
                    b2[ft] = 0.0
                    cands[f"revive_{k}x"] = (w, b2)
                for r in range(3):
                    w = dw.clone()
                    w[ft] = torch.tensor(np.abs(rng.normal(0, med, size=N_FAULT)), dtype=w.dtype,
                                         device=device)
                    b2 = db.clone()
                    b2[ft] = torch.tensor(rng.normal(0, med, size=N_FAULT), dtype=b2.dtype, device=device)
                    cands[f"random_{r}"] = (w, b2)
            elif kind == "direction":
                for a in (1.0, 0.5):
                    b2 = db - a * torch.dot(db, u) * u
                    cands[f"project_{a}"] = (dw, b2)
                for r in range(3):
                    vr = rng.normal(size=C)
                    vr = torch.tensor(vr / np.linalg.norm(vr), dtype=torch.float32, device=device)
                    cands[f"random_{r}"] = (dw, db - torch.dot(db, vr) * vr)
            cands["oracle"] = (orig_w.clone(), orig_b.clone())

            rows = {}
            for name, (w, b) in cands.items():
                a = ap(w, b)
                rec = (a - damaged) / (base - damaged) if base != damaged else float("nan")
                rows[name] = {"tune_AP": a, "recovery": rec}
            selectable = {k: v for k, v in rows.items() if k != "oracle"}
            chosen = max(selectable, key=lambda k: selectable[k]["tune_AP"])
            results[kind][f"seed_{seed}"] = {
                "faulty_channels": faulty, "damaged_tune_AP": damaged, "candidates": rows,
                "selected": chosen,
            }
            print(f"{kind:<9} seed {seed}: damaged {damaged:.4f}  selected {chosen} "
                  f"(recovery {rows[chosen]['recovery']:+.2f})  oracle recovery "
                  f"{rows['oracle']['recovery']:+.2f}", flush=True)
            ap(orig_w, orig_b)  # restore before the next fault

    summary = {}
    for kind in KINDS:
        seeds = results[kind]
        sel = [seeds[s]["candidates"][seeds[s]["selected"]]["recovery"] for s in seeds]
        ctrl = [seeds[s]["candidates"][f"random_{r}"]["recovery"] for s in seeds for r in range(3)]
        orc = [seeds[s]["candidates"]["oracle"]["recovery"] for s in seeds]
        summary[kind] = {"selected_recovery_mean": float(np.mean(sel)),
                         "random_control_recovery_mean": float(np.mean(ctrl)),
                         "random_control_recovery_max": float(np.max(ctrl)),
                         "oracle_recovery_mean": float(np.mean(orc))}
        print(f"\n{kind}: selected recovery {np.mean(sel):+.2f}  random controls {np.mean(ctrl):+.2f} "
              f"(max {np.max(ctrl):+.2f})  oracle {np.mean(orc):+.2f}")

    ap(orig_w, orig_b)
    out = {"weights": str(weights), "base_tune_AP": base, "seeds": SEEDS, "n_fault": N_FAULT,
           "results": results, "summary": summary}
    out_file = OUT / "planted_fault_repair_tune.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
