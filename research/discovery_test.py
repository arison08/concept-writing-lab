"""Discovery test: can an edit search FIND a repair without being given the planted direction?

Planted fault: a direction u is added to features.0's BatchNorm bias (beta). u is one of the top
principal components of the clean pre-activation channel vectors, chosen at random per seed (so the
planted direction IS in the search space, but the search does not know which one).

Search (the method under test):
  candidates: remove the component along each of the top K=16 principal components (alpha = 1),
              i.e. beta <- beta - (beta . v_k) v_k. Selection by TUNING AP only.
Controls: remove a RANDOM direction (3 draws) with the same budget.
Held-out: the selected candidate is scored once on held-out, against the damaged model on held-out.

Also reported: which principal component was planted, and which one the search selected
(did it find the planted one?).

Tuning split for search; held-out used once per seed for the selected edit. Budget: 16 + 3 + 1 evals/seed.

Usage:
  .venv/bin/python research/discovery_test.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision.io import read_image, ImageReadMode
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
K_PCS = 16
N_RANDOM = 3
SEEDS = [11, 12, 13]
PCA_IMAGES = 100
FAULT_SCALE = 3.0       # multiplier on max |beta| for the planted shift


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    splits = make_split(coco, 500, 1000, 0)

    bn = model.backbone.features[0][-1][1]
    conv = model.backbone.features[0][-1][0]
    prefix = model.backbone.features[0][:-1]
    C = bn.num_features
    orig_w = bn.weight.detach().clone()
    orig_b = bn.bias.detach().clone()

    # ---- principal components of the clean pre-activation channel vectors -------
    feats = []
    with torch.no_grad():
        for iid in splits["tune"][:PCA_IMAGES]:
            info = coco.loadImgs(iid)[0]
            img = read_image(str(ROOT / "val2017" / info["file_name"]),
                             mode=ImageReadMode.RGB).to(device).float() / 255.0
            il, _ = model.transform([img])
            y = conv(prefix(il.tensors))
            y = (y - bn.running_mean[None, :, None, None]) / torch.sqrt(
                bn.running_var[None, :, None, None] + bn.eps)  # pre-affine, per-channel normalised
            feats.append(y.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy())
    X = np.concatenate(feats, 0).astype(np.float64)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc[::4], full_matrices=False)
    PCS = Vt[:K_PCS]                                   # (K, C), orthonormal rows

    def ap(ids, beta):
        with torch.no_grad():
            bn.weight.copy_(orig_w)
            bn.bias.copy_(beta)
        return run_eval(model, preprocess, coco, ids, device)[0]

    tune, test = splits["tune"], splits["test"]
    base_tune = ap(tune, orig_b)
    base_test = ap(test, orig_b)
    print(f"base tune {base_tune:.4f}  base held-out {base_test:.4f}", flush=True)

    results = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        planted_idx = int(rng.integers(K_PCS))
        u = torch.tensor(PCS[planted_idx], dtype=torch.float32, device=device)
        beta_dmg = orig_b + FAULT_SCALE * float(orig_b.abs().max()) * u
        dmg_tune = ap(tune, beta_dmg)
        dmg_test = ap(test, beta_dmg)

        cands = {}
        for k in range(K_PCS):
            v = torch.tensor(PCS[k], dtype=torch.float32, device=device)
            cands[f"pc_{k}"] = beta_dmg - torch.dot(beta_dmg, v) * v
        for r in range(N_RANDOM):
            v = rng.normal(size=C)
            v = torch.tensor(v / np.linalg.norm(v), dtype=torch.float32, device=device)
            cands[f"random_{r}"] = beta_dmg - torch.dot(beta_dmg, v) * v

        rows = {}
        for name, beta in cands.items():
            rows[name] = {"tune_AP": ap(tune, beta)}
        search_names = [f"pc_{k}" for k in range(K_PCS)]
        selected = max(search_names, key=lambda n: rows[n]["tune_AP"])
        selected_idx = int(selected.split("_")[1])

        held = ap(test, cands[selected])                 # once, for the selected edit
        found = selected_idx == planted_idx
        results[f"seed_{seed}"] = {
            "planted_pc": planted_idx, "selected_pc": selected_idx, "found_planted": found,
            "damaged_tune_AP": dmg_tune, "damaged_heldout_AP": dmg_test,
            "candidates_tune_AP": rows, "selected": selected,
            "selected_heldout_AP": held,
            "heldout_recovery": (held - dmg_test) / (base_test - dmg_test)
            if base_test != dmg_test else float("nan"),
        }
        print(f"seed {seed}: planted PC {planted_idx}  selected {selected}  found={found}  "
              f"tune dmg {dmg_tune:.4f} -> {rows[selected]['tune_AP']:.4f}  "
              f"held dmg {dmg_test:.4f} -> {held:.4f}", flush=True)

    ap(tune, orig_b)  # restore
    found_rate = float(np.mean([results[s]["found_planted"] for s in results]))
    rec = [results[s]["heldout_recovery"] for s in results]
    print(f"\nfound the planted component: {found_rate:.2f} of {len(SEEDS)} seeds")
    print(f"held-out recovery of selected edit: mean {np.mean(rec):+.2f}")
    out = {"weights": str(weights), "base_tune_AP": base_tune, "base_heldout_AP": base_test,
           "K_PCS": K_PCS, "N_RANDOM": N_RANDOM, "seeds": SEEDS, "fault_scale": FAULT_SCALE,
           "found_rate": found_rate, "results": results}
    out_file = OUT / "discovery_test.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
