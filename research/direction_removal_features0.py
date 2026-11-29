"""Direction-removal edit on features.0, the operator used by Fan et al. (2026):  W <- (I - alpha u u^T) W.

Why a fold first: the features.0 output channel is Hardswish(BatchNorm(Conv(x))). BatchNorm is an
affine map per channel, so it folds into the convolution: W_f = W * gamma/sqrt(var+eps),
b_f = beta - mean * gamma/sqrt(var+eps). The pre-activation is then y = W_f x + b_f, and a direction u
in channel space can be removed exactly:
    W_f' = (I - alpha u u^T) W_f,   b_f' = (I - alpha u u^T) b_f.
Step 1 checks that the folded model reproduces the original AP (must match).

Directions (channel space, from pre-activation vectors on 100 tuning images):
  pca_1..pca_4   : top principal components
  random_0..2    : random unit directions (controls)
Strengths: alpha in {0.05, 0.2}. Tuning split only.

Usage:
  .venv/bin/python research/direction_removal_features0.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
ALPHAS = [0.05, 0.2]
N_PCA = 4
N_RANDOM = 3
PCA_IMAGES = 100
SEED = 4


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    tune = make_split(coco, 500, 1000, 0)["tune"]

    prefix = model.backbone.features[0][:-1]      # everything before the last conv of features.0
    block = model.backbone.features[0][-1]        # Conv2dNormActivation: conv, bn, act
    conv, bn = block[0], block[1]
    C = conv.out_channels

    # ---- 1. fold BatchNorm into the convolution -------------------------------
    with torch.no_grad():
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        W_f = conv.weight * s[:, None, None, None]
        b_f = bn.bias - bn.running_mean * s
    folded = nn.Conv2d(conv.in_channels, C, conv.kernel_size, conv.stride, conv.padding,
                       bias=True).to(device)
    with torch.no_grad():
        folded.weight.copy_(W_f)
        folded.bias.copy_(b_f)

    def ap():
        return run_eval(model, preprocess, coco, tune, device)[0]

    def set_block(conv_mod, bn_mod):
        block[0] = conv_mod
        block[1] = bn_mod

    set_block(conv, bn)
    base = ap()
    set_block(folded, nn.Identity())
    folded_ap = ap()
    print(f"original AP {base:.4f}   folded AP {folded_ap:.4f}  (must match)", flush=True)

    # ---- 2. directions from pre-activation channel vectors (folded model) -------
    feats = []
    with torch.no_grad():
        for iid in tune[:PCA_IMAGES]:
            info = coco.loadImgs(iid)[0]
            img = read_image(str(ROOT / "val2017" / info["file_name"]),
                             mode=ImageReadMode.RGB).to(device).float() / 255.0
            il, _ = model.transform([img])
            y = folded(prefix(il.tensors))                       # (1, C, h, w), pre-activation
            feats.append(y.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy())
    X = np.concatenate(feats, 0).astype(np.float64)
    Xc = X - X.mean(0)
    _, _, Vt = np.linalg.svd(Xc[::4], full_matrices=False)
    rng = np.random.default_rng(SEED)
    directions = {}
    for k in range(N_PCA):
        directions[f"pca_{k + 1}"] = Vt[k]
    for r in range(N_RANDOM):
        v = rng.normal(size=C)
        directions[f"random_{r}"] = v / np.linalg.norm(v)

    # ---- 3. edits: W <- (I - a u u^T) W on the folded conv ----------------------
    rows = {}
    for name, u in directions.items():
        u_t = torch.tensor(u, dtype=torch.float32, device=device)
        for a in ALPHAS:
            M = torch.eye(C, device=device) - a * torch.outer(u_t, u_t)   # symmetric
            e = nn.Conv2d(conv.in_channels, C, conv.kernel_size, conv.stride, conv.padding,
                          bias=True).to(device)
            with torch.no_grad():
                e.weight.copy_(torch.einsum("oc...,op->pc...", W_f, M))
                e.bias.copy_(M @ b_f)
            set_block(e, nn.Identity())
            tune_ap = ap()
            rows[f"{name}_a{a}"] = {"tune_AP": tune_ap, "delta": tune_ap - base}
            print(f"{name:<9} alpha {a:<5}  AP {tune_ap:.4f}  delta {tune_ap - base:+.4f}", flush=True)
    set_block(conv, bn)

    best = max(rows, key=lambda k: rows[k]["tune_AP"])
    print(f"best on tuning: {best}  delta {rows[best]['delta']:+.4f}")
    out = {"weights": str(weights), "original_tune_AP": base, "folded_tune_AP": folded_ap,
           "rows": rows, "best_on_tuning": best}
    out_file = OUT / "direction_removal_features0_tune.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
