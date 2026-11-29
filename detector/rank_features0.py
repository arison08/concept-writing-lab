"""Rank the 672 channels of backbone.features.0 by how much the detector needs them.

Method (cheap, no per-channel sweep):
  1. Draw M random subsets. In each subset, every channel is zeroed with
     probability P (so each channel is zeroed in about P*M subsets).
  2. Measure COCO AP for each subset on the TUNING split.
  3. Regress the AP drop on the zeroed-channel indicators with ridge
     regression. Each coefficient estimates how much AP falls when that
     channel alone is removed. Positive = the detector needs this channel.

Checks:
  - Stability: fit the ridge on two halves of the subsets and compare the
    two rankings (Spearman correlation, top-20 overlap). No extra evaluations.
  - Validation: zero the top-20 channels vs 3 random sets of 20. If the
    ranking is meaningful, the top-20 set should hurt AP more than random.

The held-out test split is never used.

Usage:
  .venv/bin/python detector/rank_features0.py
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

sys.path.insert(0, str(Path(__file__).parent))
from baseline_eval import make_split  # noqa: E402
from ablate_layers import run_eval, ROOT  # noqa: E402

OUT = Path(__file__).parent / "results"
LAYER = "features.0"          # index into model.backbone.features
M = 300                       # random subsets to evaluate
P = 0.2                       # chance each channel is zeroed in a subset
RIDGE = 1.0
TOP_K = 20
N_RANDOM = 3
SEED = 0


def ridge_fit(Z, y, lam):
    """Ridge regression with an intercept. Returns one weight per channel."""
    zm, ym = Z.mean(0), y.mean()
    Zc, yc = Z - zm, y - ym
    A = Zc.T @ Zc + lam * np.eye(Z.shape[1])
    return np.linalg.solve(A, Zc.T @ yc)


def rank_corr(a, b):
    """Spearman rank correlation without scipy."""
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / np.sqrt((ra @ ra) * (rb @ rb)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    img_ids = make_split(coco, 500, 1000, 0)["tune"]  # tuning split only

    block = model.backbone.features[0]
    C = None
    mask = None  # set per evaluation; 1 = keep, 0 = zero

    def apply_mask(m, i, o):
        return o * mask.view(1, -1, 1, 1)

    # Find the channel count once, then attach the masking hook for all runs.
    captured = {}
    h = block.register_forward_hook(lambda m, i, o: captured.__setitem__("c", o.shape[1]) or None)
    with torch.no_grad():
        model.backbone(torch.zeros(1, 3, 320, 320, device=device))
    h.remove()
    C = captured["c"]

    handle = block.register_forward_hook(apply_mask)

    def ap_with_zeroed(zeroed_idx):
        nonlocal mask
        m = torch.ones(C, device=device)
        if len(zeroed_idx):
            m[torch.tensor(list(zeroed_idx), device=device)] = 0.0
        mask = m
        return run_eval(model, preprocess, coco, img_ids, device)[0]

    base_ap = ap_with_zeroed([])
    print(f"baseline tune AP = {base_ap:.4f}  (channels in {LAYER}: {C})", flush=True)

    # ---- random subsets -------------------------------------------------------
    rng = np.random.default_rng(SEED)
    Z = (rng.random((M, C)) < P).astype(float)  # 1 = zeroed
    y = np.zeros(M)
    for mi in range(M):
        idx = np.flatnonzero(Z[mi])
        ap = ap_with_zeroed(idx)
        y[mi] = base_ap - ap  # AP drop; positive = hurts
        if (mi + 1) % 25 == 0 or mi == M - 1:
            print(f"subset {mi+1}/{M}  zeroed {len(idx)}  drop {y[mi]:+.4f}", flush=True)

    # ---- ridge ranking ---------------------------------------------------------
    w_all = ridge_fit(Z, y, RIDGE)

    # ---- stability: two halves -------------------------------------------------
    half = M // 2
    w_a = ridge_fit(Z[:half], y[:half], RIDGE)
    w_b = ridge_fit(Z[half:], y[half:], RIDGE)
    corr = rank_corr(w_a, w_b)
    top_a = set(np.argsort(-w_a)[:TOP_K].tolist())
    top_b = set(np.argsort(-w_b)[:TOP_K].tolist())
    overlap = len(top_a & top_b)

    # ---- validation: top-K vs random K ----------------------------------------
    order = np.argsort(-w_all)
    top = order[:TOP_K].tolist()
    ap_top = ap_with_zeroed(top)
    rand_aps = []
    for r in range(N_RANDOM):
        rnd = rng.choice(C, size=TOP_K, replace=False).tolist()
        rand_aps.append(ap_with_zeroed(rnd))
    rand_mean = float(np.mean(rand_aps))

    handle.remove()

    ranking = [{"channel": int(c), "weight": float(w_all[c])} for c in order]
    out = {
        "weights": str(weights),
        "split": "tune",
        "layer": f"backbone.{LAYER}",
        "channels": int(C),
        "subsets": M,
        "zero_prob": P,
        "ridge_lambda": RIDGE,
        "baseline_AP": base_ap,
        "stability": {"spearman_halves": corr, f"top{TOP_K}_overlap": overlap},
        "validation": {
            f"AP_zero_top{TOP_K}": ap_top,
            f"AP_zero_random{TOP_K}_mean": rand_mean,
            f"AP_zero_random{TOP_K}_all": rand_aps,
        },
        "ranking": ranking,
    }
    (OUT / "features0_ranking_tune.json").write_text(json.dumps(out, indent=2))

    print()
    print(f"stability: Spearman(halves) = {corr:.3f}, top-{TOP_K} overlap = {overlap}/{TOP_K}")
    print(f"validation: baseline {base_ap:.4f} | zero top-{TOP_K} {ap_top:.4f} "
          f"| zero random-{TOP_K} mean {rand_mean:.4f}")
    print("top 10 channels (weight = AP drop per zeroed channel):")
    for r in ranking[:10]:
        print(f"  channel {r['channel']:>3}  weight {r['weight']:+.5f}")
    print(f"saved: {OUT / 'features0_ranking_tune.json'}")


if __name__ == "__main__":
    main()
