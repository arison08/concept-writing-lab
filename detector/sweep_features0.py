"""Rank the 672 channels of backbone.features.0 by zeroing each channel alone.

For every channel c: zero only c, measure COCO AP on the TUNING split, and
record the drop from the baseline. A bigger drop means the detector needs c more.

Resumable: progress is saved after every channel, so if the run stops (crash,
closed terminal, reboot), rerunning the script continues where it left off.

Validation at the end: zero the top-20 channels vs 3 random sets of 20.
If the ranking is meaningful, the top-20 set should hurt AP more than random.

The held-out test split is never used.

Usage (overnight):
  .venv/bin/python detector/sweep_features0.py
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
PARTIAL = OUT / "sweep_features0_partial.json"
FINAL = OUT / "features0_sweep_tune.json"
TOP_K = 20
N_RANDOM = 3
SEED = 0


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

    # channel count from one forward pass; the hook returns None so output is unchanged
    captured = {}

    def record(m, i, o):
        captured["c"] = o.shape[1]

    h = block.register_forward_hook(record)
    with torch.no_grad():
        model.backbone(torch.zeros(1, 3, 320, 320, device=device))
    h.remove()
    C = captured["c"]

    state = {"mask": None}

    def apply_mask(m, i, o):
        return o * state["mask"].view(1, -1, 1, 1)

    block.register_forward_hook(apply_mask)

    def ap_with_zeroed(zeroed):
        m = torch.ones(C, device=device)
        if len(zeroed):
            m[torch.tensor(list(zeroed), device=device)] = 0.0
        state["mask"] = m
        return run_eval(model, preprocess, coco, img_ids, device)[0]

    # ---- baseline ---------------------------------------------------------------
    base_ap = ap_with_zeroed([])
    print(f"baseline tune AP = {base_ap:.4f}  (channels in features.0: {C})", flush=True)

    # ---- resume from partial results -------------------------------------------
    done = {}
    if PARTIAL.exists():
        done = {int(k): v for k, v in json.loads(PARTIAL.read_text())["ap_zeroed_one"].items()}
        print(f"resuming: {len(done)}/{C} channels already done", flush=True)

    # ---- one channel at a time -------------------------------------------------
    for c in range(C):
        if c in done:
            continue
        done[c] = ap_with_zeroed([c])
        PARTIAL.write_text(json.dumps({"base_ap": base_ap,
                                       "ap_zeroed_one": {str(k): v for k, v in done.items()}}))
        if (c + 1) % 25 == 0 or c == C - 1:
            print(f"channel {c+1}/{C}  drop(last) {base_ap - done[c]:+.5f}", flush=True)

    drops = np.array([base_ap - done[c] for c in range(C)])
    order = np.argsort(-drops)

    # ---- validation: top-K vs random K -----------------------------------------
    top = order[:TOP_K].tolist()
    ap_top = ap_with_zeroed(top)
    rng = np.random.default_rng(SEED)
    rand_aps = [ap_with_zeroed(rng.choice(C, size=TOP_K, replace=False).tolist())
                for _ in range(N_RANDOM)]
    rand_mean = float(np.mean(rand_aps))

    result = {
        "weights": str(weights),
        "split": "tune",
        "layer": "backbone.features.0",
        "channels": int(C),
        "baseline_AP": base_ap,
        "ranking": [{"channel": int(c), "drop": float(drops[c])} for c in order],
        "validation": {
            f"AP_zero_top{TOP_K}": ap_top,
            f"AP_zero_random{TOP_K}_mean": rand_mean,
            f"AP_zero_random{TOP_K}_all": rand_aps,
        },
    }
    FINAL.write_text(json.dumps(result, indent=2))

    print()
    print(f"validation: baseline {base_ap:.4f} | zero top-{TOP_K} {ap_top:.4f} "
          f"| zero random-{TOP_K} mean {rand_mean:.4f}")
    print("top 10 channels (drop = AP lost when that channel alone is zeroed):")
    for c in order[:10]:
        print(f"  channel {c:>3}  drop {drops[c]:+.5f}")
    print(f"saved: {FINAL}")


if __name__ == "__main__":
    main()
