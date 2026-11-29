"""First gradient-free weight edit: scale one channel of backbone.features.0.

The 672 channels of features.0 come from a Conv2d -> BatchNorm2d -> Hardswish block.
An edit scales one channel's BatchNorm weight (gamma) and bias (beta) by a factor s.
That scales the channel's pre-activation output by s. No gradients are used.

Protocol (fixed in advance to avoid fooling ourselves):
  1. TUNING: try each candidate channel x factor. Candidates are the top-20
     channels from the sweep plus 20 random channels (the control group).
  2. SELECT: keep the single edit with the largest AP gain on the tuning set.
  3. HELD-OUT: apply that one edit, evaluate it once on the held-out test split,
     and compare with the unedited model on the same split.

Usage:
  .venv/bin/python detector/weight_edit_search.py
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
RANKING = OUT / "features0_sweep_tune.json"
PARTIAL = OUT / "edit_search_partial.json"
FINAL = OUT / "edit_search_result.json"
FACTORS = [0.5, 0.8, 1.2, 1.5]
N_CONTROL = 20
SEED = 1


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    splits = make_split(coco, 500, 1000, 0)

    bn = model.backbone.features[0][-1][1]  # BatchNorm2d after the 672-channel conv
    assert bn.num_features == 672, bn.num_features
    orig_w = bn.weight.detach().clone()
    orig_b = bn.bias.detach().clone()

    def set_edit(channel=None, factor=1.0):
        """Reset BN to the original values, then scale one channel if requested."""
        with torch.no_grad():
            bn.weight.copy_(orig_w)
            bn.bias.copy_(orig_b)
            if channel is not None:
                bn.weight[channel] = orig_w[channel] * factor
                bn.bias[channel] = orig_b[channel] * factor

    def ap(split_ids):
        return run_eval(model, preprocess, coco, split_ids, device)[0]

    # ---- candidates -------------------------------------------------------------
    ranking = json.loads(RANKING.read_text())["ranking"]
    top = [r["channel"] for r in ranking[:20]]
    rest = [c for c in range(672) if c not in set(top)]
    rng = np.random.default_rng(SEED)
    control = rng.choice(rest, size=N_CONTROL, replace=False).tolist()
    groups = {"top": top, "control": control}

    tune_ids = splits["tune"]
    set_edit(None)
    base_tune = ap(tune_ids)
    print(f"baseline tune AP = {base_tune:.4f}", flush=True)

    done = {}
    if PARTIAL.exists():
        done = json.loads(PARTIAL.read_text())["results"]
        print(f"resuming: {len(done)} candidates done", flush=True)

    results = []
    for group, chans in groups.items():
        for c in chans:
            for f in FACTORS:
                key = f"{group}:{c}:{f}"
                if key not in done:
                    set_edit(c, f)
                    done[key] = ap(tune_ids)
                    PARTIAL.write_text(json.dumps({"base_tune": base_tune, "results": done}))
                results.append({"group": group, "channel": c, "factor": f,
                                "tune_AP": done[key], "delta": done[key] - base_tune})
        print(f"finished group '{group}'", flush=True)

    # ---- summary by group and factor --------------------------------------------
    summary = {}
    for group in groups:
        for f in FACTORS:
            vals = [r["delta"] for r in results if r["group"] == group and r["factor"] == f]
            summary[f"{group}_x{f}"] = {"mean_delta": float(np.mean(vals)),
                                        "max_delta": float(np.max(vals)),
                                        "min_delta": float(np.min(vals))}
    best = max(results, key=lambda r: r["delta"])
    print()
    print(f"{'group':<10}{'factor':>8}{'mean delta':>13}{'max delta':>12}{'min delta':>12}")
    for group in groups:
        for f in FACTORS:
            s = summary[f"{group}_x{f}"]
            print(f"{group:<10}{f:>8}{s['mean_delta']:>+13.4f}{s['max_delta']:>+12.4f}{s['min_delta']:>+12.4f}")
    print(f"\nbest on tuning: channel {best['channel']} ({best['group']}) x{best['factor']} "
          f"delta {best['delta']:+.4f}")

    # ---- held-out check: one edit, run once ---------------------------------------
    test_ids = splits["test"]
    set_edit(None)
    base_test = ap(test_ids)
    set_edit(best["channel"], best["factor"])
    edited_test = ap(test_ids)
    set_edit(None)

    result = {
        "weights": str(weights),
        "factors": FACTORS,
        "tune": {"baseline_AP": base_tune, "candidates": results, "summary": summary},
        "selected": best,
        "held_out_test": {"baseline_AP": base_test, "edited_AP": edited_test,
                          "delta": edited_test - base_test},
    }
    FINAL.write_text(json.dumps(result, indent=2))

    print(f"\nheld-out test (run once): baseline {base_test:.4f} -> edited {edited_test:.4f} "
          f"(delta {edited_test - base_test:+.4f})")
    print(f"saved: {FINAL}")


if __name__ == "__main__":
    main()
