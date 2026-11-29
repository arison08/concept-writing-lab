"""Random-search baseline for the weight-edit search.

Same edit family and the same budget as detector/weight_edit_search.py:
  - edit: scale one features.0 channel's BatchNorm gamma and beta by a factor in {0.5, 0.8, 1.2, 1.5}
  - 160 tuning evaluations, each a DIFFERENT (channel, factor) pair drawn uniformly at random
    from all 672 channels (not from the sweep ranking)
  - select the single best on tuning, then score it once on held-out

Why: a structured search is only useful if it beats a random search with the same budget
(Salem 2026, YOLO26: LLM-guided search did not beat matched random search).

Compare the two results with research/compare_searches.py once both are finished.

Usage:
  .venv/bin/python detector/random_search_baseline.py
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
PARTIAL = OUT / "random_search_partial.json"
FINAL = OUT / "random_search_result.json"
FACTORS = [0.5, 0.8, 1.2, 1.5]
N_CANDIDATES = 160
N_CHANNELS = 672
SEED = 2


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
    assert bn.num_features == N_CHANNELS
    orig_w = bn.weight.detach().clone()
    orig_b = bn.bias.detach().clone()

    def set_edit(channel=None, factor=1.0):
        with torch.no_grad():
            bn.weight.copy_(orig_w)
            bn.bias.copy_(orig_b)
            if channel is not None:
                bn.weight[channel] = orig_w[channel] * factor
                bn.bias[channel] = orig_b[channel] * factor

    def ap(ids):
        return run_eval(model, preprocess, coco, ids, device)[0]

    # draw N distinct (channel, factor) pairs
    rng = np.random.default_rng(SEED)
    pairs = set()
    while len(pairs) < N_CANDIDATES:
        pairs.add((int(rng.integers(N_CHANNELS)), FACTORS[int(rng.integers(len(FACTORS)))]))
    pairs = sorted(pairs)

    tune_ids = splits["tune"]
    set_edit(None)
    base_tune = ap(tune_ids)
    print(f"baseline tune AP = {base_tune:.4f}; {len(pairs)} random candidates", flush=True)

    done = {}
    if PARTIAL.exists():
        done = json.loads(PARTIAL.read_text())["results"]
        print(f"resuming: {len(done)} candidates done", flush=True)

    results = []
    for c, f in pairs:
        key = f"{c}:{f}"
        if key not in done:
            set_edit(c, f)
            done[key] = ap(tune_ids)
            PARTIAL.write_text(json.dumps({"base_tune": base_tune, "results": done}))
        results.append({"channel": c, "factor": f, "tune_AP": done[key],
                        "delta": done[key] - base_tune})

    deltas = np.array([r["delta"] for r in results])
    best = max(results, key=lambda r: r["delta"])
    print(f"\nrandom search: mean delta {deltas.mean():+.5f}  max {deltas.max():+.5f}  "
          f"min {deltas.min():+.5f}")
    print(f"best on tuning: channel {best['channel']} x{best['factor']} delta {best['delta']:+.5f}")

    # held-out, once, for the selected random edit
    test_ids = splits["test"]
    set_edit(None)
    base_test = ap(test_ids)
    set_edit(best["channel"], best["factor"])
    edited_test = ap(test_ids)
    set_edit(None)

    out = {
        "weights": str(weights), "base_tune": base_tune, "candidates": results,
        "summary": {"mean_delta": float(deltas.mean()), "max_delta": float(deltas.max()),
                    "min_delta": float(deltas.min())},
        "selected": best,
        "held_out_test": {"baseline_AP": base_test, "edited_AP": edited_test,
                          "delta": edited_test - base_test},
    }
    FINAL.write_text(json.dumps(out, indent=2))
    print(f"held-out test (run once): baseline {base_test:.4f} -> edited {edited_test:.4f} "
          f"(delta {edited_test - base_test:+.4f})")
    print(f"saved: {FINAL}")


if __name__ == "__main__":
    main()
