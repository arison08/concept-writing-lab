"""Pairwise interaction test on features.0 channels (idea from Balestriero et al., 2026:
the effect of one change is additive only if it does not depend on the other change).

For channels i and j:
  single_i, single_j : AP loss when each is zeroed alone (taken from the sweep, same tuning split)
  joint_ij           : AP loss when both are zeroed together, measured here
  interaction_ij     : joint_ij - (single_i + single_j)
    ~0       -> the two channels contribute additively
    negative -> joint loss is smaller than the sum: they do overlapping jobs (redundant)
    positive -> joint loss is larger than the sum: they support each other

Control: random pairs of low-ranked channels (ranks 100-671 in the sweep), whose interactions show
what "unrelated" pairs look like.

Only tuning images are used. The held-out split is never touched.

Usage:
  .venv/bin/python research/pairwise_interaction.py
"""
import contextlib
import io
import itertools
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
SWEEP = DET / "results/features0_sweep_tune.json"
TOP = 10
CONTROL_PAIRS = 10
SEED = 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    tune = make_split(coco, 500, 1000, 0)["tune"]

    block = model.backbone.features[0]
    C = 672
    state = {"mask": None}

    def apply_mask(m, i, o):
        return o * state["mask"].view(1, -1, 1, 1)

    block.register_forward_hook(apply_mask)

    def ap(zeroed):
        m = torch.ones(C, device=device)
        if zeroed:
            m[list(zeroed)] = 0.0
        state["mask"] = m
        return run_eval(model, preprocess, coco, tune, device)[0]

    base = ap([])
    sweep = json.loads(SWEEP.read_text())
    ranking = sweep["ranking"]
    rank_of = {r["channel"]: k for k, r in enumerate(ranking)}
    single = {r["channel"]: r["drop"] for r in ranking}
    print(f"baseline tune AP {base:.4f}", flush=True)

    top = [r["channel"] for r in ranking[:TOP]]
    rows = []
    for a, b in itertools.combinations(top, 2):
        joint = base - ap([a, b])
        inter = joint - (single[a] + single[b])
        rows.append({"group": "top", "pair": [a, b], "single_sum": single[a] + single[b],
                     "joint_drop": joint, "interaction": inter})
        print(f"top  ({a:>3},{b:>3})  singles {single[a] + single[b]:+.4f}  joint {joint:+.4f}  "
              f"interaction {inter:+.4f}", flush=True)

    rng = np.random.default_rng(SEED)
    low = [r["channel"] for r in ranking[100:]]
    for _ in range(CONTROL_PAIRS):
        a, b = (int(x) for x in rng.choice(low, size=2, replace=False))
        joint = base - ap([a, b])
        inter = joint - (single[a] + single[b])
        rows.append({"group": "control", "pair": [a, b], "single_sum": single[a] + single[b],
                     "joint_drop": joint, "interaction": inter})
        print(f"ctrl ({a:>3},{b:>3})  singles {single[a] + single[b]:+.4f}  joint {joint:+.4f}  "
              f"interaction {inter:+.4f}", flush=True)

    summary = {}
    for g in ["top", "control"]:
        vals = np.array([r["interaction"] for r in rows if r["group"] == g])
        summary[g] = {"n": int(len(vals)), "median_interaction": float(np.median(vals)),
                      "mean_abs_interaction": float(np.mean(np.abs(vals))),
                      "negative_share": float(np.mean(vals < 0))}
    print("\nsummary (interaction = joint loss - sum of single losses):")
    for g, s in summary.items():
        print(f"  {g:<8} n={s['n']}  median {s['median_interaction']:+.4f}  "
              f"mean |interaction| {s['mean_abs_interaction']:.4f}  "
              f"share negative {s['negative_share']:.2f}")

    result = {"weights": str(weights), "split": "tune", "baseline_AP": base,
              "top_channels": top, "rows": rows, "summary": summary}
    out_file = OUT / "pairwise_interaction_tune.json"
    out_file.write_text(json.dumps(result, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
