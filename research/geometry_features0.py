"""First measurement of how features.0 represents pictures: sparse signals or a dense shared code?

Uses 100 TUNING images. Each image gives 20x20 = 400 spatial vectors of 672 channel activations.
Measures:
  1. Sparsity per location: how many channels carry most of the energy at a spot
     (Hoyer sparsity, 0 = dense, 1 = one channel only).
  2. Sparsity per channel: how spiky each channel is across space and images (Hoyer).
  3. Dimensionality: how many principal components explain 90% and 99% of the variance.
  4. Redundancy: how many channel pairs are strongly correlated (|r| > 0.8).

Interpretation (rough, to be tested, not final):
  - High per-location sparsity + few components => the layer is a sparse code of separate signals.
  - Low per-location sparsity + many correlated pairs => a dense, shared code (superposition-like).

Usage:
  .venv/bin/python research/geometry_features0.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from pycocotools.coco import COCO

sys.path.insert(0, str(Path(__file__).parent.parent / "detector"))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
N_IMAGES = 100


def hoyer(x):
    """Hoyer sparsity of each row of a non-negative-ish matrix (rows = vectors)."""
    a = np.abs(x)
    n = a.shape[1]
    l1 = a.sum(1)
    l2 = np.sqrt((a ** 2).sum(1)) + 1e-12
    return (np.sqrt(n) - l1 / l2) / (np.sqrt(n) - 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"][:N_IMAGES]

    feats = []
    with torch.no_grad():
        for start in range(0, len(ids), 8):
            batch = ids[start:start + 8]
            imgs = []
            for iid in batch:
                info = coco.loadImgs(iid)[0]
                imgs.append(read_image(str(ROOT / "val2017" / info["file_name"]),
                                       mode=ImageReadMode.RGB).to(device).float() / 255.0)
            il, _ = model.transform(imgs)
            f = model.backbone(il.tensors)["0"]        # (B, 672, 20, 20), features.0 output
            feats.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).cpu().numpy())
    X = np.concatenate(feats, 0).astype(np.float64)    # (N*400, 672)
    print(f"vectors: {X.shape[0]}  channels: {X.shape[1]}", flush=True)

    # 1. per-location sparsity
    loc_hoyer = hoyer(X)
    # 2. per-channel sparsity (each channel's values over all locations)
    chan_hoyer = hoyer(X.T)
    # 3. dimensionality via PCA on centred activations
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc[::4], full_matrices=False)[1]  # subsample rows for speed
    var = s ** 2 / (s ** 2).sum()
    cum = np.cumsum(var)
    k90 = int(np.searchsorted(cum, 0.90) + 1)
    k99 = int(np.searchsorted(cum, 0.99) + 1)
    # 4. redundancy: channel correlations
    sd = Xc.std(0) + 1e-9
    corr = (Xc.T @ Xc) / (Xc.shape[0] * np.outer(sd, sd))
    iu = np.triu_indices_from(corr, k=1)
    absr = np.abs(corr[iu])
    pairs_08 = int((absr > 0.8).sum())

    result = {
        "weights": str(weights), "images": len(ids), "vectors": int(X.shape[0]),
        "channels": int(X.shape[1]),
        "per_location_hoyer": {"median": float(np.median(loc_hoyer)),
                               "p10": float(np.percentile(loc_hoyer, 10)),
                               "p90": float(np.percentile(loc_hoyer, 90))},
        "per_channel_hoyer": {"median": float(np.median(chan_hoyer)),
                              "p10": float(np.percentile(chan_hoyer, 10)),
                              "p90": float(np.percentile(chan_hoyer, 90))},
        "components_for_90pct": k90, "components_for_99pct": k99,
        "channel_pairs_total": int(len(absr)),
        "channel_pairs_abs_corr_gt_0.8": pairs_08,
        "median_abs_corr": float(np.median(absr)),
    }
    (OUT / "geometry_features0.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
