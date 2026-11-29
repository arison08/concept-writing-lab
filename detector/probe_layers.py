"""Linear probes on the backbone layers of the pretrained SSDLite detector.

For each hooked layer, this asks: can a simple linear classifier read a fact
about the image from that layer's activations?

Tasks (image-level, on the TUNING split only; the held-out split is never used):
  person   : does the image contain a person?
  small    : does the image contain an object with area < 32*32 px?
  category : which of the 20 most common categories are present? (multi-label)

Each probe is trained on 80% of the tuning images and scored (ROC AUC) on the
other 20%. A control probe is trained on label-shuffled data; a good probe
should beat its control by a clear margin.

Layer features are the per-channel spatial MEAN and MAX (2*C numbers per layer).
Pooling drops where things are, so these probes test "is it present", not "where".

Also reports "constant channels": channels whose activation does not change
across images at all (a stricter dead-channel check than the baseline's).

Usage:
  .venv/bin/python detector/probe_layers.py
"""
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

sys.path.insert(0, str(Path(__file__).parent))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
PERSON_ID = 1
SMALL_AREA = 32 * 32
TOP_K = 20
SEED = 0


def auc(y, s):
    """ROC AUC via the rank statistic. Returns nan if one class is missing."""
    y = np.asarray(y, dtype=bool)
    s = np.asarray(s, dtype=float)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    ranks = np.empty(len(s))
    ranks[np.argsort(s)] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def fit_logreg(Xtr, Ytr, Xva, wd=1e-3, steps=400, lr=0.05):
    """Multi-output logistic regression (one column per label), full-batch Adam."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    Xva = torch.tensor((Xva - mu) / sd, dtype=torch.float32)
    Ytr = torch.tensor(Ytr, dtype=torch.float32)
    W = torch.zeros(Xtr.shape[1], Ytr.shape[1], requires_grad=True)
    b = torch.zeros(Ytr.shape[1], requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(Xtr @ W + b, Ytr) + wd * (W ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(Xva @ W + b).numpy()


def mean_auc(Y, P):
    """Average AUC over label columns that have both classes in the eval split."""
    vals = [auc(Y[:, j], P[:, j]) for j in range(Y.shape[1])]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    preprocess = weights.transforms()

    coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    img_ids = make_split(coco, 500, 1000, SEED)["tune"]  # tuning split only

    # ---- labels -------------------------------------------------------------
    cat_counts = {}
    per_img_cats = {}
    labels_person, labels_small = [], []
    for iid in img_ids:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid))
        cats = {a["category_id"] for a in anns}
        per_img_cats[iid] = cats
        labels_person.append(PERSON_ID in cats)
        labels_small.append(any(a["area"] < SMALL_AREA for a in anns))
        for c in cats:
            cat_counts[c] = cat_counts.get(c, 0) + 1
    top_cats = [c for c, _ in sorted(cat_counts.items(), key=lambda kv: -kv[1])[:TOP_K]]
    labels_cat = np.array([[c in per_img_cats[iid] for c in top_cats] for iid in img_ids])
    y_person = np.array(labels_person)
    y_small = np.array(labels_small)

    # ---- hooks: per-layer spatial mean and max ------------------------------
    feats = {}
    cur = {}

    def make_hook(name):
        def hook(_m, _i, outp):
            cur[name] = torch.cat([outp.mean((2, 3)), outp.amax((2, 3))], dim=1)
        return hook

    names = []
    handles = []
    for i, blk in enumerate(model.backbone.features):
        n = f"backbone.features.{i}"
        names.append(n)
        handles.append(blk.register_forward_hook(make_hook(n)))
    for i, blk in enumerate(model.backbone.extra):
        n = f"backbone.extra.{i}"
        names.append(n)
        handles.append(blk.register_forward_hook(make_hook(n)))
    for n in names:
        feats[n] = []

    # ---- extraction -----------------------------------------------------------
    with torch.no_grad():
        for start in range(0, len(img_ids), 8):
            batch_ids = img_ids[start:start + 8]
            imgs = [preprocess(read_image(str(ROOT / "val2017" / coco.loadImgs(i)[0]["file_name"]),
                                          mode=ImageReadMode.RGB).to(device)) for i in batch_ids]
            model(imgs)
            for n in names:
                feats[n].append(cur[n].cpu().numpy())
    for h in handles:
        h.remove()

    # ---- probes -------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(img_ids))
    n_tr = int(0.8 * len(img_ids))
    tr, va = perm[:n_tr], perm[n_tr:]

    shuffled = rng.permutation(len(img_ids))  # control: labels reassigned to other images
    results = {}
    for n in names:
        X = np.concatenate(feats[n], axis=0)  # (N, 2C)
        C = X.shape[1] // 2
        # constant channels: mean activation identical across all images
        chan_mean = X[:, :C]
        const = int((chan_mean.std(0) < 1e-6).sum())

        entry = {"channels": C, "constant_channels": const}
        for task, (y, is_multi) in {
            "person": (y_person.reshape(-1, 1), False),
            "small": (y_small.reshape(-1, 1), False),
            "category": (labels_cat, True),
        }.items():
            P = fit_logreg(X[tr], y[tr], X[va])
            score = mean_auc(y[va], P) if is_multi else auc(y[va, 0], P[:, 0])
            Pc = fit_logreg(X[tr], y[shuffled][tr], X[va])
            Yc = y[shuffled][va]
            control = mean_auc(Yc, Pc) if is_multi else auc(Yc[:, 0], Pc[:, 0])
            entry[task] = {"val_auc": round(score, 4), "control_auc": round(control, 4)}
        results[n] = entry

    out = {
        "weights": str(weights),
        "split": "tune",
        "n_images": len(img_ids),
        "n_train": int(n_tr),
        "n_val": int(len(va)),
        "top_categories": top_cats,
        "layers": results,
    }
    (OUT / "probes_tune.json").write_text(json.dumps(out, indent=2))

    print(f"{'layer':<22}{'C':>5}{'const':>7}{'person':>10}{'(ctrl)':>9}{'small':>10}{'(ctrl)':>9}{'cat':>10}{'(ctrl)':>9}")
    for n, e in results.items():
        print(f"{n:<22}{e['channels']:>5}{e['constant_channels']:>7}"
              f"{e['person']['val_auc']:>10.3f}{e['person']['control_auc']:>9.3f}"
              f"{e['small']['val_auc']:>10.3f}{e['small']['control_auc']:>9.3f}"
              f"{e['category']['val_auc']:>10.3f}{e['category']['control_auc']:>9.3f}")
    print(f"saved: {OUT / 'probes_tune.json'}")


if __name__ == "__main__":
    main()
