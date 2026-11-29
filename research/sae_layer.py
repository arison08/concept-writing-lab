"""Sparse autoencoder (SAE) on one backbone layer of the pretrained SSDLite detector.

Question: are there directions in this layer that are sparser and more single-concept than the
raw channels? If yes, superposition is present and the SAE directions are better units.

Layers (backbone source index in brackets): features.0 [0], features.1 [1], extra.0 [2].

Steps:
  1. Collect the layer's activations at every spatial location for TUNING images.
  2. Train a TopK SAE (each vector is reconstructed from its K strongest dictionary features)
     on 80% of the tuning images. Evaluate on the other 20%.
  3. Label every unit, both the raw channels and the SAE features, with the same dissection
     pipeline (IoU with COCO category masks at 40x40), and compare against a shift null.
  4. Controls: an SAE trained on Gaussian noise matched to each channel's mean and spread, and
     an SAE trained on data with each channel shuffled independently (same marginals, no joint
     structure). Real data should beat both on reconstruction.

Only tuning images are used. The held-out test split is never touched.

Usage:
  .venv/bin/python research/sae_layer.py --layer features.0
  .venv/bin/python research/sae_layer.py --layer features.1
  .venv/bin/python research/sae_layer.py --layer extra.0
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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
SOURCE = {"features.0": "0", "features.1": "1", "extra.0": "2"}
GRID = 40          # labelling resolution (activation maps and masks both resized to 40x40)
QUANTILE = 0.995
IOU_CUT = 0.04
SEED = 0


class TopKSAE(nn.Module):
    def __init__(self, c, m, k):
        super().__init__()
        self.k = k
        self.b_dec = nn.Parameter(torch.zeros(c))
        self.W_enc = nn.Parameter(torch.randn(c, m) * (1.0 / np.sqrt(c)))
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.randn(m, c) * (1.0 / np.sqrt(m)))
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=1)

    def encode(self, x):
        pre = (x - self.b_dec) @ self.W_enc + self.b_enc
        vals, idx = torch.topk(pre, self.k, dim=1)
        z = torch.zeros_like(pre)
        z.scatter_(1, idx, F.relu(vals))
        return z

    def forward(self, x):
        z = self.encode(x)
        return z @ self.W_dec + self.b_dec, z

    @torch.no_grad()
    def normalise_decoder(self):
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)


def train_sae(X, c, m, k, steps, lr, device, seed, resample_every=500):
    """Train a TopK SAE. Dead features are re-seeded every `resample_every` steps.

    A feature is dead if it did not fire in the last window. Dead features are re-initialised
    to directions of inputs that the current dictionary reconstructs worst (resampling, as in
    Bricken et al. 2023). Their encoder and decoder rows are replaced and their bias reset.
    """
    torch.manual_seed(seed)
    sae = TopKSAE(c, m, k).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    n = X.shape[0]
    fired = torch.zeros(m, device=device)
    n_resampled = 0
    for step in range(steps):
        idx = torch.randint(0, n, (4096,), device=device)
        xb = X[idx]
        recon, z = sae(xb)
        loss = F.mse_loss(recon, xb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sae.normalise_decoder()
        with torch.no_grad():
            fired += (z > 0).float().sum(0)
        if resample_every and (step + 1) % resample_every == 0 and step + 1 < steps:
            dead = torch.nonzero(fired == 0).flatten()
            if dead.numel() > 0:
                with torch.no_grad():
                    probe = X[torch.randint(0, n, (4096,), device=device)]
                    err = ((probe - sae(probe)[0]) ** 2).sum(1)
                    pick = torch.multinomial(err / err.sum(), dead.numel(), replacement=True)
                    direction = F.normalize(probe[pick] - sae.b_dec, dim=1)
                    sae.W_dec.data[dead] = direction
                    sae.W_enc.data[:, dead] = direction.T / np.sqrt(c)
                    sae.b_enc.data[dead] = 0.0
                n_resampled += int(dead.numel())
            fired.zero_()
    sae.n_resampled = n_resampled
    return sae


@torch.no_grad()
def explained_variance(sae, X):
    recon, _ = sae(X)
    resid = ((X - recon) ** 2).sum()
    total = ((X - X.mean(0)) ** 2).sum()
    return float(1 - resid / total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", default="features.0", choices=list(SOURCE))
    p.add_argument("--expansion", type=int, default=4, help="dictionary size = expansion x channels")
    p.add_argument("--k", type=int, default=16, help="active features per location")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--images", type=int, default=500)
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"][:args.images]
    n = len(ids)
    cats = coco.loadCats(coco.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_index = {c["id"]: k for k, c in enumerate(cats)}
    K = len(cats)
    src = SOURCE[args.layer]

    # ---- 1. collect activations and 40x40 maps --------------------------------
    vecs, grid = [], None
    gen = torch.Generator().manual_seed(SEED)
    with torch.no_grad():
        for start in range(0, n, 8):
            batch = ids[start:start + 8]
            imgs = []
            for iid in batch:
                info = coco.loadImgs(iid)[0]
                imgs.append(read_image(str(ROOT / "val2017" / info["file_name"]),
                                       mode=ImageReadMode.RGB).to(device).float() / 255.0)
            il, _ = model.transform(imgs)
            f = model.backbone(il.tensors)[src]           # (B, C, h, w)
            grid = tuple(f.shape[2:])
            vecs.append(f.permute(0, 2, 3, 1).reshape(f.shape[0], -1, f.shape[1]).cpu())
    V = torch.cat(vecs, 0)                                 # (N, L, C), kept on CPU
    C = V.shape[2]
    L = V.shape[1]
    print(f"{args.layer}: {C} channels, grid {grid}, {L} locations per image, {n} images", flush=True)

    # split by image: 80% train, 20% held-out for the SAE itself
    perm = torch.randperm(n, generator=gen)
    n_tr = int(0.8 * n)
    tr_img, ev_img = perm[:n_tr], perm[n_tr:]
    Xtr = V[tr_img].reshape(-1, C).float()
    Xev = V[ev_img].reshape(-1, C).float()
    mu = Xtr.mean(0)
    sd = Xtr.std()
    Xtr_n = ((Xtr - mu) / sd).to(device)
    Xev_n = ((Xev - mu) / sd).to(device)

    m = args.expansion * C
    k = args.k
    print(f"training SAE: dictionary {m}, k {k}, steps {args.steps}", flush=True)
    sae = train_sae(Xtr_n, C, m, k, args.steps, args.lr, device, SEED)
    ev_real = explained_variance(sae, Xev_n)
    with torch.no_grad():
        z = sae.encode(Xev_n)
        active = (z > 0).float()
        freq = active.mean(0).cpu().numpy()                # how often each feature fires
    dead = int((freq == 0).sum())

    # controls: Gaussian with matched marginals, and per-channel shuffled real data
    g = torch.randn_like(Xtr_n)
    gauss = train_sae(g, C, m, k, args.steps, args.lr, device, SEED)
    ev_gauss = explained_variance(gauss, Xev_n)
    del g, gauss
    torch.cuda.empty_cache()
    shuffled = Xtr_n.clone()
    for c in range(C):
        shuffled[:, c] = shuffled[torch.randperm(shuffled.shape[0], device=device), c]
    shuf = train_sae(shuffled, C, m, k, args.steps, args.lr, device, SEED)
    ev_shuf = explained_variance(shuf, Xev_n)
    del shuffled, shuf, Xtr_n, Xev_n
    torch.cuda.empty_cache()
    print(f"explained variance on held-out locations: real {ev_real:.3f}  "
          f"gaussian control {ev_gauss:.3f}  shuffled control {ev_shuf:.3f}", flush=True)

    # ---- 2. labels for channels and SAE features, same pipeline ----------------
    def channel_maps(i):
        """Raw channel maps for image i, at 40x40. (C, 40, 40)"""
        f = V[i].reshape(grid[0], grid[1], C).permute(2, 0, 1)[None]
        return F.interpolate(f, size=(GRID, GRID), mode="bilinear", align_corners=False)[0].to(device)

    @torch.no_grad()
    def sae_maps(i):
        """SAE feature maps for image i, at 40x40. (m, 40, 40), built one image at a time."""
        z = sae.encode(((V[i].float() - mu) / sd).to(device))           # (L, m)
        zm = z.reshape(grid[0], grid[1], m).permute(2, 0, 1)[None]
        return F.interpolate(zm, size=(GRID, GRID), mode="bilinear", align_corners=False)[0]

    def category_masks(iid):
        M = torch.zeros(K, GRID, GRID)
        for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
            mm = torch.from_numpy(coco.annToMask(ann)).float()[None, None]
            mm = F.interpolate(mm, size=(GRID, GRID), mode="area")[0, 0] > 0.5
            M[cat_index[ann["category_id"]]] = torch.maximum(M[cat_index[ann["category_id"]]], mm.float())
        return M.reshape(K, -1).to(device)

    def label_units(get_maps):
        """get_maps(i) -> (U, 40, 40) for image i. Returns best IoU, best category, shift-null IoU."""
        U = get_maps(0).shape[0]
        # threshold sample: 2000 random pixels from each of 40 images (keeps GPU memory small)
        picks = []
        for i in range(min(40, n)):
            mp = get_maps(i).reshape(U, -1)
            sel = torch.randint(0, mp.shape[1], (2000,), generator=gen).to(device)
            picks.append(mp[:, sel])
        sample = torch.cat(picks, 1)
        T = torch.tensor([torch.quantile(sample[u].float(), QUANTILE).item() for u in range(U)],
                         device=device)
        del picks, sample
        I = torch.zeros(U, K, dtype=torch.float64, device=device)
        Un = torch.zeros(U, K, dtype=torch.float64, device=device)
        Is = torch.zeros(U, K, dtype=torch.float64, device=device)
        Us = torch.zeros(U, K, dtype=torch.float64, device=device)
        for i in range(n):
            Bm = (get_maps(i) > T[:, None, None]).float()
            B = Bm.reshape(U, -1)
            dy, dx = (int(v) for v in np.random.default_rng(i).integers(-GRID // 2, GRID // 2, size=2))
            Bs = torch.roll(Bm, shifts=(dy, dx), dims=(1, 2)).reshape(U, -1)
            M = category_masks(ids[i])
            inter = B @ M.T
            I += inter.double()
            Un += (B.sum(1)[:, None] + M.sum(1)[None, :] - inter).double()
            inter_s = Bs @ M.T
            Is += inter_s.double()
            Us += (Bs.sum(1)[:, None] + M.sum(1)[None, :] - inter_s).double()
        iou = (I / Un.clamp(min=1)).cpu().numpy()
        iou_s = (Is / Us.clamp(min=1)).cpu().numpy()
        best = iou.argmax(1)
        return iou.max(1), best, iou_s.max(1)

    print("labelling channels and SAE features...", flush=True)
    ch_best, ch_cat, ch_null = label_units(channel_maps)
    sae_best, sae_cat, sae_null = label_units(sae_maps)
    null_thr = float(np.percentile(np.concatenate([ch_null, sae_null]), 95))

    def summarise(best, cat, null, freq_arr=None):
        sig = best > null_thr
        out = {
            "units": int(len(best)),
            "above_shift_null_95pct": int(sig.sum()),
            "above_fixed_cut_0.04": int((best >= IOU_CUT).sum()),
            "median_best_iou": float(np.median(best)),
            "top_units": [{"unit": int(u), "label": cat_names[cat[u]], "iou": float(best[u])}
                          for u in np.argsort(-best)[:10]],
        }
        if freq_arr is not None:
            live = freq_arr > 0
            out["never_active"] = int((~live).sum())
            out["live_units"] = int(live.sum())
            out["above_null_among_live"] = int((sig & live).sum())
            out["above_0.04_among_live"] = int(((best >= IOU_CUT) & live).sum())
            out["median_best_iou_among_live"] = float(np.median(best[live])) if live.any() else None
        return out

    result = {
        "layer": args.layer, "weights": str(weights), "images": n, "grid": list(grid),
        "channels": C, "dictionary": m, "k": k, "steps": args.steps,
        "explained_variance_heldout": {"real": ev_real, "gaussian_control": ev_gauss,
                                       "shuffled_control": ev_shuf},
        "dead_feature_resampling": {"enabled": True, "every_steps": 500,
                                    "features_resampled": getattr(sae, "n_resampled", 0)},
        "null_threshold_95pct": null_thr,
        "channels_summary": summarise(ch_best, ch_cat, ch_null),
        "sae_summary": summarise(sae_best, sae_cat, sae_null, freq),
    }
    tag = args.layer.replace(".", "")
    (OUT / f"sae_{tag}.json").write_text(json.dumps(result, indent=2))
    torch.save({"state": sae.state_dict(), "mu": mu, "sd": sd, "k": k, "m": m, "C": C},
               OUT / f"sae_{tag}.pt")
    print(json.dumps({k_: v for k_, v in result.items() if k_ != "channels_summary"
                      and k_ != "sae_summary"}, indent=2))
    for name in ["channels_summary", "sae_summary"]:
        s = result[name]
        print(f"{name}: units {s['units']}  above null {s['above_shift_null_95pct']}  "
              f"above 0.04 {s['above_fixed_cut_0.04']}  median best IoU {s['median_best_iou']:.3f}")
    print(f"saved: {OUT / f'sae_{tag}.json'}")


if __name__ == "__main__":
    main()
