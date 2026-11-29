"""Which backbone inputs drive channel 229's active-minus-inactive difference, before the backbone nonlinearity?

Verified module layout (features.0): ... -> features.0[:-1] (112 channels, 20 x 20)
  -> features.0[-1] = Conv2d 1x1 (672 <- 112, no bias) -> BatchNorm2d -> Hardswish  (the BACKBONE nonlinearity)
The regression head's ReLU6 (after its depthwise conv and BatchNorm) is a different, later gate.

Reconstruction (no assumptions beyond the layout above):
  z_j  = s_j * (W_j . x_in) + (beta_j - s_j * mean_j), s_j = gamma_j / sqrt(var_j + eps), W = conv weight
  post = Hardswish(z)
Verified against the real features.0 output for every channel and cell (max abs error reported).

Matched discovery pairs: the same far-background, discovery-only pairs as research/patch_decomposition.py
(imported from far_background_cues). Validation is not read.

For each pair (a, b) at channel 229:
  dz      = z_a - z_b (exact; the bias cancels), and dz = sum_j dC_j with dC_j = s_229 * W_229j * (x_a,j - x_b,j)
  dpost   = Hardswish(z_a) - Hardswish(z_b) (exact); nonlinearity-adjusted contributors use the mean slope
            of Hardswish over the two cells: dpost ~= slope * dz
Reported: signed contributions (before and after the nonlinearity), top contributors per pair, whether the
same inputs dominate across images, the sign-flip rate of the nonlinearity, and the relation between the
change in the 3 x 3 patch mean (what the regression depthwise sees) and the change at the centre cell.

Crops: random and counterexample pairs, with the two context crops and the activation maps of the top two
input channels (20 x 20 map, upscaled) for the active and inactive cells. Counterexamples are pairs where the
top pre-nonlinearity contributor opposes the total difference. Totals and saved panels are reported separately.

Usage (run one at a time):
  .venv/bin/python research/backbone_contributors.py --source research/audit/boundary_preference_smoke2.json --tag smoke
  .venv/bin/python research/backbone_contributors.py --source research/audit/boundary_preference_pilot.json --tag pilot
"""
import argparse
import contextlib
import io
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
CROPS = AUDIT / "backbone_contributor_crops"
CHANNEL = 229
CELL = 16
INPUT = 320
TOP_K = 5
N_RANDOM = 4
N_COUNTER = 3


def hardswish_slope(z):
    return np.where(z < -3, 0.0, np.where(z > 3, 1.0, (2 * z + 3) / 6))


def hardswish(z):
    return z * np.clip(z + 3, 0, 6) / 6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""
    crop_dir = CROPS / (args.tag or "run")
    crop_dir.mkdir(parents=True, exist_ok=True)

    src = json.loads(Path(args.source).read_text())
    recs = [r for r in src["records"] if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]
    img_ids = sorted({r["image_id"] for r in recs})
    shuffled = list(img_ids)
    random.Random(fb.SEED).shuffle(shuffled)
    disc_ids = set(shuffled[:math.ceil(len(shuffled) / 2)])

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    block = model.backbone.features[0]
    last = block[-1]
    conv, bn, act = last[0], last[1], last[2]
    assert isinstance(conv, torch.nn.Conv2d) and conv.kernel_size == (1, 1) and conv.bias is None
    assert isinstance(bn, torch.nn.BatchNorm2d) and isinstance(act, torch.nn.Hardswish)
    C_in = conv.in_channels
    with torch.no_grad():
        s = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).numpy().astype(np.float64)
        W = (conv.weight[:, :, 0, 0].numpy().astype(np.float64) * s[:, None])          # folded (672, 112)
        b_eff = (bn.bias - torch.from_numpy(s).float() * bn.running_mean).numpy().astype(np.float64)

    by_img = {}
    for r in recs:
        if r["image_id"] in disc_ids:
            by_img.setdefault(r["image_id"], []).append(r)

    layout_err = []
    pairs_out = []
    crop_inputs = {}
    for iid in sorted(by_img):
        img = fb.image_tensor(model, coco, iid)
        il, _ = model.transform([img])
        with torch.no_grad():
            x_in = block[:-1](il.tensors)[0].numpy().astype(np.float64)        # (112, 20, 20)
            full = block(il.tensors)[0].numpy().astype(np.float64)               # (672, 20, 20), real output
        z_all = np.einsum("oi,ihw->ohw", W, x_in) + b_eff[:, None, None]
        recon = hardswish(z_all)
        layout_err.append(float(np.abs(recon - full).max()))
        cells = []
        for r in by_img[iid]:
            rr, cc = r["cell"]
            cy = min(INPUT - 1, int(round(rr * CELL + CELL / 2)))
            cx = min(INPUT - 1, int(round(cc * CELL + CELL / 2)))
            border = float(min(cx, cy, INPUT - 1 - cx, INPUT - 1 - cy))
            cells.append({"image_id": iid, "cell": [rr, cc], "d": r["d"], "border": border,
                          "active": r["active"], "pre_head": r["pre"]})
        act_c = [c for c in cells if c["active"]]
        ina_c = [c for c in cells if not c["active"]]
        matched, _ = fb.match_pairs(act_c, ina_c)
        crop_inputs[iid] = (img, x_in, z_all, full)
        for a, bcell in matched:
            ra, ca = a["cell"]
            rb, cb = bcell["cell"]
            za = float(z_all[CHANNEL, ra, ca])
            zb = float(z_all[CHANNEL, rb, cb])
            ca_vec = W[CHANNEL] * x_in[:, ra, ca]
            cb_vec = W[CHANNEL] * x_in[:, rb, cb]
            dC = ca_vec - cb_vec
            # 3x3 patch mean of the real features.0 output for channel 229 (what the regression depthwise sees)
            def patch_mean(rr, cc):
                pad = np.pad(full[CHANNEL], 1)
                return float(pad[rr:rr + 3, cc:cc + 3].mean())
            pairs_out.append({
                "image_id": iid, "active_cell": [ra, ca], "inactive_cell": [rb, cb],
                "z_a": za, "z_b": zb, "dz": za - zb, "dz_from_contrib_sum": float(dC.sum()),
                "dpost": float(hardswish(np.array(za)) - hardswish(np.array(zb))),
                "slope": float((hardswish_slope(np.array(za)) + hardswish_slope(np.array(zb))) / 2),
                "dC": dC.tolist(),
                "dpatch_mean": patch_mean(ra, ca) - patch_mean(rb, cb),
                "dpost_center": float(full[CHANNEL, ra, ca] - full[CHANNEL, rb, cb]),
            })

    n_pairs = len(pairs_out)
    layout_max = max(layout_err) if layout_err else float("nan")
    recon_checks = [abs(p_["dz"] - p_["dz_from_contrib_sum"]) for p_ in pairs_out]
    dz = np.array([p_["dz"] for p_ in pairs_out])
    dpost = np.array([p_["dpost"] for p_ in pairs_out])
    flip = float(np.mean(np.sign(dz) != np.sign(dpost))) if n_pairs else None
    slopes = np.array([p_["slope"] for p_ in pairs_out])
    dC_mat = np.array([p_["dC"] for p_ in pairs_out]) if n_pairs else np.zeros((0, C_in))
    dC_adj = dC_mat * slopes[:, None] if n_pairs else dC_mat

    def top_k_per_pair(mat):
        idx = np.argsort(-np.abs(mat), axis=1)[:, :TOP_K] if len(mat) else np.zeros((0, TOP_K), int)
        return idx

    top_pre = top_k_per_pair(dC_mat)
    top_post = top_k_per_pair(dC_adj)
    # dominance across images: mean contributor change per image
    per_image = {}
    for iid in sorted({p_["image_id"] for p_ in pairs_out}):
        sel = [i for i, p_ in enumerate(pairs_out) if p_["image_id"] == iid]
        mean_pre = dC_mat[sel].mean(axis=0)
        mean_post = dC_adj[sel].mean(axis=0)
        top = np.argsort(-np.abs(mean_pre))[:TOP_K]
        per_image[str(iid)] = {"pairs": len(sel), "mean_dz": float(dz[sel].mean()),
                               "top_pre_inputs": [{"input": int(j), "mean_contrib": float(mean_pre[j])} for j in top],
                               "top_post_inputs": [{"input": int(j), "mean_contrib": float(mean_post[j])}
                                                   for j in np.argsort(-np.abs(mean_post))[:TOP_K]]}
    freq = {}
    for v in per_image.values():
        for e in v["top_pre_inputs"]:
            freq.setdefault(e["input"], []).append(np.sign(e["mean_contrib"]))
    consistent = sorted(((j, len(sg), float(np.mean(np.array(sg) == np.sign(np.mean(sg))))) for j, sg in freq.items()),
                        key=lambda t: (-t[1], -t[2]))[:10]

    # relation to the 3x3 patch mean
    dpm = np.array([p_["dpatch_mean"] for p_ in pairs_out]) if n_pairs else np.array([])
    dpc = np.array([p_["dpost_center"] for p_ in pairs_out]) if n_pairs else np.array([])
    corr_pm_center = float(np.corrcoef(dpm, dpc)[0, 1]) if n_pairs > 2 else None
    corr_dz_dpost = float(np.corrcoef(dz, dpost)[0, 1]) if n_pairs > 2 else None

    # counterexamples: top pre-nonlinearity input opposes the total dz
    opp = []
    for i, p_ in enumerate(pairs_out):
        j = int(top_pre[i][0])
        if np.sign(dC_mat[i, j]) != np.sign(dz[i]):
            opp.append(i)
    rng = random.Random(fb.SEED)
    rand_idx = rng.sample(range(n_pairs), min(N_RANDOM, n_pairs))
    counter_idx = opp[:N_COUNTER]
    for label, idxs in [("random", rand_idx), ("counterexample", counter_idx)]:
        for jj, i in enumerate(idxs):
            p_ = pairs_out[i]
            panel = build_panel(p_, crop_inputs, top_pre[i], label)
            panel.save(crop_dir / f"{label}_{jj}_img{p_['image_id']}.png")

    out = {"source": args.source, "channel": CHANNEL, "layout": {"input_channels": C_in, "conv_kernel": [1, 1],
           "bias": False, "bn": "BatchNorm2d", "backbone_nonlinearity": "Hardswish"},
           "layout_max_abs_error": layout_max,
           "dz_identity_max_error": float(max(recon_checks)) if recon_checks else None,
           "pairs": n_pairs, "nonlinearity_sign_flip_rate": flip,
           "corr_dz_vs_dpost": corr_dz_dpost, "corr_dpatch_mean_vs_dpost_center": corr_pm_center,
           "contradicting_pairs_total": len(opp), "contradicting_panels_saved": len(counter_idx),
           "consistent_top_inputs": [{"input": j, "images_in_top5": n, "same_sign_share": sh}
                                     for j, n, sh in consistent],
           "per_image": per_image}
    jf = AUDIT / f"backbone_contributors{tag}.json"
    jf.write_text(json.dumps(out, indent=2))

    md = [f"# Backbone contributors to channel 229, discovery pairs: {args.tag or 'run'}", "",
          f"Layout verified: features.0[-1] = Conv2d 1x1 ({C_in} -> 672, no bias) + BatchNorm2d + Hardswish.",
          f"Reconstruction vs real features.0 output, max abs error {layout_max:.2e}.",
          f"dz identity (sum of contributions vs logged difference), max error {out['dz_identity_max_error']}.",
          f"Pairs: {n_pairs}. Sign flip rate of the Hardswish (dz vs dpost): {flip}.",
          f"Correlation dz vs dpost: {corr_dz_dpost}. Correlation patch-mean change vs centre change: {corr_pm_center}.", "",
          "Inputs most often in the top five across images (pre-nonlinearity):", "",
          "| input | images in top 5 | same-sign share |", "|---|---|---|"]
    for e in out["consistent_top_inputs"]:
        md.append(f"| {e['input']} | {e['images_in_top5']} | {e['same_sign_share']:.2f} |")
    md += ["", "Per image (mean dz and top pre-nonlinearity inputs):", ""]
    for img_id, v in per_image.items():
        tops = ", ".join(f"{e['input']} ({e['mean_contrib']:+.3f})" for e in v["top_pre_inputs"])
        md.append(f"- image {img_id}: {v['pairs']} pairs, mean dz {v['mean_dz']:+.3f}; top inputs {tops}")
    md += ["", f"Contradicting pairs (top pre-nonlinearity input opposes dz): {len(opp)} of {n_pairs}; "
           f"panels saved for {len(counter_idx)}.", f"Crops: {crop_dir}."]
    mf = AUDIT / f"backbone_contributors{tag}_summary.md"
    mf.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


def build_panel(p_, crop_inputs, top_inputs, label):
    out = Image.new("RGB", (2 * 230 + 10, 300), (255, 255, 255))
    d = ImageDraw.Draw(out)
    for col, key in enumerate(["active", "inactive"]):
        iid = p_["image_id"]
        r, c = p_["active_cell"] if key == "active" else p_["inactive_cell"]
        img, x_in, z_all, full = crop_inputs[iid]
        arr = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        cy, cx = r * CELL + CELL // 2, c * CELL + CELL // 2
        y0 = max(0, min(INPUT - 64, cy - 32))
        x0 = max(0, min(INPUT - 64, cx - 32))
        ctx = Image.fromarray(arr[y0:y0 + 64, x0:x0 + 64]).resize((110, 110), Image.NEAREST)
        ox = col * 240
        out.paste(ctx, (ox, 26))
        d.text((ox, 2), f"{key} cell {r},{c}  z={z_all[CHANNEL, r, c]:+.3f}", fill=(0, 0, 0))
        for k_i, j in enumerate(top_inputs[:2]):
            amap = x_in[int(j)]
            norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-9)
            tile = Image.fromarray((norm * 255).astype(np.uint8)).resize((70, 70), Image.NEAREST)
            px = ox + 120 + k_i * 60
            out.paste(tile.convert("RGB"), (px, 26))
            d.text((px, 100), f"in {int(j)}", fill=(0, 0, 0))
            d.text((px, 114), f"x={x_in[int(j), r, c]:+.2f}", fill=(0, 0, 0))
    d.text((2, 130), f"{label}: dz={p_['dz']:+.3f}  dpost={p_['dpost']:+.3f}  slope={p_['slope']:.2f}", fill=(0, 0, 0))
    d.text((2, 146), "left: 64 px context; right: activation maps of the top-2 pre-nonlinearity inputs", fill=(0, 0, 0))
    d.text((2, 162), "top inputs: " + ", ".join(f"{int(j)} (dC {p_['dC'][int(j)]:+.3f})" for j in top_inputs[:3]), fill=(0, 0, 0))
    return out


if __name__ == "__main__":
    main()
