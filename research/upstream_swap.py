"""Causal upstream swap: do inputs 53 and 72 drive channel 229's gate and the type-5 dw/dh offsets?

Discovery only. Pairs are the far-background, discovery-split matched pairs (as in patch_decomposition.py and
backbone_contributors.py). Validation is not read.

Pipeline, traced explicitly for every configuration:
  x (112 x 20 x 20)  = features.0[:-1] output (projection inputs)
  z_bb = Wf x + bf   ; feat0 = Hardswish(z_bb)                      (backbone pointwise projection + BN + Hardswish)
  h    = BN_head(depthwise3x3(feat0))  ; gate = h[229]              (regression-head gate, pre-ReLU6)
  post = ReLU6(h) ; out = pointwise(post)                           (head output, 24 = 6 anchors x dx,dy,dw,dh)
  type-5 dw, dh at the recipient cell = out[20 + 2], out[20 + 3]

Swap: in the padded input (zero border, as the convolution pads), the 3 x 3 window of input channels
{53}, {72} or {53, 72} (or the control channels) around the RECIPIENT cell is replaced by the window of the
DONOR cell in the same image. Border windows use the same zero padding on both sides, so padding is unchanged.
Two donor directions:
  into_inactive : recipient = inactive cell, donor = active cell   (expected: gate rises, dw/dh rise)
  into_active   : recipient = active cell,   donor = inactive cell (expected: gate falls, dw/dh fall)

Checks before any effect is read:
  - identity swap (donor = recipient) changes nothing (max abs change reported)
  - unswapped gate and offsets match the real model head (max abs error reported)
  - reconstructed features.0 match the real features.0 output (max abs error reported)

Controls: for each target input, a control input with the nearest projection-weight magnitude |Wf[229, j]|
(log distance) and similar mean window-difference magnitude, chosen once on discovery pairs, not used in
the target sets. Matched magnitudes are reported.

Uncertainty: per-pair effects are averaged within image; images are resampled with replacement
(2000 resamples) for each configuration, and for the target-minus-control contrast.

Usage (run one at a time):
  .venv/bin/python research/upstream_swap.py --source research/audit/boundary_preference_smoke2.json --tag smoke
  .venv/bin/python research/upstream_swap.py --source research/audit/boundary_preference_pilot.json --tag pilot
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
from pycocotools.coco import COCO
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402

COCO_ROOT = Path.home() / "data/coco"
AUDIT = Path(__file__).parent / "audit"
CH = 229
TARGETS = [53, 72]
ANCHOR_TYPE = 5
CELL = 16
INPUT = 320
N_BOOT = 2000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--tag", default="")
    args = p.parse_args()
    torch.set_num_threads(4)
    AUDIT.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    src = json.loads(Path(args.source).read_text())
    recs = [r for r in src["records"] if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]
    img_ids = sorted({r["image_id"] for r in recs})
    shuffled = list(img_ids)
    random.Random(fb.SEED).shuffle(shuffled)
    disc_ids = set(shuffled[:math.ceil(len(shuffled) / 2)])
    by_img = {}
    for r in recs:
        if r["image_id"] in disc_ids:
            by_img.setdefault(r["image_id"], []).append(r)

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))

    block = model.backbone.features[0]
    proj, bn1 = block[-1][0], block[-1][1]
    head_seq = model.head.regression_head.module_list[0]
    dw_h, bn_h = head_seq[0][0], head_seq[0][1]
    pw_h = head_seq[1]
    with torch.no_grad():
        s1 = bn1.weight / torch.sqrt(bn1.running_var + bn1.eps)
        Wf = proj.weight[:, :, 0, 0] * s1[:, None]               # (672, 112)
        bf = bn1.bias - s1 * bn1.running_mean                    # (672,)
        s_h = bn_h.weight / torch.sqrt(bn_h.running_var + bn_h.eps)
        dw_w = dw_h.weight[:, 0]                                  # (672, 3, 3)
        dw_b = (bn_h.bias - s_h * bn_h.running_mean)              # folded head BN bias, per channel
        dw_s = s_h

    def forward(x):
        """x: (112, 20, 20). Returns feat0, gate pre-ReLU6 (672, 20, 20) and head output (24, 20, 20)."""
        z = torch.einsum("oi,ihw->ohw", Wf, x) + bf[:, None, None]
        feat0 = F.hardswish(z)
        d = F.conv2d(feat0[None], dw_w[:, None], padding=1, groups=672)[0]
        h = d * dw_s[:, None, None] + dw_b[:, None, None]         # BN in eval mode, pre-ReLU6
        post = F.relu6(h)
        out = pw_h(post[None])[0]
        return feat0, h, out

    # ---- per-image state, identity and verification checks --------------------------
    store = {}
    verify_gate, verify_out, verify_feat = [], [], []
    for iid in sorted(by_img):
        img = fb.image_tensor(model, coco, iid)
        il, _ = model.transform([img])
        with torch.no_grad():
            x = block[:-1](il.tensors)[0]                          # (112, 20, 20) real projection input
            real_feat = block(il.tensors)[0]
            real_head = model.head.regression_head([real_feat[None]])[0]   # (400*6, 4) source-0 offsets
            feat0, h, out = forward(x)
        verify_feat.append(float((feat0 - real_feat).abs().max()))
        for r in by_img[iid]:
            rr, cc = r["cell"]
            verify_gate.append(abs(float(h[CH, rr, cc]) - r["pre"]))
            a_idx = (rr * 20 + cc) * 6 + ANCHOR_TYPE
            verify_out.append(float((out[:, rr, cc].reshape(6, 4)[ANCHOR_TYPE] -
                                     real_head[a_idx]).abs().max()))
        x_pad = F.pad(x, (1, 1, 1, 1))
        store[iid] = {"x": x, "x_pad": x_pad, "base_h": h, "base_out": out}

    # ---- matched pairs (discovery only) -------------------------------------------------
    pairs = []
    for iid in sorted(by_img):
        cells = [{"image_id": iid, "cell": r["cell"], "d": r["d"], "active": r["active"], "pre": r["pre"],
                  "border": float(min(
                      min(r["cell"][1] * CELL + 8, INPUT - 1 - (r["cell"][1] * CELL + 8)),
                      min(r["cell"][0] * CELL + 8, INPUT - 1 - (r["cell"][0] * CELL + 8)))), "row": r}
                 for r in by_img[iid]]
        act = [c for c in cells if c["active"]]
        ina = [c for c in cells if not c["active"]]
        matched, _ = fb.match_pairs(act, ina)
        for a, b in matched:
            pairs.append({"image_id": iid, "active": a["cell"], "inactive": b["cell"]})

    # ---- matched controls by projection weight and window-difference magnitude -----------
    mag = np.zeros(112)
    for pr in pairs:
        sx = store[pr["image_id"]]["x_pad"]
        ra, ca = pr["active"]
        rb, cb = pr["inactive"]
        wa = sx[:, ra:ra + 3, ca:ca + 3]
        wb = sx[:, rb:rb + 3, cb:cb + 3]
        mag += (wa - wb).abs().mean(dim=(1, 2)).numpy()
    mag = mag / max(1, len(pairs))
    w_abs = np.abs(Wf[CH].numpy().astype(np.float64))
    controls = {}
    for t in TARGETS:
        cands = [j for j in range(112) if j not in TARGETS and j not in controls.values()]
        def dist(j):
            return abs(math.log((w_abs[j] + 1e-9) / (w_abs[t] + 1e-9))) + abs(math.log((mag[j] + 1e-9) / (mag[t] + 1e-9)))
        controls[t] = min(cands, key=dist)
    match_table = {str(t): {"control": controls[t], "w_target": float(w_abs[t]), "w_control": float(w_abs[controls[t]]),
                            "mag_target": float(mag[t]), "mag_control": float(mag[controls[t]])} for t in TARGETS}

    configs = {"53": [53], "72": [72], "53+72": [53, 72],
               f"ctrl_{controls[53]}": [controls[53]], f"ctrl_{controls[72]}": [controls[72]],
               f"ctrl_{controls[53]}+{controls[72]}": [controls[53], controls[72]]}

    def swap_window(x_pad_src, x_pad_dst, chans, dst_cell, src_cell):
        xp = x_pad_dst.clone()
        rr, cc = dst_cell
        sr, sc = src_cell
        for j in chans:
            xp[j, rr:rr + 3, cc:cc + 3] = x_pad_src[j, sr:sr + 3, sc:sc + 3]
        return xp[:, 1:-1, 1:-1]

    identity_err = []
    effects = {}
    rows = []
    for pr in pairs:
        iid = pr["image_id"]
        st = store[iid]
        ra, ca = pr["active"]
        rb, cb = pr["inactive"]
        base_gate_a = float(st["base_h"][CH, ra, ca])
        base_gate_b = float(st["base_h"][CH, rb, cb])
        for dname, (rec_c, don_c, rec_state) in {
            "into_inactive": ((rb, cb), (ra, ca), "inactive"),
            "into_active": ((ra, ca), (rb, cb), "active"),
        }.items():
            rec_r, rec_col = rec_c
            don_r, don_col = don_c
            base_gate = base_gate_b if rec_state == "inactive" else base_gate_a
            base_dw = float(st["base_out"][ANCHOR_TYPE * 4 + 2, rec_r, rec_col])
            base_dh = float(st["base_out"][ANCHOR_TYPE * 4 + 3, rec_r, rec_col])
            base_post = float(F.relu6(torch.tensor(base_gate)))
            # identity check: donor = recipient
            if dname == "into_inactive":
                ident = swap_window(st["x_pad"], st["x_pad"], [53, 72], rec_c, rec_c)
                _, hid, oid = forward(ident)
                identity_err.append(float((oid - st["base_out"]).abs().max()))
            for cname, chans in configs.items():
                xs = swap_window(st["x_pad"], st["x_pad"], chans, rec_c, don_c)
                _, hs, os_ = forward(xs)
                g_after = float(hs[CH, rec_r, rec_col])
                dw_after = float(os_[ANCHOR_TYPE * 4 + 2, rec_r, rec_col])
                dh_after = float(os_[ANCHOR_TYPE * 4 + 3, rec_r, rec_col])
                post_after = float(F.relu6(torch.tensor(g_after)))
                readout229_dw = float(pw_h.weight[ANCHOR_TYPE * 4 + 2, CH, 0, 0])
                readout229_dh = float(pw_h.weight[ANCHOR_TYPE * 4 + 3, CH, 0, 0])
                row = {"image_id": iid, "direction": dname, "config": cname, "recipient": (rec_r, rec_col),
                       "donor": (don_r, don_col), "d_gate": g_after - base_gate,
                       "gate_crossed": (base_gate <= 0) != (g_after <= 0),
                       "d_dw": dw_after - base_dw, "d_dh": dh_after - base_dh,
                       "d_dw_channel229": readout229_dw * (post_after - base_post),
                       "d_dh_channel229": readout229_dh * (post_after - base_post)}
                rows.append(row)

    max_identity = max(identity_err) if identity_err else float("nan")

    def image_ci(rs, fn, reps=N_BOOT):
        """Mean of fn over pairs, averaged within image, with a 95% image-cluster bootstrap."""
        by = {}
        for r in rs:
            v = fn(r)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            by.setdefault(r["image_id"], []).append(v)
        per = {i: float(np.mean(v)) for i, v in by.items() if v}
        if not per:
            return None
        ids = list(per)
        vals = np.array([per[i] for i in ids])
        rng = np.random.default_rng(1)
        boots = [vals[rng.choice(len(ids), len(ids), replace=True)].mean() for _ in range(reps)]
        return {"mean": float(vals.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "images": len(ids), "pairs": int(sum(len(v) for v in by.values()))}

    def summarise_group(rs):
        if not rs:
            return None
        out_ = {"effects": len(rs), "images": len({r["image_id"] for r in rs}),
                "d_gate": image_ci(rs, lambda r: r["d_gate"]),
                "gate_crossed_fraction": float(np.mean([r["gate_crossed"] for r in rs]))}
        for off, key229 in [("dw", "d_dw_channel229"), ("dh", "d_dh_channel229")]:
            out_[f"total_{off}"] = image_ci(rs, lambda r, o=off: r[f"d_{o}"])
            out_[f"ch229_{off}"] = image_ci(rs, lambda r, k=key229: r[k])
            out_[f"remainder_{off}"] = image_ci(rs, lambda r, o=off, k=key229: r[f"d_{o}"] - r[k])
            out_[f"reversal_{off}"] = image_ci(
                rs, lambda r, o=off, k=key229: (float(np.sign(r[f"d_{o}"] - r[k]) != np.sign(r[k]))
                                               if r[k] != 0 else None))
        return out_

    summary = {}
    for dname in ["into_inactive", "into_active"]:
        summary[dname] = {}
        for cname in configs:
            summary[dname][cname] = summarise_group([r for r in rows if r["direction"] == dname and r["config"] == cname])

    contrast = {}
    for dname in ["into_inactive", "into_active"]:
        for label, tname, cname in [("53_minus_ctrl", "53", f"ctrl_{controls[53]}"),
                                    ("72_minus_ctrl", "72", f"ctrl_{controls[72]}")]:
            a_rows = {(r["image_id"], r["recipient"]): r for r in rows if r["direction"] == dname and r["config"] == tname}
            b_rows = {(r["image_id"], r["recipient"]): r for r in rows if r["direction"] == dname and r["config"] == cname}
            keys = [k for k in a_rows if k in b_rows]
            if not keys:
                continue
            by = {}
            for k in keys:
                by.setdefault(k[0], []).append(a_rows[k]["d_gate"] - b_rows[k]["d_gate"])
            per = {i: float(np.mean(v)) for i, v in by.items()}
            ids = list(per)
            vals = np.array([per[i] for i in ids])
            rng = np.random.default_rng(2)
            boots = [vals[rng.choice(len(ids), len(ids), replace=True)].mean() for _ in range(N_BOOT)]
            contrast[f"{dname}:{label}"] = {"mean_d_gate": float(vals.mean()),
                                            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                                            "images": len(ids), "pairs": len(keys)}

    out = {"source": args.source, "scope": "discovery pairs only; validation untouched", "pairs": len(pairs),
           "images": len(by_img), "controls": match_table,
           "checks": {"identity_swap_max_abs_change": max_identity,
                      "gate_vs_logged_pre_max_abs_error": max(verify_gate) if verify_gate else None,
                      "offsets_vs_real_head_max_abs_error": max(verify_out) if verify_out else None,
                      "features0_reconstruction_max_abs_error": max(verify_feat) if verify_feat else None},
           "summary": summary, "contrasts": contrast, "rows": rows}
    jf = AUDIT / f"upstream_swap{tag}.json"
    jf.write_text(json.dumps(out, indent=2))

    md = [f"# Upstream swap of inputs 53 and 72 on channel 229: {args.tag or 'run'}", "",
          f"Discovery pairs: {len(pairs)} from {len(by_img)} images (validation untouched).",
          "Checks: identity swap max change "
          f"{max_identity:.2e}; gate vs logged pre {max(verify_gate):.2e}; offsets vs real head {max(verify_out):.2e}; "
          f"features.0 reconstruction {max(verify_feat):.2e}.", "",
          "Matched controls (projection-weight magnitude and mean window-difference magnitude):", ""]
    for t, m_ in match_table.items():
        flag = " FLAG: control projection weight is smaller than the target's" if m_["w_control"] < m_["w_target"] else ""
        md.append(f"- input {t} vs control {m_['control']}: |w| {m_['w_target']:.3f} vs {m_['w_control']:.3f}; "
                  f"window diff {m_['mag_target']:.3f} vs {m_['mag_control']:.3f}.{flag}")
    md += ["", "## Effects (mean per image, 95% image-cluster bootstrap)", ""]
    for dname in ["into_inactive", "into_active"]:
        md += [f"### {dname}", "", "| config | effects | images | d gate | d dw | d dh | gate crossed |", "|---|---|---|---|---|---|---|"]
        for cname, s_ in summary[dname].items():
            if s_ is None:
                continue
            fmt = lambda x: f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
            md.append(f"| {cname} | {s_['effects']} | {s_['images']} | {fmt(s_['d_gate'])} | {fmt(s_['total_dw'])} | "
                      f"{fmt(s_['total_dh'])} | {s_['gate_crossed_fraction']:.2f} |")
        md.append("")
    md += ["## Type-5 offsets by route (mean per image, 95% image-cluster bootstrap)", ""]
    for dname in ["into_inactive", "into_active"]:
        md += [f"### {dname}", "", "| config | ch229 dw | remainder dw | total dw | reversal dw | ch229 dh | remainder dh | total dh | reversal dh |",
               "|---|---|---|---|---|---|---|---|---|"]
        for cname, s_ in summary[dname].items():
            if s_ is None:
                continue
            def f_(x):
                return "n/a" if x is None else f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
            rv = lambda x: "n/a" if x is None else f"{x['mean']:.2f}"
            md.append(f"| {cname} | {f_(s_['ch229_dw'])} | {f_(s_['remainder_dw'])} | {f_(s_['total_dw'])} | {rv(s_['reversal_dw'])} | "
                      f"{f_(s_['ch229_dh'])} | {f_(s_['remainder_dh'])} | {f_(s_['total_dh'])} | {rv(s_['reversal_dh'])} |")
        md.append("")
    md += ["Reversal = share of pairs (per image mean) where the remainder has the opposite sign to the channel-229 part.", ""]
    md += ["## Target minus control (paired)", ""]
    for k, c_ in contrast.items():
        md.append(f"- {k}: {c_['mean_d_gate']:+.3f} [{c_['ci95'][0]:+.3f}, {c_['ci95'][1]:+.3f}] over {c_['images']} images, {c_['pairs']} pairs")
    md += ["", "Read: the expected sign is positive for into_inactive and negative for into_active. If the target effect is not larger than its matched control, the input is not specifically responsible."]
    mf = AUDIT / f"upstream_swap{tag}_summary.md"
    mf.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")


if __name__ == "__main__":
    main()
