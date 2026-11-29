"""Fresh-image test of the frozen three-channel residual correction (229 + 173 + 43, joint 53+72 swap).

Nothing is fitted here. The channel list, swap, anchor type, near-zero rule and all prediction constants
are read from the frozen discovery fit research/audit/shortlist_validation_residual_fit_v1.json and
checked against its SHA-256 recorded in the manifest.

Predictions for each pair, direction (into_inactive, into_active) and offset (dw, dh) of the type-5 anchor
at the recipient cell:
  raw shortlist      = sum of exact contributions of channels 229, 173, 43
                       contribution_c = (post_swap_c - post_base_c) * W_out[k*4 + j, c]
  corrected shortlist = raw shortlist + fitted shortlist_residual constant (per direction and offset)
  direction-only      = fitted direction_only constant (per direction and offset)
  measured            = real regression-head output (swap) - real regression-head output (base)
Full check: sum of all 672 channel contributions versus the measured head change (must be <= 1e-4).

Primary endpoint (fixed in the manifest before any fresh image is read):
  into_active, dw: image-weighted MAE(corrected) - MAE(direction-only), paired over the same pairs.
  Interval: 95% percentile image bootstrap, BOOT_REPS resamples, seed BOOT_SEED.
  Corrected better if the upper bound < 0; worse if the lower bound > 0; otherwise no detectable difference.
Secondary: the other three conditions, corrected - raw and raw - direction-only, sign agreement, residual
distributions and the pairs where the corrected prediction loses most to direction-only.

Images: COCO val2017, sorted IDs, random.Random(0).shuffle, ids[FRESH_SLICE]. Per-cell records use the
rules of research/boundary_preference.py (pre-ReLU6 gate of channel 229, signed distance d, local mask
coverage fg). Pairs use the far-background rules of research/far_background_cues.py (d <= -24, fg == 0,
fb.match_pairs). All eligible fresh images are scored; there is no further split.

Modes (one at a time):
  --discovery-smoke   Rebuild discovery records, pairs and rows; compare them with the saved boundary
                      records and the frozen fit rows; check the scorer on discovery. Reads no fresh image.
  --write-manifest    Register the fresh slice: verify IDs against reserved slices and every saved
                      manifest, freeze the protocol. Reads annotations only, no image and no model.
  --manifest FILE     Fresh run. Verifies the manifest, then scores the fresh slice once.
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

sys.path.insert(0, str(Path(__file__).parent))
import far_background_cues as fb  # noqa: E402
from boundary_preference import band_of, signed_distance  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
AUDIT = Path(__file__).resolve().parent / "audit"
COCO_ROOT = Path.home() / "data/coco"
FIT = AUDIT / "shortlist_validation_residual_fit_v1.json"
BOUNDARY_PILOT = AUDIT / "boundary_preference_pilot.json"
FRESH_SLICE = (3000, 3200)
RESERVED_SLICES = [(0, 500), (500, 1500), (1500, 2500), (2500, 2600), (2600, 2700), (2700, 2800),
                   (2800, 2850), (2850, 2900), (2900, 3000)]
SCAN_ROOTS = ["research", "detector", "comparison", "tracking", "harness"]
ID_KEY = re.compile(r"image|img|(^|_)ids?$", re.I)
COUNT_KEY = re.compile(r"^(n|num)_", re.I)       # e.g. n_images: a count, not an ID
OWN_OUTPUT = "shortlist_fresh_"
PRIMARY = "into_active:dw"
CONDITIONS = ["into_inactive:dw", "into_inactive:dh", "into_active:dw", "into_active:dh"]
PREDICTIONS = ["raw_shortlist", "corrected_shortlist", "direction_only"]
CONTRASTS = [("corrected_shortlist", "direction_only"), ("corrected_shortlist", "raw_shortlist"),
             ("raw_shortlist", "direction_only")]
BOOT_REPS = 5000
BOOT_SEED = 20261130
TOL = 1e-4
CHANNEL = 229
GRID = 20
CELL = 16
INPUT = 320
N_LOSS_EXAMPLES = 8


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_fit():
    fit = json.loads(FIT.read_text())
    frozen = fit["frozen"]
    if frozen["shortlist"] != [229, 173, 43] or frozen["swap"] != [53, 72] or frozen["anchor_type"] != 5:
        raise SystemExit(f"frozen fit does not describe the expected circuit: {frozen}")
    if sorted(fit["prediction_constants"]) != sorted(CONDITIONS):
        raise SystemExit("frozen fit is missing prediction constants")
    return fit


def shuffled_val_ids(coco):
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    return ids


def load_coco():
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))


# ---------------------------------------------------------------------------------------------
# freshness check
# ---------------------------------------------------------------------------------------------
def _ints(v):
    if isinstance(v, bool):
        return
    if isinstance(v, int):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from _ints(x)


def _walk(obj, hits):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if ID_KEY.search(k) and not COUNT_KEY.search(k):
                hits.setdefault(k, set()).update(_ints(v))
            _walk(v, hits)
    elif isinstance(obj, list):
        for x in obj:
            _walk(x, hits)


def scan_saved_manifests(valid_ids):
    """Every image ID stored under an ID-like key in any saved JSON/JSONL output (own outputs excluded)."""
    files = []
    for root in SCAN_ROOTS:
        base = REPO / root
        if base.exists():
            files += sorted(p for p in base.rglob("*") if p.suffix in (".json", ".jsonl") and p.is_file())
    used, per_file, unreadable = set(), {}, []
    for f in files:
        if f.name.startswith(OWN_OUTPUT):
            continue
        hits = {}
        try:
            if f.suffix == ".jsonl":
                for line in f.read_text().splitlines():
                    if line.strip():
                        _walk(json.loads(line), hits)
            else:
                _walk(json.loads(f.read_text()), hits)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            unreadable.append(f"{f.relative_to(REPO)}: {e}")
            continue
        found = set().union(*hits.values()) & valid_ids if hits else set()
        if found:
            per_file[str(f.relative_to(REPO))] = len(found)
            used |= found
    return used, per_file, unreadable, len(files)


def freshness_report(coco, fresh_ids):
    ids = shuffled_val_ids(coco)
    valid = set(ids)
    reserved = set()
    for lo, hi in RESERVED_SLICES:
        reserved |= set(ids[lo:hi])
    used, per_file, unreadable, n_files = scan_saved_manifests(valid)
    fresh = set(fresh_ids)
    missing = [i for i in fresh_ids
               if not (COCO_ROOT / "val2017" / coco.loadImgs(i)[0]["file_name"]).exists()]
    pos = {iid: k for k, iid in enumerate(ids)}
    outside_reserved = sorted(pos[i] for i in used - reserved)
    return {
        "reserved_slices": [list(s) for s in RESERVED_SLICES],
        "overlap_with_reserved_slices": sorted(fresh & reserved),
        "saved_files_scanned": n_files,
        "files_with_image_ids": per_file,
        "unreadable_files": unreadable,
        "ids_in_saved_manifests": len(used),
        "saved_ids_outside_reserved_slices_shuffled_positions": outside_reserved,
        "overlap_with_saved_manifests": sorted(fresh & used),
        "missing_image_files": missing,
        "id_key_rule": f"keys matching {ID_KEY.pattern!r}, excluding counts matching {COUNT_KEY.pattern!r}",
    }


# ---------------------------------------------------------------------------------------------
# model pieces
# ---------------------------------------------------------------------------------------------
class Circuit:
    def __init__(self):
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        self.weights_name = str(weights)
        self.model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
        self.block = self.model.backbone.features[0]
        proj, bn1 = self.block[-1][0], self.block[-1][1]
        self.head_seq = self.model.head.regression_head.module_list[0]
        dw_h, bn_h = self.head_seq[0][0], self.head_seq[0][1]
        pw_h = self.head_seq[1]
        self.gate_dw, self.gate_bn = dw_h, bn_h
        s1 = bn1.weight / torch.sqrt(bn1.running_var + bn1.eps)
        self.Wf = proj.weight[:, :, 0, 0] * s1[:, None]
        self.bf = bn1.bias - s1 * bn1.running_mean
        self.s_h = bn_h.weight / torch.sqrt(bn_h.running_var + bn_h.eps)
        self.dw_w = dw_h.weight[:, 0]
        self.dw_b = bn_h.bias - self.s_h * bn_h.running_mean
        self.W_out = pw_h.weight[:, :, 0, 0]
        self.b_out = pw_h.bias

    def explicit(self, x):
        """Same decomposition as shortlist_validation.py. x: (112, 20, 20)."""
        z = torch.einsum("oi,ihw->ohw", self.Wf, x) + self.bf[:, None, None]
        feat0 = F.hardswish(z)
        d = F.conv2d(feat0[None], self.dw_w[:, None], padding=1, groups=672)[0]
        h = d * self.s_h[:, None, None] + self.dw_b[:, None, None]
        post = F.relu6(h)
        out = torch.einsum("oc,chw->ohw", self.W_out, post) + self.b_out[:, None, None]
        return feat0, h, post, out

    def real(self, x):
        """Real torchvision modules: last features.0 layer, then the first regression head."""
        feat0 = self.block[-1](x[None])
        return feat0[0], self.head_seq(feat0)[0]


def cell_records(circ, coco, iid):
    """Per-cell records exactly as research/boundary_preference.py builds them."""
    info = coco.loadImgs(iid)[0]
    raw = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB).float() / 255.0
    il, _ = circ.model.transform([raw])
    feat0 = circ.block(il.tensors)
    pre = circ.gate_bn(circ.gate_dw(feat0))[0, CHANNEL].numpy()
    mask = np.zeros((INPUT, INPUT), bool)
    usable = 0
    for ann in coco.loadAnns(coco.getAnnIds(imgIds=iid)):
        m = coco.annToMask(ann)
        if m.any():
            usable += 1
            mt = F.interpolate(torch.from_numpy(m).float()[None, None], size=(INPUT, INPUT), mode="nearest")[0, 0]
            mask |= mt.numpy() > 0.5
    d_map = signed_distance(mask) if usable else None
    recs = []
    for r in range(GRID):
        for c in range(GRID):
            cy = min(INPUT - 1, int(round(r * CELL + CELL / 2)))
            cx = min(INPUT - 1, int(round(c * CELL + CELL / 2)))
            d = None if d_map is None else float(d_map[cy, cx])
            fg = float(mask[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL].mean())
            recs.append({"image_id": iid, "cell": [r, c], "pre": float(pre[r, c]), "active": bool(pre[r, c] > 0),
                         "d": d, "band": band_of(d), "fg": fg})
    return recs, usable


def far_background(recs):
    return [r for r in recs if r["d"] is not None and r["d"] <= -24 and r["fg"] == 0]


def image_pairs(iid, recs):
    """Far-background matched pairs, same cell fields and order as shortlist_validation.py."""
    cells = []
    for r in recs:
        rr, cc = r["cell"]
        cx, cy = cc * CELL + CELL // 2, rr * CELL + CELL // 2
        border = float(min(cx, cy, INPUT - 1 - cx, INPUT - 1 - cy))
        cells.append({"image_id": iid, "cell": [rr, cc], "d": r["d"], "border": border,
                      "active": r["active"], "pre": r["pre"]})
    act = [c for c in cells if c["active"]]
    ina = [c for c in cells if not c["active"]]
    matched, unmatched = fb.match_pairs(act, ina)
    return [{"image_id": iid, "active": tuple(a["cell"]), "inactive": tuple(b["cell"])} for a, b in matched], \
        unmatched, len(act), len(ina)


def swap_window(x_pad, dst, src_cell, chans):
    xp = x_pad.clone()
    rr, cc = dst
    sr, sc = src_cell
    for j in chans:
        xp[j, rr:rr + 3, cc:cc + 3] = x_pad[j, sr:sr + 3, sc:sc + 3]
    return xp[:, 1:-1, 1:-1]


def score_image(circ, coco, iid, pairs, fit, checks):
    frozen = fit["frozen"]
    shortlist, swap, k = frozen["shortlist"], frozen["swap"], frozen["anchor_type"]
    consts = fit["prediction_constants"]
    img = fb.image_tensor(circ.model, coco, iid)                 # same input path as the frozen fit
    il, _ = circ.model.transform([img])
    x = circ.block[:-1](il.tensors)[0]
    feat_e, h_e, post_b, out_b = circ.explicit(x)
    feat_r, out_rb = circ.real(x)
    feat_full = circ.block(il.tensors)[0]
    checks["features0_explicit_vs_real"].append(float((feat_e - feat_full).abs().max()))
    checks["features0_last_layer_vs_full_block"].append(float((feat_r - feat_full).abs().max()))
    checks["baseline_head_explicit_vs_real"].append(float((out_b - out_rb).abs().max()))
    x_pad = F.pad(x, (1, 1, 1, 1))
    ident = swap_window(x_pad, (0, 0), (0, 0), swap)
    checks["identity_swap"].append(float((circ.real(ident)[1] - out_rb).abs().max()))
    rows = []
    for pr in pairs:
        for dname, (rec, don) in {"into_inactive": (pr["inactive"], pr["active"]),
                                  "into_active": (pr["active"], pr["inactive"])}.items():
            xs = swap_window(x_pad, rec, don, swap)
            _, h_s, post_s, out_s = circ.explicit(xs)
            _, out_rs = circ.real(xs)
            rr, cc = rec
            for off, j in [("dw", 2), ("dh", 3)]:
                oi = k * 4 + j
                contrib = ((post_s[:, rr, cc] - post_b[:, rr, cc]) * circ.W_out[oi]).double().numpy()
                measured = float(out_rs[oi, rr, cc] - out_rb[oi, rr, cc])
                measured_explicit = float(out_s[oi, rr, cc] - out_b[oi, rr, cc])
                checks["full_672_sum_vs_measured_head"].append(abs(float(contrib.sum()) - measured))
                checks["explicit_vs_real_head_change"].append(abs(measured_explicit - measured))
                cond = f"{dname}:{off}"
                raw = float(sum(contrib[c] for c in shortlist))
                row = {"image_id": iid, "direction": dname, "offset": off, "recipient": list(rec), "donor": list(don),
                       "gate_base": float(h_e[CHANNEL, rr, cc]), "gate_swap": float(h_s[CHANNEL, rr, cc]),
                       "measured": measured, "measured_explicit": measured_explicit,
                       "contrib_229": float(contrib[229]), "contrib_173": float(contrib[173]),
                       "contrib_43": float(contrib[43]), "remainder_outside_shortlist": float(contrib.sum()) - raw,
                       "residual": measured - raw,
                       "pred_raw_shortlist": raw,
                       "pred_corrected_shortlist": raw + consts[cond]["shortlist_residual"],
                       "pred_direction_only": consts[cond]["direction_only"]}
                rows.append(row)
    return rows, x


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------
def category(x, near_zero):
    if abs(x) < near_zero:
        return 0
    return 1 if x > 0 else -1


def per_image(rows, fn):
    by = {}
    for r in rows:
        by.setdefault(r["image_id"], []).append(fn(r))
    return {i: float(np.mean(v)) for i, v in by.items()}


def boot(per_img, ids, idx):
    vals = np.array([per_img[i] for i in ids])
    b = vals[idx].mean(axis=1)
    return {"mean": float(vals.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


def image_weighted_median(rows, field):
    counts = {}
    for r in rows:
        counts[r["image_id"]] = counts.get(r["image_id"], 0) + 1
    vals = sorted(rows, key=lambda r: r[field])
    w = [1 / counts[r["image_id"]] for r in vals]
    return float(vals[int(np.searchsorted(np.cumsum(w), len(counts) / 2))][field])


def score(rows, fit):
    near_zero = fit["frozen"]["near_zero"]
    consts = fit["prediction_constants"]
    out = {}
    for cond in CONDITIONS:
        dname, off = cond.split(":")
        rs = [r for r in rows if r["direction"] == dname and r["offset"] == off]
        if not rs:
            out[cond] = None
            continue
        ids = sorted({r["image_id"] for r in rs})
        rng = np.random.default_rng(BOOT_SEED)
        idx = rng.integers(0, len(ids), size=(BOOT_REPS, len(ids)))   # same resamples for every quantity
        err = {p: per_image(rs, lambda r, p=p: abs(r[f"pred_{p}"] - r["measured"])) for p in PREDICTIONS}
        n_per = np.array([sum(1 for r in rs if r["image_id"] == i) for i in ids])
        cell = {"pairs": len(rs), "images": len(ids),
                "pairs_per_image": {"min": int(n_per.min()), "median": float(np.median(n_per)), "max": int(n_per.max())},
                "mae": {}, "sign_agreement": {}, "paired_mae_difference": {}}
        for p in PREDICTIONS:
            cell["mae"][p] = boot(err[p], ids, idx)
            sa = per_image(rs, lambda r, p=p: float(category(r[f"pred_{p}"], near_zero) ==
                                                   category(r["measured"], near_zero)))
            cell["sign_agreement"][p] = boot(sa, ids, idx)
        for a, b in CONTRASTS:
            diff = {i: err[a][i] - err[b][i] for i in ids}
            res = boot(diff, ids, idx)
            res["images_first_lower"] = int(sum(v < 0 for v in diff.values()))
            res["images_first_higher"] = int(sum(v > 0 for v in diff.values()))
            cell["paired_mae_difference"][f"{a}_minus_{b}"] = res
        resid = np.array([r["residual"] for r in rs])
        meas = np.array([r["measured"] for r in rs])
        q = [5, 25, 50, 75, 95]
        cell["residual"] = {
            "fitted_constant": consts[cond]["shortlist_residual"],
            "image_weighted_median": image_weighted_median(rs, "residual"),
            "image_weighted_mean": boot(per_image(rs, lambda r: r["residual"]), ids, idx),
            "pooled_quantiles": dict(zip([f"p{x}" for x in q], map(float, np.percentile(resid, q)))),
            "share_above_fitted_constant": float(np.mean(resid > consts[cond]["shortlist_residual"])),
        }
        cell["measured"] = {
            "direction_only_constant": consts[cond]["direction_only"],
            "image_weighted_median": image_weighted_median(rs, "measured"),
            "pooled_quantiles": dict(zip([f"p{x}" for x in q], map(float, np.percentile(meas, q)))),
        }
        losses = sorted(rs, key=lambda r: abs(r["pred_corrected_shortlist"] - r["measured"]) -
                        abs(r["pred_direction_only"] - r["measured"]), reverse=True)
        cell["largest_corrected_losses"] = [
            {k_: r[k_] for k_ in ["image_id", "recipient", "donor", "measured", "pred_raw_shortlist",
                                  "pred_corrected_shortlist", "pred_direction_only", "residual",
                                  "remainder_outside_shortlist"]} |
            {"corrected_minus_direction_only_abs_error": abs(r["pred_corrected_shortlist"] - r["measured"]) -
             abs(r["pred_direction_only"] - r["measured"])}
            for r in losses[:N_LOSS_EXAMPLES] if "recipient" in r]
        out[cond] = cell
    return out


def verdict(cell):
    d = cell["paired_mae_difference"]["corrected_shortlist_minus_direction_only"]
    lo, hi = d["ci95"]
    if hi < 0:
        return "corrected shortlist better than direction-only (interval below zero)"
    if lo > 0:
        return "corrected shortlist worse than direction-only (interval above zero)"
    return "no detectable difference (interval includes zero)"


def fmt_ci(x, digits=3):
    return f"{x['mean']:+.{digits}f} [{x['ci95'][0]:+.{digits}f}, {x['ci95'][1]:+.{digits}f}]"


def summary_md(title, header_lines, scores, checks_max, counts):
    md = [f"# {title}", ""] + header_lines + [""]
    p = scores.get(PRIMARY)
    if p:
        d = p["paired_mae_difference"]["corrected_shortlist_minus_direction_only"]
        md += ["## Primary endpoint", "",
               f"Active-recipient width (`{PRIMARY}`): paired image-weighted MAE, corrected minus direction-only = "
               f"**{fmt_ci(d)}** (95% image bootstrap, {BOOT_REPS} resamples, seed {BOOT_SEED}).",
               f"{p['pairs']} pairs from {p['images']} images. Corrected lower in {d['images_first_lower']} images, "
               f"higher in {d['images_first_higher']}.",
               f"Pre-registered reading: **{verdict(p)}**.", ""]
    md += ["## All conditions", "",
           "MAE: mean absolute error in encoded offset units, averaged within image, then across images.", "",
           "| condition | pairs | images | raw MAE | corrected MAE | direction-only MAE | corrected − direction-only | "
           "corrected − raw | raw − direction-only |",
           "|---|---:|---:|---:|---:|---:|---|---|---|"]
    for cond in CONDITIONS:
        c = scores.get(cond)
        if not c:
            md.append(f"| {cond} | 0 | 0 | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        m, pd_ = c["mae"], c["paired_mae_difference"]
        tag = " (primary)" if cond == PRIMARY else ""
        md.append(f"| {cond}{tag} | {c['pairs']} | {c['images']} | {m['raw_shortlist']['mean']:.3f} | "
                  f"{m['corrected_shortlist']['mean']:.3f} | {m['direction_only']['mean']:.3f} | "
                  f"{fmt_ci(pd_['corrected_shortlist_minus_direction_only'])} | "
                  f"{fmt_ci(pd_['corrected_shortlist_minus_raw_shortlist'])} | "
                  f"{fmt_ci(pd_['raw_shortlist_minus_direction_only'])} |")
    md += ["", "## Sign agreement (|x| < 0.05 counts as zero)", "",
           "| condition | raw | corrected | direction-only |", "|---|---:|---:|---:|"]
    for cond in CONDITIONS:
        c = scores.get(cond)
        if c:
            s = c["sign_agreement"]
            md.append(f"| {cond} | {s['raw_shortlist']['mean']:.2f} | {s['corrected_shortlist']['mean']:.2f} | "
                      f"{s['direction_only']['mean']:.2f} |")
    md += ["", "## Residual (measured − raw shortlist) versus the frozen correction", "",
           "| condition | fitted constant | image-weighted median | image-weighted mean | p5 | p25 | p50 | p75 | p95 | "
           "share above constant |", "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for cond in CONDITIONS:
        c = scores.get(cond)
        if c:
            r = c["residual"]
            qq = r["pooled_quantiles"]
            md.append(f"| {cond} | {r['fitted_constant']:+.3f} | {r['image_weighted_median']:+.3f} | "
                      f"{fmt_ci(r['image_weighted_mean'])} | {qq['p5']:+.3f} | {qq['p25']:+.3f} | {qq['p50']:+.3f} | "
                      f"{qq['p75']:+.3f} | {qq['p95']:+.3f} | {r['share_above_fitted_constant']:.2f} |")
    md += ["", "Measured change versus the frozen direction-only constant:", "",
           "| condition | direction-only constant | image-weighted median of measured | p5 | p50 | p95 |",
           "|---|---:|---:|---:|---:|---:|"]
    for cond in CONDITIONS:
        c = scores.get(cond)
        if c:
            m = c["measured"]
            qq = m["pooled_quantiles"]
            md.append(f"| {cond} | {m['direction_only_constant']:+.3f} | {m['image_weighted_median']:+.3f} | "
                      f"{qq['p5']:+.3f} | {qq['p50']:+.3f} | {qq['p95']:+.3f} |")
    if p and p["largest_corrected_losses"]:
        md += ["", f"## Pairs where the corrected prediction loses most to direction-only ({PRIMARY})", "",
               "| image | recipient | donor | measured | raw | corrected | direction-only | omitted channels | "
               "extra abs error |", "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
        for e in p["largest_corrected_losses"]:
            md.append(f"| {e['image_id']} | {tuple(e['recipient'])} | {tuple(e['donor'])} | {e['measured']:+.3f} | "
                      f"{e['pred_raw_shortlist']:+.3f} | {e['pred_corrected_shortlist']:+.3f} | "
                      f"{e['pred_direction_only']:+.3f} | {e['remainder_outside_shortlist']:+.3f} | "
                      f"{e['corrected_minus_direction_only_abs_error']:+.3f} |")
    md += ["", "## Checks", ""]
    for k_, v in checks_max.items():
        md.append(f"- {k_}: max abs {v:.2e}")
    md += ["", "## Counts", ""] + [f"- {k_}: {v}" for k_, v in counts.items()]
    md += ["", "Constants, shortlist and swap come from the frozen discovery fit. Nothing was refitted on these images. "
           "The fitted constant is a prediction aid; it does not identify a pathway."]
    return md


def run_checks(checks):
    mx = {k: (max(v) if v else float("nan")) for k, v in checks.items()}
    bad = {k: v for k, v in mx.items() if k != "gate_vs_record_pre" and not (math.isfinite(v) and v <= TOL)}
    return mx, bad


def new_checks():
    return {k: [] for k in ["full_672_sum_vs_measured_head", "explicit_vs_real_head_change",
                            "baseline_head_explicit_vs_real", "features0_explicit_vs_real",
                            "features0_last_layer_vs_full_block", "identity_swap", "gate_vs_record_pre"]}


def score_images(circ, coco, by_img, fit):
    checks = new_checks()
    rows, pair_rows, counts = [], [], {"unmatched_active": 0, "active_far_cells": 0, "inactive_far_cells": 0}
    for iid in sorted(by_img):
        pairs, unmatched, n_act, n_ina = image_pairs(iid, by_img[iid])
        counts["unmatched_active"] += unmatched
        counts["active_far_cells"] += n_act
        counts["inactive_far_cells"] += n_ina
        if not pairs:
            continue
        rs, _ = score_image(circ, coco, iid, pairs, fit, checks)
        gate_base = {tuple(r["recipient"]): r["gate_base"] for r in rs}
        for rec in by_img[iid]:
            if tuple(rec["cell"]) in gate_base:
                checks["gate_vs_record_pre"].append(abs(gate_base[tuple(rec["cell"])] - rec["pre"]))
        rows += rs
        pair_rows += pairs
        print(f"image {iid}: {len(pairs)} pairs, {len(rows)} rows so far", flush=True)
    return rows, pair_rows, checks, counts


# ---------------------------------------------------------------------------------------------
# modes
# ---------------------------------------------------------------------------------------------
def outputs(tag):
    jf = AUDIT / f"shortlist_fresh_{tag}.json"
    mf = AUDIT / f"shortlist_fresh_{tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit(f"Output tag '{tag}' already exists. Choose a fresh --tag.")
    return jf, mf


def mode_manifest(args, fit):
    mpath = AUDIT / f"shortlist_fresh_manifest_{args.tag}.json"
    if mpath.exists():
        raise SystemExit(f"{mpath} already exists. Choose a fresh --tag.")
    coco = load_coco()
    ids = shuffled_val_ids(coco)
    fresh_ids = ids[FRESH_SLICE[0]:FRESH_SLICE[1]]
    report = freshness_report(coco, fresh_ids)
    problems = [k for k in ["overlap_with_reserved_slices", "overlap_with_saved_manifests", "missing_image_files",
                            "unreadable_files"] if report[k]]
    if problems:
        raise SystemExit(f"fresh slice rejected: {problems}: " + json.dumps({k: report[k] for k in problems})[:2000])
    manifest = {
        "purpose": "Fresh-image test of the frozen three-channel residual correction. Written before any fresh image is read.",
        "split": {"dataset": "COCO val2017", "order": "sorted image IDs, random.Random(0).shuffle",
                  "slice": list(FRESH_SLICE), "image_ids": fresh_ids, "n_images": len(fresh_ids),
                  "use": "score all eligible images once; no split, no fitting"},
        "freshness_check": report,
        "frozen_fit": {"path": str(FIT.relative_to(REPO)), "sha256": sha256(FIT), "frozen": fit["frozen"],
                       "prediction_constants": fit["prediction_constants"],
                       "fit_images": len(fit["discovery_images"]), "fit_pairs": fit["discovery_pairs"]},
        "records_rule": "research/boundary_preference.py: channel-229 pre-ReLU6 gate, active = pre > 0, signed distance d "
                        "at the cell centre, fg = union-mask coverage of the 16 x 16 window",
        "pairing_rule": {"scope": "d <= -24 px and fg == 0", "matcher": "far_background_cues.match_pairs",
                         "tolerances": {"object_distance_px": fb.TOL_OBJ, "border_px": fb.TOL_BORDER,
                                        "grid_cells": fb.MAX_GRID}},
        "swap": "joint 53+72 3x3 window, recipient window replaced by donor window, both directions",
        "readout": "type-5 anchor at the recipient cell, dw (j=2) and dh (j=3), real regression-head change",
        "predictions": {"raw_shortlist": "sum of exact contributions of 229, 173, 43",
                        "corrected_shortlist": "raw_shortlist + shortlist_residual constant",
                        "direction_only": "direction_only constant"},
        "primary_endpoint": {"condition": PRIMARY,
                             "statistic": "image-weighted MAE(corrected_shortlist) - MAE(direction_only), same pairs",
                             "interval": f"95% percentile image bootstrap, {BOOT_REPS} resamples, numpy seed {BOOT_SEED}",
                             "decision": "better if upper bound < 0; worse if lower bound > 0; otherwise no detectable difference"},
        "secondary": "other three conditions; corrected - raw; raw - direction-only; sign agreement (near-zero rule); "
                     "residual distributions; largest corrected losses",
        "reconstruction_gate": f"stop before scoring if any check exceeds {TOL}",
        "script": {"path": "research/shortlist_fresh_test.py", "sha256": sha256(__file__)},
    }
    with mpath.open("x") as f:
        json.dump(manifest, f, indent=2)
    print(f"fresh slice ids[{FRESH_SLICE[0]}:{FRESH_SLICE[1]}]: {len(fresh_ids)} images; "
          f"{report['ids_in_saved_manifests']} IDs found in {len(report['files_with_image_ids'])} saved files; "
          f"overlap 0; missing files 0")
    print(f"saved: {mpath}")


def mode_discovery_smoke(args, fit):
    jf, mf = outputs(args.tag)
    coco = load_coco()
    circ = Circuit()
    disc_ids = sorted(fit["discovery_images"])
    if args.limit:
        disc_ids = disc_ids[:args.limit]
    saved_recs = {}
    for r in json.loads(BOUNDARY_PILOT.read_text())["records"]:
        if r["image_id"] in disc_ids:
            saved_recs.setdefault(r["image_id"], []).append(r)
    rec_diff = {"pre_max_abs": 0.0, "active_flips": 0, "d_mismatch": 0, "fg_mismatch": 0, "cells": 0}
    by_img = {}
    for iid in disc_ids:
        recs, _ = cell_records(circ, coco, iid)
        for a, b in zip(recs, saved_recs[iid], strict=True):
            assert a["cell"] == b["cell"]
            rec_diff["cells"] += 1
            rec_diff["pre_max_abs"] = max(rec_diff["pre_max_abs"], abs(a["pre"] - b["pre"]))
            rec_diff["active_flips"] += int(a["active"] != b["active"])
            rec_diff["d_mismatch"] += int((a["d"] is None) != (b["d"] is None) or
                                          (a["d"] is not None and abs(a["d"] - b["d"]) > 1e-6))
            rec_diff["fg_mismatch"] += int(abs(a["fg"] - b["fg"]) > 1e-9)
        by_img[iid] = far_background(recs)
    with torch.no_grad():
        rows, _, checks, counts = score_images(circ, coco, by_img, fit)
    saved_rows = {}
    for r in fit["rows"]:
        saved_rows.setdefault(r["image_id"], []).append(r)
    row_diff = {"images_with_row_count_mismatch": 0, "measured_max_abs": 0.0, "raw_shortlist_max_abs": 0.0,
                "direction_or_offset_mismatch": 0}
    new_by = {}
    for r in rows:
        new_by.setdefault(r["image_id"], []).append(r)
    for iid in disc_ids:
        a_rows, b_rows = new_by.get(iid, []), saved_rows.get(iid, [])
        if len(a_rows) != len(b_rows):
            row_diff["images_with_row_count_mismatch"] += 1
            continue
        for a, b in zip(a_rows, b_rows):
            row_diff["direction_or_offset_mismatch"] += int(a["direction"] != b["direction"] or a["offset"] != b["offset"])
            row_diff["measured_max_abs"] = max(row_diff["measured_max_abs"], abs(a["measured"] - b["measured"]))
            row_diff["raw_shortlist_max_abs"] = max(row_diff["raw_shortlist_max_abs"],
                                                    abs(a["pred_raw_shortlist"] - b["pred_shortlist_229_173_43"]))
    # scorer check: score the saved fit rows with the same scorer
    consts = fit["prediction_constants"]
    saved_scored = []
    for r in fit["rows"]:
        if r["image_id"] not in disc_ids:
            continue
        cond = f"{r['direction']}:{r['offset']}"
        raw = r["pred_shortlist_229_173_43"]
        saved_scored.append({"image_id": r["image_id"], "direction": r["direction"], "offset": r["offset"],
                             "measured": r["measured"], "residual": r["measured"] - raw, "pred_raw_shortlist": raw,
                             "remainder_outside_shortlist": r["remainder_outside_shortlist"],
                             "pred_corrected_shortlist": raw + consts[cond]["shortlist_residual"],
                             "pred_direction_only": consts[cond]["direction_only"]})
    scores = score(rows, fit)
    saved_scores = score(saved_scored, fit)
    mae_diff = max(abs(scores[c]["mae"][p]["mean"] - saved_scores[c]["mae"][p]["mean"])
                   for c in CONDITIONS if scores.get(c) and saved_scores.get(c) for p in PREDICTIONS)
    refit_diff = {}
    if not args.limit:
        for cond in CONDITIONS:
            dname, off = cond.split(":")
            rs = [r for r in rows if r["direction"] == dname and r["offset"] == off]
            refit_diff[cond] = {"direction_only": image_weighted_median(rs, "measured") - consts[cond]["direction_only"],
                                "shortlist_residual": image_weighted_median(rs, "residual") -
                                consts[cond]["shortlist_residual"]}
    mx, bad = run_checks(checks)
    failures = list(bad)
    if rec_diff["active_flips"] or rec_diff["d_mismatch"] or rec_diff["fg_mismatch"] or rec_diff["pre_max_abs"] > TOL:
        failures.append("records differ from boundary_preference_pilot.json")
    if row_diff["images_with_row_count_mismatch"] or row_diff["direction_or_offset_mismatch"] or \
            row_diff["measured_max_abs"] > TOL or row_diff["raw_shortlist_max_abs"] > TOL:
        failures.append("rows differ from the frozen fit")
    if mae_diff > TOL:
        failures.append("scorer does not reproduce discovery MAE from saved rows")
    if refit_diff and max(abs(v) for d in refit_diff.values() for v in d.values()) > TOL:
        failures.append("discovery medians do not reproduce the frozen constants")
    counts.update({"discovery_images": len(disc_ids), "images_with_pairs": len(new_by), "pairs": len(rows) // 4})
    out = {"mode": "discovery smoke (no fresh image read)", "fit": str(FIT.relative_to(REPO)), "fit_sha256": sha256(FIT),
           "limit": args.limit, "record_comparison": rec_diff, "row_comparison": row_diff,
           "scorer_mae_max_abs_difference_vs_saved_rows": mae_diff, "constant_replay_difference": refit_diff,
           "checks_max": mx, "counts": counts, "failures": failures, "scores": scores}
    with jf.open("x") as f:
        json.dump(out, f, indent=2)
    header = [f"Discovery replay through the fresh-test code path. {len(disc_ids)} discovery images; no fresh image read.",
              f"Result: **{'PASS' if not failures else 'FAIL: ' + '; '.join(failures)}**.", "",
              f"- records vs boundary pilot: {rec_diff}",
              f"- rows vs frozen fit: {row_diff}",
              f"- scorer MAE vs saved fit rows: max abs difference {mae_diff:.2e}",
              f"- frozen constants replayed from discovery: "
              + ("skipped (--limit)" if not refit_diff else
                 f"max abs difference {max(abs(v) for d in refit_diff.values() for v in d.values()):.2e}"),
              "", "These are discovery scores, on the pairs used to fit the constants. They check the code, not generalization."]
    md = summary_md(f"Fresh-test discovery smoke: {args.tag}", header, scores, mx, counts)
    with mf.open("x") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}")
    if failures:
        raise SystemExit("discovery smoke FAILED: " + "; ".join(failures))


def mode_fresh(args, fit):
    jf, mf = outputs(args.tag)
    rf = AUDIT / f"shortlist_fresh_{args.tag}_records.json"
    if rf.exists():
        raise SystemExit(f"{rf} already exists. Choose a fresh --tag.")
    manifest = json.loads(Path(args.manifest).read_text())
    if manifest["frozen_fit"]["sha256"] != sha256(FIT):
        raise SystemExit("frozen fit changed since the manifest was written; stopping")
    if manifest["frozen_fit"]["prediction_constants"] != fit["prediction_constants"]:
        raise SystemExit("prediction constants differ from the manifest; stopping")
    if manifest["script"]["sha256"] != sha256(__file__):
        print("NOTE: script changed since the manifest was written; the protocol fields are re-checked below.",
              flush=True)
    if manifest["primary_endpoint"]["condition"] != PRIMARY or list(manifest["split"]["slice"]) != list(FRESH_SLICE):
        raise SystemExit("manifest protocol differs from the script; stopping")
    coco = load_coco()
    ids = shuffled_val_ids(coco)
    fresh_ids = ids[FRESH_SLICE[0]:FRESH_SLICE[1]]
    if fresh_ids != manifest["split"]["image_ids"]:
        raise SystemExit("recomputed fresh IDs differ from the manifest; stopping")
    report = freshness_report(coco, fresh_ids)
    if report["overlap_with_reserved_slices"] or report["overlap_with_saved_manifests"] or report["missing_image_files"]:
        raise SystemExit("fresh slice now overlaps saved manifests or files are missing; stopping")
    if set(fit["discovery_images"]) & set(fresh_ids):
        raise SystemExit("fresh slice overlaps the fit images; stopping")
    print(f"manifest verified: {len(fresh_ids)} fresh images, fit sha256 {manifest['frozen_fit']['sha256'][:12]}", flush=True)

    circ = Circuit()
    by_img, all_recs = {}, []
    usable_imgs = 0
    with torch.no_grad():
        for iid in fresh_ids:
            recs, usable = cell_records(circ, coco, iid)
            usable_imgs += int(usable > 0)
            all_recs += recs
            far = far_background(recs)
            if far:
                by_img[iid] = far
        with rf.open("x") as f:
            json.dump({"manifest": args.manifest, "records": all_recs}, f)
        print(f"records saved: {rf} ({len(all_recs)} cells)", flush=True)
        rows, pairs, checks, counts = score_images(circ, coco, by_img, fit)
    mx, bad = run_checks(checks)
    if bad:
        with jf.open("x") as f:
            json.dump({"status": "stopped before scoring: reconstruction check failed", "checks_max": mx}, f, indent=2)
        raise SystemExit(f"reconstruction check failed before scoring: {bad}")
    counts = {"slice_images": len(fresh_ids), "images_with_usable_masks": usable_imgs,
              "images_with_far_background_cells": len(by_img),
              "images_with_matched_pairs": len({p['image_id'] for p in pairs}), "matched_pairs": len(pairs),
              "rows (pairs x 2 directions x 2 offsets)": len(rows)} | counts
    scores = score(rows, fit)
    out = {"manifest": args.manifest, "manifest_sha256": sha256(args.manifest), "fit": str(FIT.relative_to(REPO)),
           "fit_sha256": sha256(FIT), "weights": circ.weights_name, "fresh_images": fresh_ids, "counts": counts,
           "checks_max": mx, "primary_endpoint": PRIMARY, "primary_verdict": verdict(scores[PRIMARY]) if scores.get(PRIMARY) else None,
           "scores": scores, "pairs": pairs, "rows": rows}
    with jf.open("x") as f:
        json.dump(out, f, indent=2)
    header = [f"COCO val2017 ids[{FRESH_SLICE[0]}:{FRESH_SLICE[1]}], registered in `{args.manifest}` before scoring. "
              f"Frozen fit: `{FIT.relative_to(REPO)}` (46 discovery images). Nothing refitted.",
              "Predictions: raw shortlist = exact 229+173+43 contribution; corrected = raw + frozen residual constant; "
              "direction-only = frozen discovery median."]
    md = summary_md(f"Fresh-image test of the corrected shortlist: {args.tag}", header, scores, mx, counts)
    with mf.open("x") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"saved: {jf}\nsaved: {mf}\nsaved: {rf}")


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--discovery-smoke", action="store_true")
    g.add_argument("--write-manifest", action="store_true")
    g.add_argument("--manifest")
    p.add_argument("--tag", required=True)
    p.add_argument("--limit", type=int, default=0, help="discovery smoke only: first N discovery images")
    args = p.parse_args()
    if args.limit and not args.discovery_smoke:
        p.error("--limit applies to --discovery-smoke only")
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    fit = load_fit()
    if args.write_manifest:
        mode_manifest(args, fit)
    elif args.discovery_smoke:
        mode_discovery_smoke(args, fit)
    else:
        mode_fresh(args, fit)


if __name__ == "__main__":
    main()
