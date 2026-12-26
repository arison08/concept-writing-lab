"""Global channel-to-output map for every SSDLite prediction head.

Protocol: research/phase_protocols/head_channel_map.md.
Outputs:  research/audit/phase_runs/head_channel_map/ (nothing is written anywhere else).

Each head level is depthwise conv + BN + ReLU6 followed by a 1 x 1 readout, so every output is exactly
Y_o = sum_c W[o, c] * post_c + b_o. The depthwise conv mixes space, not channels, so head channel c depends only on
backbone feature channel c. This runner measures, for every output (6 levels x 6 anchor types x {dx, dy, dw, dh,
person logit}) and every cell stratum, how much of Y's variance each channel carries:

    share_c = W[o, c] * Cov(post_c, Y_o) / Var(Y_o),   sum_c share_c = 1 exactly.

Pooled shares mix differences between photos with differences within a photo, so within-image shares (per-image
means removed) are reported alongside. Magnitude shares |W[o, c]| * mean(post_c) / sum are a third view.

Stages (each tag is written once)
  smoke --tag T              4 tuning images: ordering and reconstruction checks, planted shares, bootstrap
  run   --smoke S --tag T    tuning [0:500] -> score.json, channel_shares.npz, report.md
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.ops import box_iou

STUDY = "head_channel_map"
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "research" / "audit" / "phase_runs" / STUDY
PROTOCOL = REPO / "research" / "phase_protocols" / f"{STUDY}.md"
COCO_ROOT = Path.home() / "data/coco"

# ---- frozen design constants (protocol)
POOL = (0, 500)                       # tuning slice; sealed reserves are never read
N_SMOKE = 4
PERSON = 1
COORDS = ("dx", "dy", "dw", "dh")
STRATA = ("all", "matched_person", "matched_other")
PRIMARY = {"head": "reg", "level": 0, "anchor": 5, "coord": 2, "channel": 229}   # level-0 row 22
NAMED = (229, 173, 43)                 # the channel-229 thread's channels, reported at level 0
TOP_K = 10
BOOT_REPS, BOOT_SEED = 2000, 20261208
MINOR_BAR, MAJOR_BAR = 0.05, 0.20      # primary reading thresholds on 229's pooled share
STABLE_RHO = 0.8
TOL = {"order": 1e-5, "explicit": 1e-4, "sum": 1e-9, "planted": 1e-9}


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tuning_ids(coco: COCO) -> list[int]:
    """Return the tuning slice image IDs.

    Returns
    -------
    list of int
        Sorted val2017 IDs shuffled with ``random.Random(0)``, positions ``POOL``.
    """
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    return ids[POOL[0]:POOL[1]]


def head_blocks(model) -> dict[str, list]:
    """Return the per-level (depthwise block, readout conv) pairs for both heads."""
    return {"reg": list(model.head.regression_head.module_list),
            "cls": list(model.head.classification_head.module_list)}


def readout(head: str, block, n_anchor: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the readout weights and biases for one level, shaped (A, K, C) and (A, K).

    For the classification head only the person logit is kept, so K = 1.
    """
    conv = block[1]
    w = conv.weight.detach().double().cpu().numpy()[:, :, 0, 0]
    b = conv.bias.detach().double().cpu().numpy()
    k_all = w.shape[0] // n_anchor
    w, b = w.reshape(n_anchor, k_all, -1), b.reshape(n_anchor, k_all)
    if head == "cls":
        w, b = w[:, PERSON:PERSON + 1], b[:, PERSON:PERSON + 1]
    return w, b


def forward_image(model, preprocess, coco: COCO, image_id: int, device) -> dict:
    """Run one image and return per-level activations, outputs and stratum masks.

    Parameters
    ----------
    model : torchvision SSD
        The pretrained SSDLite in eval mode.
    preprocess : callable
        ``weights.transforms()``.
    coco : COCO
        val2017 annotations.
    image_id : int
        COCO image ID.
    device : torch.device
        Device for the forward pass.

    Returns
    -------
    dict
        ``levels``: list of dicts with ``post`` {head: (C, H, W) float64}, ``y_real`` {head: (A, K, H, W)},
        ``masks`` {stratum: (A, H, W) bool}; ``order_err``: max error of the per-level outputs against
        ``model.head`` in torchvision's flattened anchor order.
    """
    info = coco.imgs[image_id]
    image = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
    inputs, _ = model.transform([preprocess(image).to(device)])
    features = list(model.backbone(inputs.tensors).values())
    anchors = model.anchor_generator(inputs, features)[0]
    full = model.head(features)
    n_anchor = model.anchor_generator.num_anchors_per_location()

    anns = [a for a in coco.imgToAnns[image_id] if not a["iscrowd"] and min(a["bbox"][2:]) > 0]
    matched = torch.full((anchors.shape[0],), -1, dtype=torch.long, device=device)
    labels = torch.zeros(0, dtype=torch.long, device=device)
    if anns:
        height, width = inputs.image_sizes[0]
        x, y, w, h = torch.tensor([a["bbox"] for a in anns], device=device).T
        boxes = torch.stack((x, y, x + w, y + h), dim=1)
        boxes *= torch.tensor([width / info["width"], height / info["height"]] * 2, device=device)
        matched = model.proposal_matcher(box_iou(boxes, anchors))
        labels = torch.tensor([a["category_id"] for a in anns], device=device)

    levels, flat = [], {"reg": [], "cls": []}
    start = 0
    for lvl, feat in enumerate(features):
        _, _, hh, ww = feat.shape
        a = n_anchor[lvl]
        lv = {"post": {}, "y_real": {}}
        for head, blocks in head_blocks(model).items():
            post = blocks[lvl][0](feat)
            y = blocks[lvl][1](post)
            k_all = y.shape[1] // a
            flat[head].append(y.view(1, a, k_all, hh, ww).permute(0, 3, 4, 1, 2).reshape(1, -1, k_all))
            y = y.view(a, k_all, hh, ww)
            if head == "cls":
                y = y[:, PERSON:PERSON + 1]
            lv["post"][head] = post[0].double().cpu().numpy()
            lv["y_real"][head] = y.double().cpu().numpy()
        idx = matched[start:start + hh * ww * a].view(hh, ww, a).permute(2, 0, 1)
        start += hh * ww * a
        hit = idx >= 0
        lab = torch.where(hit, labels[idx.clamp(min=0)] if len(labels) else idx, torch.zeros_like(idx))
        lv["masks"] = {"all": np.ones((a, hh, ww), bool),
                       "matched_person": (hit & (lab == PERSON)).cpu().numpy(),
                       "matched_other": (hit & (lab != PERSON)).cpu().numpy()}
        levels.append(lv)
    order_err = max(float((torch.cat(flat["reg"], 1) - full["bbox_regression"]).abs().max()),
                    float((torch.cat(flat["cls"], 1) - full["cls_logits"]).abs().max()))
    return {"levels": levels, "order_err": order_err}


def image_sums(post: np.ndarray, w: np.ndarray, b: np.ndarray, mask: np.ndarray) -> dict:
    """Return the sufficient statistics of one image for one head, level and stratum.

    Parameters
    ----------
    post : ndarray, shape (C, H, W)
        Post-ReLU6 head activations.
    w : ndarray, shape (A, K, C)
        Readout weights.
    b : ndarray, shape (A, K)
        Readout biases.
    mask : ndarray of bool, shape (A, H, W)
        Cells in the stratum, per anchor type.

    Returns
    -------
    dict
        ``n`` (A,), ``sp`` (A, C), ``sy`` (A, K), ``syy`` (A, K), ``spy`` (A, K, C), and the within-image centred
        ``wpy`` (A, K, C) and ``wyy`` (A, K). Y is the explicit float64 reconstruction, so shares sum to 1 exactly.
    """
    y = np.einsum("akc,chw->akhw", w, post) + b[:, :, None, None]
    m = mask.astype(np.float64)
    n = m.sum((1, 2))
    sp = np.einsum("ahw,chw->ac", m, post)
    sy = np.einsum("ahw,akhw->ak", m, y)
    syy = np.einsum("ahw,akhw->ak", m, y * y)
    spy = np.einsum("ahw,akhw,chw->akc", m, y, post)
    safe = np.maximum(n, 1)[:, None]
    wpy = spy - sp[:, None, :] * (sy / safe)[:, :, None]
    wyy = syy - sy * sy / safe
    return {"n": n, "sp": sp, "sy": sy, "syy": syy, "spy": spy, "wpy": wpy, "wyy": wyy, "y": y}


def shares(tot: dict, w: np.ndarray) -> dict:
    """Return pooled, within-image and magnitude shares from summed statistics.

    Parameters
    ----------
    tot : dict
        Summed ``image_sums`` fields (without ``y``).
    w : ndarray, shape (A, K, C)
        Readout weights.

    Returns
    -------
    dict
        ``pooled``, ``within``, ``magnitude``: (A, K, C) arrays (NaN where the variance or count is zero);
        ``var_pooled``, ``var_within``: (A, K).
    """
    n = tot["n"][:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        mp, my = tot["sp"] / n, tot["sy"] / n
        cov = tot["spy"] / n[:, :, None] - mp[:, None, :] * my[:, :, None]
        var = tot["syy"] / n - my * my
        pooled = w * cov / var[:, :, None]
        var_w = tot["wyy"] / n
        within = w * (tot["wpy"] / n[:, :, None]) / var_w[:, :, None]
        mag = np.abs(w) * mp[:, None, :]
        magnitude = mag / mag.sum(-1, keepdims=True)
    return {"pooled": pooled, "within": within, "magnitude": magnitude, "var_pooled": var, "var_within": var_w}


def k_reach(share: np.ndarray, level: float) -> int | None:
    """Return how many top channels (by share, descending) reach a cumulative share, or None if undefined."""
    if not np.isfinite(share).all():
        return None
    cum = np.cumsum(np.sort(share)[::-1])
    hit = np.nonzero(cum >= level)[0]
    return int(hit[0] + 1) if len(hit) else None


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    """Return the Spearman rank correlation of two vectors, or None if either is not finite."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def rank_of(share: np.ndarray, channel: int) -> int:
    """Return the 1-based rank of a channel by descending share."""
    return int((share > share[channel]).sum() + 1)


def bootstrap_primary(per_image: dict, w: np.ndarray, reps: int, seed: int) -> dict:
    """Return image-bootstrap intervals for the primary channel's pooled share and rank.

    Parameters
    ----------
    per_image : dict
        Per-image arrays for the primary output: ``n`` (N,), ``sp`` (N, C), ``sy`` (N,), ``syy`` (N,), ``spy`` (N, C).
    w : ndarray, shape (C,)
        Readout weights of the primary output.
    reps, seed : int
        Bootstrap replicates and RNG seed.

    Returns
    -------
    dict
        Point estimate, 95% percentile interval for the share, rank interval, and the image count.
    """
    keep = per_image["n"] > 0
    arr = {k: v[keep] for k, v in per_image.items()}
    n_img = int(keep.sum())
    rng = np.random.default_rng(seed)
    ch = PRIMARY["channel"]

    def stat(counts: np.ndarray) -> tuple[float, int]:
        n = counts @ arr["n"]
        mp, my = counts @ arr["sp"] / n, counts @ arr["sy"] / n
        var = counts @ arr["syy"] / n - my * my
        share = w * (counts @ arr["spy"] / n - mp * my) / var
        return float(share[ch]), rank_of(share, ch)

    point = stat(np.ones(n_img))
    draws = np.array([stat(np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float))
                      for _ in range(reps)])
    return {"share": point[0], "share_ci95": np.percentile(draws[:, 0], [2.5, 97.5]).tolist(),
            "rank": point[1], "rank_ci95": np.percentile(draws[:, 1], [2.5, 97.5]).tolist(), "images": n_img}


def collect(model, preprocess, coco, ids, device) -> tuple[dict, dict, dict, dict]:
    """Accumulate statistics over images, split into halves by position (even = A, odd = B).

    Returns
    -------
    tuple of dict
        ``totals[(head, level, stratum, half)]`` summed statistics, ``primary[stratum]`` per-image arrays for the
        primary output, ``checks`` (worst ordering and explicit-reconstruction errors, image count) and
        ``weights[(head, level)]`` readout weights and biases.
    """
    totals, primary = {}, {s: {k: [] for k in ("n", "sp", "sy", "syy", "spy")} for s in ("all", "matched_person")}
    checks = {"order_err": 0.0, "explicit_err": 0.0, "images": 0}
    weights = None
    for pos, image_id in enumerate(ids):
        with torch.inference_mode():
            res = forward_image(model, preprocess, coco, image_id, device)
        if weights is None:
            weights = {(h, l): readout(h, blocks[l], res["levels"][l]["y_real"][h].shape[0])
                       for h, blocks in head_blocks(model).items() for l in range(len(res["levels"]))}
        checks["order_err"] = max(checks["order_err"], res["order_err"])
        checks["images"] += 1
        half = "A" if pos % 2 == 0 else "B"
        for lvl, lv in enumerate(res["levels"]):
            for head in ("reg", "cls"):
                w, b = weights[(head, lvl)]
                for stratum in STRATA:
                    s = image_sums(lv["post"][head], w, b, lv["masks"][stratum])
                    if stratum == "all":
                        err = float(np.abs(s["y"] - lv["y_real"][head]).max())
                        checks["explicit_err"] = max(checks["explicit_err"], err)
                    s.pop("y")
                    key = (head, lvl, stratum, half)
                    totals[key] = s if key not in totals else {k: totals[key][k] + v for k, v in s.items()}
                    if (head, lvl) == (PRIMARY["head"], PRIMARY["level"]) and stratum in primary:
                        a, k = PRIMARY["anchor"], PRIMARY["coord"]
                        p = primary[stratum]
                        p["n"].append(s["n"][a]); p["sp"].append(s["sp"][a]); p["sy"].append(s["sy"][a, k])
                        p["syy"].append(s["syy"][a, k]); p["spy"].append(s["spy"][a, k])
        print(f"[{pos + 1}/{len(ids)}] image {image_id}", flush=True)
    primary = {s: {k: np.array(v) for k, v in p.items()} for s, p in primary.items()}
    return totals, primary, checks, weights


def summarise(totals: dict, weights: dict, n_levels: int) -> tuple[list, dict, float]:
    """Return per-output summary rows, full share arrays and the worst share-sum error."""
    rows, arrays, sum_err = [], {}, 0.0
    for head in ("reg", "cls"):
        for lvl in range(n_levels):
            w, _ = weights[(head, lvl)]
            for stratum in STRATA:
                parts = {h: totals[(head, lvl, stratum, h)] for h in ("A", "B")}
                full = {k: parts["A"][k] + parts["B"][k] for k in parts["A"]}
                sh, sa, sb = shares(full, w), shares(parts["A"], w), shares(parts["B"], w)
                arrays[f"{head}_L{lvl}_{stratum}_pooled"] = sh["pooled"]
                arrays[f"{head}_L{lvl}_{stratum}_within"] = sh["within"]
                arrays[f"{head}_L{lvl}_{stratum}_magnitude"] = sh["magnitude"]
                for a in range(w.shape[0]):
                    for k in range(w.shape[1]):
                        pooled = sh["pooled"][a, k]
                        name = COORDS[k] if head == "reg" else "person_logit"
                        row = {"head": head, "level": lvl, "anchor": a, "output": name, "stratum": stratum,
                               "cells": int(full["n"][a]), "var_pooled": float(sh["var_pooled"][a, k]),
                               "var_within": float(sh["var_within"][a, k])}
                        if not np.isfinite(pooled).all():
                            rows.append({**row, "defined": False})
                            continue
                        sum_err = max(sum_err, abs(float(pooled.sum()) - 1.0))
                        top = np.argsort(pooled)[::-1][:TOP_K]
                        within = sh["within"][a, k]
                        top_a = np.argsort(sa["pooled"][a, k])[::-1][:TOP_K]
                        top_b = np.argsort(sb["pooled"][a, k])[::-1][:TOP_K]
                        row.update({
                            "defined": True,
                            "top_pooled": [[int(c), float(pooled[c])] for c in top],
                            "top_within": ([[int(c), float(within[c])] for c in np.argsort(within)[::-1][:TOP_K]]
                                           if np.isfinite(within).all() else None),
                            "top_magnitude": [[int(c), float(sh["magnitude"][a, k, c])]
                                              for c in np.argsort(sh["magnitude"][a, k])[::-1][:TOP_K]],
                            "k50": k_reach(pooled, 0.5), "k80": k_reach(pooled, 0.8),
                            "split_spearman": spearman(sa["pooled"][a, k], sb["pooled"][a, k]),
                            "split_top10_overlap": (len(set(top_a) & set(top_b))
                                                    if np.isfinite(sa["pooled"][a, k]).all()
                                                    and np.isfinite(sb["pooled"][a, k]).all() else None),
                        })
                        if lvl == 0:
                            row["named"] = {str(c): {"share": float(pooled[c]), "rank": rank_of(pooled, c),
                                                     "within": float(within[c]) if np.isfinite(within).all()
                                                     else None} for c in NAMED}
                        rows.append(row)
    return rows, arrays, sum_err


def planted_check() -> float:
    """Return the share error on a planted table where one channel carries all output variance."""
    rng = np.random.default_rng(0)
    c, j = 12, 7
    post = np.full((c, 5, 5), 0.5)
    post[j] = rng.uniform(0, 6, (5, 5))
    w = rng.normal(size=(1, 1, c))
    s = image_sums(post, w, np.zeros((1, 1)), np.ones((1, 5, 5), bool))
    s.pop("y")
    sh = shares(s, w)["pooled"][0, 0]
    expect = np.zeros(c)
    expect[j] = 1.0
    return float(np.abs(sh - expect).max())


def reading(boot: dict) -> str:
    """Return the frozen reading of channel 229's pooled width share (protocol, primary)."""
    lo, hi = boot["share_ci95"]
    if hi < MINOR_BAR:
        return "minor_lever"
    if lo >= MAJOR_BAR:
        return "major_lever"
    return "intermediate"


def report(score: dict) -> str:
    """Return a short markdown report of the primary result and the most concentrated outputs."""
    lines = [f"# {STUDY} {score['tag']}", "", f"Images: {score['checks']['images']}. Evidence class: "
             "exploratory engineering (tuning slice, previously exposed).", "", "## Primary: channel 229, level-0 "
             "type-5 width", ""]
    for stratum, b in score["primary"].items():
        lines.append(f"- **{stratum}**: share {b['share']:.4f} [{b['share_ci95'][0]:.4f}, {b['share_ci95'][1]:.4f}],"
                     f" rank {b['rank']} [{b['rank_ci95'][0]:.0f}, {b['rank_ci95'][1]:.0f}], {b['images']} images,"
                     f" reading **{b['reading']}**")
    lines += ["", "## Level-0 regression outputs, all cells", "", "| anchor | output | k50 | k80 | split rho | "
              "top 5 channels (pooled share) |", "|---|---|---|---|---|---|"]
    for r in score["outputs"]:
        if r["head"] == "reg" and r["level"] == 0 and r["stratum"] == "all" and r["defined"]:
            top = ", ".join(f"{c} ({s:.3f})" for c, s in r["top_pooled"][:5])
            rho = "—" if r["split_spearman"] is None else f"{r['split_spearman']:.2f}"
            lines.append(f"| {r['anchor']} | {r['output']} | {r['k50']} | {r['k80']} | {rho} | {top} |")
    return "\n".join(lines) + "\n"


def load(device):
    """Return the pretrained model, its preprocessing transform and the COCO annotations."""
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval().to(device)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    return model, weights.transforms(), coco


def run_stage(stage: str, tag: str, smoke_path: str | None) -> None:
    """Run the smoke or the full stage and write its outputs."""
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hashes = {"runner": sha256(Path(__file__)), "protocol": sha256(PROTOCOL) if PROTOCOL.exists() else None}
    OUT.mkdir(parents=True, exist_ok=True)
    if stage == "smoke":
        dest = OUT / f"smoke__{tag}.json"
    else:
        smoke = json.loads(Path(smoke_path).read_text())
        if not smoke["pass"] or smoke["hashes"] != hashes:
            raise SystemExit("smoke did not pass, or the runner/protocol changed since the smoke")
        dest = OUT / f"run__{tag}"
    if dest.exists():
        raise SystemExit(f"{dest} exists; use a new tag")

    model, preprocess, coco = load(device)
    ids = tuning_ids(coco)
    if stage == "smoke":
        ids = ids[:N_SMOKE]
    t0 = time.time()
    totals, primary, checks, weights = collect(model, preprocess, coco, ids, device)
    rows, arrays, sum_err = summarise(totals, weights, len(model.head.regression_head.module_list))
    reps = 200 if stage == "smoke" else BOOT_REPS
    boot = {}
    w_primary = weights[(PRIMARY["head"], PRIMARY["level"])][0][PRIMARY["anchor"], PRIMARY["coord"]]
    for stratum, arr in primary.items():
        if (arr["n"] > 0).sum() >= 2:
            boot[stratum] = bootstrap_primary(arr, w_primary, reps, BOOT_SEED)
            boot[stratum]["reading"] = reading(boot[stratum])
    checks.update({"share_sum_err": sum_err, "planted_err": planted_check()})
    checks["pass"] = (checks["order_err"] <= TOL["order"] and checks["explicit_err"] <= TOL["explicit"]
                      and checks["share_sum_err"] <= TOL["sum"] and checks["planted_err"] <= TOL["planted"])
    score = {"study": STUDY, "stage": stage, "tag": tag, "hashes": hashes, "device": str(device),
             "pool": list(POOL), "image_ids": [int(i) for i in ids], "seconds": round(time.time() - t0, 1),
             "checks": checks, "primary": boot, "outputs": rows}
    if stage == "smoke":
        score["pass"] = checks["pass"]
        dest.write_text(json.dumps(score, indent=1))
    else:
        if not checks["pass"]:
            raise SystemExit(f"checks failed: {checks}")
        dest.mkdir()
        (dest / "score.json").write_text(json.dumps(score, indent=1))
        np.savez_compressed(dest / "channel_shares.npz", **arrays)
        (dest / "report.md").write_text(report(score))
    print(json.dumps({"dest": str(dest), "checks": checks,
                      "primary": {s: {k: b[k] for k in ("share", "share_ci95", "rank", "reading")}
                                  for s, b in boot.items()}}, indent=1))


def main() -> None:
    """Parse the command line and run a stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("smoke", "run"))
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", help="smoke JSON that the run must match (run only)")
    args = parser.parse_args()
    if args.stage == "run" and not args.smoke:
        parser.error("run needs --smoke")
    run_stage(args.stage, args.tag, args.smoke)


if __name__ == "__main__":
    main()
