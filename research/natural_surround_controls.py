"""Natural-texture surround and matched phase-shuffled controls for the input-53 surround study.

Standalone. It reuses the natural annulus of research/block89_transfer.py (SurroundGrid.texture "nat") and the pilot's
surround family, read-only, and never writes to block89_transfer artifacts. Discovery images only.

Commands
  pixels   --set smoke16|subset --tag T   pixel-only: reproduce the old shuffle, build the redesigned shuffle with a
                                          seeded retry budget, record every attempt and failure (no detector forward)
  report   --smoke16 JSON --subset JSON --tag T   comparison report (Markdown) from the two pixel runs
  detector-smoke --tag T                  at most two discovery images, four matched arms with fixed SE gains; refuses
                                          while a block89_transfer run is active

Old control (block89_transfer v1): phase-randomise the centred photo luminance over the whole 128 px square, then mask
with the annulus taper and normalise. The in-band fraction of the final perturbation then depends on content outside
the annulus (centre object, corners) and on one random draw.

Redesigned control (annulus_matched): (1) amplitude spectrum of the tapered annulus texture only, random phase;
(2) a few alternating projections between the Fourier amplitude of the final natural perturbation and the annulus taper
(least-squares projection onto {taper * w}); (3) masked centring and normalisation as for the natural arm; (4) a final
scale so the clipped (fed) annulus RMS equals the natural arm's fed annulus RMS. Attempts are drawn in a fixed seed order
and the first that passes every pixel bar is used. Projections are kept few because amplitude plus support is a
phase-retrieval problem: enough iterations can reconstruct the natural texture or its 180-degree rotation, so phase
disruption is measured against both.
"""
import argparse
import contextlib
import io
import json
import os
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from block89_transfer import SurroundGrid, surround_stats
from spatial_trace_runner import store
from visual_runner.families import lum, stable_seed

REPO = store.REPO
B89_TOML = REPO / "research/spatial_trace_protocols/block89_transfer.toml"
B89_SMOKE = REPO / "research/audit/spatial_trace_runs/block89_transfer__smoke__smoke_v3"
OUT = REPO / "research/audit/natural_surround_runs"
SCRIPT = Path(__file__).resolve()

# Registered before any redesigned control was rendered. The first four bars and the cell pass rate are the block89
# natural controls unchanged; RMS match and phase disruption are added because the redesign optimises the spectrum.
CONFIG = {
    "seed": 20261204,
    "contrast": 0.12,
    "band_px": [24, 48],
    "retry_budget": 16,
    "projections": 5,
    "projection_eps": 1e-2,
    "rms_match_steps": 4,
    "bars": {"min_native_rms": 0.03, "max_clip_fraction": 0.005, "rms_tolerance": 0.05,
             "band_ratio": [0.8, 1.25], "rms_match": [0.95, 1.05], "max_coherence": 0.25,
             "max_abs_corr": 0.25, "min_pass_fraction": 0.9},
    "octaves_px": [[8, 16], [16, 32], [24, 48], [32, 64], [64, 128]],
    "threads": 2,
}
METHODS = ("old", "old_retry", "annulus_matched")


def sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ environment
def pixel_env():
    # The detector loads images with 2 threads; the resize differs at the last bit with 1, so match it.
    torch.set_num_threads(CONFIG["threads"])
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
    from pycocotools.coco import COCO
    import far_background_cues as fb
    with B89_TOML.open("rb") as f:
        b89 = tomllib.load(f)
    trace = store.load_protocol(REPO / b89["source"]["trace_protocol"])
    fam = store.family(trace)
    grid = SurroundGrid(fam.cfg, fam.seed)
    model = ssdlite320_mobilenet_v3_large(weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(fb.COCO_ROOT / "annotations/instances_val2017.json"))
    ids, prov = store.split_ids(trace, "discovery")
    if b89["stimulus"]["natural"]["contrast"] != CONFIG["contrast"] or b89["stimulus"]["natural"]["band_px"] != CONFIG["band_px"]:
        raise SystemExit("natural contrast or band differs from block89")
    load = lambda iid: {"image_id": iid, "raw": fb.image_tensor(model, coco, iid), "cache": {}}
    return dict(b89=b89, trace=trace, grid=grid, ids=ids, prov=prov, load=load, cells=b89["units"]["cells"])


# ------------------------------------------------------------------------------------------------ constructions
def centred_texture(grid, image_ctx, cell):
    _, ys, xs = grid._geom(cell)
    _, mask = grid.masks()
    t = lum(image_ctx["raw"])[ys, xs].double()
    t = t - (mask * t).sum() / mask.sum()
    native = float(((mask * t.square()).sum() / mask.sum()).sqrt())
    return t, native


def old_shuffle(grid, image_ctx, cell, rng_seed):
    """block89 SurroundGrid.texture('shuf') with an explicit generator seed."""
    _, mask = grid.masks()
    t, _ = centred_texture(grid, image_ctx, cell)
    rng = np.random.default_rng(rng_seed)
    amp = np.abs(np.fft.fft2(t.numpy()))
    ph = np.angle(np.fft.fft2(rng.standard_normal(amp.shape)))
    t = torch.from_numpy(np.real(np.fft.ifft2(amp * np.exp(1j * ph))))
    w, _ = grid.normalise(t, mask.double(), CONFIG["contrast"])
    return w.float()


def annulus_matched(grid, image_ctx, cell, rng_seed, w_nat, projections=None):
    _, mask = grid.masks()
    m = mask.double().numpy()
    t, _ = centred_texture(grid, image_ctx, cell)
    rng = np.random.default_rng(rng_seed)
    amp = np.abs(np.fft.fft2(m * t.numpy()))
    ph = np.angle(np.fft.fft2(rng.standard_normal(amp.shape)))
    w, _ = grid.normalise(torch.from_numpy(np.real(np.fft.ifft2(amp * np.exp(1j * ph)))), mask.double(),
                          CONFIG["contrast"])
    w = w.numpy()
    target = np.abs(np.fft.fft2(m * w_nat.double().numpy()))
    eps = CONFIG["projection_eps"]
    for _ in range(CONFIG["projections"] if projections is None else projections):
        P = np.fft.fft2(m * w)
        p = np.real(np.fft.ifft2(target * np.exp(1j * np.angle(P))))
        w = p * m / (m * m + eps)
    w, _ = grid.normalise(torch.from_numpy(w), mask.double(), CONFIG["contrast"])
    return w.float()


def render(grid, image_ctx, cell, arm, p):
    """The parent's render with a given tapered surround perturbation p (bit-identical summation order)."""
    R, ys, xs = grid._geom(cell)
    base = grid.control_image(image_ctx, cell, None)
    center, _ = grid.masks()
    cc = grid.cfg["center"]
    add = torch.zeros(2 * R, 2 * R)
    if arm == "CS":
        add += center * grid.grating(cc["angle"], cc["period"], cc["contrast"], center)
    add += p
    img = base.clone()
    img[:, ys, xs] += add
    return img, base


def fed_delta(grid, cell, img, base):
    _, ys, xs = grid._geom(cell)
    return lum(img.clamp(0, 1) - base)[ys, xs].numpy().astype(np.float64)


def annulus_rms(grid, d):
    _, mask = grid.masks()
    region = (mask > 0.5).numpy()
    return float(np.sqrt((d[region] ** 2).mean()))


def matched_scale(grid, image_ctx, cell, p, target_rms):
    s, hist = 1.0, []
    for _ in range(CONFIG["rms_match_steps"]):
        img, base = render(grid, image_ctx, cell, "S", s * p)
        r = annulus_rms(grid, fed_delta(grid, cell, img, base))
        hist.append(r)
        if r <= 0:
            break
        s *= target_rms / r
    return s, hist


# ------------------------------------------------------------------------------------------------ statistics
def band_fraction(d, lo, hi):
    power = np.abs(np.fft.fft2(d)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(d.shape[0]), np.fft.fftfreq(d.shape[1]), indexing="ij")
    f = np.hypot(fy, fx)
    tot = power.sum()
    return float(power[(f >= 1 / hi) & (f <= 1 / lo)].sum() / tot) if tot > 0 else 0.0


def coherence(a, b, band):
    """Amplitude-weighted mean cos(phase difference) inside the band: 1 identical, 0 unrelated, -1 sign-flipped."""
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    fy, fx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing="ij")
    f = np.hypot(fy, fx)
    sel = (f >= 1 / band[1]) & (f <= 1 / band[0])
    cross = A[sel] * np.conj(B[sel])
    den = np.abs(cross).sum()
    return float(np.real(cross).sum() / den) if den > 0 else 0.0


def pair_stats(grid, cell, arms, native):
    """arms: {"nat": {"S": (img, base), "CS": ...}, "shuf": {...}}. All statistics on what the detector would see."""
    _, ys, xs = grid._geom(cell)
    _, mask = grid.masks()
    band = CONFIG["band_px"]
    st = {k: {a: surround_stats(img, base, ys, xs, mask, band) for a, (img, base) in v.items()} for k, v in arms.items()}
    dn = fed_delta(grid, cell, *arms["nat"]["S"])
    ds = fed_delta(grid, cell, *arms["shuf"]["S"])
    region = (mask > 0.5).numpy()
    rot = dn[::-1, ::-1].copy()
    corr = lambda a, b: float(np.corrcoef(a[region], b[region])[0, 1])
    bn = st["nat"]["S"]["fed"]["band_power_fraction"]
    out = {
        "native_rms": native,
        "band_ratio": st["shuf"]["S"]["fed"]["band_power_fraction"] / bn if bn > 0 else None,
        "rms_ratio": st["shuf"]["S"]["fed"]["rms_annulus"] / st["nat"]["S"]["fed"]["rms_annulus"],
        "max_clip_fraction": max(st[k][a]["clip_fraction_square"] for k in st for a in st[k]),
        "rms_fed_over_unclipped": [st[k][a]["rms_fed_over_unclipped"] for k in st for a in st[k]],
        "coherence": coherence(dn, ds, band), "coherence_rot180": coherence(rot, ds, band),
        "corr": corr(dn, ds), "corr_rot180": corr(rot, ds),
        "octave_log2_ratio": {f"{lo}-{hi}": float(np.log2(max(band_fraction(ds, lo, hi), 1e-12)
                                                         / max(band_fraction(dn, lo, hi), 1e-12)))
                              for lo, hi in CONFIG["octaves_px"]},
        "arms": st,
    }
    out["failures"] = failures(out)
    return out


def failures(s):
    b = CONFIG["bars"]
    f = []
    if s["native_rms"] < b["min_native_rms"]:
        f.append("native_rms")
    if s["max_clip_fraction"] > b["max_clip_fraction"]:
        f.append("clipping")
    if any(abs(r - 1) > b["rms_tolerance"] for r in s["rms_fed_over_unclipped"]):
        f.append("rms_vs_unclipped")
    if s["band_ratio"] is None or not b["band_ratio"][0] <= s["band_ratio"] <= b["band_ratio"][1]:
        f.append("band_ratio")
    if not b["rms_match"][0] <= s["rms_ratio"] <= b["rms_match"][1]:
        f.append("rms_match")
    if max(abs(s["coherence"]), abs(s["coherence_rot180"])) > b["max_coherence"]:
        f.append("phase_coherence")
    if max(abs(s["corr"]), abs(s["corr_rot180"])) > b["max_abs_corr"]:
        f.append("pixel_corr")
    return f


def natural_eligible(r):
    """The natural arm alone meets the clipping and RMS bars (a stimulus property no control can change)."""
    b = CONFIG["bars"]
    return all(r[a]["clip_fraction_square"] <= b["max_clip_fraction"]
               and abs(r[a]["rms_fed_over_unclipped"] - 1) <= b["rms_tolerance"] for a in ("nat_S", "nat_CS"))


def count_lists(lists):
    out = {}
    for x in lists:
        k = "+".join(x) or "none"
        out[k] = out.get(k, 0) + 1
    return out


def legacy_failures(s):
    """The block89 rule only (four bars), for reproducing its pass counts."""
    return [x for x in s["failures"] if x in ("native_rms", "clipping", "rms_vs_unclipped", "band_ratio")]


# ------------------------------------------------------------------------------------------------ per cell
def seeds(iid, cell, method, k):
    if method == "annulus_matched":
        return stable_seed(iid, *cell, "natural_shuffle_v2", k, base=CONFIG["seed"])
    b89_seed = stable_seed(iid, *cell, "natural_shuffle", base=ENV_B89_SEED[0])
    return b89_seed if k == 0 else stable_seed(iid, *cell, "natural_shuffle_retry", k, base=ENV_B89_SEED[0])


ENV_B89_SEED = [None]
BUDGET = [None]


def surround_p(grid, mask, w):
    return mask * w


def cell_record(env, image_ctx, cell, smoke_ref=None, projections=None):
    grid = env["grid"]
    iid = image_ctx["image_id"]
    _, mask = grid.masks()
    w_nat, native = grid.texture(image_ctx, cell, "nat", CONFIG["contrast"], env["b89"]["protocol"]["seed"])
    p_nat = surround_p(grid, mask, w_nat)
    nat_arms = {a: render(grid, image_ctx, cell, a, p_nat) for a in ("S", "CS")}
    nat_fed_rms = annulus_rms(grid, fed_delta(grid, cell, *nat_arms["S"]))
    rec = {"image_id": iid, "cell": list(cell), "native_rms": native, "nat_fed_annulus_rms": nat_fed_rms, "methods": {}}
    checks = {}
    # identity of the natural arm and the old shuffle with block89 (same function, same seed)
    w_old_b89, _ = grid.texture(image_ctx, cell, "shuf", CONFIG["contrast"], env["b89"]["protocol"]["seed"])
    checks["old_shuffle_reimplementation_equal"] = bool(torch.equal(
        w_old_b89, old_shuffle(grid, image_ctx, cell, seeds(iid, cell, "old", 0))))
    if smoke_ref is not None:
        ref = smoke_ref.get((iid, tuple(cell)))
        if ref is not None:
            got = {f"nat:{a}": measure_sha(nat_arms[a][0]) for a in ("S", "CS")}
            p_old = surround_p(grid, mask, w_old_b89)
            got |= {f"shuf:{a}": measure_sha(render(grid, image_ctx, cell, a, p_old)[0]) for a in ("S", "CS")}
            checks["block89_smoke_sha_equal"] = all(got[k] == ref[k] for k in got)
    for method in METHODS:
        budget = 1 if method == "old" else (BUDGET[0] or CONFIG["retry_budget"])
        attempts, accepted = [], None
        for k in range(budget):
            seed = seeds(iid, cell, method, k)
            if method == "annulus_matched":
                w = annulus_matched(grid, image_ctx, cell, seed, w_nat, projections)
                p = surround_p(grid, mask, w)
                scale, hist = matched_scale(grid, image_ctx, cell, p, nat_fed_rms)
                p = scale * p
            else:
                p = surround_p(grid, mask, old_shuffle(grid, image_ctx, cell, seed))
                scale, hist = 1.0, []
            arms = {"nat": nat_arms, "shuf": {a: render(grid, image_ctx, cell, a, p) for a in ("S", "CS")}}
            st = pair_stats(grid, cell, arms, native)
            row = {"attempt": k, "seed": seed, "scale": scale, "scale_rms_history": hist,
                   "failures": st["failures"], "legacy_failures": legacy_failures(st),
                   **{x: st[x] for x in ("band_ratio", "rms_ratio", "max_clip_fraction", "rms_fed_over_unclipped",
                                         "coherence", "coherence_rot180", "corr", "corr_rot180", "octave_log2_ratio")},
                   "shuf_S": st["arms"]["shuf"]["S"], "shuf_CS": st["arms"]["shuf"]["CS"]}
            if k == 0:
                rec.setdefault("nat_S", st["arms"]["nat"]["S"])
                rec.setdefault("nat_CS", st["arms"]["nat"]["CS"])
            attempts.append(row)
            if not st["failures"]:
                accepted = k
                break
        rec["methods"][method] = {"budget": budget, "attempts": attempts, "accepted": accepted,
                                  "first_attempt_pass": not attempts[0]["failures"],
                                  "first_attempt_legacy_pass": not attempts[0]["legacy_failures"]}
    rec["checks"] = checks
    return rec


def measure_sha(img):
    import hashlib
    return hashlib.sha256(img.clamp(0, 1).detach().float().contiguous().numpy().tobytes()).hexdigest()


def smoke_reference():
    """Rendered-image sha256 of the natural and old shuffled arms recorded by block89 smoke_v3 (read-only)."""
    _, payloads, _ = store.read_run(B89_SMOKE)
    ref = {}
    for p in payloads:
        for u in p["units"]:
            c = u["conditions"]
            ref[(u["image_id"], tuple(u["cell"]))] = {
                **{f"nat:{a}": c["nat"]["image_sha256"][a] for a in ("S", "CS")},
                **{f"shuf:{a}": c["shuf"]["image_sha256"][a] for a in ("S", "CS")},
                "legacy_pass": u["natural_controls"]["pass"], "band_ratio": u["natural_controls"]["band_ratio"]}
    return ref


# ------------------------------------------------------------------------------------------------ commands
def image_set(env, name):
    ids = env["ids"]
    return {"smoke16": ids[:2], "subset": ids[2:]}[name]


def cmd_pixels(args):
    env = pixel_env()
    ENV_B89_SEED[0] = env["b89"]["protocol"]["seed"]
    BUDGET[0] = args.budget
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"pixels__{args.set}__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    ids = image_set(env, args.set)
    ref = smoke_reference() if args.set == "smoke16" else None
    t0, rows = time.monotonic(), []
    for k, iid in enumerate(ids, 1):
        image_ctx = env["load"](iid)
        for cell in env["cells"]:
            rows.append(cell_record(env, image_ctx, tuple(cell), ref, args.projections))
        print(f"[{k}/{len(ids)}] image {iid} ({time.monotonic() - t0:.0f}s)", flush=True)
    rec = {"set": args.set, "image_ids": ids, "cells": env["cells"], "split_provenance": env["prov"],
           "config": CONFIG | ({"projections": args.projections} if args.projections is not None else {})
           | ({"retry_budget": args.budget, "budget_override": "post hoc"} if args.budget else {}),
           "script_sha256": sha(SCRIPT), "block89_toml_sha256": sha(B89_TOML),
           "block89_script_sha256": sha(REPO / "research/block89_transfer.py"),
           "block89_smoke": store.rel(B89_SMOKE) if ref else None, "detector_forwards": 0,
           "summary": summarise(rows, ref), "rows": rows}
    store.write_json(out, rec)
    print(json.dumps(rec["summary"], indent=1))
    print(store.rel(out))


def q(v):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if not v.size:
        return None
    return {"median": float(np.median(v)), "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)),
            "min": float(v.min()), "max": float(v.max())}


def summarise(rows, ref=None):
    n = len(rows)
    s = {"cells": n, "images": len({r["image_id"] for r in rows}),
         "checks": {"old_shuffle_reimplementation_equal": all(r["checks"]["old_shuffle_reimplementation_equal"] for r in rows)}}
    if ref is not None:
        s["checks"]["block89_smoke_sha_equal"] = all(r["checks"].get("block89_smoke_sha_equal", False) for r in rows)
        legacy = [ref[(r["image_id"], tuple(r["cell"]))]["legacy_pass"] for r in rows]
        mine = [r["methods"]["old"]["first_attempt_legacy_pass"] for r in rows]
        s["checks"]["block89_legacy_pass_reproduced"] = legacy == mine
        s["checks"]["block89_legacy_pass_count"] = [sum(legacy), n]
        s["checks"]["block89_band_ratio_max_abs"] = max(
            abs(ref[(r["image_id"], tuple(r["cell"]))]["band_ratio"] - r["methods"]["old"]["attempts"][0]["band_ratio"])
            for r in rows)
    bars = CONFIG["bars"]
    elig = [natural_eligible(r) for r in rows]
    s["natural_arm_eligible"] = sum(elig)
    for m in METHODS:
        acc = [r["methods"][m]["accepted"] for r in rows]
        acc_e = [a for a, e in zip(acc, elig) if e]
        first = [r["methods"][m]["attempts"][0] for r in rows]
        chosen = [r["methods"][m]["attempts"][a] for r, a in zip(rows, acc) if a is not None]
        fail_counts = {}
        for r in rows:
            for a in r["methods"][m]["attempts"]:
                for f in a["failures"]:
                    fail_counts[f] = fail_counts.get(f, 0) + 1
        best = [min(r["methods"][m]["attempts"], key=lambda a: (len(a["failures"]), abs(np.log(a["band_ratio"] or 1e-9))))
                for r, a in zip(rows, acc) if a is None]
        s[m] = {
            "first_attempt_legacy_pass": sum(r["methods"][m]["first_attempt_legacy_pass"] for r in rows),
            "first_attempt_pass": sum(r["methods"][m]["first_attempt_pass"] for r in rows),
            "accepted": sum(a is not None for a in acc), "pass_fraction": sum(a is not None for a in acc) / n,
            "meets_cell_bar": sum(a is not None for a in acc) / n >= bars["min_pass_fraction"],
            "accepted_eligible": sum(a is not None for a in acc_e),
            "pass_fraction_eligible": sum(a is not None for a in acc_e) / len(acc_e) if acc_e else None,
            "attempts_total": sum(len(r["methods"][m]["attempts"]) for r in rows),
            "attempts_used_when_accepted": q([a + 1 for a in acc if a is not None]),
            "failures_all_attempts": fail_counts,
            "first_attempt": {k: q([a[k] for a in first]) for k in ("band_ratio", "rms_ratio", "coherence",
                                                                    "coherence_rot180", "corr", "corr_rot180",
                                                                    "max_clip_fraction")},
            "accepted_residuals": {
                **{k: q([a[k] for a in chosen]) for k in ("band_ratio", "rms_ratio", "coherence", "coherence_rot180",
                                                          "corr", "corr_rot180", "max_clip_fraction")},
                "octave_log2_ratio": {o: q([a["octave_log2_ratio"][o] for a in chosen])
                                      for o in (chosen[0]["octave_log2_ratio"] if chosen else {})}},
            "unaccepted_best_failures": count_lists([b["failures"] for b in best]),
        }
    return s


# ------------------------------------------------------------------------------------------------ detector smoke
def block89_active():
    out = subprocess.run(["pgrep", "-af", "block89_transfer.py run"], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if "pgrep" not in l]


def cmd_detector_smoke(args):
    if active := block89_active():
        raise SystemExit(f"block89_transfer evaluation still running; pixel checks only:\n" + "\n".join(active))
    import block89_transfer as b89m
    from se_gain_runner.gains import hooks_left
    from spatial_trace_runner import measure
    out = OUT / f"detector_smoke__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    pix = json.loads(Path(args.pixels).read_text())
    if pix["set"] != "smoke16" or pix["script_sha256"] != sha(SCRIPT):
        raise SystemExit("--pixels must be this script's smoke16 run")
    _, trace, ctx, grid, keys = b89m.setup(2)
    ENV_B89_SEED[0] = b89m.load_protocol()["protocol"]["seed"]
    ids = pix["image_ids"][:2]
    det = ctx.det
    chosen = {(r["image_id"], tuple(r["cell"])): r["methods"]["annulus_matched"] for r in pix["rows"]}
    ref = {}
    _, payloads, _ = store.read_run(B89_SMOKE)
    for p in payloads:
        for u in p["units"]:
            ref[(u["image_id"], tuple(u["cell"]))] = u
    rows, _, mask = [], None, grid.masks()[1]
    for iid in ids:
        raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
        image_ctx = {"image_id": iid, "raw": raw, "cache": {}}
        for cell in map(tuple, trace["units"]["cells"]):
            m = chosen[(iid, cell)]
            if m["accepted"] is None:
                rows.append({"image_id": iid, "cell": list(cell), "skipped": "no accepted control"})
                continue
            att = m["attempts"][m["accepted"]]
            w_nat, _ = grid.texture(image_ctx, cell, "nat", CONFIG["contrast"], ENV_B89_SEED[0])
            w = annulus_matched(grid, image_ctx, cell, att["seed"], w_nat, pix["config"]["projections"])
            ctrl = grid.control_image(image_ctx, cell, None)
            C, _ = render_center(grid, image_ctx, cell)
            arms = {"nat": surround_p(grid, mask, w_nat), "shuf": att["scale"] * surround_p(grid, mask, w)}
            row = {"image_id": iid, "cell": list(cell), "seed": att["seed"], "scale": att["scale"], "conditions": {}}
            chk = {}
            # natural batch for the control gains, with hooked vs unhooked parity
            imgs0 = [ctrl, C.clamp(0, 1), render(grid, image_ctx, cell, "S", arms["nat"])[0].clamp(0, 1),
                     render(grid, image_ctx, cell, "CS", arms["nat"])[0].clamp(0, 1)]
            N, gN, _ = measure.forward(ctx, imgs0, [{} for _ in imgs0])
            chk["capture_vs_unhooked"] = measure.full_diff(N, det.forward(imgs0, batch=4))
            gains = {n: gN.computed[n][0].clone() for n in ctx.names}
            classes = det.fixed_classes(N, 0, cell, measure.ANCHORS)
            for name, p in arms.items():
                imgs = [ctrl, C.clamp(0, 1), render(grid, image_ctx, cell, "S", p)[0].clamp(0, 1),
                        render(grid, image_ctx, cell, "CS", p)[0].clamp(0, 1)]
                nat_out, gn, _ = measure.forward(ctx, imgs, [{} for _ in imgs])
                ctrl_gain_dev = max(float((gn.computed[n][0] - gains[n]).abs().max()) for n in ctx.names)
                four, _ = b89m.four_arm(ctx, imgs, [gains] * 4, cell, classes, keys, 1e-5)
                four["natural_interaction"] = {k: b89m.interaction(measure.readouts(ctx, nat_out, cell, classes), k)
                                               for k in keys}
                four["checks"]["ctrl_gain_same_across_conditions"] = ctrl_gain_dev
                four["image_sha256"] = {a: measure.tensor_sha(x) for a, x in zip(measure.ARMS, imgs)}
                row["conditions"][name] = four
            _, ys, xs = grid._geom(cell)
            s_img, s_base = render(grid, image_ctx, cell, "S", arms["shuf"])
            regen = surround_stats(s_img, s_base, ys, xs, mask, CONFIG["band_px"])["fed"]
            chk["shuf_regenerated_vs_pixel_run"] = max(abs(regen[k] - att["shuf_S"]["fed"][k])
                                                        for k in ("rms_annulus", "band_power_fraction"))
            r89 = ref[(iid, cell)]["conditions"]["nat"]
            chk["nat_vs_block89_smoke_readouts"] = max(
                abs(a[k] - b[k]) for s in ("intact", "baseline", "b8", "b9")
                for a, b in zip(row["conditions"]["nat"]["readouts"][s], r89["readouts"][s]) for k in a)
            chk["nat_sha_equal_block89"] = row["conditions"]["nat"]["image_sha256"] == r89["image_sha256"]
            chk["classes_equal_block89"] = classes == ref[(iid, cell)]["classes"]
            chk["hooks_left"] = hooks_left(det.model)
            chk["pass"] = bool(chk["capture_vs_unhooked"] == 0 and chk["nat_vs_block89_smoke_readouts"] <= 1e-6
                               and chk["nat_sha_equal_block89"] and chk["classes_equal_block89"]
                               and chk["shuf_regenerated_vs_pixel_run"] == 0 and chk["hooks_left"] == 0
                               and all(c["checks"]["pass"] and c["checks"]["ctrl_gain_same_across_conditions"] <= 1e-6
                                       for c in row["conditions"].values()))
            row["checks"] = chk
            rows.append(row)
        print(f"image {iid} done", flush=True)
    done = [r for r in rows if "checks" in r]
    summ = {"cells": len(rows), "measured": len(done), "pass": sum(r["checks"]["pass"] for r in done),
            "contrast_nat_minus_shuf": {}}
    for k in ("x53", "L0t5:dw", "route229_dw", "L0t5:person_margin"):
        for s in ("intact", "b8", "b9", "D"):
            v = [r["conditions"]["nat"]["interactions"][s][k] - r["conditions"]["shuf"]["interactions"][s][k] for r in done]
            summ["contrast_nat_minus_shuf"][f"{k}|{s}"] = {"mean": float(np.mean(v)), "min": float(np.min(v)),
                                                          "max": float(np.max(v))}
        v = [r["conditions"]["nat"]["natural_interaction"][k] - r["conditions"]["shuf"]["natural_interaction"][k]
             for r in done]
        summ["contrast_nat_minus_shuf"][f"{k}|natural_unclamped"] = {"mean": float(np.mean(v))}
    rec = {"pixels": store.rel(args.pixels), "pixels_sha256": sha(args.pixels), "script_sha256": sha(SCRIPT),
           "image_ids": ids, "summary": summ, "rows": rows}
    store.write_json(out, rec)
    print(json.dumps(summ, indent=1))
    print(store.rel(out))


def cmd_report(args):
    out = OUT / f"comparison__{args.tag}.md"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    pairs = [("smoke16", args.smoke16), ("subset", args.subset)] + ([("posthoc", args.posthoc)] if args.posthoc else [])
    runs = {k: json.loads(Path(v).read_text()) for k, v in pairs}
    for k, r in runs.items():
        if r["set"] != (k if k != "posthoc" else "subset") or r["script_sha256"] != sha(SCRIPT):
            raise SystemExit(f"{k}: wrong set or produced by a different script version")
    out.write_text(comparison_markdown(runs, {k: store.rel(v) for k, v in pairs}))
    print(store.rel(out))


def f3(x, k="median"):
    return "—" if x is None else f"{x[k]:.3f}"


def rng3(x):
    return "—" if x is None else f"{x['median']:.3f} [{x['p10']:.3f}, {x['p90']:.3f}] (max {x['max']:.3f})"


def comparison_markdown(runs, paths):
    b = CONFIG["bars"]
    L = ["# Natural surround: matched phase-shuffled controls (pixel comparison)", "",
         "Discovery images only. No detector forward. Selection used pixel statistics only.", "",
         f"Runs: smoke16 `{paths['smoke16']}`, subset `{paths['subset']}`.", "",
         "## Acceptance bars (per cell; registered in `CONFIG` before any redesigned control was rendered)", "",
         f"- Unchanged from block89: native RMS >= {b['min_native_rms']}; clipped channel values <= "
         f"{b['max_clip_fraction']:.1%} of the square in every arm; fed annulus RMS within {b['rms_tolerance']:.0%} "
         f"of the unclipped construction in every arm; shuffled / natural fed in-band (24–48 px) power fraction in "
         f"[{b['band_ratio'][0]}, {b['band_ratio'][1]}]; cell pass rate >= {b['min_pass_fraction']:.0%}.",
         f"- Added: shuffled / natural fed annulus RMS in [{b['rms_match'][0]}, {b['rms_match'][1]}]; phase "
         f"disruption |in-band amplitude-weighted mean cos Δφ| <= {b['max_coherence']} and |annulus pixel "
         f"correlation| <= {b['max_abs_corr']}, each against the natural perturbation and its 180° rotation.",
         f"- Retry budget {CONFIG['retry_budget']} seeds per cell in a fixed order; the first draw passing every bar "
         "is used. `old` is the single block89 draw. `old_retry` is the block89 construction with retries "
         "(attempt 0 = the block89 seed). `annulus_matched` is the redesign "
         f"({CONFIG['projections']} projections, final fed-RMS scaling).", ""]
    for k, r in runs.items():
        s = r["summary"]
        title = {"smoke16": "Same 16 smoke cells", "subset": "Separate discovery subset (registered design)",
                 "posthoc": f"Post hoc: same subset, retry budget {r['config']['retry_budget']}"}[k]
        L += [f"## {title}: {s['images']} images, {s['cells']} cells", ""]
        if k == "posthoc":
            L += ["Chosen after reading the registered subset result, on the same images. It shows what a larger "
                  "pixel-only retry budget buys; it is not a validation of that budget.", ""]
        if k == "smoke16":
            c = s["checks"]
            L += [f"Reproduction of the block89 smoke_v3 natural rows: rendered natural and old-shuffle arms "
                  f"bit-identical {c['block89_smoke_sha_equal']}; block89 rule pass count reproduced "
                  f"{c['block89_legacy_pass_reproduced']} ({c['block89_legacy_pass_count'][0]}/"
                  f"{c['block89_legacy_pass_count'][1]}); band ratio max |Δ| {c['block89_band_ratio_max_abs']:.1e}; "
                  f"explicit-seed reimplementation equal {c['old_shuffle_reimplementation_equal']}.", ""]
        else:
            L += [f"Explicit-seed reimplementation of the old shuffle equal to block89's function: "
                  f"{s['checks']['old_shuffle_reimplementation_equal']}.", ""]
        L += [f"Cells whose natural arm alone meets the clipping and RMS bars: {s['natural_arm_eligible']}/{s['cells']}.", "",
              "| Method | first draw, block89 rule | first draw, all bars | accepted within budget | pass rate | "
              "meets 90% | accepted, eligible cells | draws rendered |", "|---|---:|---:|---:|---:|---|---:|---:|"]
        for m in METHODS:
            x = s[m]
            L.append(f"| {m} | {x['first_attempt_legacy_pass']}/{s['cells']} | {x['first_attempt_pass']}/{s['cells']} | "
                     f"{x['accepted']}/{s['cells']} | {x['pass_fraction']:.1%} | {'yes' if x['meets_cell_bar'] else 'no'} | "
                     f"{x['accepted_eligible']}/{s['natural_arm_eligible']} ({x['pass_fraction_eligible']:.1%}) | "
                     f"{x['attempts_total']} |")
        L += ["", "Failures counted over every rendered draw (a draw can fail several bars):", ""]
        for m in METHODS:
            ub = s[m]["unaccepted_best_failures"]
            L.append(f"- {m}: {s[m]['failures_all_attempts'] or 'none'}; cells without an accepted draw: "
                     f"{sum(ub.values())}" + (f"; their closest draw failed {ub}" if ub else ""))
        L += ["", "First draw, before any selection — median [10th, 90th percentile] (max):", "",
              "| Method | band ratio | RMS ratio | coherence | coherence 180° | corr | corr 180° | max clip |",
              "|---|---|---|---|---|---|---|---|"]
        for m in METHODS:
            fa = s[m]["first_attempt"]
            L.append(f"| {m} | " + " | ".join(rng3(fa[q_]) for q_ in ("band_ratio", "rms_ratio", "coherence",
                                                                       "coherence_rot180", "corr", "corr_rot180",
                                                                       "max_clip_fraction")) + " |")
        L += ["", "Residual mismatch of the accepted draws — median [10th, 90th percentile] (max):", "",
              "| Method | band ratio | RMS ratio | coherence | corr | log2 power-fraction ratio by octave (median [p10, p90]) |",
              "|---|---|---|---|---|---|"]
        for m in METHODS:
            ar = s[m]["accepted_residuals"]
            octs = "; ".join(f"{o}: {v['median']:+.2f} [{v['p10']:+.2f}, {v['p90']:+.2f}]"
                             for o, v in ar["octave_log2_ratio"].items() if v)
            L.append(f"| {m} | {rng3(ar['band_ratio'])} | {rng3(ar['rms_ratio'])} | {rng3(ar['coherence'])} | "
                     f"{rng3(ar['corr'])} | {octs or '—'} |")
        L.append("")
    L += ["## Reading", "",
          "The phase bars are two-sided and referenced to the natural perturbation; the first-draw rows of `old` "
          "(fully random Fourier phase) give their null distribution. A shared annulus taper and a few dominant "
          "low-frequency components make chance coherence large, so these bars mainly reject draws that happen to "
          "resemble the natural texture. Seeds, scales and every failed draw are saved per cell in the JSON runs.", ""]
    return "\n".join(L)


def render_center(grid, image_ctx, cell):
    R, ys, xs = grid._geom(cell)
    base = grid.control_image(image_ctx, cell, None)
    center, _ = grid.masks()
    cc = grid.cfg["center"]
    add = torch.zeros(2 * R, 2 * R)
    add += center * grid.grating(cc["angle"], cc["period"], cc["contrast"], center)
    img = base.clone()
    img[:, ys, xs] += add
    return img, base


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pixels")
    p.add_argument("--set", choices=("smoke16", "subset"), required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--projections", type=int, default=None, help="override for development; recorded in the output")
    p.add_argument("--budget", type=int, default=None, help="post hoc retry-budget override; recorded in the output")
    r = sub.add_parser("report")
    r.add_argument("--smoke16", required=True)
    r.add_argument("--subset", required=True)
    r.add_argument("--posthoc", help="optional post hoc subset run (e.g. a larger retry budget), reported separately")
    r.add_argument("--tag", required=True)
    d = sub.add_parser("detector-smoke")
    d.add_argument("--pixels", required=True)
    d.add_argument("--tag", required=True)
    args = ap.parse_args()
    {"pixels": cmd_pixels, "report": cmd_report, "detector-smoke": cmd_detector_smoke}[args.cmd](args)


if __name__ == "__main__":
    main()
