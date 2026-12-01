"""Block 1 depthwise ReLU switching at channels 3 and 15 on the fixed partial stem.

Exploratory replay on the saved 24/48 px joint targets (46 reused boundary-validation images, the original cells,
phases and contrasts). Template: the linear filter -> rectification -> pooling stages of a convolutional subunit
model (Vintch, Movshon & Simoncelli, 2015). Block 1's depthwise conv + BN is the linear stage, its ReLU the
rectification, and the pointwise projection plus everything downstream to channel 229's pre-ReLU6 gate the pooling.

Partial stem h (every condition): the additive (A + B - C) post-Hardswish stem, with channels [1, 3, 14, 15] replaced
by Hardswish of the summed pre-activation. Block 1's residual always adds h.

Preactivations (depthwise conv + BN, taken before the in-place ReLU), per channel and position:
  z_C, z_A, z_B   from the isolated native stem maps of the control and the two single-grating arms
  z_S             from h, the superposed partial stem that the combined condition feeds to block 1
Switch criterion: a position is switching when the four ReLU states [z > 0] of C, A, B and S are not all equal.
Non-switching positions are all on or all off. The block 1 correction at a position is
  ReLU(z_S) - [ReLU(z_A) + ReLU(z_B) - ReLU(z_C)]   (exact minus additive depthwise output).
It is exactly zero at all-off positions. At all-on positions it equals z_S - (z_A + z_B - z_C): the stem correction
passed linearly through the depthwise conv and BN. Masks are applied over the whole 160 x 160 map.

Window: the convolutional receptive field of the gate cell at block 1's depthwise output, from the kernel, stride,
padding and dilation of every downstream convolution, excluding squeeze-excitation (its global pool reaches the whole
map). Switching is summarized on the driven part of the window: positions whose 7 x 7 input footprint (stem 3 x 3 /2
followed by the depthwise 3 x 3) touches the aperture support.

Conditions (depthwise output = exact where selected, additive elsewhere):
  stem_only            nothing selected (the saved stem_only)
  pair_full            [3, 15] everywhere (the saved combined)
  pair_switch          [3, 15] at their switching positions only
  pair_nonswitch       [3, 15] at their non-switching positions only
  pair_rest_switch     [3, 15] everywhere, the other 14 channels at switching positions
  pair_rest_nonswitch  [3, 15] everywhere, the other 14 channels at non-switching positions
  all_switch           all 16 channels at switching positions
  all_nonswitch        all 16 channels at non-switching positions
  native_decomposed    all 16 everywhere; must equal native block 1 on the partial stem
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torchvision.ops.misc import SqueezeExcitation

import phase_combined_replay as combined
import phase_early_channels as early
from phase_block2 import superpose
from phase_circuit_search import attach_targets
from phase_engine import score, store
from phase_engine.device import backend, make_detector
from visual_runner.families import cosine_aperture

STEM, PAIR = combined.STEM, combined.BLOCK1
REST = [c for c in range(16) if c not in PAIR]
GROUPS = {"pair": PAIR, "rest": REST}
REFERENCE = store.RUNS / "phase_combined_replay__v1"
CONDITIONS = {
    "stem_only": {},
    "pair_full": {"pair": "all"},
    "pair_switch": {"pair": "switch"},
    "pair_nonswitch": {"pair": "nonswitch"},
    "pair_rest_switch": {"pair": "all", "rest": "switch"},
    "pair_rest_nonswitch": {"pair": "all", "rest": "nonswitch"},
    "all_switch": {"pair": "switch", "rest": "switch"},
    "all_nonswitch": {"pair": "nonswitch", "rest": "nonswitch"},
    "native_decomposed": {"pair": "all", "rest": "all"},
}
# saved v1 combined-replay key -> condition recomputed here
REFERENCE_KEYS = {"combined": "pair_full", "stem_only": "stem_only"}
PATTERN = "states ordered control, a, b, superposed; 1 = z > 0"
PROFILE = ("stem_only", "pair_switch", "pair_nonswitch", "pair_full", "native")


# ------------------------------------------------------------------------------------------------ geometry
def conv_window(sites, cell, shape):
    """Inclusive (row, col) bounds at block 1's depthwise output that reach the gate cell through convolutions."""
    convs, skipped = [], 0
    for module in (sites.proj, *sites.b[2:], sites.det.circ.gate_dw):
        excitation = [m for m in module.modules() if isinstance(m, SqueezeExcitation)]
        skipped += len(excitation)
        inner = {id(x) for m in excitation for x in m.modules()}
        convs += [x for x in module.modules() if isinstance(x, torch.nn.Conv2d) and id(x) not in inner]
    bounds = []
    for axis, centre in enumerate(cell):
        lo = hi = centre
        for conv in reversed(convs):
            k, s, p, d = (conv.kernel_size[axis], conv.stride[axis], conv.padding[axis], conv.dilation[axis])
            lo, hi = lo * s - p, hi * s - p + d * (k - 1)
        bounds.append([max(lo, 0), min(hi, shape[axis] - 1)])
    return bounds, skipped


def driven_mask(fam, cell, pixels, device):
    """Block 1 positions whose 7 x 7 input footprint touches the aperture support."""
    radius, ys, xs = fam._geom(cell)
    support = torch.zeros(1, 1, pixels, pixels)
    support[0, 0, ys, xs] = (cosine_aperture(radius) > 0).float()
    return (F.max_pool2d(support, 7, 2, 3)[0, 0] > 0).to(device)


def window_mask(bounds, shape, device):
    (r0, r1), (c0, c1) = bounds
    mask = torch.zeros(shape, dtype=torch.bool, device=device)
    mask[r0:r1 + 1, c0:c1 + 1] = True
    return mask


# ------------------------------------------------------------------------------------------------ replay
def select(spec, switch):
    chosen = torch.zeros_like(switch)
    for group, where in spec.items():
        ch = GROUPS[group]
        chosen[:, ch] = True if where == "all" else (switch[:, ch] if where == "switch" else ~switch[:, ch])
    return chosen


def gate_with(sites, h, base, exact, switch, spec, cell):
    out = []
    for i in range(0, len(h), sites.chunk):
        part = slice(i, i + sites.chunk)
        dw = torch.where(select(spec, switch[part]), exact[part], base[part])
        out.append(sites.from_b1(sites.proj(dw) + h[part], cell))
    return torch.cat(out)


def preact(sites, x):
    return torch.cat([sites.dw[1](sites.dw[0](p)) for p in x.split(sites.chunk)])


class Tail(torch.nn.Module):
    """Block 1 depthwise output -> gate at one cell, the same modules as Sites.from_b1 after the projection."""

    def __init__(self, sites, cell):
        super().__init__()
        self.proj, self.body, self.last = sites.proj, sites.b[2:-1], sites.b[-1]
        self.gate_dw, self.gate_bn = sites.det.circ.gate_dw, sites.det.circ.gate_bn
        self.trace, self.cell = sites.det.trace, cell

    def forward(self, dw, h):
        r, c = self.cell
        return self.gate_bn(self.gate_dw(self.last(self.body(self.proj(dw) + h))))[:, self.trace, r, c]


def window_gradient_share(sites, h, base, cell, bounds):
    """Share of the gate's squared gradient w.r.t. block 1 [3, 15] depthwise output inside the window (one arm).
    The detector is built under inference mode, so the gradient uses cloned parameters and buffers."""
    tail = Tail(sites, cell)
    with torch.inference_mode(False), torch.enable_grad():
        params = {k: v.clone() for k, v in (*tail.named_parameters(), *tail.named_buffers())}
        dw = base[:1].clone().requires_grad_(True)
        gate = torch.func.functional_call(tail, params, (dw, h[:1].clone()))
        grad, = torch.autograd.grad(gate.sum(), dw)
    agree = float((gate.detach() - sites.from_b1(sites.proj(base[:1]) + h[:1], cell)).abs().max())
    sq = grad[0, PAIR].square()
    (r0, r1), (c0, c1) = bounds
    return float(sq[:, r0:r1 + 1, c0:c1 + 1].sum() / sq.sum()), agree


def switching(sites, grid, maps, h, base, exact, window, drive):
    z_iso, z_s = preact(sites, maps["b0"]), preact(sites, h)
    ia, ib = grid["ia"], grid["ib"]
    on_iso, on_s = z_iso > 0, z_s > 0
    on_c, on_a, on_b = on_iso[:1], on_iso[ia], on_iso[ib]
    any_on, all_on = on_c | on_a | on_b | on_s, on_c & on_a & on_b & on_s
    switch = any_on & ~all_on
    corr = exact - base
    linear = z_s - (z_iso[ia] + z_iso[ib] - z_iso[:1])
    outside = ~drive
    checks = {
        "relu_superposed_vs_block1": float((z_s.relu() - exact).abs().max()),
        "relu_isolated_vs_additive": float((superpose(z_iso.relu(), ia, ib) - base).abs().max()),
        "all_off_correction": float(corr[~any_on].abs().max()) if (~any_on).any() else 0.0,
        "all_on_linear_residual": float((corr - linear)[all_on].abs().max()) if all_on.any() else 0.0,
        "undriven_isolated_preact": float((z_iso - z_iso[:1])[..., outside].abs().max()),
        "undriven_superposed_preact": float((z_s - z_iso[:1])[..., outside].abs().max()),
        "undriven_switching_positions": int(switch[..., outside].sum()),
    }
    del linear
    drv, sq = window & drive, corr.square()
    stats = {
        "driven": switch[..., drv].sum(-1).cpu().numpy(),
        "energy_switch": (sq * (switch & window)).sum((-2, -1)).cpu().numpy(),
        "energy_on": (sq * (all_on & window)).sum((-2, -1)).cpu().numpy(),
    }
    code = (on_c.int() * 8 + on_a.int() * 4 + on_b.int() * 2 + on_s.int())[:, PAIR][..., drv]
    stats["patterns"] = F.one_hot(code.long(), 16).sum(2).cpu().numpy()
    return switch, checks, stats


def check_reference(cells, reference, tol):
    """Max abs difference to the saved v1 combined replay, after labels are renamed (pred keys are condition names)."""
    diffs = dict.fromkeys(REFERENCE_KEYS, 0.0)
    for pc, ref in zip(cells, reference["cells"], strict=True):
        if pc["cell"] != ref["cell"]:
            raise SystemExit("Reference cell order differs")
        for arm, saved in zip(pc["arms"], ref["arms"], strict=True):
            if arm["id"] != saved["id"] or arm["target"] != saved["target"]:
                raise SystemExit("Reference arm or target differs")
            for key, name in REFERENCE_KEYS.items():
                diffs[key] = max(diffs[key], abs(arm["pred"][name] - saved["pred"][key]))
    if max(diffs.values()) > tol:
        raise SystemExit(f"Replay differs from {store.rel(REFERENCE)}: {diffs}")
    return diffs


def replay_image(det, sites, grid, man, iid, saved, reference, labels, tol, smoke):
    replay = {labels["native"]: ("stem", STEM), labels["full"]: ("stem", list(range(16)))}
    ctx = {"image_id": iid, "raw": det.hinge.fb.image_tensor(det.model, det.coco, iid), "cache": {}}
    pixels = ctx["raw"].shape[-1]
    if tuple(ctx["raw"].shape[-2:]) != (pixels, pixels):
        raise SystemExit("Expected a square model input")
    cells, extra = [], {}
    for ref in saved["cells"]:
        cell = tuple(ref["cell"])
        pc, (_, maps, state) = early.predict_cell(det, sites, grid, ctx, cell, replay, 8)
        h, base = sites.state(state, "stem", STEM), state["base_dw"]
        exact = torch.cat([sites.dw(p) for p in h.split(sites.chunk)])
        shape = tuple(base.shape[-2:])
        if shape != (pixels // 2, pixels // 2):
            raise SystemExit("Block 1 map is not half the input size")
        bounds, skipped = conv_window(sites, cell, shape)
        window = window_mask(bounds, shape, base.device)
        drive = driven_mask(grid["fam"], cell, pixels, base.device)
        switch, checks, stats = switching(sites, grid, maps, h, base, exact, window, drive)
        values = {name: gate_with(sites, h, base, exact, switch, spec, cell) for name, spec in CONDITIONS.items()}
        if smoke:
            partial = {"pair_full": PAIR, "stem_only": [], "native_decomposed": list(range(16))}
            checks["torch_where_vs_partial_gate"] = max(
                float((combined.partial_gate(sites, state, ch, cell) - values[name]).abs().max())
                for name, ch in partial.items())
            everywhere = torch.ones_like(switch)
            checks["mask_all_true_vs_pair_full"] = float(
                (gate_with(sites, h, base, exact, everywhere, {"pair": "switch"}, cell) - values["pair_full"])
                .abs().max())
            checks["mask_all_false_vs_stem_only"] = float(
                (gate_with(sites, h, base, exact, ~everywhere, {"pair": "switch"}, cell) - values["stem_only"])
                .abs().max())
            checks["window_gradient_share_pair"], checks["gradient_tail_vs_from_b1"] = window_gradient_share(
                sites, h, base, cell, bounds)
            checks["squeeze_excitation_modules_skipped"] = skipped
        del state, maps, h, base, exact, switch
        for name, v in values.items():
            for arm, value in zip(pc["arms"], v.tolist(), strict=True):
                arm["pred"][name] = store.f32(value)
        # attach_targets replaces recomputed native and full-stem gates with the saved ones, so record them first
        checks["source_isolated_gates"] = max(abs(v - ref["iso"][k]) for k, v in pc["iso"].items())
        for name in ("native", "full"):
            checks[f"source_{name}"] = max(abs(a["pred"][labels[name]] - s["pred"][labels[name]])
                                           for a, s in zip(pc["arms"], ref["arms"], strict=True))
        attach_targets(pc, ref, dict.fromkeys(labels.values()), tol)
        checks["native_decomposed_vs_native"] = max(
            abs(a["pred"]["native_decomposed"] - a["pred"][labels["native"]]) for a in pc["arms"])
        if checks["native_decomposed_vs_native"] > tol:
            raise SystemExit(f"Decomposed native block 1 differs: {checks['native_decomposed_vs_native']}")
        for j, arm in enumerate(pc["arms"]):
            arm.pop("mag", None)
            arm["pred"] = {name: arm["pred"][key] for name, key in labels.items()}
            arm["switch"] = {"driven": stats["driven"][j].tolist(),
                             "energy_switch": [store.f32(x) for x in stats["energy_switch"][j]],
                             "energy_on": [store.f32(x) for x in stats["energy_on"][j]],
                             "patterns": {str(c): stats["patterns"][j, k].tolist() for k, c in enumerate(PAIR)}}
        pc.update(window=bounds, n_window=int(window.sum()), n_driven=int((window & drive).sum()),
                  driven_outside_window=int((drive & ~window).sum()), checks=checks)
        cells.append(pc)
    extra["reference"] = check_reference(cells, reference, tol)
    return {"image_id": iid, "cells": cells, "replay_agreement": extra["reference"]}


# ------------------------------------------------------------------------------------------------ scoring
def collect(shards):
    rows = []
    for sh in shards:
        for c in sh["cells"]:
            for a in c["arms"]:
                rows.append({"image": sh["image_id"], "cell": tuple(c["cell"]), "params": a["params"],
                             "target": a["target"], "pred": a["pred"], "switch": a["switch"],
                             "n_driven": c["n_driven"]})
    return rows


def image_mean(values, rows):
    return score.per_image(np.asarray(values, dtype=np.float64), rows)[1]


def switching_summary(rows, scorer):
    driven = np.array([r["switch"]["driven"] for r in rows], dtype=np.float64)
    frac = driven / np.array([r["n_driven"] for r in rows], dtype=np.float64)[:, None]
    e_sw = np.array([r["switch"]["energy_switch"] for r in rows], dtype=np.float64)
    e_on = np.array([r["switch"]["energy_on"] for r in rows], dtype=np.float64)

    def est(values):
        return dict(zip(("mean", "ci"), scorer.mean_ci(image_mean(values, rows))))

    def share(cols):
        total = (e_sw[:, cols] + e_on[:, cols]).sum(1)
        return np.divide(e_sw[:, cols].sum(1), total, out=np.full(len(rows), np.nan), where=total > 0)

    out = {}
    for name, cols in (("3", [3]), ("15", [15]), ("pair", PAIR), ("rest", REST)):
        s = share(cols)
        out[name] = {"switching_fraction_driven": est(frac[:, cols].mean(1)),
                     "correction_energy_share_switching": est(np.nan_to_num(s, nan=0.0)),
                     "arms_without_correction": int(np.isnan(s).sum())}
    patterns = {}
    for c in PAIR:
        counts = np.array([r["switch"]["patterns"][str(c)] for r in rows], dtype=np.float64).sum(0)
        patterns[str(c)] = {format(k, "04b"): float(v / counts.sum()) for k, v in enumerate(counts)}
    out["patterns_pooled"] = {"order": PATTERN, **patterns}
    return out, frac, e_sw, e_on


def phase_profile(rows, scorer, frac, e_sw, e_on):
    sq = {}
    for name in PROFILE:
        p = np.array([r["pred"][name] for r in rows], dtype=np.float64)
        err, _ = score.center(p, rows, score.group)
        sq[name] = (err - scorer.ref) ** 2
    total = (e_sw[:, PAIR] + e_on[:, PAIR]).sum(1)
    share = np.divide(e_sw[:, PAIR].sum(1), total, out=np.zeros(len(rows)), where=total > 0)

    def table(key):
        bins = defaultdict(list)
        for i, r in enumerate(rows):
            bins[key(r["params"])].append(i)
        out = []
        for k, idx in sorted(bins.items()):
            sub = [rows[i] for i in idx]
            entry = dict(zip(key.__doc__.split(), k))
            entry["arms"] = len(idx)
            entry["switch_frac_3"] = float(image_mean(frac[idx, 3], sub).mean())
            entry["switch_frac_15"] = float(image_mean(frac[idx, 15], sub).mean())
            entry["pair_energy_share_switching"] = float(image_mean(share[idx], sub).mean())
            for name in PROFILE:
                entry[f"sq_{name}"] = float(image_mean(sq[name][idx], sub).mean())
            gain = entry["sq_stem_only"] - entry["sq_pair_full"]
            entry["pair_gain"] = gain
            entry["switch_recovered"] = ((entry["sq_stem_only"] - entry["sq_pair_switch"]) / gain
                                         if gain != 0 else None)
            out.append(entry)
        return out

    def compact(p):
        """contrast rel8"""
        return p["contrast"], p["rel8"]

    def full(p):
        """contrast phase_a8 rel8"""
        return p["contrast"], p["phase_a8"], p["rel8"]

    detailed = table(full)
    gain = np.array([b["pair_gain"] for b in detailed])
    association = {
        "bins": len(detailed),
        "pair_gain_vs_pair_switch_fraction": float(spearmanr(
            gain, [(b["switch_frac_3"] + b["switch_frac_15"]) / 2 for b in detailed]).statistic),
        "pair_gain_vs_switch_gain": float(spearmanr(
            gain, [b["sq_stem_only"] - b["sq_pair_switch"] for b in detailed]).statistic),
        "pair_gain_vs_nonswitch_gain": float(spearmanr(
            gain, [b["sq_stem_only"] - b["sq_pair_nonswitch"] for b in detailed]).statistic),
    }
    return table(compact), detailed, association


def score_run(run_dir, man, shards, proto, level):
    rows = collect(shards)
    expected = len(man["image_ids"]) * len(man["cells"]) * 50
    if len(rows) != expected:
        raise SystemExit(f"Incomplete replay grid: {len(rows)} of {expected} arms")
    cfg = proto["score"]
    scorer = early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], level)
    labels = list(rows[0]["pred"])
    m = {name: scorer.mse(name) for name in labels}

    def diff(a, b):
        mean, ci = scorer.mean_ci(m[a] - m[b])
        return {"mse_reduction": mean, "ci": ci}

    gain = {k: m["stem_only"] - m[k] for k in ("pair_full", "pair_switch", "pair_nonswitch")}
    interaction, interaction_ci = scorer.mean_ci(gain["pair_full"] - gain["pair_switch"] - gain["pair_nonswitch"])
    summary, frac, e_sw, e_on = switching_summary(rows, scorer)
    compact, detailed, association = phase_profile(rows, scorer, frac, e_sw, e_on)
    checks = defaultdict(float)
    for sh in shards:
        for c in sh["cells"]:
            for k, v in c["checks"].items():
                checks[k] = min(checks.get(k, 1.0), v) if k == "window_gradient_share_pair" else max(checks[k], v)
            checks["driven_outside_window"] = max(checks["driven_outside_window"], c["driven_outside_window"])
    agreement = defaultdict(float)
    for sh in shards:
        for k, v in sh["replay_agreement"].items():
            agreement[k] = max(agreement[k], v)
    result = {
        "images": len(scorer.ids), "arms": len(rows), "interval": level, "smoke": man["smoke"],
        "replay_agreement_max_abs": dict(agreement), "checks_worst": dict(checks),
        "windows": {str(c["cell"]): {"bounds": c["window"], "n_window": c["n_window"], "n_driven": c["n_driven"]}
                    for c in shards[0]["cells"]},
        "mse": {k: dict(zip(("mean", "ci"), scorer.mean_ci(v))) for k, v in m.items()},
        "vs_additive_and_full_stem": {k: scorer.stats(m[k], m["additive"], m["full"])
                                      for k in ("stem_only", "pair_switch", "pair_nonswitch", "pair_full", "native")},
        "pair_gain_recovered": {k: scorer.stats(m[k], m["stem_only"], m["pair_full"])
                                for k in ("pair_switch", "pair_nonswitch", "pair_full", "native")},
        "switch_minus_nonswitch": diff("pair_nonswitch", "pair_switch"),
        "pair_full_minus_switch": diff("pair_switch", "pair_full"),
        "pair_partition_interaction": {"gain_full_minus_parts": interaction, "ci": interaction_ci},
        "gap_to_native_recovered": {k: scorer.stats(m[k], m["pair_full"], m["native"])
                                    for k in ("pair_rest_switch", "pair_rest_nonswitch", "native")},
        "native_gain_by_position": {k: scorer.stats(m[k], m["stem_only"], m["native"])
                                    for k in ("all_switch", "all_nonswitch", "pair_full", "native")},
        "switching": summary, "phase_association": association, "phase_profile": compact,
    }
    (run_dir / "score.json").write_text(json.dumps(result, indent=2) + "\n")
    with (run_dir / "phase_profile.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed[0]))
        writer.writeheader()
        writer.writerows(detailed)
    (run_dir / "report.md").write_text(report(result))
    return result


def fmt(x, n=4):
    return "—" if x is None else f"{x:.{n}g}"


def fci(ci, n=4):
    return f"[{fmt(ci[0], n)}, {fmt(ci[1], n)}]" if ci else "—"


def report(r):
    pct = int(round(r["interval"] * 100 * 10)) / 10
    lines = [
        "# Block 1 ReLU switching on the partial stem (exploratory)",
        "",
        f"{r['images']} images, {r['arms']} arms, saved 24/48 px targets reused. Intervals are {pct}% paired "
        "image bootstraps. Endpoint: image-weighted phase-centered pre-ReLU6 gate MSE. Every condition uses the "
        "stem with channels [1, 3, 14, 15] restored. The switching mask is defined by the depthwise conv + BN "
        "preactivations of the control, the two isolated arms (native stems) and the superposed partial stem: "
        "a position switches when their four ReLU states are not all equal.",
        "",
        "## Replay agreement",
        "",
        "Recomputed gates against the saved v1 combined replay (`combined` = pair_full, `stem_only`), against the "
        "saved validation predictions (`source_*`), and native block 1 rebuilt channel by channel.",
        "",
        "| comparison | max abs difference |", "|---|---|",
        *[f"| v1 {k} | {fmt(v)} |" for k, v in r["replay_agreement_max_abs"].items()],
        *[f"| {k} | {fmt(v)} |" for k, v in r["checks_worst"].items()
          if k.startswith("source_") or k == "native_decomposed_vs_native"],
        "",
        "## Engineering checks",
        "",
        "| check | worst value |", "|---|---|",
        *[f"| {k} | {fmt(v)} |" for k, v in r["checks_worst"].items()
          if not (k.startswith("source_") or k == "native_decomposed_vs_native")],
        "",
        "Window (inclusive rows, cols at the 160 × 160 block 1 map) and driven positions per cell: "
        + "; ".join(f"{c} rows {w['bounds'][0]}, cols {w['bounds'][1]}, {w['n_driven']} driven of {w['n_window']}"
                    for c, w in r["windows"].items()) + ".",
        "",
        "## Conditions",
        "",
        "| condition | MSE | fraction of pair gain | fraction of full-stem gain |", "|---|---|---|---|",
    ]
    for k in ("stem_only", "pair_nonswitch", "pair_switch", "pair_full", "native"):
        pg = r["pair_gain_recovered"].get(k)
        fs = r["vs_additive_and_full_stem"][k]
        lines.append(f"| {k} | {fmt(r['mse'][k]['mean'])} {fci(r['mse'][k]['ci'])} | "
                     f"{fmt(pg['fraction']) + ' ' + fci(pg['fraction_ci']) if pg else '0 (reference)'} | "
                     f"{fmt(fs['fraction'])} {fci(fs['fraction_ci'])} |")
    d, x = r["switch_minus_nonswitch"], r["pair_partition_interaction"]
    lines += ["",
              f"Switch-only beats non-switch-only by {fmt(d['mse_reduction'])} {fci(d['ci'])} MSE. "
              f"Partition interaction (full pair gain minus the two parts): {fmt(x['gain_full_minus_parts'])} "
              f"{fci(x['ci'])}.",
              "", "## Remaining gap to native block 1", "",
              "| condition | MSE | fraction of pair → native gap closed |", "|---|---|---|"]
    for k, v in r["gap_to_native_recovered"].items():
        lines.append(f"| {k} | {fmt(v['mse'])} | {fmt(v['fraction'])} {fci(v['fraction_ci'])} |")
    lines += ["", "| condition | fraction of stem_only → native gain |", "|---|---|"]
    for k, v in r["native_gain_by_position"].items():
        lines.append(f"| {k} | {fmt(v['fraction'])} {fci(v['fraction_ci'])} |")
    lines += ["", "## Switching in the driven window", "",
              "| channels | switching fraction | correction energy at switching positions |", "|---|---|---|"]
    for k in ("3", "15", "pair", "rest"):
        s = r["switching"][k]
        lines.append(f"| {k} | {fmt(s['switching_fraction_driven']['mean'])} "
                     f"{fci(s['switching_fraction_driven']['ci'])} | "
                     f"{fmt(s['correction_energy_share_switching']['mean'])} "
                     f"{fci(s['correction_energy_share_switching']['ci'])} |")
    lines += ["", "## Phase profile (pooled over phase A and cells)", "",
              "| contrast | rel8 | switch 3 | switch 15 | energy share | stem_only | switch | nonswitch | pair | "
              "native | switch recovered |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in r["phase_profile"]:
        lines.append(f"| {b['contrast']} | {b['rel8']} | {fmt(b['switch_frac_3'], 3)} | "
                     f"{fmt(b['switch_frac_15'], 3)} | {fmt(b['pair_energy_share_switching'], 3)} | "
                     f"{fmt(b['sq_stem_only'], 3)} | {fmt(b['sq_pair_switch'], 3)} | "
                     f"{fmt(b['sq_pair_nonswitch'], 3)} | {fmt(b['sq_pair_full'], 3)} | {fmt(b['sq_native'], 3)} | "
                     f"{fmt(b['switch_recovered'], 3)} |")
    a = r["phase_association"]
    lines += ["", f"Spearman over {a['bins']} contrast × phase A × relative-phase bins: pair gain vs pair switching "
              f"fraction {fmt(a['pair_gain_vs_pair_switch_fraction'], 3)}, vs switch-only gain "
              f"{fmt(a['pair_gain_vs_switch_gain'], 3)}, vs non-switch gain "
              f"{fmt(a['pair_gain_vs_nonswitch_gain'], 3)}.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ entry
@torch.inference_mode()
def run(args):
    source = args.source.resolve()
    proto = early.load()
    man, refs = early.load_measured(source)
    if man["stage"] != "measure_new" or man["smoke"]:
        raise SystemExit("Expected the completed 24/48 px validation measurement")
    frozen_path = store.REPO / man["frozen"]
    if store.sha256(frozen_path) != man["frozen_sha256"]:
        raise SystemExit("Frozen manifest changed")
    frozen = early.load_frozen(frozen_path, proto)
    ref_man = json.loads((REFERENCE / "manifest.json").read_text())
    if ref_man["source"] != store.rel(source) or ref_man["stem"] != STEM or ref_man["block1"] != PAIR:
        raise SystemExit("Reference combined replay used a different source or channel sets")
    pair, = man["stimulus"]["pairs"]
    grid = early.grid_for(man["stimulus"], man["phases"], pair)
    image_ids = man["image_ids"][:1] if args.smoke else man["image_ids"]
    refs = refs[:len(image_ids)]
    labels = {"additive": early.setkey("block1", []), "full": early.setkey("stem", range(16)),
              "native": early.setkey("stem", STEM), **{name: name for name in CONDITIONS}}
    manifest = {
        "source": store.rel(source), "source_digest": store.digest_of_shards(source),
        "source_manifest_sha256": store.sha256(source / "manifest.json"),
        "reference": store.rel(REFERENCE), "reference_digest": store.digest_of_shards(REFERENCE),
        "script_sha256": store.sha256(Path(__file__)),
        "combined_replay_sha256": store.sha256(Path(combined.__file__)), **early.identity(proto),
        "execution": backend(args.device), "stem": STEM, "pair": PAIR, "conditions": CONDITIONS,
        "switch_criterion": "ReLU states [z > 0] of control, a, b and superposed partial stem not all equal",
        "window": "convolutional receptive field of the gate cell at block 1 depthwise output, squeeze-excitation "
                  "excluded; summaries on positions whose 7 x 7 input footprint touches the aperture support",
        "image_ids": image_ids, "cells": man["cells"], "smoke": args.smoke,
    }
    output = early.open_run(store.RUNS / f"phase_switch_replay__{args.tag}", manifest)
    if not all(output.done(iid) for iid in image_ids):
        det = make_detector(proto["measure"]["threads"], args.device)
        sites = early.Sites(det, 10)
        tol = proto["measure"]["tolerance"]
        for index, (iid, ref) in enumerate(zip(image_ids, refs, strict=True), 1):
            if output.done(iid):
                continue
            if ref["image_id"] != iid or [c["cell"] for c in ref["cells"]] != man["cells"]:
                raise SystemExit("Reference image or cells differ from manifest")
            reference = store.read_json_gz(REFERENCE / "shards" / f"image_{iid}.json.gz")
            shard = replay_image(det, sites, grid, man, iid, ref, reference, labels, tol, args.smoke)
            output.write_shard(iid, shard)
            worst = max(shard["replay_agreement"].values())
            print(f"[{index}/{len(image_ids)}] {iid} max reference diff {worst:.3g}", flush=True)
    shards = [store.read_json_gz(output.shards / f"image_{iid}.json.gz") for iid in image_ids]
    result = score_run(output.dir, manifest, shards, proto, frozen["rule"]["interval"])
    print(json.dumps({k: result[k] for k in ("replay_agreement_max_abs", "checks_worst", "pair_gain_recovered",
                                             "gap_to_native_recovered")}, indent=1))
    print(f"Saved {store.rel(output.dir / 'score.json')}, report.md and phase_profile.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path,
                        default=store.RUNS / "phase_early_channels__validation__new_v1")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke", action="store_true", help="first image only, with extra engineering checks")
    args = parser.parse_args()
    if args.smoke != args.tag.startswith("smoke"):
        parser.error("Smoke runs need a tag starting with 'smoke', and only smoke runs may use one")
    run(args)


if __name__ == "__main__":
    main()
