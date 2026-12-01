"""Records-only local sensitivity engine for SSDLite's first box-regression head.

Given a recipient activation window X (112 projection inputs x 3x3 around a level-0 cell), an additive perturbation E of
selected input channels over the nine positions, and a regression readout row, the engine computes

  exact      W_out[row, ch] * (ReLU6(g1) - ReLU6(g0))  for every regression channel ch, where
             z = Wf X + bf (folded projection, 672 x 3x3), f = Hardswish(z), g = sum_p dw[ch,p] f[ch,p] * s_h + b_h
  linear     the first-order response at X:  sum_{c,p} S[row, ch, c, p] E[c, p]  with
             S[row, ch, c, p] = W_out[row, ch] * 1[0 < g0 < 6] * s_h[ch] * dw[ch, p] * Hardswish'(z0[ch, p]) * Wf[ch, c]
  state      g0 per channel (the starting ReLU6 regime: off <= 0 < linear < 6 <= saturated) and Hardswish'(z0)

Sums over a fixed channel set and its complement add up to the all-channel value exactly. The input channels, readout
rows and channel sets are parameters, so the same engine serves input 72, input 53 and other box offsets.

Command
  develop --tag T   development records only (the 333 cells in input72_pixel_width/development_v1): exact-response
                    parity with the saved widths and with input72_recipient_state; linear parity with its saved
                    "both_local" predictions; finite differences away from activation boundaries; reproduction of
                    input72_recipient_shortlist (full versus eight-channel fixed change); compact per-cell targets.
No image is opened and no detector forward is run. The proposed final cohort and [4000:5000] are not read beyond the
cohort's ID list, which is used only to assert that it is disjoint from the development images.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import input72_pixel_width as model
import input72_recipient_state as state_mod
from natural_surround_width_channels import CONTROL, SHORTLIST, WIDTH_ROW
from se_gain_runner.analysis import summarize
from shortlist_fresh_test import Circuit
from spatial_trace_runner import store

OFFSETS = ("dx", "dy", "dw", "dh")
TYPE5 = {name: 5 * 4 + j for j, name in enumerate(OFFSETS)}          # WIDTH_ROW == TYPE5["dw"]
GROUPS = {"shortlist": SHORTLIST, "control": CONTROL, "three": [229, 173, 43], "229": [229]}
COHORT = Path(store.REPO / "research/audit/pixel_width_group/manifest__v1.json")
RECIPIENTS, ARMS = ("shuf", "nat"), ("S", "CS")


# ------------------------------------------------------------------------------------------------ engine
class LocalHead:
    """The projection, Hardswish, 3x3 depthwise gate and pointwise readout at one level-0 cell, in float64."""

    def __init__(self, circuit=None):
        c = circuit or Circuit()
        d = lambda t: t.detach().to(torch.float64)
        self.Wf, self.bf = d(c.Wf), d(c.bf)                       # (672, 112), (672,)
        self.dw, self.s_h, self.b_h = d(c.dw_w), d(c.s_h), d(c.dw_b)    # (672, 3, 3), (672,), (672,)
        self.W_out = d(c.W_out)                                   # (24, 672)

    def _z(self, X):
        return torch.einsum("oi,nihw->nohw", self.Wf, X) + self.bf[None, :, None, None]

    def _gate(self, f):
        return (f * self.dw[None]).sum((2, 3)) * self.s_h + self.b_h

    def state(self, X):
        """X: (N, 112, 3, 3). Returns z0, Hardswish slope at z0, g0 and the ReLU6 regime (-1 off, 0 linear, 1 sat)."""
        X = torch.as_tensor(X, dtype=torch.float64)
        z0 = self._z(X)
        slope = torch.where(z0 <= -3, 0.0, torch.where(z0 >= 3, 1.0, z0 / 3 + 0.5))
        g0 = self._gate(F.hardswish(z0))
        regime = torch.where(g0 <= 0, -1, torch.where(g0 >= 6, 1, 0))
        return {"z0": z0, "slope": slope, "g0": g0, "regime": regime}

    def perturbation(self, E, inputs):
        """E: (N, len(inputs), 3, 3) -> projection change (N, 672, 3, 3)."""
        E = torch.as_tensor(E, dtype=torch.float64)
        return torch.einsum("oc,nchw->nohw", self.Wf[:, inputs], E)

    def exact(self, X, E, inputs, rows):
        """Per-channel exact readout changes, (N, len(rows), 672)."""
        X = torch.as_tensor(X, dtype=torch.float64)
        z0 = self._z(X)
        z1 = z0 + self.perturbation(E, inputs)
        dpost = F.relu6(self._gate(F.hardswish(z1))) - F.relu6(self._gate(F.hardswish(z0)))
        return dpost[:, None, :] * self.W_out[rows][None]

    def sensitivity(self, X, inputs, rows, st=None):
        """S[n, row, ch, input, position]: d readout contribution of ch / d E[input, position] at X."""
        st = st or self.state(X)
        active = (st["regime"] == 0).to(torch.float64)                         # (N, 672)
        local = (self.dw[None] * st["slope"]).reshape(len(active), 672, 9)     # (N, 672, 9)
        per = (active * self.s_h)[:, :, None] * local                          # d g / d z at each position
        return (self.W_out[rows][None, :, :, None, None] * per[:, None, :, None, :]
                * self.Wf[:, inputs][None, None, :, :, None])

    def linear(self, X, E, inputs, rows, st=None):
        """Per-channel first-order readout changes, (N, len(rows), 672)."""
        S = self.sensitivity(X, inputs, rows, st)
        E = torch.as_tensor(E, dtype=torch.float64).reshape(len(S), len(inputs), 9)
        return torch.einsum("nrkcp,ncp->nrk", S, E)


def channel_sums(per_channel, sets):
    """per_channel (..., 672) -> {name: (...)} for each fixed set, its complement and all channels."""
    out = {"all": per_channel.sum(-1)}
    for name, ch in sets.items():
        mask = torch.zeros(per_channel.shape[-1], dtype=torch.bool)
        mask[list(ch)] = True
        out[name] = per_channel[..., mask].sum(-1)
        out[f"not_{name}"] = per_channel[..., ~mask].sum(-1)
    return out


def swap_effect(values):
    """values (cells, 2 recipients, 2 arms, ...) -> oriented natural-minus-shuffle interaction change per recipient:
    recipient shuf receives +delta, nat receives -delta; interaction = CS - S (ctrl and C are unchanged)."""
    sign = torch.tensor([1.0, -1.0], dtype=torch.float64).reshape(1, 2, *([1] * (values.dim() - 3)))
    return (values[:, :, 1] - values[:, :, 0]) * sign


# ------------------------------------------------------------------------------------------------ development
def load_development():
    man, records, _ = store.read_run(state_mod.SOURCE)
    rows = [r for p in records for r in p["units"]]
    if not (len(man["image_ids"]) == len(records) == 46 and len(rows) == 333):
        raise SystemExit("expected 333 development cells in 46 images")
    x, d, y, ids, cells = (np.array([r[k] for r in rows]) for k in ("windows", "delta", "width", "image_id", "cell"))
    return man, x, d.reshape(-1, 2, 3, 3), y, ids, cells


def applied(d):
    """(cells, 2 arms, 3, 3) change -> (cells, 2 recipients, 2 arms, 1 input, 3, 3): +delta into shuf, -delta into nat."""
    return torch.stack((torch.as_tensor(d), -torch.as_tensor(d)), dim=1)[:, :, :, None]


def responses(head, x, d, rows, sets, chunk=32):
    """Exact and linear oriented effects for the saved windows with change d, by channel set."""
    ex, li = [], []
    for i in range(0, len(x), chunk):
        X = torch.as_tensor(x[i:i + chunk], dtype=torch.float64).reshape(-1, 112, 3, 3)
        E = applied(d[i:i + chunk]).reshape(-1, 1, 3, 3).to(torch.float64)
        st = head.state(X)
        n = len(x[i:i + chunk])
        ex.append(head.exact(X, E, [72], rows).reshape(n, 2, 2, len(rows), 672))
        li.append(head.linear(X, E, [72], rows, st).reshape(n, 2, 2, len(rows), 672))
    ex, li = torch.cat(ex), torch.cat(li)
    return ({k: swap_effect(v) for k, v in channel_sums(ex, sets).items()},
            {k: swap_effect(v) for k, v in channel_sums(li, sets).items()})


def finite_differences(head, x, inputs, rows, eps=1e-5, margin=1e-2, limit=96):
    """Central differences of each channel's exact response per input position, against the analytic sensitivity, for
    channels and positions whose starting point is at least `margin` from every activation boundary."""
    X = torch.as_tensor(x[:limit], dtype=torch.float64).reshape(-1, 112, 3, 3)
    st = head.state(X)
    S = head.sensitivity(X, inputs, rows, st)                         # (N, R, 672, C, 9)
    g0, z0 = st["g0"], st["z0"].reshape(len(X), 672, 9)
    gate_ok = ((g0.abs() > margin) & ((g0 - 6).abs() > margin))
    hs_ok = ((z0 + 3).abs() > margin) & ((z0 - 3).abs() > margin)      # (N, 672, 9)
    worst_abs, worst_rel, used, excluded = 0.0, 0.0, 0, 0
    for ci in range(len(inputs)):
        for p in range(9):
            E = torch.zeros(len(X), len(inputs), 9, dtype=torch.float64)
            E[:, ci, p] = eps
            plus = head.exact(X, E.reshape(len(X), len(inputs), 3, 3), inputs, rows)
            minus = head.exact(X, (-E).reshape(len(X), len(inputs), 3, 3), inputs, rows)
            fd = (plus - minus) / (2 * eps)                              # (N, R, 672)
            ok = (gate_ok & hs_ok[:, :, p])[:, None, :].expand_as(fd)
            # Hardswish kinks at other positions do not move under a single-position change; only position p matters.
            err = (fd - S[:, :, :, ci, p]).abs()[ok]
            scale = S[:, :, :, ci, p].abs()[ok].clamp(min=1e-12)
            worst_abs = max(worst_abs, float(err.max()))
            worst_rel = max(worst_rel, float((err / scale)[S[:, :, :, ci, p].abs()[ok] > 1e-6].max()))
            used += int(ok.sum())
            excluded += int((~ok).sum())
    return {"windows": len(X), "inputs": inputs, "rows": rows, "eps": eps, "margin": margin,
            "compared": used, "excluded_near_boundary": excluded, "max_abs_error": worst_abs,
            "max_rel_error_where_|S|>1e-6": worst_rel}


def reproduce_shortlist(head, x, d, y, ids):
    """input72_recipient_shortlist with this engine: fold-median change through the measured recipient."""
    sets = {k: v for k, v in GROUPS.items()}
    preds = {k: np.zeros_like(y) for k in ("full", *GROUPS, "constant", "zero")}
    lin = {k: np.zeros_like(y) for k in ("full", *GROUPS)}
    complement_gap = 0.0
    for train, check in model.fold_indices(ids, 5, model.SEED):
        fixed = model.median(d[train].reshape(-1, 18), ids[train]).reshape(1, 2, 3, 3)
        change = np.repeat(fixed, check.sum(), axis=0)
        ex, li = responses(head, x[check], change, [WIDTH_ROW], sets)
        preds["full"][check] = ex["all"][..., 0].numpy()
        lin["full"][check] = li["all"][..., 0].numpy()
        for name in GROUPS:
            preds[name][check] = ex[name][..., 0].numpy()
            lin[name][check] = li[name][..., 0].numpy()
        complement_gap = max(complement_gap, float((ex["shortlist"] + ex["not_shortlist"] - ex["all"]).abs().max()))
        preds["constant"][check] = model.median(y[train], ids[train])
    return preds, lin, complement_gap


def compact_targets(head, x, inputs, sets, chunk=32):
    """Per cell, recipient, arm: summed sensitivity over each set (9 positions) per input, plus shortlist detail."""
    out = {f"S_{k}": [] for k in ("all", *sets, *(f"not_{s}" for s in sets))}
    out |= {"S_shortlist_per_channel": [], "g0_shortlist": [], "slope_shortlist": [], "regime_counts": []}
    sl = torch.as_tensor(SHORTLIST)
    for i in range(0, len(x), chunk):
        X = torch.as_tensor(x[i:i + chunk], dtype=torch.float64).reshape(-1, 112, 3, 3)
        n = len(x[i:i + chunk])
        st = head.state(X)
        S = head.sensitivity(X, inputs, list(TYPE5.values()), st)       # (N, 4 offsets, 672, C, 9)
        for k, v in channel_sums(S.movedim(2, -1), sets).items():       # (N, 4, C, 9)
            out[f"S_{k}"].append(v.reshape(n, 2, 2, 4, len(inputs), 9))
        out["S_shortlist_per_channel"].append(S[:, :, sl].reshape(n, 2, 2, 4, len(sl), len(inputs), 9))
        out["g0_shortlist"].append(st["g0"][:, sl].reshape(n, 2, 2, len(sl)))
        out["slope_shortlist"].append(st["slope"][:, sl].reshape(n, 2, 2, len(sl), 9))
        out["regime_counts"].append(torch.stack([(st["regime"] == r).sum(1) for r in (-1, 0, 1)], -1).reshape(n, 2, 2, 3))
    return {k: torch.cat(v).to(torch.float32 if k.startswith("S_") or k.startswith("slope") or k.startswith("g0")
                               else torch.int32).numpy() for k, v in out.items()}


def mae_table(pred, y, ids):
    return summarize(model.by_image(abs(pred - y), ids), "error", 5000, model.SEED)


@torch.no_grad()
def cmd_develop(args):
    root = model.OUT / f"sensitivity__{args.tag}"
    if root.exists():
        raise SystemExit(f"{store.rel(root)} exists; use a fresh --tag")
    torch.set_num_threads(2)
    t0 = time.monotonic()
    man, x, d, y, ids, cells = load_development()
    cohort = json.loads(COHORT.read_text())["image_ids"]
    if set(cohort) & set(ids.tolist()):
        raise SystemExit("development images overlap the proposed final cohort")
    circuit = Circuit()
    head = LocalHead(circuit)
    sets = dict(GROUPS)
    checks = {}

    # 1. exact-response parity with the saved swaps and with input72_recipient_state (float32 reference)
    ex, li = responses(head, x, d, [WIDTH_ROW], sets)
    exact_all = ex["all"][..., 0].numpy()
    ref32 = state_mod.evaluate(circuit, x, d)
    checks["exact_vs_saved_width_max_abs"] = float(np.abs(exact_all - y).max())
    checks["exact_vs_recipient_state_exact_max_abs"] = float(np.abs(exact_all - ref32["exact"]).max())
    checks["linear_vs_recipient_state_both_local_max_abs"] = float(np.abs(li["all"][..., 0].numpy() - ref32["both_local"]).max())
    checks["set_plus_complement_max_abs"] = max(float((ex[k] + ex[f"not_{k}"] - ex["all"]).abs().max()) for k in sets)

    # 2. finite differences away from boundaries: input 72 and 53, all four type-5 offsets
    checks["finite_differences"] = finite_differences(head, x, [72, 53], list(TYPE5.values()))

    # 3. reproduce input72_recipient_shortlist from the saved development windows
    preds, lin, gap = reproduce_shortlist(head, x, d, y, ids)
    prior = model.OUT / "recipient_shortlist__v1"
    with np.load(prior / "predictions.npz") as saved:
        checks["shortlist_predictions_vs_saved_max_abs"] = {k: float(np.abs(preds[k] - saved[k]).max())
                                                            for k in preds if k in saved.files}
    saved_score = json.loads((prior / "score.json").read_text())
    scores = model.report_scores(y, preds, ids)
    paired = {}
    for name in GROUPS:
        for base in ("full", "control"):
            if name != base:
                delta = abs(preds[name] - y) - abs(preds[base] - y)
                paired[f"{name}_minus_{base}"] = summarize(model.by_image(delta, ids), "error", 5000, model.SEED)
    checks["shortlist_scores_vs_saved_max_abs"] = max(
        abs(scores[k]["mean"] - saved_score["scores"][k]["mean"]) for k in saved_score["scores"])
    checks["shortlist_paired_vs_saved_max_abs"] = max(
        abs(paired[k][f] - saved_score["paired"][k][f]) if f == "mean" else
        max(abs(a - b) for a, b in zip(paired[k][f], saved_score["paired"][k][f]))
        for k in saved_score["paired"] for f in ("mean", "ci95"))
    checks["set_plus_complement_fixed_change_max_abs"] = gap
    checks["pass"] = bool(checks["exact_vs_saved_width_max_abs"] < 1e-5
                          and checks["exact_vs_recipient_state_exact_max_abs"] < 1e-5
                          and checks["linear_vs_recipient_state_both_local_max_abs"] < 1e-5
                          and checks["set_plus_complement_max_abs"] < 1e-9
                          and checks["finite_differences"]["max_rel_error_where_|S|>1e-6"] < 1e-4
                          and max(checks["shortlist_predictions_vs_saved_max_abs"].values()) < 1e-5
                          and checks["shortlist_scores_vs_saved_max_abs"] < 1e-5
                          and checks["shortlist_paired_vs_saved_max_abs"] < 1e-5)

    # 4. how good the local linear approximation is, on the measured swaps and on the fixed change
    approx = {}
    for label, e_, l_ in (("measured_change", {k: v[..., 0].numpy() for k, v in ex.items()},
                           {k: v[..., 0].numpy() for k, v in li.items()}),
                          ("fixed_change", preds, lin)):
        approx[label] = {}
        for name in ("all" if label == "measured_change" else "full", "shortlist", "control"):
            approx[label][name] = {"exact_mae_vs_width": mae_table(e_[name], y, ids),
                                   "linear_mae_vs_width": mae_table(l_[name], y, ids),
                                   "linear_minus_exact_mae": mae_table(l_[name], e_[name], ids)}

    # 5. compact per-cell targets for later pixel models
    targets = compact_targets(head, x, [72, 53], sets)
    root.mkdir()
    np.savez_compressed(root / "targets.npz", image_id=ids, cell=cells, width=y, delta72=d,
                        exact_effect_all=exact_all, linear_effect_all=li["all"][..., 0].numpy(),
                        exact_effect_shortlist=ex["shortlist"][..., 0].numpy(),
                        linear_effect_shortlist=li["shortlist"][..., 0].numpy(), **targets)
    rec = {"source": store.rel(state_mod.SOURCE), "source_shards": store.shard_hashes(state_mod.SOURCE),
           "script_sha256": store.sha256(__file__), "reused": {p: store.sha256(store.REPO / p) for p in (
               "research/input72_recipient_state.py", "research/input72_recipient_shortlist.py",
               "research/input72_pixel_width.py", "research/shortlist_fresh_test.py")},
           "images": int(len(np.unique(ids))), "cells": int(len(ids)), "checks": checks,
           "reproduced": {"mae": {k: scores[k]["mean"] for k in preds}, "paired": paired},
           "linear_approximation": approx,
           "regime_summary": {"shortlist_linear_fraction": float((targets["g0_shortlist"] > 0).mean()
                                                                 - (targets["g0_shortlist"] >= 6).mean()),
                              "all_channels_mean_counts_off_linear_sat":
                                  targets["regime_counts"].reshape(-1, 3).mean(0).tolist()},
           "targets": {"file": "targets.npz", "layout": "(cell, recipient [shuf, nat], arm [S, CS], offset [dx, dy, dw, "
                       "dh], input [72, 53], position 0-8 row-major) for S_*; per_channel adds the 8 shortlist channels "
                       "before input; g0 and slope are the shortlist channels' starting gate and Hardswish slopes"},
           "sealed": "image_opens 0; detector forwards 0; the proposed final cohort is read only as an ID list for a "
                     "disjointness assertion; [4000:5000] is never computed",
           "seconds": round(time.monotonic() - t0, 1)}
    store.write_json(root / "score.json", rec)
    (root / "report.md").write_text(report(rec))
    print(json.dumps({"pass": checks["pass"], **{k: v for k, v in checks.items() if k not in ("pass",)}}, indent=1,
                     default=str))
    print(store.rel(root))


def f(s):
    return f"{s['mean']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]"


def report(rec):
    c, a, r = rec["checks"], rec["linear_approximation"], rec["reproduced"]
    fd = c["finite_differences"]
    L = ["# Local sensitivity engine for the SSDLite box head (development records)", "",
         f"Records only: {rec['cells']} cells in {rec['images']} previously used images from `{rec['source']}`. "
         "No image opened, no detector forward. The proposed final cohort was read only as an ID list to assert that "
         "it is disjoint; [4000:5000] stays sealed.", "",
         "## Checks", "",
         f"- Exact response (float64) vs saved input-72 swap widths: max |Δ| {c['exact_vs_saved_width_max_abs']:.2e}; vs "
         f"`input72_recipient_state` exact composition: {c['exact_vs_recipient_state_exact_max_abs']:.2e}.",
         f"- Local linear response vs that script's saved `both_local` composition (fixed ReLU6 regime, linear "
         f"Hardswish): {c['linear_vs_recipient_state_both_local_max_abs']:.2e}.",
         f"- Fixed set + complement = all channels: {c['set_plus_complement_max_abs']:.1e} (measured change), "
         f"{c['set_plus_complement_fixed_change_max_abs']:.1e} (fixed change).",
         f"- Finite differences (ε {fd['eps']}, inputs {fd['inputs']}, all four type-5 offsets, {fd['windows']} recipient "
         f"windows): {fd['compared']} channel × position entries at least {fd['margin']} from every ReLU6 and Hardswish "
         f"boundary; max abs error {fd['max_abs_error']:.1e}, max relative error {fd['max_rel_error_where_|S|>1e-6']:.1e}. "
         f"{fd['excluded_near_boundary']} entries near a boundary were not compared.",
         f"- `input72_recipient_shortlist` reproduced from the saved windows: predictions max |Δ| "
         f"{max(c['shortlist_predictions_vs_saved_max_abs'].values()):.1e}; scores {c['shortlist_scores_vs_saved_max_abs']:.1e}; "
         f"paired summaries {c['shortlist_paired_vs_saved_max_abs']:.1e}.",
         f"- **{'All checks passed' if c['pass'] else 'CHECKS FAILED'}.**", "",
         "## Reproduced full-versus-eight-channel fixed-change result", "",
         f"Fold-median input-72 change through the measured recipient: MAE full {r['mae']['full']:.4f}, shortlist "
         f"{r['mae']['shortlist']:.4f}, control {r['mae']['control']:.4f}, constant {r['mae']['constant']:.4f}. "
         f"Shortlist − full {f(r['paired']['shortlist_minus_full'])}; shortlist − control "
         f"{f(r['paired']['shortlist_minus_control'])}.", "",
         "## Local linear approximation", "",
         "| Change | Channels | exact MAE vs width | linear MAE vs width | linear vs exact (mean abs) |", "|---|---|---:|---:|---:|"]
    for label, t in a.items():
        for name, s in t.items():
            L.append(f"| {label.replace('_', ' ')} | {name} | {f(s['exact_mae_vs_width'])} | {f(s['linear_mae_vs_width'])} | "
                     f"{f(s['linear_minus_exact_mae'])} |")
    L += ["", f"Starting regimes, mean channels per window (off, linear, saturated): "
              f"{[round(v, 1) for v in rec['regime_summary']['all_channels_mean_counts_off_linear_sat']]}.", "",
          "## Saved targets", "", f"`targets.npz`: {rec['targets']['layout']}. Also saved: exact and linear oriented "
          "effects of the measured swap (all channels and shortlist), the input-72 change, widths, IDs and cells.", "",
          "The sensitivities describe the head at the measured recipient state; a pixel model that predicts them, or the "
          "input-72 change, still needs its own held-out test.", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("develop").add_argument("--tag", required=True)
    args = ap.parse_args()
    {"develop": cmd_develop}[args.cmd](args)


if __name__ == "__main__":
    main()
