"""Synthetic regression-head check: signed contributions through ReLU6, computed by hand-checkable numbers.

CPU only. No data, no checkpoint, no downloads. The head is torchvision's own SSDLite `_prediction_block`
(depthwise 3x3 conv -> BatchNorm2d(eps=0.001) -> ReLU6(inplace=True) -> 1x1 conv), the same module structure as
`model.head.regression_head.module_list[k]`. It is shrunk to two channels and one output ("width"), with hand-set weights:

  input           2 channels on a 5 x 5 grid; all zeros at baseline; a case fills the 3 x 3 window around the
                  recipient cell (2, 2) with one value per channel
  depthwise 3x3   same kernel for both channels: centre 0.5, each of the 8 neighbours 0.0625 (sums to 1), so a
                  uniform window value v gives d = v
  BatchNorm       running mean 0, running var 1, weight sqrt(1 + eps) so the folded scale is 1, bias -0.5
                  -> pre-activation h = v - 0.5
  ReLU6           post = min(max(h, 0), 6)
  1x1 readout     width = +1 * post_0 - 3 * post_1 + 0.25

Contribution of channel c at the recipient cell, exactly as in research/upstream_swap_contributors.py and
research/shortlist_fresh_test.py:
  contribution_c = (post_case_c - post_base_c) * W_out[width, c]
The readout is linear in the post-ReLU6 values, so the contributions sum exactly to the readout change and the
bias cancels. The real scripts compute this formula inline inside main() on the real model, and their reusable
class (shortlist_fresh_test.Circuit) loads the SSDLite checkpoint. So the formula and their two-path check are
re-implemented here on a toy head:
  explicit  folded math (depthwise conv, folded BN scale and bias, ReLU6, einsum readout), as in Circuit.explicit
  real      the torchvision module forward, as in Circuit.real
Pre-activations are taken from a forward hook on BatchNorm, cloned before the in-place ReLU6 runs. The script also
stores the same hook output without cloning, to show that in-place ReLU6 overwrites it with post-activation values.

Cases (expected width change from baseline):
  positive_off        ch0 window 0.25 -> h0 = -0.25, still off              expected  0
  positive_on_alone   ch0 window 1.50 -> h0 = +1.00, on                     expected +1
  both_on             ch0 and ch1 windows 1.50 -> both h = +1.00             expected +1 - 3 = -2

Usage:
  .venv/bin/python research/toy_regression_head.py --tag v1
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection.ssdlite import _prediction_block

AUDIT = Path(__file__).resolve().parent / "audit"
REPO = AUDIT.parent.parent
GRID = 5
CELL = (2, 2)
BN_EPS = 0.001                       # SSDLite's norm layer: partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
BN_BIAS = [-0.5, -0.5]
READOUT_W = [1.0, -3.0]
READOUT_B = 0.25
CASES = [
    ("positive_off", {0: 0.25, 1: 0.0}, 0.0),
    ("positive_on_alone", {0: 1.5, 1: 0.0}, 1.0),
    ("both_on", {0: 1.5, 1: 1.5}, -2.0),
]
TOL = 1e-12


def build_head():
    head = _prediction_block(2, 1, 3, partial(nn.BatchNorm2d, eps=BN_EPS, momentum=0.03)).double().eval()
    dw, bn, act, pw = head[0][0], head[0][1], head[0][2], head[1]
    assert isinstance(act, nn.ReLU6) and act.inplace and dw.groups == 2
    k = torch.full((3, 3), 0.0625, dtype=torch.float64)
    k[1, 1] = 0.5
    with torch.no_grad():
        dw.weight.copy_(k.expand(2, 1, 3, 3))
        bn.running_mean.zero_()
        bn.running_var.fill_(1.0)
        bn.weight.copy_(torch.sqrt(bn.running_var + bn.eps))
        bn.bias.copy_(torch.tensor(BN_BIAS, dtype=torch.float64))
        pw.weight.copy_(torch.tensor(READOUT_W, dtype=torch.float64).view(1, 2, 1, 1))
        pw.bias.fill_(READOUT_B)
    return head


def fold(head):
    """BatchNorm folded into a per-channel scale and bias, as in shortlist_fresh_test.Circuit."""
    dw, bn, pw = head[0][0], head[0][1], head[1]
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return {"dw_w": dw.weight[:, 0], "s": s, "b": bn.bias - s * bn.running_mean,
            "W_out": pw.weight[:, :, 0, 0], "b_out": pw.bias}


def explicit(P, x):
    d = F.conv2d(x[None], P["dw_w"][:, None], padding=1, groups=2)[0]
    h = d * P["s"][:, None, None] + P["b"][:, None, None]
    post = F.relu6(h)
    out = torch.einsum("oc,chw->ohw", P["W_out"], post) + P["b_out"][:, None, None]
    return h, post, out


def real(head, x):
    store = {}

    def hook(_m, _inp, out):
        store["pre_clone"] = out.detach().clone()      # taken before the in-place ReLU6 runs
        store["pre_uncloned"] = out                     # same storage that ReLU6(inplace=True) then overwrites

    h = head[0][1].register_forward_hook(hook)
    try:
        out = head(x[None])[0]
    finally:
        h.remove()
    return store["pre_clone"][0], store["pre_uncloned"][0], out


def make_input(window):
    x = torch.zeros(2, GRID, GRID, dtype=torch.float64)
    r, c = CELL
    for ch, v in window.items():
        x[ch, r - 1:r + 2, c - 1:c + 2] = v
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out_json = AUDIT / f"toy_regression_head_{args.tag}.json"
    out_md = AUDIT / f"toy_regression_head_{args.tag}_summary.md"
    if out_json.exists() or out_md.exists():
        raise SystemExit(f"Output tag '{args.tag}' already exists. Choose a fresh --tag.")
    torch.set_num_threads(1)
    head = build_head()
    P = fold(head)
    r, c = CELL
    x0 = make_input({})
    with torch.no_grad():
        h0_e, post0, out0_e = explicit(P, x0)
        h0_r, _, out0_r = real(head, x0)
    rows, ok = [], True
    for name, window, expected in CASES:
        x = make_input(window)
        with torch.no_grad():
            h_e, post, out_e = explicit(P, x)
            h_r, h_unc, out_r = real(head, x)
        pre_b, pre = h0_r[:, r, c], h_r[:, r, c]
        dpost = post[:, r, c] - post0[:, r, c]
        contrib = dpost * P["W_out"][0]
        actual = float(out_r[0, r, c] - out0_r[0, r, c])
        explicit_change = float(out_e[0, r, c] - out0_e[0, r, c])
        row = {
            "case": name, "window": {f"ch{k}": v for k, v in window.items()}, "expected_change": expected,
            "pre_base": pre_b.tolist(), "pre": pre.tolist(), "pre_change": (pre - pre_b).tolist(),
            "post_base": post0[:, r, c].tolist(), "post": post[:, r, c].tolist(), "post_change": dpost.tolist(),
            "readout_weights": P["W_out"][0].tolist(), "contributions": contrib.tolist(),
            "contribution_sum": float(contrib.sum()), "actual_change": actual,
            "explicit_change": explicit_change,
            "reconstruction_error": abs(float(contrib.sum()) - actual),
            "explicit_vs_real_output_max_abs": float(max((out_e - out_r).abs().max(), (out0_e - out0_r).abs().max())),
            "explicit_vs_hooked_pre_max_abs": float((h_e - h_r).abs().max()),
            "uncloned_hook_value": h_unc[:, r, c].tolist(),
            "uncloned_hook_equals_post": bool(torch.equal(h_unc, F.relu6(h_r))),
            "abs_error_vs_expected": abs(actual - expected),
        }
        row["passed"] = (row["reconstruction_error"] <= TOL and row["explicit_vs_real_output_max_abs"] <= TOL
                         and row["explicit_vs_hooked_pre_max_abs"] <= TOL and row["abs_error_vs_expected"] <= TOL
                         and row["uncloned_hook_equals_post"])
        ok &= row["passed"]
        rows.append(row)
    off = rows[0]
    pitfall = off["pre"][0] < 0 and off["uncloned_hook_value"][0] == 0.0
    ok &= pitfall
    meta = {"script": "research/toy_regression_head.py", "tag": args.tag, "torch": torch.__version__,
            "dtype": "float64", "grid": GRID, "recipient_cell": list(CELL),
            "depthwise_kernel": "centre 0.5, eight neighbours 0.0625", "bn_eps": BN_EPS,
            "bn_folded_scale": P["s"].tolist(), "bn_folded_bias": P["b"].tolist(), "readout_weights": READOUT_W,
            "readout_bias": READOUT_B, "baseline_width": float(out0_r[0, r, c]), "tolerance": TOL,
            "inplace_pitfall_reproduced": pitfall,
            "contribution_formula": "(post_case_c - post_base_c) * W_out[width, c]; same as "
                                    "upstream_swap_contributors.py and shortlist_fresh_test.py"}
    AUDIT.mkdir(exist_ok=True)
    out_json.write_text(json.dumps({"meta": meta, "checks_passed": ok, "cases": rows}, indent=1) + "\n")

    def f(v):
        z = 0.0                          # adding 0.0 turns -0.0 (e.g. 0 * -3) into 0.0
        return "[" + ", ".join(f"{x + z:+.4g}" for x in v) + "]" if isinstance(v, list) else f"{v + z:+.4g}"
    L = [f"# Toy regression head: signed contributions through ReLU6 ({args.tag})", "",
         f"Baseline: all-zero input, pre-activation {f(rows[0]['pre_base'])}, post {f(rows[0]['post_base'])}, "
         f"width {meta['baseline_width']:+.4g}. Readout weights {f(READOUT_W)}. Folded BN scale "
         f"{f(meta['bn_folded_scale'])}, bias {f(meta['bn_folded_bias'])}. Checks: "
         f"{'PASSED' if ok else 'FAILED'} (tolerance {TOL:g}).", "",
         "| case | pre (ch0, ch1) | post | post change | contributions | sum | actual change | expected | "
         "reconstruction error | uncloned hook |", "|---|---|---|---|---|---:|---:|---:|---:|---|"]
    for w in rows:
        L.append(f"| {w['case']} | {f(w['pre'])} | {f(w['post'])} | {f(w['post_change'])} | {f(w['contributions'])} "
                 f"| {f(w['contribution_sum'])} | {f(w['actual_change'])} | {f(w['expected_change'])} | "
                 f"{w['reconstruction_error']:.1e} | {f(w['uncloned_hook_value'])} |")
    L += ["", f"The uncloned hook shows the in-place pitfall: in `positive_off` the true pre-activation of ch0 is "
          f"{off['pre'][0]:+.4g}, but the uncloned hook reads {off['uncloned_hook_value'][0]:+.4g} because ReLU6 "
          "overwrote it."]
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out_json.relative_to(REPO)} and {out_md.relative_to(REPO)}; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
