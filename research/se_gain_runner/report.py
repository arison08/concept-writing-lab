"""Markdown report: checks first, then input 53, then secondary readouts, gain vectors, and how to read the cases."""
from collections import defaultdict

import numpy as np

from se_gain_runner.analysis import CASES

PRIMARY = "x53"
SECONDARY = [("x53_center", "input 53, centre cell"), ("x72", "input 72 (3×3 mean)"),
             ("g229_pre", "channel 229 gate before ReLU6"), ("route229_dw", "channel 229 width contribution"),
             ("L0t5:dw", "full type-5 width (level 0)"), ("L0t5:person_margin", "type-5 person − background")]


def f(x, digits=4):
    if x is None or x.get("mean") is None:
        return "–"
    s = f"{x['mean']:+.{digits}f}"
    return s + (f" [{x['ci95'][0]:+.{digits}f}, {x['ci95'][1]:+.{digits}f}]" if x.get("ci95") else "")


def readout_table(t, sets, smoke=False):
    head = "point reading (descriptive)" if smoke else "reading"
    L = [f"Intact interaction I = {f(t['I'])}; centre-present surround effect CS − C = {f(t['dC'])}; "
         f"centre-absent surround effect S − ctrl = {f(t['d0'])}.", "",
         f"| SE set | I under clamp | retained | swap fwd G_f | recreated fwd | swap rev G_r | recreated rev | {head} |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    for B in sets:
        L.append(f"| {B} | {f(t[f'{B}:Iclamp'])} | {f(t[f'{B}:retained'], 2)} | {f(t[f'{B}:Gf'])} | "
                 f"{f(t[f'{B}:recreated_fwd'], 2)} | {f(t[f'{B}:Gr'])} | {f(t[f'{B}:recreated_rev'], 2)} | "
                 f"{t[f'{B}:reading']} |")
    return L


def swap_parts(t, sets):
    L = ["| SE set | C ← CS gains | CS − (CS ← C gains) | ctrl ← S gains | S − (S ← ctrl gains) |", "|---|---:|---:|---:|---:|"]
    for B in sets:
        L.append(f"| {B} | {f(t[f'{B}:Pf'])} | {f(t[f'{B}:Pr'])} | {f(t[f'{B}:Af'])} | {f(t[f'{B}:Ar'])} |")
    return L


def gain_table(units):
    acc = defaultdict(lambda: defaultdict(list))
    for u in units:
        for n, g in u["gain_summary"].items():
            for k, v in g.items():
                acc[n][k].append(v)
    L = ["| block | mean gain (ctrl) | mean abs(g_CS − g_C) | mean abs(g_S − g_ctrl) | mean abs(gain interaction) | max abs(gain interaction) |",
         "|---|---:|---:|---:|---:|---:|"]
    for n, d in acc.items():
        L.append(f"| {n} | {np.mean(d['mean_gain_ctrl']):.4f} | {np.mean(d['center_present_abs']):.2e} | "
                 f"{np.mean(d['center_absent_abs']):.2e} | {np.mean(d['interaction_abs']):.2e} | {np.max(d['interaction_max_abs']):.2e} |")
    return L


def reading_guide(bars):
    return ["## How to read the three cases", "",
            f"Bars (provisional, set before any detector measurement; to be frozen with the primary contrast after the "
            f"pilot's surround result): retained ≤ {bars['reduced_max']} counts as reduced, retained ≥ "
            f"{bars['intact_min']} as largely intact, and recreated ≥ {bars['recreated_min']} in a direction as recreated. "
            "With intervals, the whole interval must clear a bar.", "",
            f"1. **Clamp reduces, reciprocal swap recreates (case1).** {CASES['case1']}. The SE gains at that set are "
            "sufficient and necessary for the interaction under this stimulus. Next: compare single blocks to find which "
            "block carries it; the per-block clamps let downstream blocks recompute, so a block whose clamp alone "
            "removes the effect is upstream of or equal to the carrier.",
            f"2. **Clamp reduces, swap fails (case2).** {CASES['case2']}. The gain change multiplies features that only "
            "exist when the pixels also change (for example the centre's own response), so transplanting gains into the "
            "unchanged image does too little. Check which direction fails in the swap-component table: a failing forward "
            "swap (C ← CS gains ≈ ctrl ← S gains) with a working reverse swap means a gain × feature product, as in the "
            "toy's conj network. A clamp that over-reduces (retained < 0) means the clamp itself is a large "
            "intervention; read it alongside the swaps rather than alone.",
            f"3. **Clamp leaves it largely intact (case3).** {CASES['case3']}. The interaction is computed by "
            "overlapping convolutional receptive fields and the pointwise nonlinearities (Hardswish, residual sums). "
            "Next: trace the direct spatial path (window patches at the depthwise stages) rather than the gains.",
            f"- **no_interaction:** {CASES['no_interaction']}. Do not interpret clamp or swap ratios when I is near zero: "
            "they divide by I. Without intervals (smoke), check that |I| is large relative to the main effects first.",
            ""]


def write(path, *, title, man, toy, verify, replay, checks, table, units, sets, bars, smoke, pending):
    names = [s for s, _ in sets]
    imgs = sorted({u["image_id"] for u in units})
    L = [f"# {title}", "",
         f"Protocol `{man['protocol_path']}` (sha256 {man['protocol_sha256'][:12]}), stimuli from "
         f"`{man['stimulus_source']}` (sha256 {man['stimulus_sha256'][:12]}). Split `{man['split']}`: {len(imgs)} images "
         f"{imgs}, cells {man['cells']}, surround settings {man['settings']}. {len(units)} units "
         "(image × cell × surround setting).", "",
         f"Exposure: {man['split_provenance']['exposure']}. Sealed: {man['sealed']}.", ""]
    if smoke:
        L += ["**Smoke run.** This checks the intervention machinery on two images. Values are descriptive; no "
              "intervals (fewer than five images), no verdict.", ""]
    if pending:
        L += ["**Full scoring pending.** The primary surround contrast for the full experiment is chosen after the "
              "pilot's surround result (`[decision]` in the protocol).", ""]
    L += ["## Checks before interpretation", ""]
    if toy is not None:
        L += [f"- **Toy check:** {'pass' if toy['pass'] else 'FAIL'}. " + "; ".join(
            f"{k}: expected {v['expected']}, got {v['reading_all']} (I {v['I']:+.3f}, clamp {v['Iclamp_all']:+.3f}, "
            f"G_f {v['Gf_all']:+.3f}, G_r {v['Gr_all']:+.3f}; per set {v['readings_by_set']})" for k, v in toy["toys"].items())]
    if verify is not None:
        eff = verify["upstream_gain_to_one_effect"]
        L += [f"- **SE modules:** {'pass' if verify['pass'] else 'FAIL'}. Upstream of the projection inputs: " + ", ".join(
            f"`{d['path']}` ({d['channels']} ch, {d['scale_activation']})" for d in verify["upstream_se"]) +
              f"; global pools in that stack: {verify['upstream_global_pools']}. Downstream (never hooked): "
              f"{verify['downstream_se_features1']} in features[1]. Forcing each upstream gain to 1 moved input 53 by "
              + ", ".join(f"{n} {v['x53_mean_abs']:.3g}" for n, v in eff.items()) +
              f" (mean abs over the map). Forcing `{verify['downstream_gain_to_one']['path']}` left the projection inputs "
              f"unchanged (max {verify['downstream_gain_to_one']['x_max_abs']:.1g}) and moved the box outputs by "
              f"{verify['downstream_gain_to_one']['reg_max_abs']:.3g}."]
    mx = lambda k: max(c[k] for c in checks)
    L += [f"- **Identity gain replacement** (all five blocks given the image's own gains) reproduced the full forward "
          f"(projection inputs, feat0, gate, all logits and offsets): max abs {mx('identity_full_max_abs'):.2e}.",
          f"- **Capture hooks** (hooked, nothing replaced) versus the unhooked forward: max abs "
          f"{mx('capture_vs_unhooked_full_max_abs'):.2e} (same batches). Sentinel unhooked forward after all arms of a "
          f"cell: {mx('sentinel_after_arms_max_abs'):.2e}. For scale, running the control alone instead of in a batch "
          f"changes the float32 outputs by up to {mx('batch_size_effect_full_max_abs'):.1e} (readouts "
          f"{mx('batch_size_effect_readouts_max_abs'):.1e}); this is not a hook effect.",
          f"- **Hooks removed:** after every arm batch, forward hooks and pre-hooks remaining in the model (plus global "
          f"hooks): max {mx('hooks_left_max')}; after each cell {mx('hooks_left_after_cell')}.",
          f"- **Applied gain provenance:** every arm records, per block, the source condition and the fingerprint of the "
          f"vector actually multiplied in. Replaced blocks matched their donor's natural gains to max abs "
          f"{mx('applied_vs_donor_max_abs'):.1e}. Blocks left to recompute shifted from the image's natural gains by up "
          f"to {mx('downstream_recomputed_gain_shift_max'):.3g} (downstream recomputation is active).",
          f"- **Cells passing all checks:** {sum(c['pass'] for c in checks)}/{len(checks)}."]
    if replay is not None:
        L += [f"- **Stimulus reuse:** natural control, centre, surround and centre+surround readouts versus the pilot's "
              f"saved rows (`{replay['run']}`) for the same images and cells: {replay['rows']} rows, {replay['keys']} "
              f"readouts each, max abs {replay['max_abs']:.2e}; pixel accounting max abs {replay['pixel_max_abs']:.2e} "
              f"({'pass' if replay['pass'] else 'FAIL'}, tolerance {replay['tolerance']})."]
    L += ["", "## Input 53 (primary): signed centre-by-surround interaction, 3×3 mean", ""]
    L += readout_table(table[PRIMARY], names, smoke)
    L += ["", "Swap components for input 53 (G_f = first − third column; G_r = second − fourth):", ""]
    L += swap_parts(table[PRIMARY], names)
    L += ["", "## Secondary readouts", ""]
    for k, label in SECONDARY:
        L += [f"### {label} (`{k}`)", ""] + readout_table(table[k], names, smoke) + [""]
    L += ["## SE gain vectors", "", "Natural gains per condition are saved per cell in `shards/image_<id>.npz` "
          "(keys `r<row>c<col>|<condition>|<block>`). Averages over units:", ""] + gain_table(units) + [""]
    L += reading_guide(bars)
    path.write_text("\n".join(L) + "\n")
    return path
