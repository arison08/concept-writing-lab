"""One report, three questions, all from the same stored arms of one shared run. Every claim names its readout and
the arms it compares. Values are image-weighted means over units; with fewer than five images they are descriptive."""
from pathlib import Path

import numpy as np

from shared_exec import analysis as A
from shared_exec import store

SETS = ["se4", "se5", "se6", "se11", "se12", "all5"]
ROUTES = ["p53", "p72", "p53_72", "comp", "window"]
WIDTH = ["g229_pre", "g229_post", "route229_dw", "L0t5:dw"]
HEAD = ["L0t5:dx", "L0t5:dy", "L0t5:dw", "L0t5:dh", "L0t5:person_margin"]


def fmt(x, d=4):
    return "–" if x is None else f"{x:+.{d}f}"


def load(run_dir):
    man, payloads = store.read_run(run_dir, require_complete=True)
    vectors = {}
    for p in payloads:
        with np.load(Path(run_dir) / "shards" / f"image_{p['image_id']}.npz") as z:
            vectors[p["image_id"]] = {k: z[k] for k in z.files}
    return man, payloads, vectors


def write(spec, run_dir):
    man, payloads, vectors = load(run_dir)
    keys = sorted(set(["x53", "x72", "x53_center"] + WIDTH + HEAD))
    vis = A.visual_units(payloads, ROUTES, keys)
    se = A.se_units(payloads, SETS, keys)
    st = A.stage_units(payloads, vectors, ["x53", "x72", "g229_pre", "g229_post", "route229_dw", "L0t5:dw",
                                           "L0t5:person_margin"], ["b12_53_72", "b11_all", "feat0_229"])
    ps = spec["analysis"]["primary_setting"]
    P = (ps["surround_angle"], ps["surround_contrast"])
    imgs = sorted({p["image_id"] for p in payloads})
    m = lambda units, f, s=P: A.mean(units, f, s)

    def small(k):
        """|I| below 10% of |CS - C| + |S - ctrl|: the interaction is a small difference of large main effects."""
        i, dc, d0 = m(se, f"I:{k}"), m(se, f"dC:{k}"), m(se, f"d0:{k}")
        return abs(i) < 0.1 * (abs(dc) + abs(d0))

    def rat(num, k, d=2):
        return "– (I small)" if small(k) else fmt(A.ratio(num, m(se, f"I:{k}")), d)
    L = [f"# Input 53's centre-by-surround response: SE clamp, channel 229 route, and head readouts", "",
         f"Shared run `{store.rel(run_dir)}`, plan `{man['plan_id']}` v{man['plan_version']} (manifest "
         f"{man['manifest_sha256'][:12]}). Images {imgs}, cells {man['cells']}. Primary surround setting: angle "
         f"{P[0]} (cross-oriented), contrast {P[1]}, chosen in {spec['analysis']['primary_source']}.", "",
         f"Exposure: {man['split_provenance']['exposure']}. {man['sealed']}.", ""]
    if len(imgs) < 5:
        L += [f"**Descriptive.** {len(imgs)} images × {len(man['cells'])} cells = "
              f"{len([u for u in se if tuple(u['setting']) == P])} units at the primary setting. No intervals and no "
              "verdict; these numbers show what the pilot will measure.", ""]
    L += ["All three questions use the same stored forwards. The intact control, centre, surround and centre+surround "
          "forwards are shared by the visual, SE-gain and stage experiments; each experiment scored its own contrast "
          "from them offline.", "",
          "Notation: I = R(CS) − R(S) − R(C) + R(ctrl), the centre-by-surround interaction of readout R. "
          "Negative I at input 53 is suppression: the surround lowers input 53 more when the centre is present. "
          "Ratios to I are shown only when |I| is at least 10% of |CS − C| + |S − ctrl|; otherwise they divide by a "
          "small difference of large main effects and are marked 'I small'.", ""]

    # ------------------------------------------------------------------ Q1
    I53 = m(se, "I:x53")
    L += ["## 1. How much suppression survives the SE clamp at input 53?", "",
          "Readout `x53` (3×3 mean). Comparison: intact arms versus the same four stimuli with the listed SE blocks "
          "given the control's gains (downstream blocks recompute). Swaps transplant only gains (G_f: surround's "
          "gains into the no-surround images; G_r: what the surround images lose when given no-surround gains).", "",
          f"Intact I = {fmt(I53)}.", "",
          "| SE set | I under clamp | retained = clamp / intact | G_f | G_f / I | G_r | G_r / I |", "|---|---:|---:|---:|---:|---:|---:|"]
    for B in SETS:
        c, gf, gr = m(se, f"{B}:Iclamp:x53"), m(se, f"{B}:Gf:x53"), m(se, f"{B}:Gr:x53")
        L.append(f"| {B} | {fmt(c)} | {fmt(A.ratio(c, I53), 2)} | {fmt(gf)} | {fmt(A.ratio(gf, I53), 2)} | {fmt(gr)} | "
                 f"{fmt(A.ratio(gr, I53), 2)} |")
    L += ["", "All surround settings, joint clamp (`all5`), readout `x53`:", "",
          "| angle | contrast | intact I | I under all5 clamp | retained |", "|---:|---:|---:|---:|---:|"]
    for s in sorted({tuple(u["setting"]) for u in se}):
        i, c = m(se, "I:x53", s), m(se, "all5:Iclamp:x53", s)
        L.append(f"| {s[0]} | {s[1]} | {fmt(i)} | {fmt(c)} | {fmt(A.ratio(c, i), 2)} |")
    ret = A.ratio(m(se, "all5:Iclamp:x53"), I53)
    L += ["", f"**Claim 1** (readout x53; intact vs all5-clamped arms, primary setting): the joint clamp leaves "
          f"{fmt(ret, 2)} of the intact interaction ({fmt(m(se, 'all5:Iclamp:x53'))} vs {fmt(I53)}); the gain-only "
          f"transplants recreate {fmt(A.ratio(m(se, 'all5:Gf:x53'), I53), 2)} (forward) and "
          f"{fmt(A.ratio(m(se, 'all5:Gr:x53'), I53), 2)} (reverse).", ""]

    # ------------------------------------------------------------------ Q2
    L += ["## 2. How much of that response reaches width through channel 229?", "",
          "Readouts: channel 229's gate before and after ReLU6 (`g229_pre`, `g229_post`), its term in type-5 width "
          "(`route229_dw` = post-ReLU6 × fixed readout weight), and the full raw type-5 width (`L0t5:dw`). "
          "Comparisons: full pixel edits (intact arms) versus patch routes, where only the listed projection inputs' "
          "3×3 window is copied from each edit into the control (visual arms); and intact versus all5 clamp (SE arms).", "",
          "| readout | full edit I | p53 only | p72 only | p53+72 | other 110 (comp) | all 112 (window) | all5 clamp I | retained |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ["x53"] + WIDTH:
        row = [m(vis, f"full:{k}")] + [m(vis, f"{r}:{k}") for r in ROUTES]
        c = m(se, f"all5:Iclamp:{k}")
        L.append(f"| `{k}` | " + " | ".join(fmt(v) for v in row) + f" | {fmt(c)} | {rat(c, k)} |")
    full_w, r229 = m(vis, "full:L0t5:dw"), m(vis, "full:route229_dw")
    p53_r229 = m(vis, "p53:route229_dw")
    gate_open, gate_pre = {}, {}
    for p in payloads:
        for a in p["arms"].get("stage_trace", []):
            if (a["unit"]["surround_angle"], a["unit"]["surround_contrast"]) == P:
                g = p["forwards"][a["fid"]]["readouts"]["g229_pre"]
                gate_open.setdefault(a["label"], []).append(g > 0)
                gate_pre.setdefault(a["label"], []).append(g)
    ctrl, C, S, CS = A.conds_for(*P)
    names = {ctrl: "ctrl", C: "C", S: "S", CS: "CS"}
    gates = ", ".join(f"{names[c]} open in {sum(gate_open[c])}/{len(gate_open[c])} (mean pre-activation "
                      f"{np.mean(gate_pre[c]):+.3f})" for c in (ctrl, C, S, CS) if c in gate_open)
    closed = all(not any(v) for v in gate_open.values())
    L += ["", f"Channel 229's gate at the primary setting, per condition over units: {gates}.", ""]
    if closed:
        L += [f"- **Claim 2a** (readouts g229_pre, g229_post, route229_dw; full-edit arms): the gate stayed closed in "
              f"every condition and unit, so ReLU6 output and channel 229's width term are exactly zero in all four "
              f"conditions. The interaction reaches 229's pre-activation (I {fmt(m(vis, 'full:g229_pre'))}) but none of it "
              f"reaches width through 229. The full width interaction ({fmt(full_w)}) travels through other channels.",
              f"- **Claim 2b** (readout g229_pre; p53 patch arms vs full-edit arms): input 53's window alone moves the "
              f"pre-activation interaction by {fmt(m(vis, 'p53:g229_pre'))} versus {fmt(m(vis, 'full:g229_pre'))} for the "
              f"full edit; with the gate closed this does not reach width.",
              f"- **Claim 2c** (readout g229_pre; intact vs all5 clamp arms): under the clamp the pre-activation "
              f"interaction is {fmt(m(se, 'all5:Iclamp:g229_pre'))} versus {fmt(m(se, 'I:g229_pre'))} intact; the width "
              f"term stays zero.", ""]
    else:
        opened = [names[c] for c in (ctrl, C, S, CS) if c in gate_open and any(gate_open[c])]
        share = ("not meaningful: the width interaction is small relative to its main effects "
                 f"(CS − C {fmt(m(se, 'dC:L0t5:dw'))}, S − ctrl {fmt(m(se, 'd0:L0t5:dw'))})" if small("L0t5:dw")
                 else f"share {fmt(A.ratio(r229, full_w), 2)}")
        L += [f"- **Claim 2a** (readouts g229_post, route229_dw, L0t5:dw; full-edit arms): channel 229 adds to width "
              f"only where its gate opens, here in {', '.join(opened)}. Its width-term interaction is {fmt(r229)}, so "
              f"the surround removes that opening. The full raw width interaction is {fmt(full_w)}; 229's part of it is "
              f"{share}.",
              f"- **Claim 2b** (readouts g229_pre, route229_dw; p53 patch arms vs full-edit arms): input 53's window "
              f"alone moves 229's pre-activation interaction by {fmt(m(vis, 'p53:g229_pre'))} (full edit "
              f"{fmt(m(vis, 'full:g229_pre'))}) but gives {fmt(p53_r229)} through 229's width term, because it does not "
              f"open the gate in any condition. The other 110 inputs give {fmt(m(vis, 'comp:route229_dw'))}; the "
              f"remainder needs both together (all 112: {fmt(m(vis, 'window:route229_dw'))}). The p53 route reproduces "
              f"the x53 interaction exactly by construction ({fmt(m(vis, 'p53:x53'))} vs {fmt(m(vis, 'full:x53'))}).",
              f"- **Claim 2c** (readout route229_dw; intact vs all5 clamp arms): 229's width-term interaction under the "
              f"clamp is {fmt(m(se, 'all5:Iclamp:route229_dw'))} versus {fmt(m(se, 'I:route229_dw'))} intact.", ""]

    # ------------------------------------------------------------------ Q3
    L += ["## 3. Do the full regression and classification readouts follow the same pattern?", "",
          "Readouts: the four raw type-5 offsets and the person − background margin at the same level-0 anchor. "
          "Comparisons as in question 1 (SE arms) and question 2 (patch routes).", "",
          "| readout | intact I | all5 clamp I | retained | G_f / I | G_r / I | p53 route | comp route | p53+72 + comp − window | window − full |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ["x53"] + HEAD:
        i = m(se, f"I:{k}")
        c, gf, gr = m(se, f"all5:Iclamp:{k}"), m(se, f"all5:Gf:{k}"), m(se, f"all5:Gr:{k}")
        wf = m(vis, f"window:{k}") - m(vis, f"full:{k}")
        add = m(vis, f"p53_72:{k}") + m(vis, f"comp:{k}") - m(vis, f"window:{k}")
        L.append(f"| `{k}` | {fmt(i)} | {fmt(c)} | {rat(c, k)} | {rat(gf, k)} | "
                 f"{rat(gr, k)} | {fmt(m(vis, f'p53:{k}'))} | {fmt(m(vis, f'comp:{k}'))} | {fmt(add)} | {fmt(wf, 6)} |")
    L += ["", "The window route copies all 112 projection inputs in the cell's 3×3 window; level-0 outputs at the cell "
          "read only that window, so `window − full` must be zero for these readouts (a consistency check). "
          "`p53+72 + comp − window` measures non-additivity of the routes: when it is large, single-route effects "
          "(such as the p53 column) are not shares of the full effect.", ""]
    for k in HEAD:
        i, c = m(se, f"I:{k}"), m(se, f"all5:Iclamp:{k}")
        L.append(f"- **Claim 3 ({k})** (intact vs all5 clamp arms; full vs p53/comp routes): I {fmt(i)} (main effects "
                 f"CS − C {fmt(m(se, f'dC:{k}'))}, S − ctrl {fmt(m(se, f'd0:{k}'))}), retained {rat(c, k)}; input 53's window alone gives {fmt(m(vis, f'p53:{k}'))}, the other 110 inputs "
                 f"{fmt(m(vis, f'comp:{k}'))}.")
    L += ["", "Comparing patterns: a readout follows input 53's pattern if its clamp retention is similar to x53's and "
          "its interaction is carried by the p53 route. A large comp route means other projection inputs carry it.", ""]

    # ------------------------------------------------------------------ stages
    L += ["## Stage taps (stage_trace experiment, same intact forwards)", "",
          f"- Tap `b12_53_72` (features[0][12] output, channels 53 and 72, 3×3 mean) matches the `x53`/`x72` readouts: "
          f"max abs {max(max(abs(a - b) for a, b in zip(u['I:b12_53_72'], (u['I:x53'], u['I:x72']))) for u in st):.1e} "
          "on the interaction.",
          f"- Tap `b11_all` (block 11 output, 112 channels, 3×3 mean): largest |I| channels at the primary setting (mean over units): "
          + ", ".join(f"{c} ({v:+.3f})" for c, v in _top(st, 'I:b11_all', P)) + ".",
          f"- Tap `feat0_229` (feat0 channel 229, 3×3 values): centre-value interaction {fmt(_mean_idx(st, 'I:feat0_229', 4, P))} (mean over units).",
          ""]
    path = Path(run_dir) / "three_questions.md"
    path.write_text("\n".join(L) + "\n")
    return path, {"I_x53": I53, "retained_all5_x53": ret, "route229_share_of_width": None if small("L0t5:dw") else A.ratio(r229, full_w),
                  "p53_share_of_route229": A.ratio(p53_r229, r229)}


def _top(units, field, P, n=5):
    rows = [np.array(u[field]) for u in units if tuple(u["setting"]) == P]
    if not rows:
        return []
    v = np.mean(rows, 0)
    idx = np.argsort(-np.abs(v))[:n]
    return [(int(i), float(v[i])) for i in idx]


def _mean_idx(units, field, i, P):
    rows = [u[field][i] for u in units if tuple(u["setting"]) == P]
    return float(np.mean(rows)) if rows else None
