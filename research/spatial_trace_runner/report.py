"""Markdown reports: smoke (stage table + descriptive effects), discovery trace + nomination, frozen evaluation."""
from spatial_trace_runner import analysis

NAMES = {"x53": "input 53, 3×3 mean (primary)", "x72": "input 72, 3×3 mean", "g229_pre": "channel 229 before ReLU6",
         "g229_post": "channel 229 after ReLU6", "route229_dw": "channel 229 raw type-5 width contribution",
         "L0t5:dw": "full raw type-5 width (level 0)", "L0t5:person_margin": "type-5 person − background"}


def f(x, d=4):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return f"{x:+.{d}f}" if abs(x) >= 10 ** -d or x == 0 else f"{x:+.1e}"


def e(x):
    return "–" if x is None else f"{x:.1e}"


def ci(s, d=4):
    if s is None:
        return "–"
    if s.get("ci95"):
        return f"{f(s['mean'], d)} [{f(s['ci95'][0], d)}, {f(s['ci95'][1], d)}]"
    return f(s["mean"], d)


def header(proto, man):
    p = proto["stimulus"]["primary"]
    return (f"Protocol `{man['protocol_path']}` (sha256 {man['protocol_sha256'][:12]}), v{man['protocol_version']}. "
            f"Primary surround: angle {p['surround_angle']}, contrast {p['surround_contrast']}. Clamp: every arm gets "
            f"the matched control's natural gain vectors at {', '.join(proto['clamp']['blocks'])}. Images "
            f"{man['image_ids'] if len(man['image_ids']) <= 4 else str(len(man['image_ids'])) + ' images'}; cells "
            f"{man['cells']}.\n\nSplit role: {man['split_provenance'].get('role', '')}. Exposure: "
            f"{man['split_provenance'].get('exposure', '')}. Sealed: {man['sealed']}.\n")


def trace_rows(rows, note=""):
    out = ["| tap | map (C×H×W) | core | RMS I core | RMS (C−ctrl) core | RMS (S−ctrl) core | ρ core | Δρ | "
           "core share of rf energy | rings to 80% |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        k80 = next((i for i, v in enumerate(r["ring_cum"]) if v is not None and v >= 0.8), None)
        out.append(f"| {r['tap']} | {'×'.join(map(str, r['shape']))} | {r['core_size'][0]}×{r['core_size'][1]} | "
                   f"{e(r['rms_I_core'])} | {e(r['rms_dC_core'])} | {e(r['rms_dS_core'])} | {f(r['rho_core'], 3)} | "
                   f"{f(r['rho_jump'], 3)} | {f(r['core_energy_fraction'], 3)} | {k80 if k80 is not None else '–'} |")
    return "\n".join(out) + ("\n\n" + note if note else "") + "\n"


TRACE_NOTE = ("ρ core = RMS of the interaction CS − S − C + ctrl over all channels of the core footprint divided by the "
              "summed RMS of the two main effects there. Δρ is the change from the preceding block boundary; for fine "
              "taps inside block i it is the change from the block input b(i−1), and fine taps never enter the nomination. With every SE gain fixed, each block is affine except its ReLU/Hardswish "
              "activations, so the interaction can only be created at activations and is otherwise transported "
              "linearly. Core = positions whose geometric centre lies in the three target cells' 48 px tiles; rf = "
              "all positions the target 3×3 window can read. Rings count positions outward from the core.")


def nomination_block(nom, provisional=False):
    tag = "Provisional smoke candidate (two images, descriptive)" if provisional else "Nomination (registered rule)"
    cr = nom.get("channel_ranking", {})
    return (f"**{tag}:** tap `{nom['tap']}`, channels {nom['channels']}, window = core + {nom['window']['rings']} "
            f"rings (holds {f(nom['ring_cum_at_window'], 3)} of the rf interaction energy; bar "
            f"{nom['window_energy_bar']}). Δρ = {f(nom['rho_jump'], 3)}. Ranking by Δρ: "
            + ", ".join(f"{t} {v:+.3f}" for t, v in nom["ranking"][:5])
            + (f". Informational: largest mean core interactions at this tap are channels {cr['channels']} "
               f"({f(cr['share_of_squared_mean'], 2)} of the squared channel means)." if cr else ".") + "\n")


def patch_table(table, keys, intervals):
    cols = [("I_natural", "I natural"), ("I", "I clamped"), ("d_id", "identity Δ"), ("I_rem", "I after removal"),
            ("d_rem", "removal Δ"), ("G_rec", "recreated G"), ("I_rec", "I after recreation"),
            ("off_d_rem", "off-centre removal Δ"), ("off_G_rec", "off-centre G"), ("spec_rem", "removal Δ − off"),
            ("spec_rec", "G − off")]
    out = ["| readout | " + " | ".join(c for _, c in cols) + " |", "|---|" + "---:|" * len(cols)]
    for k in keys:
        t = table[k]
        out.append(f"| {NAMES.get(k, k)} | " + " | ".join(ci(t.get(c)) if intervals else f(t[c]["mean"]) if c in t
                                                         else "–" for c, _ in cols) + " |")
    return "\n".join(out) + "\n"


def ratio_table(table, keys):
    out = ["| readout | separated | removed share | recreated share | off-centre removed | off-centre recreated | "
           "clamped / natural I |", "|---|---|---:|---:|---:|---:|---:|"]
    for k in keys:
        t = table[k]
        out.append(f"| {NAMES.get(k, k)} | {f(t['separated'])} | " + " | ".join(
            ci(t.get(n), 2) for n in ("removed", "recreated", "off_removed", "off_recreated", "clamped_vs_natural"))
            + " |")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------------------------ smoke
def smoke_report(proto, man, s, unitsA, unitsB, rows, nom):
    cA, cB = s["checks_trace"], s["checks_patch"]
    mx = lambda cs, k: max(c[k] for c in cs if c.get(k) is not None)
    mn = lambda cs, k: min(c[k] for c in cs if c.get(k) is not None)
    rep, pil = s["replay_se"], s["replay_pilot"]
    tol, rtol = proto["measure"]["tolerance"], proto["measure"]["replay_tolerance"]
    audits = [a for u in unitsB for a in u["candidate"]["audit"]]
    offs = [u["candidate"]["off_centre"] for u in unitsB]
    dirs = {b: sum(a["batch"] == b for a in audits) for b in
            ("identity", "removal", "recreation", "off_removal", "off_recreation")}
    win_ok = all(a["win"] == (u["candidate"]["off_centre_window"] if a["batch"].startswith("off_")
                              else u["candidate"]["window"]) for u in unitsB for a in u["candidate"]["audit"])
    devs_own = [g["dev_own"] for u in unitsB for a in ("C", "S", "CS") for g in u["gain_provenance"][a].values()]
    st = list(s["stages"])
    st += [
        {"stage": "Hooked capture vs unhooked forward (same batch)", "value": e(max(mx(cA, "capture_vs_unhooked_full_max_abs"), mx(cB, "capture_vs_unhooked_full_max_abs"))), "tol": "0", "pass": mx(cA + cB, "capture_vs_unhooked_full_max_abs") == 0},
        {"stage": f"Stimulus replay vs visual pilot rows ({pil['rows']} natural arm rows, pixel accounting)", "value": f"{e(pil['max_abs'])}; pixel {e(pil['pixel_max_abs'])}", "tol": e(rtol), "pass": pil["pass"]},
        {"stage": "Natural readouts vs SE run natural rows", "value": e(rep["natural_max_abs"]), "tol": e(rtol), "pass": rep["natural_max_abs"] <= rtol},
        {"stage": "Gain source: this run's control gains vs SE run's saved control vectors (5 blocks)", "value": e(rep["gain_max_abs"]), "tol": e(rtol), "pass": rep["gain_max_abs"] <= rtol},
        {"stage": "Exact gain-source replacement: applied vs control gain, every arm and block", "value": e(max(mx(cA, "applied_vs_ctrl_gain_max_abs"), mx(cB, "applied_vs_ctrl_gain_max_abs"))), "tol": "0", "pass": mx(cA + cB, "applied_vs_ctrl_gain_max_abs") == 0},
        {"stage": "Clamped readouts vs SE run `@ all5 <- ctrl` rows", "value": e(rep["clamped_max_abs"]), "tol": e(rtol), "pass": rep["clamped_max_abs"] <= rtol},
        {"stage": "Clamped and natural interactions vs SE saved unit values (I, all5:Iclamp)", "value": f"{e(rep['I_clamped_max_abs'])}; natural {e(rep['I_natural_max_abs'])}", "tol": e(rtol), "pass": rep["I_clamped_max_abs"] <= rtol and rep["I_natural_max_abs"] <= rtol},
        {"stage": "Clamped ctrl vs natural ctrl (full outputs)", "value": e(mx(cA + cB, "clamped_ctrl_vs_natural_ctrl_full_max_abs")), "tol": e(tol), "pass": mx(cA + cB, "clamped_ctrl_vs_natural_ctrl_full_max_abs") <= tol},
        {"stage": "Tap consistency: b12 channel 53 core interaction vs x53 readout interaction", "value": e(mx(cA + cB, "tap_b12_ch53_vs_readout_I_abs")), "tol": e(tol), "pass": mx(cA + cB, "tap_b12_ch53_vs_readout_I_abs") <= tol},
        {"stage": f"Geometry: perturb everything outside rf at each of {len(man['taps'])} taps → x53 change", "value": e(mx(cB, "outside_rf_perturbation_x53_max_abs")), "tol": "1e-6", "pass": mx(cB, "outside_rf_perturbation_x53_max_abs") <= 1e-6},
        {"stage": "Geometry: perturb only rf's outer ring → x53 change (rf not overstated)", "value": f"min {e(mn(cB, 'outer_ring_perturbation_x53_min_abs'))}", "tol": "> 1e-6", "pass": mn(cB, "outer_ring_perturbation_x53_min_abs") > 1e-6},
        {"stage": "Identity patch parity at every tap (core, all channels, all arms)", "value": e(mx(cB, "identity_patch_all_taps_full_max_abs")), "tol": "0", "pass": mx(cB, "identity_patch_all_taps_full_max_abs") == 0},
        {"stage": "Candidate identity patch vs clamped intact (full outputs)", "value": e(mx(cB, "identity_patch_full_max_abs")), "tol": "0", "pass": mx(cB, "identity_patch_full_max_abs") == 0},
        {"stage": "Patch geometry: realized = requested window; inside = donor; outside = original", "value": f"windows match {f(win_ok)}; {e(mx(cB, 'patch_inside_vs_donor_max_abs'))}; {e(mx(cB, 'patch_outside_vs_original_max_abs'))}", "tol": "0", "pass": win_ok and mx(cB, "patch_inside_vs_donor_max_abs") == 0 and mx(cB, "patch_outside_vs_original_max_abs") == 0},
        {"stage": "Unpatched arms in patch batches vs clamped intact", "value": e(mx(cB, "unpatched_vs_clamped_full_max_abs")), "tol": "0", "pass": mx(cB, "unpatched_vs_clamped_full_max_abs") == 0},
        {"stage": "Both patch directions exercised (patches applied per batch)", "value": ", ".join(f"{k} {v}" for k, v in dirs.items()), "tol": "removal, recreation > 0", "pass": dirs["removal"] > 0 and dirs["recreation"] > 0},
        {"stage": "Off-centre control: available / overlaps candidate", "value": f"{sum(o['available'] for o in offs)}/{len(offs)} units; overlaps {sum(bool(o.get('overlaps_candidate')) for o in offs)}", "tol": "no overlap", "pass": not any(o.get("overlaps_candidate") for o in offs)},
        {"stage": "Hook cleanup: hooks left after every forward and cell; sentinel natural batch", "value": f"{max(c['hooks_left_after_cell'] for c in cA + cB)}; sentinel {e(mx(cA + cB, 'sentinel_natural_full_max_abs'))}", "tol": "0", "pass": max(c["hooks_left_after_cell"] for c in cA + cB) == 0 and mx(cA + cB, "sentinel_natural_full_max_abs") == 0},
        {"stage": "Determinism: patch-stage clamped readouts and traces vs trace stage", "value": e(s["determinism_max_abs"]), "tol": "0", "pass": s["determinism_max_abs"] == 0},
        {"stage": f"Per-cell checks ({len(cA)} trace + {len(cB)} patch units)", "value": f"{sum(c['pass'] for c in cA)}/{len(cA)}, {sum(c['pass'] for c in cB)}/{len(cB)}", "tol": "all", "pass": all(c["pass"] for c in cA + cB)},
    ]
    ok = all(x["pass"] for x in st)
    L = [f"# Spatial trace and activation patching — engineering smoke ({'PASS' if ok else 'FAIL'})\n", header(proto, man),
         f"Run time {s['seconds'] / 60:.1f} min. Effects below are **descriptive**: two discovery images, no intervals, "
         "and a provisional candidate chosen from these same two images. They are engineering output, not evidence.\n",
         "## Stage-by-stage checks\n", "| # | stage | value | tolerance | pass |", "|---:|---|---|---|---|"]
    for i, x in enumerate(st, 1):
        L.append(f"| {i} | {x['stage']} | {x.get('value', x.get('detail', ''))} | {x.get('tol', '')} | "
                 f"{'pass' if x['pass'] else '**FAIL**'} |")
    L += ["", f"Gain provenance: every arm records, per block, source `ctrl` from the natural batch of this run, the "
          f"fingerprint of the applied vector and its deviation from the donor (0). The clamp moved C, S and CS gains "
          f"from their own natural values by up to {max(devs_own):.3f}.\n",
          "## Trace at block boundaries (descriptive)\n", trace_rows(rows, TRACE_NOTE),
          nomination_block(nom, provisional=True)]
    fine = [t for t in man["taps"] if "." in t]
    if fine:
        frows = {r["tap"]: r for r in analysis.trace_table(unitsB, man["taps"])}
        b = s["fine_blocks"][0]
        order = ["input" if b == 0 else f"b{b - 1}"] + fine + [f"b{b}"]
        L += ["### Finer taps around the provisional block (patch stage, same clamped forwards)\n",
              trace_rows([frows[t] for t in order if t in frows],
                         f"Forward order through block {b}. For fine taps Δρ is the change from the block's input "
                         f"({order[0]}); the last row is the block output after the residual add.")]
    keys = [proto["readouts"]["primary"]] + proto["readouts"]["secondary"]
    u0 = unitsB[0]["candidate"]
    L += ["## Reciprocal patches on the provisional candidate (descriptive)\n",
          f"Candidate tap `{s['candidate']['tap']}`, channels {s['candidate']['channels']}, window rule "
          f"{s['candidate']['window']}. Removal patches CS with C's window and S with ctrl's window; recreation "
          "patches C with CS's window and ctrl with S's window. All five gains stay at the control's values in every "
          "patch arm. Image-weighted means over the smoke units; Δ = patched interaction − clamped intact interaction; "
          "recreated G = [R(C←CS) − R(C)] − [R(ctrl←S) − R(ctrl)].\n",
          patch_table(s["table"], keys, intervals=False),
          "\n### Realized windows\n", "| image | cell | tap map | candidate window (y0, y1, x0, x1) | rf | off-centre window | "
          "direction | inside rf | overlaps candidate |", "|---:|---|---|---|---|---|---|---:|---|"]
    for u in unitsB:
        c = u["candidate"]
        o = c["off_centre"]
        L.append(f"| {u['image_id']} | {u['cell']} | {'×'.join(map(str, c['geometry']['shape']))} | {c['window']} | "
                 f"{c['geometry']['rf']} | {o.get('window', '–')} | {o.get('direction', o.get('reason', '–'))} | "
                 f"{f(o.get('rf_fraction'), 2)} | {f(o.get('overlaps_candidate'))} |")
    L += ["", "Shards: `trace/shards/` and `patch/shards/` (`.json.gz` per image with every arm's readouts, gain "
          "provenance, geometry and checks; `.npz` with per-channel core statistics, compact core windows of the "
          "interaction at every tap and the control gain vectors). `smoke.json` holds the full check record.\n"]
    return "\n".join(L), ok


# ------------------------------------------------------------------------------------------------ trace + nomination
def trace_report(proto, man, units, rows, nom, rep, pil, title):
    fails = sum(not u["checks"]["pass"] for u in units)
    L = [f"# {title}\n", header(proto, man),
         f"{len(units)} units in {len({u['image_id'] for u in units})} images; per-cell checks failed: {fails}. "
         f"Replay against the SE run: natural {e(rep['natural_max_abs'])}, clamped {e(rep['clamped_max_abs'])}, "
         f"control gains {e(rep['gain_max_abs'])}, saved Iclamp {e(rep['I_clamped_max_abs'])} (tolerance "
         f"{e(rep['tolerance'])}); against the visual pilot {e(pil['max_abs'])}.\n",
         "## Interaction along features[0] under the all-five clamp\n", trace_rows(rows, TRACE_NOTE),
         nomination_block(nom),
         "\nThe nomination is a discovery choice. `freeze` records it with the protocol's reading bars before any "
         "evaluation image is patched; an override needs a written reason and is recorded beside the rule's choice.\n"]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ evaluation
def eval_report(proto, man, fr, units, table, reading, pil, rows):
    keys = [proto["readouts"]["primary"]] + proto["readouts"]["secondary"]
    cs = [u["checks"] for u in units]
    offs = [u["candidate"]["off_centre"] for u in units]
    c = fr["candidate"]
    L = [f"# Frozen window patch test of input 53's surround suppression\n", header(proto, man),
         f"Frozen manifest `{man['frozen']}` (sha256 {man['frozen_sha256'][:12]}): tap `{c['tap']}`, channels "
         f"{c['channels']}, window {c['window']}" + (f"; override of the rule's choice: {fr['override']['reason']}"
                                                     if fr.get("override") else "") + ".\n",
         f"Exposure of the evaluation images: {fr['exposure']}\n",
         "## Checks\n",
         f"- Per-cell checks passed: {sum(x['pass'] for x in cs)}/{len(cs)}.",
         f"- Identity patch vs clamped intact: {e(max(x['identity_patch_full_max_abs'] for x in cs))}; unpatched arms "
         f"{e(max(x['unpatched_vs_clamped_full_max_abs'] for x in cs))}; inside = donor "
         f"{e(max(x['patch_inside_vs_donor_max_abs'] for x in cs))}; outside = original "
         f"{e(max(x['patch_outside_vs_original_max_abs'] for x in cs))}.",
         f"- Gain replacement exact: {e(max(x['applied_vs_ctrl_gain_max_abs'] for x in cs))}; hooks left "
         f"{max(x['hooks_left_after_cell'] for x in cs)}; sentinel {e(max(x['sentinel_natural_full_max_abs'] for x in cs))}.",
         f"- Natural arms vs the visual pilot's saved validation rows: {e(pil['max_abs'])} (pixel "
         f"{e(pil['pixel_max_abs'])}); pass {f(pil['pass'])}.",
         f"- Off-centre control available in {sum(o['available'] for o in offs)}/{len(offs)} units; overlapping the "
         f"candidate in {sum(bool(o.get('overlaps_candidate')) for o in offs)}.\n",
         "## Primary reading (input 53)\n",
         f"**{reading['label']}**. " + ("; ".join(f"{k}: {v}" for k, v in reading.items() if k != "label")) + "\n",
         f"Bars (frozen): ratios only if I is separated from zero (interval excludes 0 and |mean| ≥ "
         f"{fr['reading']['separation']} × half-width); removed share lower bound ≥ {fr['reading']['removal_min']}; "
         f"recreated share lower bound ≥ {fr['reading']['recreation_min']}.\n",
         "## Interactions and paired changes (image-weighted, 95% image bootstrap)\n", patch_table(table, keys, True),
         "\n## Ratios (only for separated interactions)\n", ratio_table(table, keys),
         "\n## Trace on the evaluation images (descriptive replication, same clamped forwards)\n", trace_rows(rows, TRACE_NOTE)]
    return "\n".join(L)
