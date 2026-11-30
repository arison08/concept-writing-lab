"""Markdown report: claims, provenance, stage-by-stage path, worked pair, counterexamples, checks, reproduction."""

EDGES = {
    "ssdlite_first_level_heads": {
        "upstream_window": "swap the donor's 3x3 window of the listed projection inputs into the recipient",
        "projection_pre_hardswish": "1x1 projection + BatchNorm (linear in the inputs)",
        "hardswish": "Hardswish (curved: small interactions appear here)",
        "gate_pre_relu6": "3x3 depthwise conv + BatchNorm of the traced channel (linear in the feat0 window)",
        "post_relu6": "ReLU6 (hinge at 0 and 6: the large interaction lives here)",
        "contribution": "x fixed readout weight of the traced channel",
        "head_output": "+ every other channel's contribution (exact sum) = measured head output change",
    },
    "toy_two_channel_head": {
        "upstream_window": "set the 3x3 input window values",
        "gate_pre_relu6": "3x3 depthwise conv + BatchNorm",
        "post_relu6": "ReLU6 (in place in the real module)",
        "contribution": "x readout weight of the traced channel",
        "head_output": "+ the other channel (exact sum) = measured output change",
    },
}


def f(x, d=4):
    if x is None:
        return "–"
    if isinstance(x, dict) and "mean" in x:
        return f"{x['mean']:+.{d}f} [{x['ci95'][0]:+.{d}f}, {x['ci95'][1]:+.{d}f}]"
    return f"{x:+.{d}f}" if isinstance(x, float) else str(x)


def claims(result):
    chk = result["checks_max"]
    acc = chk.get("accounting_max_abs")
    tol = result["tolerance"]
    acc_ok = acc is not None and acc <= tol
    dec = result["decision"]
    L = ["## What was shown, and what kind of claim it is", "",
         f"1. **Exact accounting of a measured output** (bookkeeping, not a prediction): for every unit, config and "
         f"readout, the per-channel contributions sum to the measured head-output change within "
         f"{acc:.2e} (tolerance {tol:g}): **{'holds' if acc_ok else 'FAILS'}**.",
         f"2. **Predicting an intervention outcome** (the protocol's rule, scored against measured joint outcomes): "
         f"**{dec['verdict']}**" + (f"; gate tolerance {dec['gate_tolerance']}" if "gate_tolerance" in dec else "")
         + ".",
         "3. **Final detections**: not measured. Readouts are pre-decode head outputs at one fixed cell and anchor; "
         "nothing here is a claim about decoded boxes, score thresholds, NMS, or matched detections."]
    ss = result.get("stage_summary")
    traced_rule = dec.get("primary", {}).get("rule_kind") in ("gate_sum_then_relu6", "sum_of_single_contributions")
    if ss and traced_rule:
        rows = {r["stage"]: r for r in ss["rows"]}
        if "contribution" in rows and "head_output" in rows:
            t, h = rows["contribution"]["mean_abs_interaction"], rows["head_output"]["mean_abs_interaction"]
            L += ["", f"**Scope of the rule.** The rule predicts the traced channel's route only. Mean "
                      f"|joint − {ss['singles'][0]} − {ss['singles'][1]}| in `{ss['direction']}`: traced channel "
                      f"{t:.4f}, full head output {h:.4f}. The rest of the head-level interaction comes from other "
                      "channels and is accounted for exactly (item 1) but not predicted by this rule."]
    if dec.get("primary", {}).get("rule_kind") == "set_size_curve":
        L += ["", "**Scope.** A follow-up on previously exposed test images (the nested-set test already scored them), "
                  "so it describes rather than confirms. It separates two explanations for that test's shortfall: a "
                  "response spread across many inputs (steady gain with set size, ranked sets no better than random "
                  "ones) versus groups of inputs that act together (large set × complement interaction). Final "
                  "detections are outside the claim."]
    if dec.get("primary", {}).get("rule_kind") == "rank_inputs":
        L += ["", "**Scope.** This step only ranks inputs on one image group and freezes the order. It tests nothing; "
                  "the nested-set protocol scores the frozen order on the other group."]
    if dec.get("primary", {}).get("rule_kind") == "nested_set_reproduction":
        L += ["", "**Scope.** Claims concern how well patching a frozen subset of upstream inputs reproduces the per-cell "
                  "person-margin contrast at the fixed cell on held-out images. The full-window patch equals the full "
                  "edit there (checked). Final detections are outside the claim."]
    if dec.get("primary", {}).get("rule_kind") == "patch_decomposition":
        L += ["", "**Scope.** Claims concern the fixed cell's head outputs (type-5 width and person margin) after a "
                  "pixel edit. The level-0 heads at a cell read only the 3x3 window of the 112 projection inputs, so "
                  "patching the whole window reproduces the full edit there (checked against a full forward of the "
                  "edited image and against the saved edit effects). Selected and complement partition that window "
                  "exactly; any shortfall of their sum is a non-additive interaction (Hardswish, then ReLU6). Final "
                  "detections are outside the claim."]
    if dec.get("primary", {}).get("rule_kind") == "hardswish_composition":
        L += ["", "**Scope of the rule.** It predicts channel 229's local pre-ReLU6 gate, and the open/closed state, at "
                  "intermediate swap strengths: interpolate the projection at each of the nine window positions, apply "
                  "Hardswish, then the depthwise kernel and BatchNorm. Nothing is fitted. Full-head width is accounted "
                  "for exactly (item 1) but not predicted, and final detections are outside the claim."]
    if dec.get("primary", {}).get("rule_kind") == "linear_gate_interpolation":
        L += ["", "**Scope of the rule.** It predicts the traced channel's pre-ReLU6 gate at intermediate swap strengths "
                  "from the two endpoint gates, and the open/closed state that follows (open = gate above the "
                  "threshold). The downstream route is a secondary comparison; the head output is accounted for "
                  "exactly (item 1) but not predicted."]
    if acc_ok and not dec.get("rule_supported"):
        L.append("")
        L.append("**Both facts hold at once:** the contributions add up exactly to the measured output, yet the "
                 "proposed rule does not predict the intervention outcome well enough. Exact accounting does not "
                 "imply a correct mechanism.")
    return L


def path_diagram(result, model):
    ss = result.get("stage_summary")
    if not ss:
        return []
    A, B = ss["singles"]
    J = ss["joint"]
    L = ["## Signal path (traced channel, fixed recipient cell and anchor)", "",
         f"Direction `{ss['direction']}`, readout `{ss['readout']}`, {ss['units']} units. Each value is an "
         f"image-weighted mean change from the unit's baseline. The last column is the mean |joint − ({A}) − ({B})|: "
         "where the two inputs stop adding.", "", "```text"]
    rows = {r["stage"]: r for r in ss["rows"]}
    order = [k for k in rows if k.startswith("upstream_window")] + [
        k for k in ("projection_pre_hardswish", "hardswish", "gate_pre_relu6", "post_relu6", "contribution",
                    "head_output") if k in rows]
    edges = EDGES.get(model, {})
    width = max(len(k) for k in order) + 2
    L.append(f"{'stage':<{width}}{A + ' only':>12}{B + ' only':>12}{J:>12}{'|J-A-B|':>12}")
    shown_up = False
    for k in order:
        base = k.split(":")[0]
        if base == "upstream_window" and not shown_up:
            L.append(f"  | {edges.get(base, '')}")
            shown_up = True
        elif base != "upstream_window":
            L.append(f"  | {edges.get(base, '')}")
        r = rows[k]
        L.append(f"{k:<{width}}{r[A]:>+12.4f}{r[B]:>+12.4f}{r[J]:>+12.4f}{r['mean_abs_interaction']:>12.4f}")
    L += ["```", ""]
    return L


def worked(result):
    w = result.get("worked_pair")
    if not w:
        return []
    u = w["unit"]
    R = lambda x: min(max(x, 0.0), 6.0)
    g = w["g0"] + w["a"] + w["b"]
    return ["## One worked pair", "",
            f"Image {u['image_id']}, {u['direction']}, recipient {tuple(u['recipient'])}, donor {tuple(u['donor'])}.",
            "", "```text",
            f"baseline gate g0                       {w['g0']:+.4f}   ReLU6(g0) = {R(w['g0']):.4f}",
            f"single-swap gate changes  a, b         {w['a']:+.4f}, {w['b']:+.4f}",
            f"rule: g0 + a + b                       {g:+.4f}   ReLU6 = {R(g):.4f}",
            f"H = w (ReLU6(g0+a+b) - ReLU6(g0))      {w['w']:+.4f} x ({R(g):.4f} - {R(w['g0']):.4f}) = {w['H']:+.4f}",
            f"A = measured single contributions      {w['single_traced'][0]:+.4f} + {w['single_traced'][1]:+.4f} = {w['A']:+.4f}",
            f"measured joint gate change             {w['joint_gate_change']:+.4f}   (eps = {w['eps']:+.4f})",
            f"measured joint traced contribution     {w['joint_traced']:+.4f}   |error| H {w['e_H']:.4f}, A {w['e_A']:.4f}",
            f"measured joint head output             {w['joint_head']:+.4f}   = sum of all contributions "
            f"{w['joint_contribution_sum']:+.4f}",
            "```", ""]


def counter(result):
    rows = result.get("counterexamples") or []
    if not rows:
        return []
    L = ["## Largest counterexamples to the rule (informative primary units)", "",
         f"Units where the rule is worse than plain addition: {result['rule_worse_than_competitor']} of "
         f"{result['informative_units']}.", "",
         "| image | recipient | donor | g0 | a | b | eps | H | A | joint | |e_H| | |e_A| |",
         "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in rows:
        u = t["unit"]
        L.append(f"| {u['image_id']} | {tuple(u['recipient'])} | {tuple(u['donor'])} | {t['g0']:+.3f} | {t['a']:+.3f} | "
                 f"{t['b']:+.3f} | {t['eps']:+.4f} | {t['H']:+.4f} | {t['A']:+.4f} | {t['joint_traced']:+.4f} | "
                 f"{t['e_H']:.4f} | {t['e_A']:.4f} |")
    return L + [""]


def decision_block(result):
    dec = result["decision"]
    L = ["## Protocol decision", ""]
    if dec["kind"] == "channel229_hinge_v1":
        p = dec["scores"]["primary"]
        L += [f"Frozen scorer `channel229_hinge_fresh.score_all`. Readout weights {dec['readout_weights']}.", "",
              f"- informative pairs {p.get('informative_pairs')} in {p.get('informative_images')} images "
              f"(of {p.get('pairs')} pairs, {p.get('images')} images)",
              f"- MAE combined-then-ReLU6 {f(p.get('mae_combined_then_relu6'))}",
              f"- MAE plain addition {f(p.get('mae_plain_addition'))}",
              f"- D {f(p.get('D'))}; Q {f(p.get('Q'), 3)}",
              f"- verdict: **{dec['verdict']}**; gate tolerance **{dec['gate_tolerance']}**",
              f"- selection unchanged with joint values hidden and shuffled: {dec['selection_checks']['pass']}", "",
              "| condition | informative / images | MAE combined | MAE plain | D | Q |", "|---|---|---:|---:|---|---:|"]
        for k, c in dec["scores"]["conditions"].items():
            if "D" in c:
                L.append(f"| {k} | {c['informative_pairs']} / {c['informative_images']} | "
                         f"{c['mae_combined_then_relu6']['mean']:.4f} | {c['mae_plain_addition']['mean']:.4f} | "
                         f"{f(c['D'])} | {c['Q']['mean']:.3f} |")
    elif dec["kind"] == "expectations":
        L += ["| config | readout | quantity | expected | got | ok | note |", "|---|---|---|---:|---:|---|---|"]
        for e in dec["expectations"]:
            L.append(f"| {e['config']} | {e.get('readout', '')} | {e['quantity']} | {e['value']:+.4f} | {e['got']:+.4f} | "
                     f"{'yes' if e['ok'] else 'NO'} | {e.get('note', '')} |")
        L += ["", f"Predictions on the toy unit: {dec['predictions_for_first_unit']}"]
    else:
        for k, c in dec["conditions"].items():
            L.append(f"- {k}: {c.get('units')} units; MAE prediction {f(c.get('mae_prediction'))}, baseline "
                     f"{f(c.get('mae_baseline'))}, D {f(c.get('D'))}, Q {f(c.get('Q'), 3)}: **{c['verdict']}**")
    return L + [""]


def readouts_block(result):
    rs = result.get("readout_summary") or {}
    if not rs:
        return []
    L = ["## All readouts from the same replay", "",
         "One model state per unit serves every readout. Means are the joint config in the primary direction.", "",
         "| readout | mean measured change | mean traced-channel contribution | max accounting error |",
         "|---|---:|---:|---:|"]
    for n, v in rs.items():
        L.append(f"| {n} | {f(v['joint_mean_measured'])} | {f(v['joint_mean_traced'])} | {v['max_accounting_error']:.2e} |")
    return L + [""]


def checks_block(result):
    L = ["## Reconstruction and replay checks (max abs)", ""]
    L += [f"- {k}: {v:.2e}" if isinstance(v, float) else f"- {k}: n/a for this model" if v is None else f"- {k}: {v}"
          for k, v in result["checks_max"].items()]
    for k in ("saved_record_comparison", "full_map_vs_local", "full_window_patch_vs_full_map_edit",
              "agreement_with_frozen_measure_image", "toy_selftest"):
        if result.get(k) is not None:
            L.append(f"- {k}: {result[k]}")
    rp = result.get("reproduction")
    if rp:
        L += ["", "## Reproduction of the saved result (read only)", "",
              f"- reference `{rp['reference']}`: {rp['vs_reference_scores']}"]
        if "vs_protocol_stated_discovery_values" in rp:
            L.append(f"- protocol's stated discovery values: "
                     + ", ".join(f"{k} {v['runner']}" if isinstance(v['runner'], int) else f"{k} {v['runner']:.4f}"
                                 for k, v in rp["vs_protocol_stated_discovery_values"].items()))
            L.append(f"- records-only scoring of the saved rows, max abs difference "
                     f"{rp['vs_saved_rows_records_only_max_abs']:.2e}")
        L.append(f"- **reproduced: {rp['reproduced']}**")
    return L + [""]


def strength_diagram(ss, model):
    L = []
    if ss:
        al = ss["alphas"]
        L += ["## Signal path along the swap strength (traced channel, fixed recipient cell and anchor)", "",
              f"Series `{ss['series']}`, direction `{ss['direction']}`, {ss['units']} units. Each value is an "
              "image-weighted mean change from the baseline at strength α; the last column is the mean "
              "|Y(α) − α·Y(1)| over the intermediate strengths, i.e. how far each stage bends away from a straight "
              "line in α.", "", "```text"]
        width = max(len(r["stage"]) for r in ss["rows"]) + 2
        L.append(f"{'stage':<{width}}" + "".join(f"{'α=' + format(a, 'g'):>10}" for a in al) + f"{'bend':>10}")
        edges = EDGES.get(model, {})
        shown = set()
        for r in ss["rows"]:
            base = r["stage"].split(":")[0].replace("_window_mean", "")
            if base not in shown and base in edges:
                L.append(f"  | {edges[base]}")
                shown.add(base)
            L.append(f"{r['stage']:<{width}}" + "".join(f"{m:>+10.4f}" for m in r["means"])
                     + f"{r['mean_abs_deviation_from_linear']:>10.4f}")
        L += ["```", ""]
    return L


def interp_sections(result, model):
    dec = result["decision"]
    L = strength_diagram(dec.get("strength_summary"), model)
    w = dec.get("worked_unit")
    if w:
        u = w["unit"]
        L += ["## One worked unit (a straddling pair whose predicted crossing is nearest α = 0.5)", "",
              f"Image {u['image_id']}, {u['direction']}, recipient {tuple(u['recipient'])}, donor {tuple(u['donor'])}. "
              f"Endpoint gates g(0) = {w['g0']:+.4f}, g(1) = {w['g1']:+.4f}; predicted crossing "
              f"α* = (0 − g(0)) / (g(1) − g(0)) = {w['alpha_cross_pred']:.4f}.", "", "```text",
              f"{'α':>6}{'g pred':>10}{'g meas':>10}{'error':>10}{'open pred':>11}{'open meas':>11}"
              + (f"{'route rule':>12}{'route lin':>11}{'route meas':>12}" if "route_meas" in w["points"][0] else "")]
        for p in w["points"]:
            L.append(f"{p['alpha']:>6g}{p['g_pred']:>+10.4f}{p['g_meas']:>+10.4f}{p['err']:>+10.4f}"
                     f"{str(p['open_pred']):>11}{str(p['open_meas']):>11}"
                     + (f"{p['route_rule']:>+12.4f}{p['route_linear']:>+11.4f}{p['route_meas']:>+12.4f}"
                        if "route_meas" in p else ""))
        L += ["```", "", "route rule = w·(ReLU6(g pred) − ReLU6(g(0))); route lin = α·route(1).", ""]
    for title, rows in (("Largest gate errors", dec.get("largest_errors", [])),
                        ("Points where the predicted open/closed state is wrong", dec.get("state_changes", []))):
        if not rows and title.startswith("Largest"):
            continue
        L += [f"## {title} (primary condition)", ""]
        if not rows:
            L += ["None.", ""]
            continue
        L += ["| image | recipient | donor | g(0) | g(1) | α | g pred | g meas | error | open pred | open meas |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|"]
        for t in rows:
            u = t["unit"]
            L.append(f"| {u['image_id']} | {tuple(u['recipient'])} | {tuple(u['donor'])} | {t['g0']:+.3f} | "
                     f"{t['g1']:+.3f} | {t['alpha']:g} | {t['g_pred']:+.4f} | {t['g_meas']:+.4f} | {t['err']:+.4f} | "
                     f"{t['open_pred']} | {t['open_meas']} |")
        L.append("")
    L += ["## Protocol decision", "", f"Verdict on the primary condition: **{dec['verdict']}**", "",
          "| series:direction | units / images | straddling units | gate MAE | gate signed error | max |error| "
          "| state changes (all / straddling points) | changed fraction among straddling points | route MAE rule "
          "| route MAE linear |", "|---|---|---:|---|---|---:|---|---|---|---|"]
    for k, c in dec["conditions"].items():
        L.append(f"| {k} | {c['units']} / {c['images']} | {c['straddling_units']} | {f(c['gate_abs_error'])} | "
                 f"{f(c['gate_signed_error'])} | {c['gate_max_abs_error']:.4f} | {c['state_changes_all_points']} / "
                 f"{c['state_changes_straddling_points']} (of {c['intermediate_points']} / {c['straddling_points']}) | "
                 f"{f(c['state_change_fraction_straddling'])} | {f(c.get('route_mae_interpolate_gate_then_relu6'))} | "
                 f"{f(c.get('route_mae_linear_in_strength'))} |")
    L += ["", "Signed gate error by strength and state changes by strength: "
          + "; ".join(f"{k}: {c['signed_error_by_alpha']} / {c['state_changes_by_alpha']}"
                      for k, c in dec["conditions"].items()),
          f"Gate change at strength 0 (must be 0): max {max(c['strength0_max_abs_gate_change'] for c in dec['conditions'].values()):.1e}.", ""]
    return L


def hardswish_sections(result, model):
    import numpy as np
    dec = result["decision"]
    P = dec["primary"]
    pc = dec["conditions"][f"{P['series']}:{P['direction']}"]
    cm = pc["correction_match"]
    ch = dec["checks"]
    lk = dec["leakage_check"]
    miss = dec.get("line_misses_primary") or []
    bp_miss = [t for t in miss if t["breakpoint_segments"]]
    L = ["## Answers (primary condition: " + f"{P['series']}, {P['direction']})", "",
         f"Prediction inputs: the two endpoint projection windows (α = 0, 1), the border mask and the frozen kernel and "
         f"folded BatchNorm only. Leakage check (intermediate replay fields set to NaN): max change "
         f"{lk['max_abs_change']:.1e}, all finite {lk['all_finite']}. Scored against {dec['scored_against']}.", "",
         f"1. **Wrong-state predictions.** The straight line had {pc['state_misses_line']} (the saved crossing run "
         f"reported {pc['reference_line_state_misses']}). The Hardswish rule fixes "
         f"**{pc['line_misses_fixed_by_hardswish']}** of them and introduces **{pc['new_misses_from_hardswish']}** new "
         f"ones ({pc['state_misses_hardswish']} wrong states in total).",
         f"2. **Does the predicted correction match the measured gate error?** Correlation "
         f"{cm['pearson_r'] if cm['pearson_r'] is None else format(cm['pearson_r'], '.6f')}, slope through the origin "
         f"{cm['slope_through_origin'] if cm['slope_through_origin'] is None else format(cm['slope_through_origin'], '.6f')}, "
         f"mean signed residual {cm['mean_signed_residual']:+.1e} (a wrong folded bias would show as a constant "
         f"offset), largest residual {cm['max_abs_residual']:.1e} against a mean measured line error "
         f"{cm['mean_abs_measured_error']:.4f}. On the ten largest line errors the residuals are listed below. "
         f"Padding: {pc['border_points']} points come from border recipients; their largest residual is "
         f"{pc['max_abs_hardswish_border'] if pc['max_abs_hardswish_border'] is None else format(pc['max_abs_hardswish_border'], '.1e')} "
         f"(interior {pc['max_abs_hardswish_interior'] if pc['max_abs_hardswish_interior'] is None else format(pc['max_abs_hardswish_interior'], '.1e')}); "
         f"dropping the mask on border recipients would give an endpoint error of "
         f"{ch['endpoint_composition_unmasked_border_max_abs']:.2e} instead of "
         f"{ch['endpoint_composition_border_max_abs']:.1e}.",
         f"3. **Which misses involved a Hardswish breakpoint (−3 or +3)?** {len(bp_miss)} of {len(miss)} line misses "
         f"had at least one in-image window position whose projection segment crossed a breakpoint; the other "
         f"{len(miss) - len(bp_miss)} missed from curvature inside (−3, 3) alone (Hardswish is x(x+3)/6 there). "
         f"Across all primary points, {pc['points_with_breakpoint_crossing']} of {pc['points']} crossed a breakpoint; "
         f"mean |line error| was {pc['mean_abs_line_error_with_breakpoint'] if pc['mean_abs_line_error_with_breakpoint'] is None else format(pc['mean_abs_line_error_with_breakpoint'], '.4f')} "
         f"with a crossing and {pc['mean_abs_line_error_without_breakpoint'] if pc['mean_abs_line_error_without_breakpoint'] is None else format(pc['mean_abs_line_error_without_breakpoint'], '.4f')} without.", ""]
    L += strength_diagram(dec.get("strength_summary"), model)
    w, tp = dec.get("worked_point"), dec.get("trace_params")
    if w and tp:
        a = w["alpha"]
        K, sc, b = tp["kernel"], tp["scale"], tp["bias"]
        u = w["unit"]
        z0, z1, m = np.array(w["z0"]), np.array(w["z1"]), np.array(w["mask"])
        zp = z0 + a * (z1 - z0)
        hs = lambda x: x * np.clip(x + 3, 0, 6) / 6
        f0, f1, fp = hs(z0) * m, hs(z1) * m, hs(zp) * m
        fl = f0 + a * (f1 - f0)
        L += [f"## One worked point: nine positions at α = {a:g}", "",
              f"Image {u['image_id']}, {u['direction']}, recipient {tuple(u['recipient'])}, donor {tuple(u['donor'])}: "
              "the primary point where the straight line errs most" + (" among its wrong states." if miss else "."),
              f"Gate = {sc:.4f} · Σ w_k f_k + ({b:+.4f}). The chord is the straight line in α through f_k(0) and "
              "f_k(1); the curve is Hardswish of the interpolated projection.", "", "```text",
              f"{'pos':>5}{'mask':>5}{'z(0)':>9}{'z(1)':>9}{'z(α)':>9}{'curve':>9}{'chord':>9}{'w_k':>9}"
              f"{'s·w·(curve−chord)':>19}"]
        for k in range(9):
            L.append(f"{'(' + str(k // 3) + ',' + str(k % 3) + ')':>5}{int(m[k]):>5}{z0[k]:>+9.4f}{z1[k]:>+9.4f}"
                     f"{zp[k]:>+9.4f}{fp[k]:>+9.4f}{fl[k]:>+9.4f}{K[k]:>+9.4f}{sc * K[k] * (fp[k] - fl[k]):>+19.5f}")
        L += [f"  straight line   {w['g_lin']:+.5f}   Hardswish rule {w['g_hs']:+.5f}   saved measured gate {w['g_meas']:+.5f}",
              f"  predicted correction {w['correction_pred']:+.5f}   measured error {w['correction_meas']:+.5f}   "
              f"open: line {w['open_lin']}, rule {w['open_hs']}, measured {w['open_meas']}",
              f"  breakpoint crossings: {[(t['position'], t['breakpoint']) for t in w['breakpoint_segments']] or 'none'}",
              "```", ""]
    rows = dec.get("largest_line_errors_primary") or []
    if rows:
        L += ["## Predicted correction versus measured error on the ten largest line errors", "",
              "| image | recipient | α | border | line error (measured) | predicted correction | residual | breakpoints | open line / rule / measured |",
              "|---:|---|---:|---|---:|---:|---:|---|---|"]
        for t in rows:
            u = t["unit"]
            L.append(f"| {u['image_id']} | {tuple(u['recipient'])} | {t['alpha']:g} | {t['border']} | "
                     f"{t['correction_meas']:+.5f} | {t['correction_pred']:+.5f} | {t['e_hs']:+.1e} | "
                     f"{len(t['breakpoint_segments'])} | {t['open_lin']} / {t['open_hs']} / {t['open_meas']} |")
        L.append("")
    L += ["## Each straight-line miss", ""]
    if miss:
        L += ["| image | recipient | donor | α | g(0) | g(1) | line | rule | measured | rule fixes it | breakpoint crossings (pos, bp) | positions in (−3, 3) at α |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|"]
        for t in miss:
            u = t["unit"]
            L.append(f"| {u['image_id']} | {tuple(u['recipient'])} | {tuple(u['donor'])} | {t['alpha']:g} | "
                     f"{t['g0']:+.3f} | {t['g1']:+.3f} | {t['g_lin']:+.5f} | {t['g_hs']:+.5f} | {t['g_meas']:+.5f} | "
                     f"{t['open_hs'] == t['open_meas']} | "
                     f"{[(tuple(b['position']), b['breakpoint']) for b in t['breakpoint_segments']] or '–'} | "
                     f"{t['positions_in_curved_region_at_alpha']} |")
    else:
        L.append("None.")
    hm = dec.get("hardswish_misses_primary") or []
    if hm:
        L += ["", f"Points where the Hardswish rule's state is wrong: {len(hm)}; largest |residual| "
              f"{max(abs(t['e_hs']) for t in hm):.1e}."]
    L += ["", "## Protocol decision", "", f"Verdict on the primary condition: **{dec['verdict']}**", "",
          "| series:direction | points | gate MAE line | gate MAE Hardswish | Hardswish − line | max |error| line / "
          "Hardswish | wrong states line / Hardswish (fixed, new) | misses with a breakpoint | correction r / slope | "
          "route MAE line / Hardswish |", "|---|---:|---|---|---|---|---|---:|---|---|"]
    for k, c in dec["conditions"].items():
        cc = c["correction_match"]
        L.append(f"| {k} | {c['points']} | {f(c['mae_line'])} | {f(c['mae_hardswish'], 7)} | "
                 f"{f(c['D_hardswish_minus_line'])} | {c['max_abs_line']:.4f} / {c['max_abs_hardswish']:.1e} | "
                 f"{c['state_misses_line']} / {c['state_misses_hardswish']} ({c['line_misses_fixed_by_hardswish']}, "
                 f"{c['new_misses_from_hardswish']}) | {c['line_misses_with_breakpoint_crossing']} | "
                 f"{cc['pearson_r']:.6f} / {cc['slope_through_origin']:.6f} | {f(c.get('route_mae_line'))} / "
                 f"{f(c.get('route_mae_hardswish'), 7)} |")
    L += ["", "## Stage-model and scoring checks", "",
          f"- projection linear in α at every in-image position: max {ch['z_linear_max_abs']:.2e}",
          f"- composition reproduces the saved endpoint gates (tests kernel, scale and folded bias): max "
          f"{ch['endpoint_composition_max_abs']:.2e}; border recipients {ch['endpoint_composition_border_max_abs']:.2e}",
          f"- replay matches the saved crossing gates: endpoints {ch['replay_vs_saved_endpoint_gate_max_abs']:.2e}, "
          f"intermediate {ch['replay_vs_saved_intermediate_gate_max_abs']:.2e} (agreement check only); units missing "
          f"in the saved run {ch['units_missing_in_saved']}", ""]
    return L


def patch_sections(result, protocol):
    dec = result["decision"]
    roles = dec["stage_table"]["roles"]
    sets = dec["stage_table"]["sets"]
    ps = protocol["intervention"]["patch_sets"]
    desc = {k: (v if isinstance(v, str) else str(v)) for k, v in ps.items()}
    L = ["## Answers", "",
         f"Contrast `{dec['contrast']}` = " + " + ".join(f"{c:+g}·{a}" for a, c in dec["contrast_coefficients"].items())
         + f", over {dec['units']} cells in {dec['images']} images. Patch sets copy the edited 3x3 window of the "
         f"listed projection inputs into the unedited image: " + ", ".join(f"`{k}` = {desc[k]}" for k in sets) + ".", ""]
    for ro, r in dec["readouts"].items():
        st = r["sets"]
        L += [f"- **{ro}**: full-edit contrast {f(st[roles['full']]['contrast'])}. Share of it carried by "
              + ", ".join(f"`{k}` {f(st[k]['share_of_full'], 3)}" for k in sets if k != roles["full"])
              + f". Interaction (full − selected − complement) {f(r['interaction_full_minus_selected_minus_complement'])}, "
              f"mean |interaction| / mean |full| = {r['interaction_relative_mean_abs']:.3f}. **{r['verdict']}**."]
    L += ["", "Shares are ratios of image-weighted means with a paired image bootstrap, so they can exceed 1 or be "
          "negative when a patch set pushes the opposite way.", ""]
    T = dec["stage_table"]
    width = max(len(r["stage"]) for r in T["rows"]) + 2
    edges = {"upstream_window": "pixel edit -> backbone -> edited projection inputs; the patch set copies its channels' 3x3 window",
             "projection_pre_hardswish": "1x1 projection + BatchNorm (linear)",
             "hardswish": "Hardswish (verified stage: endpoint composition reproduces the gate to ~1e-7)",
             "gate_pre_relu6": "3x3 depthwise + BatchNorm, regression head channel 229",
             "post_relu6": "ReLU6", "cls_gate_pre_relu6": "same feat0 window -> classification head channel 229",
             "contribution[": "x readout weight of channel 229 (each head's own channel 229)",
             "head_output[": "+ all other channels (exact sum)"}
    L += ["## Signal path under each patch set (contrast values, image-weighted means)", "",
          "The last column is the mean |full − selected − complement|: where the two parts of the window stop adding.",
          "", "```text", f"{'stage':<{width}}" + "".join(f"{k:>12}" for k in sets) + f"{'|interact|':>12}"]
    shown = set()
    for r in T["rows"]:
        base = next((e for e in edges if r["stage"].startswith(e)), None)
        if base and base not in shown:
            L.append(f"  | {edges[base]}")
            shown.add(base)
        L.append(f"{r['stage']:<{width}}" + "".join(f"{r['means'][k]:>+12.4f}" for k in sets)
                 + f"{r['mean_abs_interaction']:>12.4f}")
    L += ["```", ""]
    w = dec.get("worked_unit")
    ros = list(dec["readouts"])
    if w:
        u = w["unit"]
        L += [f"## One worked cell: image {u['image_id']}, cell {tuple(u['recipient'])} (largest |full {ros[0]} contrast|)", "",
              f"Edit RMS {w['rms']:.4f}.", "", "| readout | " + " | ".join(sets) + " | interaction |",
              "|---|" + "---:|" * (len(sets) + 1)]
        for ro in ros:
            L.append(f"| {ro} | " + " | ".join(f"{w[f'{ro}|{k}']:+.4f}" for k in sets) + f" | {w[f'{ro}|interaction']:+.4f} |")
        L += ["", "Full edit by arm (effect relative to the unedited image): "
              + "; ".join(f"{a}: " + ", ".join(f"{ro} {v:+.4f}" for ro, v in vals.items())
                          for a, vals in w["arms_full"].items()), ""]
    rows = dec.get("largest_interactions") or []
    if rows:
        L += [f"## Largest interactions ({ros[0]})", "",
              "| image | cell | " + " | ".join(f"{ro} full / selected / complement / interaction" for ro in ros) + " |",
              "|---:|---|" + "---|" * len(ros)]
        for e in rows:
            L.append(f"| {e['unit']['image_id']} | {tuple(e['unit']['recipient'])} | " + " | ".join(
                f"{e[f'{ro}|' + roles['full']]:+.4f} / {e[f'{ro}|' + roles['selected']]:+.4f} / "
                f"{e[f'{ro}|' + roles['complement']]:+.4f} / {e[f'{ro}|interaction']:+.4f}" for ro in ros) + " |")
        L.append("")
    L += ["## Protocol decision", "", f"**{dec['verdict']}**", "",
          "| readout | set | contrast | share of full | channel-229 contrast |", "|---|---|---|---|---|"]
    for ro, r in dec["readouts"].items():
        for k in sets:
            x = r["sets"][k]
            L.append(f"| {ro} | {k} | {f(x['contrast'])} | {f(x['share_of_full'], 3)} | {f(x['traced_channel_contrast'])} |")
    return L + [""]


def rank_sections(result):
    dec = result["decision"]
    R = dec["ranking"]
    L = ["## Frozen ranking (rank image group; in-sample, not a test)", "",
         f"{dec['units']} cells in {dec['images']} images. Each input's 3x3 window was patched alone from the edited "
         f"image. Score = image-weighted mean |{dec['readout']} contrast| (`{dec['contrast']}`). Full-edit contrast "
         f"{f(dec['full_contrast'])}, mean |full| {f(dec['full_mean_abs'])}. Sum of all 112 single-input contrasts "
         f"misses the full contrast by mean {dec['additivity_mean_abs_full_minus_sum_of_all_singles']:.4f} "
         f"({dec['additivity_relative']:.3f} of mean |full|): how additive the window is.", "",
         "| rank | input | mean abs contrast | signed mean | sign consistency across images |", "|---:|---:|---:|---:|---:|"]
    for n, j in enumerate(R["order"][:16], 1):
        L.append(f"| {n} | {j} | {R['score_mean_abs_contrast'][str(j)]:.5f} | {R['signed_mean_contrast'][str(j)]:+.5f} | "
                 f"{R['sign_consistency_across_images'][str(j)]:.2f} |")
    L += ["", "In-sample sum of the top-k single-input contrasts against the full contrast (rank group; optimistic):", "",
          "| k | MAE | R² |", "|---:|---:|---:|"]
    for c in dec["in_sample_sum_of_singles"]:
        L.append(f"| {c['k']} | {c['sum_of_singles_mae']:.5f} | {c['sum_of_singles_r2']:.3f} |")
    L += ["", f"Full ordering of all inputs: result.json → decision.ranking.order. Ranks 17-32: {R['order'][16:32]}.", ""]
    return L


def nested_sections(result):
    dec = result["decision"]
    L = ["## Answers (test image group)", "",
         f"{dec['units']} cells in {dec['images']} test images; ranking frozen in `{dec['ranking_run']}` on "
         f"{len(dec['ranking_group_images'] or [])} other images (disjoint: {dec['ranking_and_test_images_disjoint']}). "
         f"Target: the per-cell full-edit {dec['readout']} contrast, mean {f(dec['target_full_contrast'])}, mean |target| "
         f"{f(dec['target_mean_abs'])}. Predicting zero gives MAE {f(dec['zero_predictor_mae'])}.", "",
         "R² is pooled over cells (1 − SSE/SST about the pooled mean). Within-image R² first removes each image's mean "
         "from prediction and target, so it scores per-cell variation even when the average direction differs across "
         "images. Controls: same-size random sets drawn from inputs outside the top 16.", "",
         "| k | ranked set | MAE ranked [CI] | R² ranked [CI] | within-image R² [CI] | r | controls: mean MAE / mean R² / max R² | controls with R² ≥ ranked | MAE ranked − controls [CI] |",
         "|---:|---|---|---|---|---:|---|---:|---|"]
    for k, sz in dec["sizes"].items():
        m, c = sz["ranked"], sz["controls"]
        ci = lambda x: "–" if not x else f"[{x[0]:+.3f}, {x[1]:+.3f}]"
        L.append(f"| {k} | {sz['ranked_set']} | {m['mae']:.5f} {ci(m['mae_ci95'])} | "
                 f"{m['r2']:+.3f} {ci(m['r2_ci95'])} | {m['r2_within_image']:+.3f} {ci(m['r2_within_image_ci95'])} | "
                 f"{m['pearson_r']:+.3f} | {c['mae_mean']:.5f} / {c['r2_mean']:+.3f} / {c['r2_max']:+.3f} | "
                 f"{c['fraction_controls_r2_at_least_ranked']:.2f} | {f(sz['mae_ranked_minus_control_mean'], 5)} |")
    L += ["", f"**Verdict: {dec['verdict']}**", "", "## Cells the largest set reproduces worst", "",
          "| image | cell | full | " + " | ".join(f"top{k}" for k in dec["sizes"]) + " |",
          "|---:|---|---:|" + "---:|" * len(dec["sizes"])]
    for e in dec["worst_cells_top_largest"]:
        L.append(f"| {e['unit']['image_id']} | {tuple(e['unit']['recipient'])} | {e['full']:+.4f} | "
                 + " | ".join(f"{e[f'top{k}']:+.4f}" for k in dec["sizes"]) + " |")
    return L + [""]


def curve_sections(result):
    dec = result["decision"]
    S = dec["sizes"]
    g = dec["gain"]
    big = dec["interaction_large_sizes"]
    L = ["## Answers (follow-up on exposed test images)", "",
         f"{dec['units']} cells in {dec['images']} images; frozen ranking `{dec['ranking_run']}` (disjoint image "
         f"group: {dec['ranking_and_test_images_disjoint']}). Full-edit {dec['readout']} contrast "
         f"{f(dec['full_contrast'])}, mean |full| {f(dec['full_mean_abs'])}.", "",
         f"1. **Spread across many inputs?** {'Yes: steady gain with set size' if dec['steady_gain'] else 'Not by the frozen rule'}. "
         f"Pooled R² gain from top{g['from']} to top{g['to']}: {f(g['pooled'], 3)}; within-image {f(g['within'], 3)}; "
         f"monotone from k = 8: {g['monotone_from_8']}. Fraction of same-size random sets at least as good as the "
         f"ranked set, by size: {dec['fraction_controls_at_least_ranked']} (near 0.5 means set size, not the ranking, "
         "does the work).",
         f"2. **Did single-input ranking miss groups that work together?** "
         + (f"Large interaction at k = {big}" if big else
            ("Small interaction at every size" if dec["interaction_small_everywhere"] else
             "The interaction is neither large nor small by the frozen bounds"))
         + ". Interaction relative size (mean |F − S − C| / mean |F|) by k: "
         + ", ".join(f"{k}: {v['interaction_relative']['mean']:.3f} [{v['interaction_relative']['ci95'][0]:.3f}, "
                     f"{v['interaction_relative']['ci95'][1]:.3f}]" for k, v in S.items()) + ".", "",
         "## R² of the ranked set against the full edit, by set size", "",
         "Bars: pooled R² of the ranked set (#) and the mean of same-size random sets (.), from 0 to 1.", "", "```text",
         f"{'k':>4}  {'ranked':>7} {'within':>7} {'random':>7}  0" + " " * 39 + "1"]
    for k, v in S.items():
        r, rw, c = v["ranked_r2"] or 0.0, v["ranked_r2_within"] or 0.0, v["controls"]["r2_mean"] or 0.0
        bar = ["·"] * 41
        for x in range(41):
            if x <= max(c, 0) * 40:
                bar[x] = "."
        for x in range(41):
            if x <= max(r, 0) * 40:
                bar[x] = "#"
        L.append(f"{k:>4}  {r:>+7.3f} {rw:>+7.3f} {c:>+7.3f}  " + "".join(bar))
    L += ["```", "", "## Set, complement and interaction", "",
          "| k | ranked R² [CI] | within [CI] | complement R² | S + C R² | interaction mean [CI] | mean abs interaction / mean abs F [CI] | interaction variance share | random sets: mean / max R² |",
          "|---:|---|---|---:|---:|---|---|---:|---|"]
    for k, v in S.items():
        c = v["controls"]
        L.append(f"| {k} | {v['ranked_r2']:+.3f} [{v['ranked_r2_ci95'][0]:+.3f}, {v['ranked_r2_ci95'][1]:+.3f}] | "
                 f"{v['ranked_r2_within']:+.3f} [{v['ranked_r2_within_ci95'][0]:+.3f}, {v['ranked_r2_within_ci95'][1]:+.3f}] | "
                 f"{v['complement_r2']:+.3f} | {v['additive_S_plus_C_r2']:+.3f} | {f(v['interaction_signed'])} | "
                 f"{v['interaction_relative']['mean']:.3f} [{v['interaction_relative']['ci95'][0]:.3f}, "
                 f"{v['interaction_relative']['ci95'][1]:.3f}] | {v['interaction_variance_share']:.3f} | "
                 f"{c['r2_mean']:+.3f} / {c['r2_max']:+.3f} |")
    L += ["", f"**Reading:** {dec['verdict']}.", ""]
    return L


def write_report(path, result, protocol):
    P = protocol["protocol"]
    prov = result["provenance"]
    L = [f"# {P['id']} v{P['version']}: {result['step']} on `{result['split']}` ({result['tag']})", "",
         f"**Question.** {P['question']}", ""]
    if P.get("status"):
        L += [f"Status: {P['status']}", ""]
    L += claims(result) + [""]
    L += ["## Split and provenance", "",
          f"- {prov['description']} (reserved: {prov['reserved']})",
          f"- units {result['units']}, images {result['images']}" + (f", limited to {result['limit']} images"
                                                                     if result.get("limit") else ""),
          f"- artifacts: " + ", ".join(f"`{k}` {v[:12]}" for k, v in prov["artifacts"].items()),
          f"- protocol `{result['protocol_path']}` sha256 {result['protocol_sha256'][:12]}; code "
          f"{len(result['code_sha256'])} files hashed in result.json",
          f"- seeds: {result['seeds']}", f"- {result['sealed']}", ""]
    if result["decision"]["kind"] == "set_size_curve":
        L += curve_sections(result) + checks_block(result)
    elif result["decision"]["kind"] == "rank_inputs":
        L += rank_sections(result) + checks_block(result)
    elif result["decision"]["kind"] == "nested_set_reproduction":
        L += nested_sections(result) + checks_block(result)
    elif result["decision"]["kind"] == "patch_decomposition":
        L += patch_sections(result, protocol) + readouts_block(result) + checks_block(result)
    elif result["decision"]["kind"] == "hardswish_interpolation":
        L += hardswish_sections(result, P["model"]) + readouts_block(result) + checks_block(result)
    elif result["decision"]["kind"] == "gate_interpolation":
        L += interp_sections(result, P["model"]) + readouts_block(result) + checks_block(result)
    else:
        L += path_diagram(result, P["model"])
        L += worked(result) + counter(result) + decision_block(result) + readouts_block(result) + checks_block(result)
    path.write_text("\n".join(L) + "\n")
