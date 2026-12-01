"""Markdown for the toy/support report, the stimulus report and the run analysis."""


def _f(x, d=4):
    if x is None:
        return "–"
    return f"{x:.{d}e}" if x != 0 and (abs(x) < 10 ** -d or abs(x) >= 1e4) else f"{x:.{d}f}"


def _ci(v, key):
    ci = v.get(f"{key}_ci95")
    s = _f(v.get(key), 3)
    return s + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")


def toys_md(res):
    nc = res["note_checks"]
    L = ["# Frequency-tagging analyzer: toy verification and grid support", "",
         f"**Overall:** {'pass' if res['pass'] else 'FAIL'}.", "",
         "## Scalar toys from the reading note (32 × 32 phase sweep)", "",
         "a = 0.6 cos φ_A, b = 0.5 cos φ_B, baseline z = −0.15, I = f(z+a+b) − f(z+a) − f(z+b) + f(z).", "",
         "| activation | max abs I | mixed (±1, ±1) magnitudes | RMS outside those four |", "|---|---:|---|---:|"]
    for name in ("affine", "hardswish", "relu"):
        r = nc[name]
        L.append(f"| {name} | {_f(r['max_abs_interaction'], 3)} | "
                 f"{', '.join(_f(v, 4) for v in r['mixed_pm1_abs'])} | {_f(r['rms_outside_mixed_pm1'], 4)} |")
    L += ["", f"Hardswish minus ab/3: {_f(nc['hardswish']['max_abs_minus_ab_over_3'], 2)}; inputs inside the quadratic "
          f"region: {nc['hardswish']['inputs_in_quadratic_region']}.", "",
          "| check | result |", "|---|---|"] + [f"| {k} | {'pass' if v else 'FAIL'} |" for k, v in nc["pass"].items()]
    for gname, g in res["grids"].items():
        t = g["toys"]
        L += ["", f"## {gname}", "", f"{t.get('grid', 'not a uniform Cartesian grid')}. Alias formula versus the "
              f"grid DFT on a band-limited polynomial: {_f(t.get('alias_formula_max_abs'), 2)}.", "",
              "| component family | what this grid supports |", "|---|---|"]
        for fam, v in g["support"].get("families", {}).items():
            L.append(f"| {fam} | {v['status']} |")
        if "relu" in t:
            L += ["", "| toy | total I energy | mixed (±1, ±1) energy | other mixed energy |", "|---|---:|---:|---:|"]
            for name in ("affine", "hardswish", "relu"):
                e = t[name]["energy"]
                L.append(f"| {name} | {_f(e['total'], 3)} | {_f(e['mixed_pm1'], 3)} | {_f(e['mixed_other'], 3)} |")
            L += ["", "Leakage into a family's bins from harmonics the grid cannot separate (ReLU toy):", "",
                  "| family | status | leakage (abs) | relative |", "|---|---|---:|---:|"]
            for fam, v in t["relu"]["families"].items():
                L.append(f"| {fam} | {v['status']} | {_f(v.get('leakage_max_abs'), 4)} | {_f(v.get('leakage_relative'), 3)} |")
    return "\n".join(L) + "\n"


def stimulus_md(res):
    L = [f"# Stimulus checks: `{res['protocol_id']}`, {res['phase_set']} phases", "",
         f"**Overall:** {'pass' if res['pass'] else 'FAIL'}. Spatial FFT = over pixels of one rendered image (checks "
         "the stimulus). The detector's phase response is analysed separately, by a DFT over the phase settings.", "",
         "## Rendered fields (no photo)", "",
         "| pair, contrast | points | phase error A / B alone (rad) | in the joint image | carrier |F| range A / B | "
         "joint power range | taper cross term | pixel four-arm |", "|---|---:|---|---|---|---:|---:|---:|"]
    for k, v in res["fields"].items():
        L.append(f"| {k} | {v['points']} | {_f(v['phase_err_A_alone'], 1)} / {_f(v['phase_err_B_alone'], 1)} | "
                 f"{_f(v['phase_err_A_in_joint'], 1)} / {_f(v['phase_err_B_in_joint'], 1)} | "
                 f"{_f(v['carrier_A_joint_abs_relative_range'], 4)} / {_f(v['carrier_B_joint_abs_relative_range'], 4)} | "
                 f"{_f(v['joint_power_relative_range'], 4)} | {_f(v['taper_cross_fraction_max_abs'], 4)} | "
                 f"{_f(v['pixel_four_arm_max'], 1)} |")
    p = res.get("photos")
    if p:
        L += ["", f"## On photos ({p['images']} images, {p['cells']} cells, {p['arms']} conditions)", "",
              "| quantity | unclipped conditions | clipped conditions |", "|---|---:|---:|",
              f"| count | {p['unclipped']} | {p['clipped']} |",
              f"| max clipped fraction | – | {_f(p['max_clipped_fraction'], 4)} |",
              f"| pixel four-arm max abs | {_f(p['pixel_unclipped'], 1)} | {_f(p['pixel_clipped'], 1)} |",
              f"| after model.transform | {_f(p['pre_unclipped'], 1)} | {_f(p['pre_clipped'], 1)} |",
              f"| four-arm residual at f_A ± f_B (/ carrier A) | {_f(p['intermod_unclipped'], 1)} | {_f(p['intermod_clipped'], 1)} |",
              "", f"model.transform versus (x − 0.5) / 0.5: {_f(p['transform_affine_max'], 1)} (no resampling shift)."]
    s = res["stride"]
    L += ["", "## Stride lattice", "", s["note"], "",
          "| tap | stride (px) | aperture-centre offset (px) | same for all cells |", "|---|---:|---|---|"]
    for t, v in s["taps"].items():
        L.append(f"| {t} | {v['stride_px']:g} | {v['aperture_centre_offset_px']} | {v['offset_same_for_all_cells']} |")
    for pair, v in s["pairs"].items():
        L += ["", f"**{pair}**: frequencies (cycles/px, (fy, fx)) "
              + "; ".join(f"{k} {tuple(round(x, 5) for x in f)}" for k, f in v["frequencies"].items()), "",
              "| tap | A | B | A + B | A − B |", "|---|---|---|---|---|"]
        seen = set()
        for t, row in v["by_tap"].items():
            key = tuple(row[k]["state"] for k in ("A", "B", "A+B", "A-B"))
            stride = s["taps"][t]["stride_px"]
            if (stride, key) in seen:
                continue
            seen.add((stride, key))
            L.append(f"| {t} (stride {stride:g}) | " + " | ".join(row[k]["state"] for k in ("A", "B", "A+B", "A-B")) + " |")
        tr = v["phase_step_translation"]
        L.append("")
        for lbl in ("A", "B"):
            x = tr[lbl]
            if x["carrier_shift_px_per_step"]:
                L.append(f"- {lbl}: {x['settings']} settings; each step shifts the carrier {x['carrier_shift_px_per_step']:.2f} px "
                         f"= {x['shift_in_strides']['b12']:.2f} of the stride-16 lattice.")
            else:
                L.append(f"- {lbl}: one setting.")
    return "\n".join(L) + "\n"


def analysis_md(res, man, verdict=None):
    L = [f"# Frequency-tagging analysis: `{res['run']}`", "",
         f"Phase set `{man['phase_set']}`; execution {man.get('execution', {'device': 'cpu'}).get('device')}. "
         f"Units excluded: {res['excluded_units']}. Shard checks: {'pass' if res['checks']['pass'] else 'FAIL'} "
         f"(affine additivity input {_f(res['checks'].get('affine_additivity_input'), 1)}, stem_bn "
         f"{_f(res['checks'].get('affine_additivity_stem_bn'), 1)}; hooks left {res['checks']['hooks_left']}). "
         "Prediction files re-hashed: " + ("all match." if not res["hash_problems"] else f"{len(res['hash_problems'])} differ."),
         "", "I = R(A+B) − R(A) − R(B) + R(0). The engine prediction is the sealed `tap:b12` joint prediction, "
         "turned into an interaction with the measured isolated arms. Transmission = the measured interaction just "
         "before the activation times the activation's slope at the control.", ""]
    if verdict:
        L += ["## Frozen predictions", "", "| id | prediction | observed | prediction held |", "|---|---|---|---|"]
        for k, v in verdict.items():
            L.append(f"| {k} | {v['prediction']} | {v['observed']} | {'yes' if v['held'] else 'no'} |")
        L.append("")
    for gname, g in res["groups"].items():
        L += [f"## {gname}: {g['grid']}", "", f"{g['units']} units in {g['images']} images.", "",
              "| family | support |", "|---|---|"] + [f"| {k} | {v} |" for k, v in g["support"].items()]
        L.append("")
    L += ["## Pooled over pairs and contrasts", "",
          "| readout :: family | images | RMS measured | RMS engine | explained: engine | power-only | transmission |",
          "|---|---:|---:|---:|---|---|---|"]
    for k, v in res["pooled"].items():
        L.append(f"| {k} | {v['images']} | {_f(v['rms_measured'], 4)} | {_f(v['rms_engine'], 4)} | "
                 f"{_ci(v, 'explained_engine')} | {_ci(v, 'explained_power')} | "
                 f"{_ci(v, 'explained_transmission') if 'explained_transmission' in v else '–'} |")
    if any(res["activation_taps"].values()):
        L += ["", "## Mixed (±1, ±1) RMS before and after each activation", "",
              "| group | activation | measured pre → post | engine pre → post |", "|---|---|---|---|"]
        for gname, rows in res["activation_taps"].items():
            for lab, r in rows.items():
                L.append(f"| {gname} | {lab} | {_f(r['measured_rms_pre'], 4)} → {_f(r['measured_rms_post'], 4)} | "
                         f"{_f(r['engine_rms_pre'], 4)} → {_f(r['engine_rms_post'], 4)} |")
    if res["amplitude_scaling"]:
        L += ["", "## Amplitude scaling of mixed families (lower contrast / higher)", "",
              "| pair | readout | family | measured [95%] | engine | 2nd-order | 3rd-order |", "|---|---|---|---|---:|---:|---:|"]
        for pair, v in res["amplitude_scaling"].items():
            for ro, fams in v["readouts"].items():
                for fam, r in fams.items():
                    ci = r["measured_ratio_ci95"]
                    L.append(f"| {pair} | {ro} | {fam} | {_f(r['measured_ratio'], 3)}"
                             + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "") + f" | {_f(r['engine_ratio'], 3)} | "
                             f"{r['second_order_expectation']:.3f} | {r['third_order_expectation']:.3f} |")
    return "\n".join(L) + "\n"
