"""Protocol files (TOML) and their validation. Field reference: research/circuit_runner/PROTOCOL_FORMAT.md."""
import tomllib
from pathlib import Path

MODELS = {"ssdlite_first_level_heads", "toy_two_channel_head"}
SOURCES = {"toy_cases", "upstream_swap_pilot", "shortlist_fresh_v1_pairs", "natural_phase_control_v1"}
EDIT_FAMILIES = {"matched_phase_edit": ("aligned_horizontal", "shuffled_horizontal", "aligned_vertical",
                                        "shuffled_vertical")}
N_INPUTS = 112
READOUT_KINDS = {"regression_offset", "regression_offsets_all", "classification_margin", "classification_logit",
                 "toy_output"}
RULES = {"gate_sum_then_relu6", "sum_of_single_contributions", "channel_set_sum", "zero",
         "linear_gate_interpolation", "hardswish_composition", "patch_set_effect"}
DECISIONS = {"channel229_hinge_v1", "paired_image_mae", "expectations", "gate_interpolation",
             "hardswish_interpolation", "patch_decomposition", "rank_inputs", "nested_set_reproduction",
             "set_size_curve"}
STAGES = {"ssdlite_first_level_heads": ["upstream_window", "projection_pre_hardswish", "hardswish", "gate_pre_relu6",
                                        "post_relu6", "contribution", "head_output"],
          "toy_two_channel_head": ["upstream_window", "gate_pre_relu6", "post_relu6", "contribution", "head_output"]}
HINGE_CONFIGS = {"53": [53], "72": [72], "53+72": [53, 72], "ctrl_40": [40], "ctrl_74": [74], "ctrl_40+74": [40, 74]}


def load(path):
    p = Path(path)
    with p.open("rb") as f:
        proto = tomllib.load(f)
    proto["_path"] = str(p.resolve())
    expand_image_edits(proto)
    return proto


def patch_channels(sets, name, seen=()):
    v = sets[name]
    if v == "all":
        return list(range(N_INPUTS))
    if isinstance(v, str) and v.startswith("complement:"):
        other = v.split(":", 1)[1]
        if other in seen or other not in sets:
            raise ValueError(f"patch set {name!r}: bad complement reference {other!r}")
        excl = set(patch_channels(sets, other, seen + (name,)))
        return [c for c in range(N_INPUTS) if c not in excl]
    return [int(c) for c in v]


def generate_patch_sets(proto):
    """[intervention.generate]: each_input = true -> in<j> = [j] for all 112 inputs;
    nested_from_ranking = {run, sizes, controls, control_seed} -> top<k> from the frozen ranking in <run>/result.json
    and ctrl<k>_<dd>: same-size random sets drawn (numpy default_rng(control_seed)) from inputs outside the largest
    ranked set. The ranking file becomes a hashed dependency."""
    iv = proto["intervention"]
    gen = iv.get("generate", {})
    sets = iv.setdefault("patch_sets", {})
    if gen.get("each_input"):
        for j in range(N_INPUTS):
            sets[f"in{j}"] = [j]
    nr = gen.get("nested_from_ranking")
    if nr:
        import json
        import numpy as np
        res = Path(__file__).resolve().parents[2] / nr["run"] / "result.json"
        if not res.exists():
            proto.setdefault("_expand_errors", []).append(
                f"ranking run {nr['run']} has no result.json: run the ranking protocol first")
            return
        r = json.loads(res.read_text())
        order = r["decision"]["ranking"]["order"]
        sizes = nr["sizes"]
        top = order[:max(sizes)]
        # control_pool: "outside_top" (default; inputs outside the largest ranked set) or "all" (all 112 inputs,
        # needed when the largest set leaves fewer inputs than a control needs)
        pool = (list(range(N_INPUTS)) if nr.get("control_pool", "outside_top") == "all"
                else [j for j in range(N_INPUTS) if j not in set(top)])
        rng = np.random.default_rng(nr["control_seed"])
        for k in sizes:
            sets[f"top{k}"] = order[:k]
            if nr.get("complements"):
                sets[f"comp{k}"] = [j for j in range(N_INPUTS) if j not in set(order[:k])]
            for d in range(nr["controls"]):
                if k > len(pool):
                    proto.setdefault("_expand_errors", []).append(
                        f"control size {k} exceeds the control pool ({len(pool)} inputs); use control_pool = \"all\"")
                    break
                sets[f"ctrl{k}_{d:02d}"] = sorted(int(c) for c in rng.choice(pool, size=k, replace=False))
        proto.setdefault("depends_on", []).append(f"{nr['run']}/result.json")
        proto["_ranking"] = {"run": nr["run"], "order": order, "group_images": r["provenance"].get("group_images"),
                             "decision": {k: r["decision"].get(k) for k in ("readout", "contrast")}}


def expand_image_edits(proto):
    """image_edit_patch: arms x patch sets -> intervention.configs named '<arm>|<set>' (+ identity)."""
    iv = proto.get("intervention", {})
    if iv.get("kind") != "image_edit_patch":
        return
    generate_patch_sets(proto)
    sets = iv.get("patch_sets", {})
    cfg = {"identity": "identity"}
    for arm in iv.get("arms", {}):
        for name in sets:
            cfg[f"{arm}|{name}"] = {"arm": arm, "set": name, "channels": patch_channels(sets, name)}
    iv["configs"] = cfg


def validate(proto):
    """Return a list of human-readable problems (empty = valid)."""
    errs = list(proto.get("_expand_errors", []))

    def need(d, key, where):
        if key not in d:
            errs.append(f"missing {where}.{key}")
            return False
        return True

    for sec in ("protocol", "split", "intervention", "trace", "readout", "prediction", "decision"):
        need(proto, sec, "<root>")
    if errs:
        return errs
    P = proto["protocol"]
    for k in ("id", "version", "question", "model"):
        need(P, k, "protocol")
    model = P.get("model")
    if model not in MODELS:
        errs.append(f"protocol.model {model!r} not in {sorted(MODELS)}")
    for name, sp in proto["split"].items():
        if sp.get("source") not in SOURCES:
            errs.append(f"split.{name}.source {sp.get('source')!r} not in {sorted(SOURCES)}")
        if sp.get("source") == "shortlist_fresh_v1_pairs" and not sp.get("reserved"):
            errs.append(f"split.{name}: the [3000:3200] source must be marked reserved = true")
    configs = proto["intervention"].get("configs", {})
    if not configs:
        errs.append("intervention.configs is empty")
    ikind = proto["intervention"].get("kind")
    if ikind not in ("window_swap", "window_add", "image_edit_patch"):
        errs.append("intervention.kind must be window_swap or image_edit_patch (SSDLite) or window_add (toy)")
    if ikind == "image_edit_patch":
        iv = proto["intervention"]
        fam = iv.get("edit")
        if fam not in EDIT_FAMILIES:
            errs.append(f"intervention.edit {fam!r} not in {sorted(EDIT_FAMILIES)}")
        for a, spec in iv.get("arms", {}).items():
            if spec.get("edit_arm") not in EDIT_FAMILIES.get(fam, ()) or spec.get("sign") not in (1, -1):
                errs.append(f"intervention.arms.{a}: needs edit_arm in {EDIT_FAMILIES.get(fam)} and sign = 1 or -1")
        if not iv.get("arms") or not iv.get("patch_sets"):
            errs.append("image_edit_patch needs [intervention.arms] and [intervention.patch_sets]")
        if any(sp.get("source") != "natural_phase_control_v1" for sp in proto["split"].values()):
            errs.append("matched_phase_edit regenerates saved edits in saved order: split source must be "
                        "natural_phase_control_v1")
        for name, cr in proto.get("contrast", {}).items():
            bad = [a for a in cr if a not in iv.get("arms", {})]
            if bad:
                errs.append(f"contrast {name!r} names unknown arms {bad}")
    for name, v in configs.items():
        if isinstance(v, dict) and ikind == "window_swap":
            if not isinstance(v.get("channels"), list) or not 0.0 <= float(v.get("strength", -1)) <= 1.0:
                errs.append(f"intervention.configs.{name}: a fractional swap needs channels = [...] and "
                            "0 <= strength <= 1")
    if "identity" not in configs.values() and "identity" not in configs:
        errs.append("intervention.configs needs an identity control (value \"identity\")")
    tr = proto["trace"]
    need(tr, "channel", "trace")
    if tr.get("head", "reg") not in ("reg", "cls"):
        errs.append("trace.head must be reg or cls")
    if tr.get("head", "reg") == "cls" and model != "ssdlite_first_level_heads":
        errs.append("trace.head = cls needs the SSDLite model")
    for r in proto["readout"]:
        rh = "cls" if r.get("kind", "").startswith("classification") else "reg"
        if r.get("role") == "primary" and model == "ssdlite_first_level_heads" and rh != tr.get("head", "reg"):
            errs.append(f"primary readout {r.get('name')!r} is on the {rh} head but trace.head is {tr.get('head', 'reg')}: "
                        "the traced channel's contribution would come from the other head")
    if model in STAGES:
        bad = [s for s in tr.get("stages", []) if s not in STAGES[model]]
        if bad:
            errs.append(f"trace.stages {bad} unknown for {model}; allowed {STAGES[model]}")
    names = set()
    for r in proto["readout"]:
        if r.get("kind") not in READOUT_KINDS:
            errs.append(f"readout {r.get('name')!r}: kind {r.get('kind')!r} not in {sorted(READOUT_KINDS)}")
        if r.get("name") in names:
            errs.append(f"duplicate readout name {r.get('name')!r}")
        names.add(r.get("name"))
        if r.get("kind", "").startswith("classification") and model != "ssdlite_first_level_heads":
            errs.append(f"readout {r.get('name')!r}: classification readouts need the SSDLite model")
    if not any(r.get("role") == "primary" for r in proto["readout"]):
        errs.append("exactly one readout needs role = \"primary\"")
    sets = proto.get("channel_sets", {})
    for p in proto["prediction"]:
        if p.get("rule") not in RULES:
            errs.append(f"prediction {p.get('name')!r}: rule {p.get('rule')!r} not in {sorted(RULES)}")
        for s in p.get("singles", []):
            if s not in configs:
                errs.append(f"prediction {p.get('name')!r}: single {s!r} is not an intervention config")
        if p.get("rule") == "channel_set_sum" and p.get("channel_set") not in sets:
            errs.append(f"prediction {p.get('name')!r}: channel_set {p.get('channel_set')!r} not in [channel_sets]")
    sel = proto.get("selection", {})
    interp = proto["decision"].get("kind") in ("gate_interpolation", "hardswish_interpolation")
    allowed = {"baseline", "singles"} | ({"endpoints"} if interp else set())
    if sel and set(sel.get("uses", [])) - allowed:
        errs.append(f"selection.uses may only list {sorted(allowed)} (never the outcome being scored)")
    D = proto["decision"]
    if D.get("kind") not in DECISIONS:
        errs.append(f"decision.kind {D.get('kind')!r} not in {sorted(DECISIONS)}")
    if D.get("kind") == "channel229_hinge_v1":
        import channel229_hinge_fresh as hinge
        if model != "ssdlite_first_level_heads":
            errs.append("decision channel229_hinge_v1 needs the SSDLite model")
        cfg = {k: v for k, v in configs.items() if v != "identity"}
        if cfg != HINGE_CONFIGS:
            errs.append(f"decision channel229_hinge_v1 needs exactly the frozen configs {HINGE_CONFIGS}")
        frozen = {"q_bar": hinge.Q_BAR, "informative_threshold": hinge.INFORMATIVE_EPS,
                  "gate_tolerance_abs": hinge.EPS_ABS_TOL, "gate_tolerance_rel": hinge.EPS_REL_TOL,
                  "bootstrap_reps": hinge.BOOT_REPS, "bootstrap_seed": hinge.BOOT_SEED, "zero_rule": hinge.SIGN_ZERO}
        for k, v in frozen.items():
            if D.get(k) != v:
                errs.append(f"decision.{k} = {D.get(k)!r} differs from the frozen hinge value {v!r}")
        if tr.get("channel") != hinge.CHANNEL:
            errs.append("decision channel229_hinge_v1 needs trace.channel = 229")
        keys = D.get("readout_keys", {})
        if set(keys) != {"dw", "dh"} or not set(keys.values()) <= names:
            errs.append("decision.readout_keys must map dw and dh to declared readouts")
    if D.get("kind") == "paired_image_mae":
        for k in ("target", "prediction", "baseline", "conditions"):
            need(D, k, "decision")
        pn = {p.get("name") for p in proto["prediction"]}
        for k in ("prediction", "baseline"):
            if D.get(k) not in pn:
                errs.append(f"decision.{k} {D.get(k)!r} is not a declared prediction")
    if D.get("kind") == "hardswish_interpolation":
        if model != "ssdlite_first_level_heads":
            errs.append("decision hardswish_interpolation needs the SSDLite model (projection windows)")
        need(D, "mae_bar", "decision")
        need(D, "reference_run", "decision")        # scoring uses the saved intermediate gates of this run
        ref = D.get("reference_run")
        if ref and not (Path(__file__).resolve().parents[2] / ref / "records.jsonl.gz").exists():
            errs.append(f"decision.reference_run {ref!r} has no records.jsonl.gz")
    if D.get("kind") in ("gate_interpolation", "hardswish_interpolation"):
        series = D.get("series", [])
        if not series:
            errs.append("decision gate_interpolation needs [[decision.series]]")
        for sr in series:
            cs = sr.get("configs", [])
            specs = [configs.get(c) for c in cs]
            if any(not isinstance(v, dict) for v in specs):
                errs.append(f"series {sr.get('name')!r}: every config must be a fractional swap table")
                continue
            st = [float(v["strength"]) for v in specs]
            if st != sorted(st) or st[0] != 0.0 or st[-1] != 1.0 or len(st) < 3:
                errs.append(f"series {sr.get('name')!r}: strengths must rise from 0 to 1 with intermediate points")
            if len({tuple(v["channels"]) for v in specs}) != 1:
                errs.append(f"series {sr.get('name')!r}: all configs must swap the same channels")
        names_s = {sr.get("name") for sr in series}
        if D.get("primary", {}).get("series") not in names_s:
            errs.append("decision.primary.series must name a series")
        if D.get("route_readout") and D["route_readout"] not in names:
            errs.append("decision.route_readout must be a declared readout")
        for k in (("state_bar",) if D.get("kind") == "gate_interpolation" else ()) + ("bootstrap_reps",
                                                                                      "bootstrap_seed"):
            need(D, k, "decision")
    if D.get("kind") == "patch_decomposition":
        if ikind != "image_edit_patch":
            errs.append("decision patch_decomposition needs intervention.kind = image_edit_patch")
        if D.get("contrast") not in proto.get("contrast", {}):
            errs.append("decision.contrast must name a [contrast] entry")
        for k in ("full", "selected", "complement"):
            if D.get("sets", {}).get(k) not in proto["intervention"].get("patch_sets", {}):
                errs.append(f"decision.sets.{k} must name a patch set")
        sets = proto["intervention"].get("patch_sets", {})
        try:
            ds = D.get("sets", {})
            full = set(patch_channels(sets, ds["full"]))
            sel, comp = set(patch_channels(sets, ds["selected"])), set(patch_channels(sets, ds["complement"]))
            if sel & comp or sel | comp != full:
                errs.append("selected and complement must partition the full patch set")
        except (KeyError, ValueError) as e:
            errs.append(f"patch sets: {e}")
        for r in D.get("readouts", []):
            if r not in names:
                errs.append(f"decision.readouts {r!r} is not a declared readout")
        for k in ("majority_share", "bootstrap_reps", "bootstrap_seed"):
            need(D, k, "decision")
    if D.get("kind") in ("rank_inputs", "nested_set_reproduction", "set_size_curve"):
        if ikind != "image_edit_patch":
            errs.append(f"decision {D.get('kind')} needs intervention.kind = image_edit_patch")
        if D.get("contrast") not in proto.get("contrast", {}):
            errs.append("decision.contrast must name a [contrast] entry")
        if D.get("readout") not in names:
            errs.append("decision.readout must be a declared readout")
        if D.get("target_set") not in proto["intervention"].get("patch_sets", {}):
            errs.append("decision.target_set must name a patch set (the full edit)")
        for sp in proto["split"].values():
            if sp.get("image_group") not in ("rank", "test"):
                errs.append("ranking and nested-set protocols need split.<name>.image_group = rank or test")
        for k in ("bootstrap_reps", "bootstrap_seed"):
            need(D, k, "decision")
    if D.get("kind") == "rank_inputs" and not proto["intervention"].get("generate", {}).get("each_input"):
        errs.append("rank_inputs needs [intervention.generate] each_input = true")
    if D.get("kind") == "set_size_curve":
        nr = proto["intervention"].get("generate", {}).get("nested_from_ranking", {})
        if not nr.get("complements"):
            errs.append("set_size_curve needs nested_from_ranking.complements = true")
        for k in ("interaction_large", "interaction_small", "gain_from", "gain_to"):
            need(D, k, "decision")
        if D.get("gain_from") not in nr.get("sizes", []) or D.get("gain_to") not in nr.get("sizes", []):
            errs.append("decision.gain_from and gain_to must be listed sizes")
        R = proto.get("_ranking")
        if R and (R["decision"].get("readout") != D.get("readout") or R["decision"].get("contrast") != D.get("contrast")):
            errs.append("the frozen ranking used a different readout or contrast")
    if D.get("kind") == "nested_set_reproduction":
        R = proto.get("_ranking")
        if R:
            if R["decision"].get("readout") != D.get("readout") or R["decision"].get("contrast") != D.get("contrast"):
                errs.append("the frozen ranking used a different readout or contrast")
            test_group = proto["split"][next(iter(proto["split"]))]
            if test_group.get("image_group") != "test":
                errs.append("the nested-set test must run on the test image group")
        need(D, "r2_bar", "decision")
    if D.get("kind") == "expectations" and not proto.get("expect"):
        errs.append("decision expectations needs [[expect]] entries")
    return errs
