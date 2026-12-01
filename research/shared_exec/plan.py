"""Experiment specs -> per-image forward requests -> deduplicated plan.

Each experiment turns (image, cell, surround setting) into named arms. An arm is a forward (stimulus + ops) plus
the readouts and taps it wants. Arms with the same forward id are executed once; their readouts and taps are
unioned. Ops reference donors by forward id, so:
  intact               ops = []
  gain identity        gain_replace at every SE site, donor = the same stimulus' intact forward (a check arm)
  clamp / transplant   gain_replace at the listed SE sites, donor = another stimulus' intact forward
  activation patch     x_patch of listed projection inputs in the cell's 3x3 window, donor = an edit's intact forward,
                       applied to the recipient stimulus' intact projection inputs (a partial forward)
A clamp and a transplant with the same image, sites and donor are the same computation and share one forward
(for example the SE design's S <- ctrl arm is both). Anything differing in pixels, sites, channels or donor is a
different forward.
"""
from collections import Counter, defaultdict

from shared_exec import ids
from shared_exec.readouts import check as check_readout, needs_full_forward, tap_config

CONTROL = "gray_surround_aperture"


def expand_readouts(exp):
    names = list(exp.get("readouts", []))
    for a in exp.get("anchors", []):
        for level in a["levels"]:
            for t in a["types"]:
                names += [f"L{level}t{t}:{o}" for o in ("dx", "dy", "dw", "dh", "person_margin")]
    out = sorted(set(names))
    for n in out:
        check_readout(n)
    return out


class Planner:
    def __init__(self, spec, checkpoint, preprocess, surround_cfg, surround_seed, renderer_sha):
        self.spec, self.ckpt, self.pre = spec, checkpoint, preprocess
        self.cfg, self.seed, self.renderer_sha = surround_cfg, surround_seed, renderer_sha
        self.cfg_hash = ids.digest(surround_cfg, 64)
        self.taps = {t["name"]: tap_config(t) for t in spec.get("tap", [])}
        self.se_paths = spec["se"]["paths"]
        self.se_sets = [(k, list(v)) for k, v in spec["se"]["sets"].items()]
        self.experiments = list(spec["experiment"])

    # ---------------------------------------------------------------- identities
    def stimulus(self, iid, cell, cond):
        return {"renderer": "visual_runner.families.Surround", "renderer_sha256": self.renderer_sha,
                "cfg_sha256": self.cfg_hash, "seed": self.seed, "image_id": int(iid), "cell": list(cell), "condition": cond}

    def fid(self, stim, ops):
        return ids.forward_id(self.ckpt, self.pre, stim, ops)

    def gain_ops(self, blocks, donor):
        return [{"op": "gain_replace", "site": f"backbone.features[0].{p}.scale_activation", "donor": donor}
                for p in self.se_paths if p in blocks]

    @staticmethod
    def patch_op(channels, cell, donor):
        return [{"op": "x_patch", "site": "backbone.features[0][:-1] output (112 projection inputs)",
                 "channels": sorted(int(c) for c in channels), "window": {"cell": list(cell), "size": 3},
                 "donor": donor}]

    # ---------------------------------------------------------------- conditions
    def conditions(self, fam):
        conds = fam.conditions()
        center = next(c["id"] for c in conds if c["params"]["arm"] == "center")
        settings = []
        for c in conds:
            if c["params"]["arm"] == "surround":
                a, s = c["params"]["surround_angle"], c["params"]["surround_contrast"]
                cs = next(d["id"] for d in conds if d["params"]["arm"] == "center+surround"
                          and d["params"]["surround_angle"] == a and d["params"]["surround_contrast"] == s)
                settings.append((a, s, c["id"], cs))
        return center, settings, [c["id"] for c in conds]

    # ---------------------------------------------------------------- experiments
    def requests(self, exp, iid, cell, fam):
        """Yield (label, unit, stimulus, ops) for one experiment at one cell."""
        center, settings, all_conds = self.conditions(fam)
        S = lambda cond: self.stimulus(iid, cell, cond)
        intact = lambda cond: self.fid(S(cond), [])
        kind = exp["kind"]
        if kind == "visual_surround":
            yield CONTROL, {"cell": list(cell)}, S(CONTROL), []
            for cond in all_conds:
                yield cond, {"cell": list(cell)}, S(cond), []
            for cond in all_conds:
                for route, chans in exp["patch_routes"].items():
                    ch = list(range(112)) if chans == "all" else (
                        [c for c in range(112) if c not in {int(x) for x in chans.split(":", 1)[1].split(",")}]
                        if isinstance(chans, str) else chans)
                    yield f"{cond}|{route}", {"cell": list(cell)}, S(CONTROL), self.patch_op(ch, cell, intact(cond))
        elif kind == "se_gain":
            names = [n for n, _ in self.se_sets]
            blocks = dict(self.se_sets)
            for a, s, Sid, CSid in settings:
                unit = {"cell": list(cell), "surround_angle": a, "surround_contrast": s}
                arms = [(x, None, None) for x in (CONTROL, center, Sid, CSid)]
                arms += [(x, "identity", x) for x in (CONTROL, center, Sid, CSid)]
                for B in names:
                    arms += [(center, B, CONTROL), (Sid, B, CONTROL), (CSid, B, CONTROL)]
                    arms += [(center, B, CSid), (CSid, B, center), (CONTROL, B, Sid)]
                for image, B, donor in arms:
                    label = image if B is None else f"{image} @ {B} <- {donor}"
                    bl = self.se_paths if B == "identity" else ([] if B is None else blocks[B])
                    ops = [] if B is None else self.gain_ops(bl, intact(donor))
                    yield label, unit, S(image), ops
        elif kind == "stage_trace":
            for a, s, Sid, CSid in settings:
                unit = {"cell": list(cell), "surround_angle": a, "surround_contrast": s}
                for cond in (CONTROL, center, Sid, CSid):
                    yield cond, unit, S(cond), []
        else:
            raise ValueError(f"unknown experiment kind {kind!r}")

    def image_plan(self, iid, cells, fam, experiments=None):
        exps = experiments if experiments is not None else self.experiments
        fw, arms, raw = {}, defaultdict(list), Counter()
        for exp in exps:
            rd = expand_readouts(exp)
            for cell in cells:
                cell = tuple(cell)
                for label, unit, stim, ops in self.requests(exp, iid, cell, fam):
                    taps = list(exp.get("taps", [])) + (list(exp.get("natural_taps", [])) if not ops else [])
                    for t in taps:
                        if t not in self.taps:
                            raise ValueError(f"experiment {exp['name']}: undefined tap {t!r}")
                        if ops and needs_full_forward(self.taps[t]) and ops[0]["op"] == "x_patch":
                            raise ValueError(f"tap {t} needs a full forward; {label} is a patch")
                    f = self.fid(stim, ops)
                    e = fw.setdefault(f, {"fid": f, "cell": list(cell), "stimulus": stim, "ops": ops, "readouts": set(),
                                          "taps": set(), "requested_by": []})
                    e["readouts"] |= set(rd)
                    e["taps"] |= set(taps)
                    e["requested_by"].append(f"{exp['name']}:{label}")
                    arms[exp["name"]].append({"label": label, "unit": unit, "fid": f})
                    raw[exp["name"]] += 1
        # dependencies: donors and patch recipients must be present (intact forwards of their stimuli)
        for e in list(fw.values()):
            need = [o["donor"] for o in e["ops"]]
            if e["ops"] and e["ops"][0]["op"] == "x_patch":
                need.append(self.fid(e["stimulus"], []))
            for d in need:
                if d not in fw:
                    raise ValueError(f"forward {e['fid']} depends on {d}, which no experiment requested")
        for e in fw.values():
            twin = self.fid(e["stimulus"], [])
            e["kind"] = ids.kind_of(e["ops"], e["fid"], twin)
            e["intact_twin"] = twin
            e["readouts"], e["taps"] = sorted(e["readouts"]), sorted(e["taps"])
        plan = {"image_id": int(iid), "forwards": fw, "arms": dict(arms), "raw_requests": dict(raw)}
        plan["hash"] = ids.digest({"forwards": sorted((f, e["readouts"], e["taps"]) for f, e in fw.items()),
                                   "arms": {k: [(a["label"], a["fid"]) for a in v] for k, v in sorted(arms.items())}}, 64)
        return plan


def summarize(plans):
    """Dry-run counts over a list of image plans."""
    per_exp_raw, per_exp_unique = Counter(), Counter()
    kinds, shared, full, partial = Counter(), 0, 0, 0
    readout_slots_unique = 0
    for p in plans:
        for name, n in p["raw_requests"].items():
            per_exp_raw[name] += n
            per_exp_unique[name] += len({a["fid"] for a in p["arms"][name]})
        for e in p["forwards"].values():
            kinds[e["kind"]] += 1
            exps = {r.split(":", 1)[0] for r in e["requested_by"]}
            shared += len(exps) > 1
            if e["kind"] == "x_patch":
                partial += 1
            else:
                full += 1
            readout_slots_unique += len(e["readouts"])
    unique = sum(len(p["forwards"]) for p in plans)
    return {"images": len(plans), "requested_by_experiment": dict(per_exp_raw),
            "unique_within_experiment": dict(per_exp_unique),
            "requested_total": sum(per_exp_raw.values()),
            "independent_total": sum(per_exp_unique.values()),
            "unique_total": unique, "unique_full_forwards": full, "unique_partial_forwards": partial,
            "unique_by_kind": dict(kinds), "forwards_shared_across_experiments": shared,
            "readout_values_stored": readout_slots_unique}
