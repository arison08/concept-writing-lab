"""Unit sources: where the replayed units come from, their split provenance, and saved records to compare with.

No source computes the val2017 shuffle, so [4000:5000] IDs are never formed. Image IDs come only from saved,
hashed artifacts.
"""
import hashlib
import json
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
REPO = RESEARCH.parent
AUDIT = RESEARCH / "audit"
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


class Source:
    reserved = False
    artifacts = []

    def provenance(self):
        return {"source": self.name, "reserved": self.reserved, "description": self.description,
                "artifacts": {rel(p): sha256(p) for p in self.artifacts}}


class ToyCases(Source):
    """One synthetic unit with an all-zero baseline. No data, no split."""
    name = "toy_cases"
    description = "synthetic toy head, baseline input all zeros; no images"

    def units(self, limit=0):
        return {0: [{"image_id": 0, "direction": "toy", "recipient": [2, 2], "donor": [2, 2], "baseline": {}}]}

    def compare_saved(self, records):
        return {"note": "no saved records for the toy"}, True


class UpstreamSwapPilot(Source):
    """Discovery: the 46 boundary-pilot discovery images ([2900:3000] discovery half), 1,762 matched pairs, both
    directions, as saved in upstream_swap_pilot.json with g0 from boundary_preference_pilot.json."""
    name = "upstream_swap_pilot"
    description = ("discovery: 46 boundary-pilot discovery images from COCO val2017 [2900:3000], 1,762 matched "
                   "far-background pairs, both directions (research/audit/upstream_swap_pilot.json)")

    def __init__(self):
        import channel229_hinge_fresh as hinge
        self.hinge = hinge
        self.artifacts = [hinge.UPSTREAM_PILOT, hinge.BOUNDARY_PILOT]
        self.saved, _ = hinge.saved_discovery_records()

    def units(self, limit=0):
        by = {}
        for r in self.saved:
            by.setdefault(r["image_id"], []).append({"image_id": r["image_id"], "direction": r["direction"],
                                                     "recipient": r["recipient"], "donor": r["donor"]})
        ids = sorted(by)
        if limit:
            ids = ids[:limit]
        return {i: by[i] for i in ids}

    def compare_saved(self, records):
        """Every replayed config field against the saved pilot row (tolerance applied by the caller)."""
        key = lambda r: (r["image_id"], r["direction"], tuple(r["recipient"]), tuple(r["donor"]))
        saved = {key(r): r for r in self.saved}
        diff = {"unmatched_units": 0, "g0": 0.0, "configs_compared": []}
        for rec in records:
            s = saved.get(key(rec["unit"]))
            if s is None:
                diff["unmatched_units"] += 1
                continue
            diff["g0"] = max(diff["g0"], abs(rec["g0_reg229"] - s["g0"]))
            for name, f in s["cfg"].items():
                # match on what was done (channels at full strength), not on the protocol's config name
                want = self.hinge.CONFIGS[name]
                hits = [n for n, c in rec["configs"].items() if c.get("spec", {}).get("channels") == want
                        and c["spec"]["strength"] == 1.0]
                if not hits:
                    continue
                name_rec = hits[0]
                if name not in diff["configs_compared"]:
                    diff["configs_compared"].append(name)
                for field, v in f.items():
                    diff[field] = max(diff.get(field, 0.0), abs(rec["configs"][name_rec]["ref229"][field] - v))
        return diff, True


class ShortlistFreshPairs(Source):
    """Reserved evaluation: the frozen 7,669 pairs of COCO val2017 [3000:3200] from shortlist_fresh_v1 (previously
    exposed for joint swaps; single swaps first measured by channel229_hinge_v1). Needs a manifest."""
    name = "shortlist_fresh_v1_pairs"
    reserved = True
    description = ("evaluation: COCO val2017 [3000:3200], 193 images, the 7,669 frozen pairs of shortlist_fresh_v1, "
                   "both directions; IDs from shortlist_fresh_manifest_v1.json")

    def __init__(self):
        import channel229_hinge_fresh as hinge
        self.hinge = hinge
        self.artifacts = [hinge.FRESH_ROWS, hinge.FRESH_MANIFEST_V1]
        self.ids, self.pairs, self.joint = hinge.evaluation_pairs()

    def units(self, limit=0):
        by = {}
        for p in self.pairs:
            by.setdefault(p["image_id"], [])
            by[p["image_id"]] += [
                {"image_id": p["image_id"], "direction": "into_inactive", "recipient": p["inactive"], "donor": p["active"]},
                {"image_id": p["image_id"], "direction": "into_active", "recipient": p["active"], "donor": p["inactive"]}]
        ids = sorted(by)
        if limit:
            ids = ids[:limit]
        return {i: by[i] for i in ids}

    def compare_saved(self, records):
        """Joint swap against the saved shortlist_fresh_v1 rows (gate_base, gate_swap, contrib_229, measured)."""
        diff = {"gate_base": 0.0, "gate_swap": 0.0, "contrib_229": 0.0, "measured": 0.0, "unmatched": 0}
        for rec in records:
            u = rec["unit"]
            if "53+72" not in rec["configs"]:
                return {"note": "protocol has no 53+72 config; joint replay comparison skipped"}, True
            J = rec["configs"]["53+72"]["ref229"]
            for off in ("dw", "dh"):
                s = self.joint.get((u["image_id"], u["direction"], tuple(u["recipient"]), tuple(u["donor"]), off))
                if s is None:
                    diff["unmatched"] += 1
                    continue
                diff["gate_base"] = max(diff["gate_base"], abs(rec["g0_reg229"] - s["gate_base"]))
                diff["gate_swap"] = max(diff["gate_swap"], abs(rec["g0"] + J["d_gate"] - s["gate_swap"]))
                diff["contrib_229"] = max(diff["contrib_229"], abs(J[f"route_{off}"] - s["contrib_229"]))
                diff["measured"] = max(diff["measured"], abs(J[f"total_{off}"] - s["measured"]))
        return diff, True


class PhaseControlV1(Source):
    """The 184 natural-texture windows (38 images) of natural_orientation_phase_control_v1, in saved row order (the
    edit generator is consumed in that order). Previously used images: attenuation -> dose sweep -> signed edits ->
    phase control, all inside the boundary-pilot images of COCO val2017 [2900:3000]."""
    name = "natural_phase_control_v1"
    description = ("previously used natural-texture windows: 184 cells in 38 images from "
                   "natural_orientation_phase_control_v1 (attenuation -> dose -> signed -> phase-control chain; "
                   "boundary-pilot images, COCO val2017 [2900:3000])")

    def __init__(self):
        import channel229_hinge_fresh as hinge
        self.path = hinge.AUDIT / "natural_orientation_phase_control_v1.json"
        self.artifacts = [self.path, hinge.BOUNDARY_PILOT]
        self.rows = json.loads(self.path.read_text())["rows"]
        pilot_ids = {r["image_id"] for r in json.loads(hinge.BOUNDARY_PILOT.read_text())["records"]}
        self.inside_boundary_pilot = {r["image_id"] for r in self.rows} <= pilot_ids
        self.group = None

    def configure(self, split_cfg):
        """Optional image groups: sorted IDs permuted by numpy default_rng(group_seed); the first floor(n/2)
        images form 'rank', the rest 'test'. Units of the other group are kept (flagged skip) so the edit
        generator is consumed in saved order."""
        g = split_cfg.get("image_group")
        if g is None:
            return
        import numpy as np
        ids = sorted({r["image_id"] for r in self.rows})
        perm = [int(i) for i in np.random.default_rng(split_cfg["group_seed"]).permutation(ids)]
        half = len(ids) // 2
        self.groups = {"rank": sorted(perm[:half]), "test": sorted(perm[half:])}
        if g not in self.groups:
            raise SystemExit(f"image_group must be rank or test, not {g!r}")
        self.group = g

    def provenance(self):
        out = super().provenance()
        out["inside_boundary_pilot_images"] = self.inside_boundary_pilot
        if self.group:
            out["image_group"] = self.group
            out["group_images"] = self.groups[self.group]
            out["other_group_images"] = self.groups["test" if self.group == "rank" else "rank"]
        return out

    def units(self, limit=0):
        by = {}
        for r in self.rows:
            u = {"image_id": r["image_id"], "direction": "edit", "recipient": r["cell"], "donor": r["cell"]}
            if self.group and r["image_id"] not in self.groups[self.group]:
                u["skip"] = True
            by.setdefault(r["image_id"], []).append(u)
        ids = list(by)
        if ids != sorted(ids):
            raise SystemExit("saved phase-control rows are not in sorted image order; edit regeneration would drift")
        if limit:
            # count measured images; keep every skipped image before the last one so the edit generator stays in step
            keep, measured = [], 0
            for i in ids:
                if measured >= limit:
                    break
                keep.append(i)
                measured += any(not u.get("skip") for u in by[i])
            ids = keep
        return {i: by[i] for i in ids}

    def compare_saved(self, records):
        """Full-window patch vs the saved full edit ('direct'), input-53 patch vs the saved 'via53', at type 5:
        dw (column 2) and person margin (column 4); regenerated edit RMS vs the saved RMS."""
        saved = {(r["image_id"], tuple(r["cell"])): r for r in self.rows}
        diff = {"unmatched": 0, "rms": 0.0, "range_error": 0.0, "direct_dw": 0.0, "direct_person_margin": 0.0,
                "via53_dw": 0.0, "via53_person_margin": 0.0, "compared_configs": 0}
        for rec in records:
            u = rec["unit"]
            s = saved.get((u["image_id"], tuple(u["recipient"])))
            if s is None:
                diff["unmatched"] += 1
                continue
            diff["rms"] = max(diff["rms"], abs(rec["edit_info"]["rms"] - s["rms"]))
            diff["range_error"] = max(diff["range_error"], rec["edit_info"]["range_error"])
            for c in rec["configs"].values():
                sp = c["spec"]
                if "edit_arm" not in sp:
                    continue
                eff = s["effects"][sp["edit_arm"]][str(sp["sign"])]
                route = "direct" if sp["channels_count"] == 112 else "via53" if sp["channels"] == [53] else None
                if route:
                    diff[f"{route}_dw"] = max(diff[f"{route}_dw"], abs(c["ref_t5"]["dw"] - eff[route][5][2]))
                    diff[f"{route}_person_margin"] = max(diff[f"{route}_person_margin"],
                                                         abs(c["ref_t5"]["person_margin"] - eff[route][5][4]))
                    diff["compared_configs"] += 1
        return diff, True


SOURCES = {"natural_phase_control_v1": PhaseControlV1, "toy_cases": ToyCases, "upstream_swap_pilot": UpstreamSwapPilot,
           "shortlist_fresh_v1_pairs": ShortlistFreshPairs}
