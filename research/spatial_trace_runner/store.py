"""Protocol, pins, split ids, replays against saved artifacts, and the resumable run store.

research/audit/spatial_trace_runs/
  <id>__trace_<split>__<tag>/     manifest.json, shards/image_<id>.json.gz (+ .npz compact windows), trace report
  <id>__nomination__<tag>.json/.md
  <id>__frozen__<tag>.json
  <id>__patch_<split>__<tag>/     manifest.json, shards, score.json, report.md
  <id>__smoke__<tag>/             trace/ and patch/ run stores, nomination.json, smoke.json, report.md
The SE runner's protocol, code and run artifacts are read only and pinned by sha256; nothing here writes to
research/audit/se_gain_runs/ or research/audit/visual_runs/.
"""
import fcntl
import gzip
import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parent.parent
REPO = RESEARCH.parent
RUNS = RESEARCH / "audit" / "spatial_trace_runs"
OWN = sorted((RESEARCH / "spatial_trace_runner").glob("*.py")) + [RESEARCH / "spatial_trace_test.py"]
REUSED = sorted((RESEARCH / "se_gain_runner").glob("*.py")) + [RESEARCH / p for p in (
    "se_gain_test.py", "visual_runner/families.py", "visual_runner/measure.py", "visual_runner/store.py",
    "channel229_hinge_fresh.py", "shortlist_fresh_test.py", "far_background_cues.py", "natural_orientation_cue.py")]
SEALED = ("[4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split "
          "(far_background_cues_pilot.json); the val2017 shuffle is never computed and no shortlist_fresh record is read")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def code_hashes():
    return {rel(p): sha256(p) for p in OWN + REUSED}


def load_protocol(path):
    p = Path(path)
    with p.open("rb") as f:
        proto = tomllib.load(f)
    proto["_path"] = str(p.resolve())
    return proto


def check_pins(proto):
    """Every pinned source must have its recorded sha256. Returns {path: sha256}."""
    out, bad = {}, []
    for path, want in proto["source"]["pins"].items():
        got = sha256(REPO / path)
        out[path] = got
        if got != want:
            bad.append(f"{path}: {got} != pinned {want}")
    if bad:
        raise SystemExit("pinned sources changed:\n  " + "\n  ".join(bad))
    return out


def se_protocol(proto):
    from se_gain_runner import store as se_store
    se = se_store.load_protocol(REPO / proto["source"]["se_protocol"])
    d = se["decision"]["primary_contrast"]
    p = proto["stimulus"]["primary"]
    if (d["surround_angle"], d["surround_contrast"]) != (p["surround_angle"], p["surround_contrast"]):
        raise SystemExit(f"primary setting {p} differs from the SE protocol's decision {d}")
    if se["se"]["sets"][proto["clamp"]["set"]] != se["se"]["paths"]:
        raise SystemExit("the clamp set must be the SE protocol's all-five set")
    return se


def family(proto):
    """The SE run's surround family (the pilot's, unchanged; pilot protocol sha256 checked by se_gain_runner)."""
    from se_gain_runner import store as se_store
    from visual_runner.families import Surround
    cfg, seed, _ = se_store.surround_config(se_protocol(proto))
    return Surround(cfg, seed)


def split_ids(proto, split):
    from visual_runner import store as vstore
    ids, prov = vstore.split_ids(proto, split)
    prov["sealed"] = SEALED
    prov["role"] = proto["split"][split]["role"]
    return ids, prov


class RunStore:
    def __init__(self, path):
        self.dir = Path(path)
        self.shards = self.dir / "shards"

    def open(self, manifest, fresh_only=False):
        if fresh_only and self.dir.exists():
            raise SystemExit(f"{rel(self.dir)} exists; use a fresh --tag")
        self.shards.mkdir(parents=True, exist_ok=True)
        self._lock = (self.dir / ".lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is using {rel(self.dir)}")
        m = self.dir / "manifest.json"
        if m.exists():
            old = json.loads(m.read_text())
            diff = sorted(k for k in old.keys() | manifest.keys() if old.get(k) != manifest.get(k))
            if diff:
                raise SystemExit(f"resume refused: {diff} differ from the saved manifest; use a fresh --tag")
        else:
            write_json(m, manifest)

    def close(self):
        if getattr(self, "_lock", None):
            self._lock.close()
            (self.dir / ".lock").unlink(missing_ok=True)
            self._lock = None

    def done(self, iid):
        return (self.shards / f"image_{iid}.json.gz").exists()

    def write(self, iid, payload, arrays):
        tmp = self.shards / f"image_{iid}.json.gz.tmp"
        with gzip.open(tmp, "wt") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        gtmp = self.shards / f"image_{iid}.tmp.npz"
        np.savez_compressed(gtmp, **arrays)
        gtmp.replace(self.shards / f"image_{iid}.npz")
        tmp.replace(self.shards / f"image_{iid}.json.gz")


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def read_run(run_dir, arrays=False):
    d = Path(run_dir)
    man = json.loads((d / "manifest.json").read_text())
    payloads, arr = [], {}
    for iid in man["image_ids"]:
        p = d / "shards" / f"image_{iid}.json.gz"
        if p.exists():
            with gzip.open(p, "rt") as fh:
                payloads.append(json.load(fh))
            if arrays:
                with np.load(d / "shards" / f"image_{iid}.npz") as z:
                    arr[iid] = {k: z[k] for k in z.files}
    return man, payloads, arr


def shard_hashes(run_dir):
    d = Path(run_dir) / "shards"
    return {p.name: sha256(p) for p in sorted(d.glob("image_*.json.gz"))}


# ------------------------------------------------------------------------------------------------ replays
def replay_vs_se(proto, units, arrays_by_image, keys):
    """Discovery only: natural arms, clamped arms, the clamp's control gains and the saved unit interactions
    against the completed SE run (read-only). Clamped ctrl is compared with the SE natural ctrl, as in its Iclamp."""
    from se_gain_runner.detector import CONTROL
    run = REPO / proto["source"]["se_run"]
    clamp_set = proto["clamp"]["set"]
    p = proto["stimulus"]["primary"]
    res = {"run": rel(run), "units": 0, "natural_max_abs": 0.0, "clamped_max_abs": 0.0, "gain_max_abs": 0.0,
           "I_natural_max_abs": 0.0, "I_clamped_max_abs": 0.0, "shards": {}, "keys": keys}
    by_image = {}
    for u in units:
        by_image.setdefault(u["image_id"], []).append(u)
    for iid, us in by_image.items():
        js, nz = run / "shards" / f"image_{iid}.json.gz", run / "shards" / f"image_{iid}.npz"
        res["shards"][js.name], res["shards"][nz.name] = sha256(js), sha256(nz)
        with gzip.open(js, "rt") as fh:
            pay = json.load(fh)
        rows = {(tuple(r["cell"]), r["key"]): r["readouts"] for r in pay["rows"]}
        se_units = {tuple(x["cell"]): x for x in pay["units"] if x["surround_angle"] == p["surround_angle"]
                    and x["surround_contrast"] == p["surround_contrast"]}
        with np.load(nz) as z:
            saved_gain = {k: z[k] for k in z.files}
        for u in us:
            cell = tuple(u["cell"])
            ck = f"r{cell[0]}c{cell[1]}"
            for a, cid in u["conditions"].items():
                nat = rows[(cell, cid)]
                cl = rows[(cell, cid)] if a == "ctrl" else rows[(cell, f"{cid} @ {clamp_set} <- {CONTROL}")]
                res["natural_max_abs"] = max(res["natural_max_abs"], max(abs(u["natural"][a][k] - nat[k]) for k in keys))
                res["clamped_max_abs"] = max(res["clamped_max_abs"], max(abs(u["clamped"][a][k] - cl[k]) for k in keys))
            for n in proto["clamp"]["blocks"]:
                ours = arrays_by_image[iid][f"{ck}|gain|ctrl|{n}"]
                res["gain_max_abs"] = max(res["gain_max_abs"],
                                          float(np.abs(ours - saved_gain[f"{ck}|{CONTROL}|{n}"]).max()))
            su = se_units[cell]["values"]
            for k in keys:
                I_n = sum(s * u["natural"][a][k] for s, a in ((1, "CS"), (-1, "S"), (-1, "C"), (1, "ctrl")))
                I_c = sum(s * u["clamped"][a][k] for s, a in ((1, "CS"), (-1, "S"), (-1, "C"), (1, "ctrl")))
                res["I_natural_max_abs"] = max(res["I_natural_max_abs"], abs(I_n - su[k]["I"]))
                res["I_clamped_max_abs"] = max(res["I_clamped_max_abs"], abs(I_c - su[k][f"{clamp_set}:Iclamp"]))
            res["units"] += 1
    tol = proto["measure"]["replay_tolerance"]
    res["tolerance"] = tol
    res["pass"] = res["units"] == len(units) and all(
        res[f] <= tol for f in ("natural_max_abs", "clamped_max_abs", "gain_max_abs", "I_natural_max_abs",
                                "I_clamped_max_abs"))
    return res


def replay_vs_pilot(proto, split, units, keys):
    """Natural arms and pixel accounting against the visual pilot's saved surround rows for this split."""
    run = REPO / proto["source"]["pilot_runs"][split]
    rk = json.loads((run / "manifest.json").read_text())["readout_keys"]
    res = {"run": rel(run), "rows": 0, "max_abs": 0.0, "pixel_max_abs": 0.0, "shards": {}}
    cache = {}
    for u in units:
        iid = u["image_id"]
        if iid not in cache:
            sh = run / "shards" / f"image_{iid}.jsonl.gz"
            res["shards"][sh.name] = sha256(sh)
            saved = {}
            with gzip.open(sh, "rt") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r["family"] == "surround" and r["route"] == "full":
                        saved[(tuple(r["cell"]), r["condition"])] = (dict(zip(rk, r["r"])), r.get("pixel"))
            cache[iid] = saved
        for a, cid in u["conditions"].items():
            ref = cache[iid].get((tuple(u["cell"]), cid))
            if ref is None:
                raise SystemExit(f"pilot row missing: image {iid} cell {u['cell']} {cid}")
            res["max_abs"] = max(res["max_abs"], max(abs(u["natural"][a][k] - ref[0][k]) for k in keys))
            pix = u["pixel"].get(a)
            if pix and ref[1]:
                for k, v in ref[1].items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and isinstance(pix.get(k), (int, float)):
                        res["pixel_max_abs"] = max(res["pixel_max_abs"], abs(pix[k] - v))
            res["rows"] += 1
    tol = proto["measure"]["replay_tolerance"]
    res["tolerance"] = tol
    res["pass"] = res["rows"] == 4 * len(units) and res["max_abs"] <= tol and res["pixel_max_abs"] <= tol
    return res
