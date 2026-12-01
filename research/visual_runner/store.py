"""Protocols, stable identities, and the resumable run store.

Run directory: research/audit/visual_runs/<protocol id>__<split>__<tag>/
  manifest.json            protocol + code hashes, split provenance, image ids, families, anchors, seeds
  shards/image_<id>.jsonl.gz   raw rows for one image, written atomically after the image completes
  shards/image_<id>.npz        opt-in captured vectors (full logits / channel vectors), keyed by row id
  .lock                     exclusive lock (one process per run directory)
A rerun with the same tag resumes: completed shards are skipped; a changed protocol, code or split refuses.
"""
import fcntl
import gzip
import hashlib
import json
import tomllib
from pathlib import Path

RESEARCH = Path(__file__).resolve().parent.parent
REPO = RESEARCH.parent
AUDIT = RESEARCH / "audit"
RUNS = AUDIT / "visual_runs"
CODE = sorted((RESEARCH / "visual_runner").glob("*.py")) + [RESEARCH / n for n in (
    "visual_test.py", "channel229_hinge_fresh.py", "shortlist_fresh_test.py", "far_background_cues.py",
    "natural_orientation_cue.py", "natural_orientation_attenuation.py", "upstream_visual_tuning.py")]


# The first pilot started before coverage and ridge-CV validation were fixed.
# These exact predecessor hashes changed orchestration and evaluation only.
PILOT_V1_WRAPPER_HASHES = {
    "research/visual_runner/cli.py": "3dcbcd633844d6b1dbfb6e11b11106fd849f833befba0e30c6c7a1c5e522bcb9",
    "research/visual_runner/evaluate.py": "789ab6ab22bfacc582ba73219bad00c71f04a96e4631d04b450346eebc4dbc63",
    "research/visual_runner/runner.py": "c55f03cb32ce1e4a53d7a48564aa52cdd47a8574a6630cbb6714a4463c7204d0",
    "research/visual_runner/store.py": "bd17b83909b5b19155e74aea0710371ecea2fff27af4a4b2b4e0001fafbe507e",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def code_hashes():
    return {rel(p): sha256(p) for p in CODE}


def manifest_mismatches(recorded, expected):
    keys = recorded.keys() | expected.keys()
    differences = sorted(k for k in keys if recorded.get(k) != expected.get(k))
    if differences == ["code_sha256"] and expected["smoke"] is False:
        compatible = expected["code_sha256"] | PILOT_V1_WRAPPER_HASHES
        if recorded["code_sha256"] == compatible:
            return []
    return differences


def f32(x):
    """Shortest decimal that round-trips the float32 value (readouts are float32 computations)."""
    import numpy as np
    return float(repr(np.float32(x)).replace("np.float32(", "").rstrip(")"))


def readout_keys(anchors, upstream):
    keys = []
    for ch in upstream:
        keys += [f"x{ch}", f"x{ch}_center"]
    keys += ["g229_pre", "g229_post"] + [f"route229_{o}" for o in ("dx", "dy", "dw", "dh")]
    for level, a in anchors:
        keys += [f"L{level}t{a}:{o}" for o in ("dx", "dy", "dw", "dh", "person_margin", "top_fg_margin")]
    return keys


def row_id(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ protocol
def load_protocol(path):
    p = Path(path)
    with p.open("rb") as f:
        proto = tomllib.load(f)
    proto["_path"] = str(p.resolve())
    return proto


def anchors(proto):
    spec = proto["measure"]["anchors"]
    out = []
    for item in spec:
        lv = range(6) if item["levels"] == "all" else item["levels"]
        ty = range(6) if item["types"] == "all" else item["types"]
        out += [(int(l), int(t)) for l in lv for t in ty]
    return sorted(set(out))


def validate(proto):
    from visual_runner.families import FAMILIES
    errs = []
    for sec in ("protocol", "split", "units", "measure", "family", "features", "evaluate"):
        if sec not in proto:
            errs.append(f"missing [{sec}]")
    if errs:
        return errs
    for name, sp in proto["split"].items():
        if sp.get("ids_from") != "far_background_cues_pilot":
            errs.append(f"split.{name}.ids_from must be far_background_cues_pilot (the only registered id source)")
        if sp.get("group") not in ("discovery_images", "validation_images"):
            errs.append(f"split.{name}.group must be discovery_images or validation_images")
    if proto["split"].get("discovery", {}).get("group") != "discovery_images":
        errs.append("the fitting split must be named 'discovery' and use discovery_images")
    for f in proto["family"]:
        if f.get("name") not in FAMILIES:
            errs.append(f"family {f.get('name')!r} is not registered ({sorted(FAMILIES)})")
        for r in f.get("patch_routes", []):
            if r not in proto["measure"]["patch_routes"]:
                errs.append(f"family {f.get('name')}: patch route {r!r} is not defined in [measure.patch_routes]")
    for c in proto["units"]["cells"]:
        if not (5 <= c[0] <= 14 and 5 <= c[1] <= 14):
            errs.append(f"cell {c}: features need the radius-80 patch inside the image (rows/cols 5..14)")
    try:
        a = anchors(proto)
        if any(not (0 <= l <= 5 and 0 <= t <= 5) for l, t in a):
            errs.append("anchors: levels and types must be 0..5")
    except (KeyError, TypeError) as e:
        errs.append(f"measure.anchors: {e}")
    ev = proto["evaluate"]
    for k in ("targets", "lambdas", "folds", "fold_seed", "bootstrap_reps", "bootstrap_seed"):
        if k not in ev:
            errs.append(f"missing evaluate.{k}")
    nm = proto["features"].get("normalization", {})
    if nm.get("surround_out", 0) > 80:
        errs.append("features.normalization.surround_out must be <= 80 (the patch radius)")
    return errs


def split_ids(proto, split):
    import channel229_hinge_fresh as hinge
    from natural_orientation_cue import SPLIT
    sp = proto["split"][split]
    data = json.loads(Path(SPLIT).read_text())
    disc, val = sorted(data["discovery_images"]), sorted(data["validation_images"])
    if len(disc) != 46 or len(val) != 46 or set(disc) & set(val):
        raise SystemExit("saved discovery/validation ids are not the expected 46/46 disjoint split")
    ids = disc if sp["group"] == "discovery_images" else val
    return ids, {"source": rel(SPLIT), "sha256": hinge.sha256(SPLIT), "group": sp["group"],
                 "exposure": sp.get("exposure", ""), "sealed": "[4000:5000] never computed or read"}


# ------------------------------------------------------------------------------------------------ run store
class RunStore:
    def __init__(self, proto, split, tag):
        self.dir = RUNS / f"{proto['protocol']['id']}__{split}__{tag}"
        self.shards = self.dir / "shards"

    def open(self, manifest):
        self.shards.mkdir(parents=True, exist_ok=True)
        self._lock = (self.dir / ".lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is using {rel(self.dir)}")
        m = self.dir / "manifest.json"
        if m.exists():
            old = json.loads(m.read_text())
            diff = manifest_mismatches(old, manifest)
            if diff:
                raise SystemExit(f"resume refused: {diff} differ from the saved manifest; use a fresh --tag")
        else:
            tmp = m.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=1) + "\n")
            tmp.replace(m)

    def done(self, image_id):
        return (self.shards / f"image_{image_id}.jsonl.gz").exists()

    def write(self, image_id, rows, captures):
        path = self.shards / f"image_{image_id}.jsonl.gz"
        tmp = self.shards / f"image_{image_id}.jsonl.gz.tmp"
        with gzip.open(tmp, "wt") as fh:
            for r in rows:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
        if captures:
            import numpy as np
            ctmp = self.shards / f"image_{image_id}.tmp.npz"
            np.savez_compressed(ctmp, **{f"{rid}__{k}": v for rid, cap in captures.items() for k, v in cap.items()})
            ctmp.replace(self.shards / f"image_{image_id}.npz")
        tmp.replace(path)


def read_rows(run_dir, *, expected_ids=None):
    """Load raw rows, optionally requiring exact shard coverage and image identity."""
    directory = Path(run_dir)
    keys = json.loads((directory / "manifest.json").read_text())["readout_keys"]
    paths = sorted((directory / "shards").glob("image_*.jsonl.gz"))
    expected = {f"image_{i}.jsonl.gz": i for i in expected_ids} if expected_ids is not None else None
    if expected is not None:
        observed = {p.name for p in paths}
        missing, extra = sorted(expected.keys() - observed), sorted(observed - expected.keys())
        if missing or extra:
            raise SystemExit(f"incomplete or unexpected shards in {rel(directory)}: "
                             f"{len(missing)} missing, {len(extra)} extra "
                             f"(examples: {missing[:3]} / {extra[:3]})")
    rows = []
    for p in paths:
        start = len(rows)
        with gzip.open(p, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                if expected is not None and r.get("image_id") != expected[p.name]:
                    raise SystemExit(f"image identity disagrees with shard name in {rel(p)}")
                values = r.pop("r")
                if len(values) != len(keys):
                    raise SystemExit(f"readout count disagrees with manifest in {rel(p)}")
                r["readouts"] = dict(zip(keys, values))
                rows.append(r)
        if expected is not None and len(rows) == start:
            raise SystemExit(f"empty measurement shard: {rel(p)}")
    return rows


def shard_digest(run_dir):
    h = hashlib.sha256()
    for p in sorted((Path(run_dir) / "shards").glob("image_*.jsonl.gz")):
        h.update(p.name.encode())
        h.update(sha256(p).encode())
    return h.hexdigest()
