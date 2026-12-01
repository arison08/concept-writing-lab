"""Protocol loading, hashes, and the resumable per-image run store (separate from visual_runs/).

research/audit/se_gain_runs/<protocol id>__<split>__<tag>/
  manifest.json                 protocol, pilot-protocol and code hashes, split provenance, image ids, settings
  shards/image_<id>.json.gz     arm records, unit effects and per-cell checks for one image (atomic)
  shards/image_<id>.npz         natural SE gain vectors: "r<row>c<col>|<condition>|<block>"
  .lock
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
RUNS = RESEARCH / "audit" / "se_gain_runs"
OWN = sorted((RESEARCH / "se_gain_runner").glob("*.py")) + [RESEARCH / "se_gain_test.py"]
REUSED = [RESEARCH / p for p in ("visual_runner/families.py", "visual_runner/measure.py", "visual_runner/store.py",
                                 "channel229_hinge_fresh.py", "shortlist_fresh_test.py", "far_background_cues.py",
                                 "natural_orientation_cue.py")]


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


def surround_config(proto):
    """The pilot protocol's surround family, used unchanged. Refuses if the pilot protocol's bytes changed."""
    st = proto["stimulus"]
    src = REPO / st["source_protocol"]
    got = sha256(src)
    if got != st["source_sha256"]:
        raise SystemExit(f"{st['source_protocol']} sha256 {got} differs from the pinned {st['source_sha256']}")
    with src.open("rb") as f:
        pilot = tomllib.load(f)
    fam = [f for f in pilot["family"] if f["name"] == "surround"]
    if len(fam) != 1:
        raise SystemExit("the pilot protocol must contain exactly one surround family")
    cfg = {k: v for k, v in fam[0].items() if k not in ("patch_routes", "smoke")}
    return cfg, pilot["protocol"]["seed"], pilot


def sets(proto):
    return [(name, list(blocks)) for name, blocks in proto["se"]["sets"].items()]


def decision_pending(proto):
    d = proto["decision"]
    return d.get("primary_contrast") == "pending" or d.get("pilot_evidence") == "pending"


class RunStore:
    def __init__(self, proto, split, tag):
        self.dir = RUNS / f"{proto['protocol']['id']}__{split}__{tag}"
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
            tmp = m.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=1) + "\n")
            tmp.replace(m)

    def done(self, iid):
        return (self.shards / f"image_{iid}.json.gz").exists()

    def write(self, iid, payload, gains):
        tmp = self.shards / f"image_{iid}.json.gz.tmp"
        with gzip.open(tmp, "wt") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        gtmp = self.shards / f"image_{iid}.tmp.npz"
        np.savez_compressed(gtmp, **gains)
        gtmp.replace(self.shards / f"image_{iid}.npz")
        tmp.replace(self.shards / f"image_{iid}.json.gz")


def read_run(run_dir):
    d = Path(run_dir)
    man = json.loads((d / "manifest.json").read_text())
    payloads = []
    for iid in man["image_ids"]:
        p = d / "shards" / f"image_{iid}.json.gz"
        if p.exists():
            with gzip.open(p, "rt") as fh:
                payloads.append(json.load(fh))
    return man, payloads
