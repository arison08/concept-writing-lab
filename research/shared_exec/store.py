"""Spec loading, setup, manifest and schema hashes, and the resumable per-image shard store.

research/audit/shared_exec_runs/<plan id>__<split>__<tag>/
  manifest.json              spec, schema, code, checkpoint, preprocessing and stimulus hashes; image ids; per-image
                             plan hashes; split provenance and sealed slices
  shards/image_<id>.json.gz  header + every executed forward's readouts and provenance, experiment arm maps, audit,
                             metrics (written atomically after the image completes)
  shards/image_<id>.npz      vector taps keyed "<forward id>|<tap>[|<se path>]"
  .lock
A shard is reused only if its header matches the manifest hash, schema hash and that image's plan hash.
Final scoring requires exactly the manifest's images, each with a valid shard.
"""
import fcntl
import gzip
import json
import tomllib
from pathlib import Path

import numpy as np

from shared_exec import ids
from shared_exec.readouts import tap_config

RESEARCH = Path(__file__).resolve().parent.parent
REPO = RESEARCH.parent
RUNS = RESEARCH / "audit" / "shared_exec_runs"
OWN = sorted((RESEARCH / "shared_exec").glob("*.py")) + [RESEARCH / "shared_exec_test.py"]
REUSED = [RESEARCH / p for p in ("visual_runner/families.py", "visual_runner/measure.py", "visual_runner/store.py",
                                 "channel229_hinge_fresh.py", "shortlist_fresh_test.py", "far_background_cues.py",
                                 "natural_orientation_cue.py")]
SEALED = ("[4000:5000] and [3000:3200] sealed: image ids come only from the saved 46/46 boundary split "
          "(far_background_cues_pilot.json); the val2017 shuffle is never formed and no shortlist_fresh record is read")


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def code_hashes():
    return {rel(p): ids.sha256_file(p) for p in OWN + REUSED}


def load_spec(path):
    p = Path(path)
    with p.open("rb") as f:
        spec = tomllib.load(f)
    spec["_path"] = str(p.resolve())
    return spec


def validate(spec):
    errs = []
    for sec in ("plan", "stimulus", "split", "units", "execute", "se", "experiment", "analysis"):
        if sec not in spec:
            errs.append(f"missing [{sec}]")
    if errs:
        return errs
    if list(spec["split"]) != ["discovery"] or spec["split"]["discovery"].get("group") != "discovery_images":
        errs.append("only split.discovery (group discovery_images) is registered")
    names = [e["name"] for e in spec["experiment"]]
    if len(set(names)) != len(names):
        errs.append("experiment names must be unique")
    for t in spec.get("tap", []):
        try:
            tap_config(t)
        except ValueError as e:
            errs.append(str(e))
    for c in spec["units"]["cells"] + spec["units"]["bench_cells"]:
        if not (5 <= c[0] <= 14 and 5 <= c[1] <= 14):
            errs.append(f"cell {c}: the radius-64 surround must fit inside the image (rows/cols 5..14)")
    try:
        surround_config(spec)
    except SystemExit as e:
        errs.append(str(e))
    return errs


def surround_config(spec):
    st = spec["stimulus"]
    src = REPO / st["source_protocol"]
    got = ids.sha256_file(src)
    if got != st["source_sha256"]:
        raise SystemExit(f"{st['source_protocol']} sha256 {got} differs from the pinned {st['source_sha256']}")
    with src.open("rb") as f:
        pilot = tomllib.load(f)
    fam = [f for f in pilot["family"] if f["name"] == "surround"]
    if len(fam) != 1:
        raise SystemExit("the stimulus protocol must contain exactly one surround family")
    return {k: v for k, v in fam[0].items() if k not in ("patch_routes", "smoke")}, pilot["protocol"]["seed"]


def split_ids(spec):
    from visual_runner import store as vstore
    got, prov = vstore.split_ids(spec, "discovery")
    prov["sealed"] = SEALED
    return got, prov


def setup(spec, threads=None, need_detector=True):
    """Returns (det or None, se_mods, planner, family). The plan needs only the model's transform and checkpoint
    hash; execution needs the detector."""
    from torchvision.ops.misc import SqueezeExcitation
    from visual_runner.families import Surround
    from shared_exec.plan import Planner
    import torch
    torch.set_grad_enabled(False)
    cfg, seed = surround_config(spec)
    fam = Surround(cfg, seed)
    if need_detector:
        from visual_runner.measure import Detector
        det = Detector(threads or spec["execute"]["threads"])
        model = det.model
    else:
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large
        det, model = None, ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    block = model.backbone.features[0]
    se_mods = [(n, m) for n, m in block[:-1].named_modules() if isinstance(m, SqueezeExcitation)]
    if [n for n, _ in se_mods] != spec["se"]["paths"]:
        raise SystemExit(f"upstream SE modules {[n for n, _ in se_mods]} differ from se.paths")
    planner = Planner(spec, ids.checkpoint_identity(), ids.preprocess_identity(model), cfg, seed,
                      ids.sha256_file(RESEARCH / "visual_runner/families.py"))
    return det, se_mods, planner, fam


def schema(spec, planner):
    from shared_exec.plan import expand_readouts
    return {"experiments": {e["name"]: {"kind": e["kind"], "readouts": expand_readouts(e), "taps": e.get("taps", []),
                                        "natural_taps": e.get("natural_taps", []),
                                        "patch_routes": e.get("patch_routes", {})} for e in spec["experiment"]},
            "taps": planner.taps, "se_sets": planner.se_sets, "readout_formulas": "shared_exec.readouts v1",
            "shard_format": 1}


def manifest(spec, planner, split, ids_, cells, plans, prov):
    sch = schema(spec, planner)
    m = {"plan_id": spec["plan"]["id"], "plan_version": spec["plan"]["version"], "spec_path": rel(spec["_path"]),
         "spec_sha256": ids.sha256_file(spec["_path"]), "schema": sch, "schema_sha256": ids.digest(sch, 64),
         "code_sha256": code_hashes(), "checkpoint": planner.ckpt, "preprocess": planner.pre,
         "stimulus": {"source": spec["stimulus"]["source_protocol"], "sha256": spec["stimulus"]["source_sha256"],
                      "surround_cfg_sha256": planner.cfg_hash},
         "split": split, "split_provenance": prov, "sealed": SEALED, "image_ids": list(ids_), "cells": cells,
         "image_plan_sha256": {str(p["image_id"]): p["hash"] for p in plans}}
    m["manifest_sha256"] = ids.digest({k: v for k, v in m.items()}, 64)
    return m


class RunStore:
    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.shards = self.dir / "shards"

    def open(self, man):
        self.shards.mkdir(parents=True, exist_ok=True)
        self._lock = (self.dir / ".lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is using {rel(self.dir)}")
        m = self.dir / "manifest.json"
        if m.exists():
            old = json.loads(m.read_text())
            if old.get("manifest_sha256") != man["manifest_sha256"]:
                diff = sorted(k for k in old.keys() | man.keys() if old.get(k) != man.get(k))
                raise SystemExit(f"resume refused: manifest differs ({diff}); use a fresh --tag")
        else:
            tmp = m.with_suffix(".tmp")
            tmp.write_text(json.dumps(man, indent=1) + "\n")
            tmp.replace(m)
        self.man = man

    def header(self, iid):
        return {"image_id": int(iid), "manifest_sha256": self.man["manifest_sha256"],
                "schema_sha256": self.man["schema_sha256"], "image_plan_sha256": self.man["image_plan_sha256"][str(iid)]}

    def done(self, iid):
        p = self.shards / f"image_{iid}.json.gz"
        if not p.exists():
            return False
        with gzip.open(p, "rt") as fh:
            got = json.load(fh)["header"]
        if got != self.header(iid):
            raise SystemExit(f"incompatible shard {rel(p)}: header {got} != expected {self.header(iid)}; use a fresh --tag")
        return True

    def write(self, iid, payload, vectors):
        payload = {"header": self.header(iid), **payload}
        tmp = self.shards / f"image_{iid}.json.gz.tmp"
        with gzip.open(tmp, "wt") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        vtmp = self.shards / f"image_{iid}.tmp.npz"
        np.savez_compressed(vtmp, **vectors)
        vtmp.replace(self.shards / f"image_{iid}.npz")
        tmp.replace(self.shards / f"image_{iid}.json.gz")


def read_run(run_dir, require_complete=True):
    d = Path(run_dir)
    man = json.loads((d / "manifest.json").read_text())
    want = {f"image_{i}.json.gz" for i in man["image_ids"]}
    have = {p.name for p in (d / "shards").glob("image_*.json.gz")}
    if require_complete and want != have:
        raise SystemExit(f"coverage check failed in {rel(d)}: {len(want - have)} missing, {len(have - want)} extra "
                         f"(e.g. {sorted(want - have)[:3]} / {sorted(have - want)[:3]})")
    payloads = []
    for iid in man["image_ids"]:
        p = d / "shards" / f"image_{iid}.json.gz"
        if not p.exists():
            continue
        with gzip.open(p, "rt") as fh:
            pl = json.load(fh)
        h = pl["header"]
        if (h["manifest_sha256"] != man["manifest_sha256"] or h["schema_sha256"] != man["schema_sha256"]
                or h["image_plan_sha256"] != man["image_plan_sha256"][str(iid)] or h["image_id"] != iid):
            raise SystemExit(f"shard {rel(p)} does not match the manifest")
        payloads.append(pl)
    return man, payloads


def storage_bytes(run_dir):
    return sum(p.stat().st_size for p in Path(run_dir).rglob("*") if p.is_file())
