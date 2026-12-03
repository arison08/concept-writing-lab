"""Prospective fresh-image transfer of the six-channel replay and block 1 ReLU switching (24/48 px, gate 229).

Question: on previously unused COCO val2017 images, do stem [1, 3, 14, 15] plus block 1 [3, 15] recover most of the
phase-prediction gain, and do positions where block 1's depthwise ReLU switches still carry most of the pair's gain?

Stimulus, cells, contrasts and phase grid are the overlapping 24/48 px pair of phase_early_channels (copied from the
validation_new_v1 manifest). Predictions use only the control and the isolated arms, and are sealed to disk per cell
before any joint arm is rendered. The joint arm's pre-ReLU6 gate is the target.

Conditions (the masked ones share the partial stem: additive stem with channels [1, 3, 14, 15] exact):
  additive            both sites additive
  stem_only           partial stem, block 1 depthwise additive
  pair_switch         partial stem, block 1 [3, 15] exact only at switching positions
  pair_nonswitch      partial stem, block 1 [3, 15] exact only at non-switching positions
  pair_full           partial stem, block 1 [3, 15] exact everywhere (the compact six-channel replay)
  native              partial stem, native block 1
  full                full stem restoration (invariant: must equal the joint gate)
  pair_rest_switch, pair_rest_nonswitch, native_decomposed   descriptive and check conditions
Switch criterion (unchanged from phase_switch_replay.py): a position switches when the ReLU states [z > 0] of the
depthwise conv + BN preactivations of the control, the two isolated arms (native stems) and the superposed partial
stem are not all equal. Masks apply over the whole map.

Commands (fish, repository root):
  audit    --tag T                          records only: 46 eligible [500:1500] images by exposure and split metadata
  smoke    --tag smoke_T                    discovery image 2431 (used before, outside reserved splits), all 4 cells
  freeze   --audit A --smoke S --tag T      pin images, stimulus, model, code, mask rule, scoring and decision rule
  measure  --frozen F                       seal predictions, then forward joint arms; resumable by image
  score    --frozen F                       endpoints, paired image-bootstrap intervals, verdict and report
"""
import argparse
import csv
import datetime
import hashlib
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
import torchvision

import input72_newimage_test as audit_tools
import phase_combined_replay as combined
import phase_early_channels as early
import phase_switch_replay as switch_replay
from phase_engine import store
from phase_engine.device import make_detector
from phase_engine.taps import hooks_left

PREFIX = "phase_fresh_transfer"
SCRIPT = Path(__file__).resolve()
RULE = store.RESEARCH / "phase_protocols" / "phase_fresh_transfer_rule.toml"
STIMULUS_SOURCE = store.RUNS / "phase_early_channels__validation__new_v1"
FAR_BACKGROUND = store.AUDIT / "far_background_cues_pilot.json"
INPUT72_FROZEN = store.AUDIT / "input72_newimage" / "frozen__v1.json"
PIXEL_WIDTH_AUDITS = store.AUDIT / "pixel_width_group"
CHECKPOINT = Path(torch.hub.get_dir()) / "checkpoints" / "ssdlite320_mobilenet_v3_large_coco-a79551df.pth"
REUSED = ["phase_early_channels.py", "phase_combined_replay.py", "phase_switch_replay.py", "phase_block2.py",
          "phase_circuit_search.py", "input72_newimage_test.py", "rome_fresh_confirm.py", "far_background_cues.py"]

# Choices fixed before the audit.
CANDIDATE = (500, 1500)             # original held-out detector test; per-image exposure is checked by the scan
N_IMAGES = 46
BOUNDARY_SLICE = (2900, 3000)       # far-background discovery and validation halves live here
EXTRA_SCAN_DIRS = ["lm_understand-logs", ".agents", ".claude", ".codex"]
SMOKE_IMAGE = 2431                  # far-background discovery image; earlier smokes ran 24/48 px on it
CHUNK, BATCH = 10, 8                # downstream continuations and detector forwards per GPU batch

STEM, PAIR = combined.STEM, combined.BLOCK1
MODULE = {"additive": ("block1", []), "native": ("stem", STEM), "full": ("stem", list(range(16)))}
MASKED = ("stem_only", "pair_switch", "pair_nonswitch", "pair_full", "pair_rest_switch", "pair_rest_nonswitch",
          "native_decomposed")
CHECK_KEYS = ("full_vs_joint", "mask_all_true_vs_partial_gate_pair", "mask_all_false_vs_partial_gate_none",
              "native_decomposed_vs_native")


# ------------------------------------------------------------------------------------------------ identity
def rel(path):
    return store.rel(Path(path).resolve())


def write_new(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{rel(path)} exists; use a fresh --tag")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(path)


def load_rule():
    with RULE.open("rb") as fh:
        return tomllib.load(fh)["rule"]


def identity(proto):
    return {**early.identity(proto), "runner_sha256": store.sha256(SCRIPT),
            "reused_sha256": {name: store.sha256(store.RESEARCH / name) for name in REUSED},
            "rule": rel(RULE), "rule_sha256": store.sha256(RULE),
            "checkpoint": CHECKPOINT.name, "checkpoint_sha256": store.sha256(CHECKPOINT),
            "torch": torch.__version__, "torchvision": torchvision.__version__}


def require_identity(saved, proto, what):
    current = identity(proto)
    stale = sorted(k for k in current if current[k] != saved.get(k))
    if stale:
        raise SystemExit(f"Changed since the {what}: {stale}")


def design(proto, rule):
    """Everything the measurement depends on besides the images. Used identically by smoke and freeze."""
    man = json.loads((STIMULUS_SOURCE / "manifest.json").read_text())
    pair, = man["stimulus"]["pairs"]
    if sorted((pair["a"]["period"], pair["b"]["period"])) != [24, 48] or man["stage"] != "measure_new":
        raise SystemExit("Stimulus source is not the 24/48 px overlapping pair")
    grid = early.grid_for(man["stimulus"], man["phases"], pair)
    bound = early.clip_bound(grid)
    if bound > 0.5:
        raise SystemExit(f"Stimulus can clip: {bound}")
    return json.loads(json.dumps({                      # JSON-normal, so saved and rebuilt designs compare equal
        "stimulus_source": rel(STIMULUS_SOURCE),
        "stimulus_source_manifest_sha256": store.sha256(STIMULUS_SOURCE / "manifest.json"),
        "stimulus": man["stimulus"], "phases": man["phases"], "cells": man["cells"],
        "condition_ids": [c["id"] for c in grid["grid"]], "clip_bound": bound,
        "stem": STEM, "pair": PAIR, "module_conditions": MODULE,
        "masked_conditions": {name: switch_replay.CONDITIONS[name] for name in MASKED},
        "switch_criterion": "a position switches when the ReLU states [z > 0] of the block 1 depthwise conv + BN "
                            "preactivations of the control, the two isolated arms (native stems) and the superposed "
                            "partial stem are not all equal; masks apply over the whole map",
        "window": "switching summaries use positions inside the gate cell's convolutional receptive field at block 1 "
                  "(squeeze-excitation excluded) whose 7 x 7 input footprint touches the aperture support",
        "batch": BATCH, "state_chunk": CHUNK, "tolerance": rule["invariant_tolerance"],
        "score": {"bootstrap_reps": proto["score"]["bootstrap_reps"],
                  "bootstrap_seed": proto["score"]["bootstrap_seed"], "interval": rule["interval"]},
    })), grid


# ------------------------------------------------------------------------------------------------ audit
def scan_supplement(valid, pool):
    """Hits the shared scanner cannot see: top-level repository files and integer ID arrays inside .npz files."""
    from rome_fresh_confirm import COUNT_KEY, ID_KEY, TEXT_ID
    per_file, n_files = {}, {"top_level_text": 0, "npz": 0}
    for f in sorted(store.REPO.iterdir()):
        if not f.is_file() or Path(f.name).suffix not in audit_tools.TEXT_SUFFIXES:
            continue
        data = f.read_bytes()
        n_files["top_level_text"] += 1
        found = ({int(t) for t in set(audit_tools.BROAD.findall(data))}
                 | {int(m) for m in TEXT_ID.findall(data.decode("utf-8", errors="replace"))}) & valid
        if found & pool:
            per_file[rel(f)] = {"broad_or_strict": sorted(found & pool)}
    roots = [store.REPO / r for r in audit_tools.SCAN_ROOTS] + [p for p in audit_tools.EXTRA_ROOTS if p.exists()]
    for root in roots:
        for f in sorted(root.rglob("*.npz")):
            if ".venv" in f.parts or ".git" in f.parts:
                continue
            n_files["npz"] += 1
            with np.load(f, allow_pickle=False) as z:
                found = set()
                for k in z.files:
                    if ID_KEY.search(k) and not COUNT_KEY.search(k) and z[k].dtype.kind in "iu":
                        found |= {int(x) for x in np.unique(z[k])}
            found &= valid & pool
            if found:
                key = rel(f) if f.is_relative_to(store.REPO) else str(f)
                per_file[key] = {"npz_id_arrays": sorted(found)}
    return per_file, n_files


def exposure_scan(valid, pool, skip):
    """Shared text scanner (strict, broad and file-name rules) plus the supplement. `skip` paths are this study's own
    audit outputs."""
    audit_tools.OUT = skip[0]
    audit_tools.EXTRA_ROOTS = list(dict.fromkeys(
        list(audit_tools.EXTRA_ROOTS) + [store.REPO / d for d in EXTRA_SCAN_DIRS if (store.REPO / d).exists()]))
    per_file, coverage = audit_tools.scan(valid, pool)
    extra, counts = scan_supplement(valid, pool)
    per_file.update(extra)
    for path in skip:
        per_file.pop(rel(path), None)
    coverage.update(supplement=counts, roots=[str(r) for r in coverage["roots"]])
    hits = {}
    for f, h in per_file.items():
        for found in h.values():
            for iid in found:
                hits.setdefault(iid, set()).add(f)
    return per_file, hits, coverage


def known_exclusions(pos):
    """Explicit ID lists from earlier studies and splits, checked in addition to the scan."""
    split = json.loads(FAR_BACKGROUND.read_text())
    boundary = set(split["discovery_images"]) | set(split["validation_images"])
    if any(not BOUNDARY_SLICE[0] <= pos[i] < BOUNDARY_SLICE[1] for i in boundary):
        raise SystemExit("Far-background images are not all inside the boundary pilot slice")
    frozen = json.loads(INPUT72_FROZEN.read_text())
    if audit_tools.ids_sha(frozen["image_ids"]) != frozen["image_ids_sha256"]:
        raise SystemExit("input72_newimage frozen list does not match its hash")
    pixel = set()
    for f in sorted(PIXEL_WIDTH_AUDITS.glob("audit__*.json")):
        pixel |= set(json.loads(f.read_text())["image_ids"])
    runs = set()
    for m in sorted(store.RUNS.glob("*/manifest.json")):
        try:
            runs |= {int(i) for i in json.loads(m.read_text()).get("image_ids") or []}
        except (ValueError, TypeError):
            continue
    return {"far_background_discovery_and_validation": boundary,
            "input72_newimage_frozen_v1": set(frozen["image_ids"]),
            "pixel_width_group_audits": pixel, "phase_run_manifests": runs}


def cmd_audit(args):
    out = store.RUNS / f"{PREFIX}__audit__{args.tag}.json"
    md = out.with_suffix(".md")
    if out.exists() or md.exists():
        raise SystemExit(f"{rel(out)} exists; use a fresh --tag")
    coco = audit_tools.load_coco()
    ids, pos, shuffle = audit_tools.slice_map(coco)
    if not (shuffle["confirmation_slice_sha_matches"] and shuffle["sealed_slice_sha_matches"]):
        raise SystemExit(f"Slice order does not reproduce the recorded hashes: {shuffle}")
    a, b = CANDIDATE
    pool_order = ids[a:b]
    pool, valid = set(pool_order), set(ids)
    explicit = known_exclusions(pos)
    per_file, hits, coverage = exposure_scan(valid, pool, [out, md])
    chosen, rejected = [], []
    for iid in pool_order:
        reasons = sorted(k for k, s in explicit.items() if iid in s)
        if iid in hits:
            reasons.append("record_hit")
        if not (audit_tools.COCO_ROOT / "val2017" / coco.imgs[iid]["file_name"]).exists():
            reasons.append("missing_file")
        if reasons:
            rejected.append({"image_id": iid, "position": pos[iid], "reasons": reasons,
                             "files": sorted(hits.get(iid, ()))[:5]})
            continue
        chosen.append(iid)
        if len(chosen) == N_IMAGES:
            break
    if len(chosen) < N_IMAGES:
        raise SystemExit(f"Only {len(chosen)} eligible images in [{a}:{b}]")
    last = pos[chosen[-1]]
    pool_hits = sorted(hits)
    rec = {
        "candidate_slice": list(CANDIDATE), "slice_roles": {f"[{x}:{y}]": r for (x, y), r in
                                                            audit_tools.SLICE_ROLES.items()},
        "shuffle_checks": shuffle,
        "sealed": "[4000:5000] positions excluded by construction; its IDs are hashed in memory to verify the order "
                  "and never written; no image opened. [1500:2500] (audit reserve), [2900:3000] (boundary pilot, "
                  "including the far-background discovery and unscored validation halves) and every other registered "
                  "slice lie outside the candidate positions.",
        "selection_rule": f"first {N_IMAGES} IDs of [{a}:{b}] in the project's shuffle order with no explicit "
                          "exclusion, no strict, broad, file-name or npz-array hit in any scanned record, and a local "
                          "image file",
        "explicit_exclusion_sizes": {k: len(v) for k, v in explicit.items()},
        "explicit_exclusions_in_candidate_slice": {k: sorted(v & pool) for k, v in explicit.items()},
        "pool_ids_with_record_hits": pool_hits, "files_with_pool_hits": len(per_file),
        "files_by_pool_hits": sorted(((f, sum(len(v) for v in h.values())) for f, h in per_file.items()),
                                     key=lambda x: -x[1])[:60],
        "scan": coverage, "scanned_positions": [a, last], "rejected_before_n": rejected,
        "image_ids": chosen, "image_ids_sha256": audit_tools.ids_sha(chosen),
        "positions": [pos[i] for i in chosen], "images_opened": 0,
        "exposure": {
            "slice_level": audit_tools.SLICE_ROLES[CANDIDATE] + ". Those runs pushed every image of the slice "
                           "through the unedited and edited detectors and saved only aggregate AP.",
            "later_new_image_draws": "input72_newimage (100 IDs) and pixel_width_group (100 IDs) drew from the same "
                                     "slice; both lists are excluded explicitly and by the scan.",
            "pending_heldout_scoring": "Box-edit and small-object protocols name [500:1500] as their held-out set "
                                       "with scoring pending. This test fits nothing to these images and chooses "
                                       "no edit; it measures channel 229's gate under grating stimuli.",
            "checkpoint": "torchvision SSDLite320_MobileNet_V3_Large COCO_V1, trained on train2017; val2017 is its "
                          "standard evaluation set.",
            "this_study": "No phase stimulus, channel restoration or ReLU-switching replay has been run on these "
                          "images, by the scan."},
        "audit_covers": "Text-like files (including gzip) under " + ", ".join(coverage["roots"]) + ", top-level "
                        "repository files, and integer ID-keyed arrays in .npz files, with the strict rule of "
                        "rome_fresh_confirm, a broad standalone-integer rule and file names. Not covered: .pt "
                        "checkpoints, raster images, PDFs, EPUB and DOCX archives, conversation transcripts outside "
                        "the repository, other machines, runs that saved only aggregate AP, and how torchvision "
                        "chose the checkpoint.",
    }
    write_new(out, rec)
    reasons = {}
    for r in rejected:
        for k in r["reasons"]:
            reasons[k] = reasons.get(k, 0) + 1
    lines = [f"# Image audit for the fresh-image phase transfer ({args.tag})", "",
             f"- Candidate slice [{a}:{b}], scanned in shuffle order through position {last}. Slice order reproduces "
             f"the recorded hashes (confirmation {shuffle['confirmation_slice_sha_matches']}, sealed "
             f"{shuffle['sealed_slice_sha_matches']}). [4000:5000] stays sealed.",
             f"- Explicit exclusion lists: " + ", ".join(f"{k} {len(v)}" for k, v in explicit.items()) + ".",
             f"- Scan: {coverage['text_files_scanned']} text files, {coverage['supplement']['npz']} npz files, "
             f"{coverage['supplement']['top_level_text']} top-level files; unreadable {len(coverage['unreadable'])}. "
             f"{len(per_file)} files mention {len(pool_hits)} IDs of the candidate slice.",
             f"- Rejected before reaching {N_IMAGES}: {len(rejected)} ({reasons}).",
             f"- Chosen: {N_IMAGES} IDs, SHA-256 {rec['image_ids_sha256']}.", "",
             "## Final image IDs", "", ", ".join(map(str, chosen)), "", "## Exposure", ""]
    lines += [f"- **{k.replace('_', ' ')}**: {v}" for k, v in rec["exposure"].items()]
    lines += ["", "## What the audit covers", "", rec["audit_covers"], "",
              "## Files that mention candidate-slice IDs (top 60)", "", "| File | IDs |", "|---|---:|"]
    lines += [f"| `{f}` | {n} |" for f, n in rec["files_by_pool_hits"]] + [""]
    md.write_text("\n".join(lines))
    print(json.dumps({k: rec[k] for k in ("shuffle_checks", "explicit_exclusion_sizes", "files_with_pool_hits",
                                          "image_ids_sha256", "scanned_positions")}, indent=1))
    print(f"Rejected before {N_IMAGES}: {reasons}")
    print(f"Saved {rel(out)} and {rel(md)}")


# ------------------------------------------------------------------------------------------------ measurement
def measure_cell(det, sites, grid, ctx, cell, tol):
    variants = {early.setkey(site, ch): (site, ch) for site, ch in MODULE.values()}
    pc, (ctrl, maps, state) = early.predict_cell(det, sites, grid, ctx, cell, variants, BATCH)
    for arm in pc["arms"]:
        arm.pop("mag")
        arm["pred"] = {name: arm["pred"][early.setkey(*MODULE[name])] for name in MODULE}
    h, base = sites.state(state, "stem", STEM), state["base_dw"]
    exact = torch.cat([sites.dw(p) for p in h.split(sites.chunk)])
    shape, pixels = tuple(base.shape[-2:]), ctx["raw"].shape[-1]
    if shape != (pixels // 2, pixels // 2):
        raise SystemExit("Block 1 map is not half the input size")
    bounds, _ = switch_replay.conv_window(sites, cell, shape)
    window = switch_replay.window_mask(bounds, shape, base.device)
    drive = switch_replay.driven_mask(grid["fam"], cell, pixels, base.device)
    switch, checks, stats = switch_replay.switching(sites, grid, maps, h, base, exact, window, drive)
    values = {name: switch_replay.gate_with(sites, h, base, exact, switch, switch_replay.CONDITIONS[name], cell)
              for name in MASKED}
    everywhere = torch.ones_like(switch)
    probe = {"pair": "switch"}
    checks["mask_all_true_vs_partial_gate_pair"] = float((
        switch_replay.gate_with(sites, h, base, exact, everywhere, probe, cell)
        - combined.partial_gate(sites, state, PAIR, cell)).abs().max())
    checks["mask_all_false_vs_partial_gate_none"] = float((
        switch_replay.gate_with(sites, h, base, exact, ~everywhere, probe, cell)
        - combined.partial_gate(sites, state, [], cell)).abs().max())
    del state, maps, h, base, exact, switch, everywhere
    for name, v in values.items():
        for arm, value in zip(pc["arms"], v.tolist(), strict=True):
            arm["pred"][name] = store.f32(value)
    checks["native_decomposed_vs_native"] = max(abs(a["pred"]["native_decomposed"] - a["pred"]["native"])
                                                for a in pc["arms"])
    for j, arm in enumerate(pc["arms"]):
        arm["switch"] = {"driven": stats["driven"][j].tolist(),
                         "energy_switch": [store.f32(x) for x in stats["energy_switch"][j]],
                         "energy_on": [store.f32(x) for x in stats["energy_on"][j]],
                         "patterns": {str(c): stats["patterns"][j, k].tolist() for k, c in enumerate(PAIR)}}
    pc.update(window=bounds, n_window=int(window.sum()), n_driven=int((window & drive).sum()),
              driven_outside_window=int((drive & ~window).sum()), checks=checks)
    return pc, ctrl


def measure_image(det, sites, grid, iid, cells, run, frozen_sha, tol):
    ctx = {"image_id": iid, "raw": det.hinge.fb.image_tensor(det.model, det.coco, iid), "cache": {}}
    out = []
    for cell in cells:
        t0 = time.monotonic()
        pc, ctrl = measure_cell(det, sites, grid, ctx, tuple(cell), tol)
        payload = {"image_id": iid, "cell": list(cell), "frozen_sha256": frozen_sha, "iso": pc["iso"],
                   "arms": [{"id": a["id"], "pred": a["pred"], "switch": a["switch"]} for a in pc["arms"]],
                   "inputs": "control and isolated arms only; sealed before any joint arm is rendered"}
        pfile, psha = run.seal_predictions(iid, cell, payload)
        t_sealed = time.monotonic()
        joints = [early.unclipped(grid["fam"].compose(ctrl, tuple(cell), [grid["fields"][c["a_key"]],
                                                                         grid["fields"][c["b_key"]]]))
                  for c in grid["grid"]]
        t_joint = time.monotonic()
        gates = det.forward(joints, BATCH)["gate"][:, cell[0], cell[1]].tolist()
        for arm, g in zip(pc["arms"], gates, strict=True):
            arm["target"] = store.f32(g)
        pc["checks"]["full_vs_joint"] = max(abs(a["pred"]["full"] - a["target"]) for a in pc["arms"])
        bad = {k: pc["checks"][k] for k in CHECK_KEYS if pc["checks"][k] > tol}
        if bad or not t_sealed <= t_joint or hooks_left(det.model):
            raise SystemExit(f"Measurement check failed for image {iid} cell {cell}: {bad or pc['checks']}")
        pc.update(predictions_file=pfile, predictions_sha256=psha, seconds=round(time.monotonic() - t0, 2))
        out.append(pc)
    return {"image_id": iid, "cells": out}


@torch.inference_mode()
def run_measurement(run_dir, manifest, grid, ids, cells, frozen_sha, tol):
    run = early.open_run(run_dir, manifest)
    if all(run.done(iid) for iid in ids):
        return run
    det = make_detector(early.load()["measure"]["threads"], "cuda")
    early.execution()
    sites = early.Sites(det, CHUNK)
    for index, iid in enumerate(ids, 1):
        if run.done(iid):
            continue
        t0 = time.monotonic()
        shard = measure_image(det, sites, grid, iid, cells, run, frozen_sha, tol)
        run.write_shard(iid, shard)
        worst = max(c["checks"]["full_vs_joint"] for c in shard["cells"])
        print(f"[{index}/{len(ids)}] image {iid}: full stem vs joint {worst:.2e}, "
              f"{time.monotonic() - t0:.1f}s", flush=True)
    return run


# ------------------------------------------------------------------------------------------------ scoring
def load_shards(run_dir, ids, cells):
    man, shards = early.load_measured(run_dir)           # verifies sealed predictions (V4)
    if man["image_ids"] != ids:
        raise SystemExit("Measured images differ from the freeze")
    for sh in shards:
        if [c["cell"] for c in sh["cells"]] != cells or any(len(c["arms"]) != 50 for c in sh["cells"]):
            raise SystemExit(f"Incomplete grid for image {sh['image_id']}")       # V5
    return man, shards


def score_shards(shards, design_rec, rule):
    rows = switch_replay.collect(shards)
    cfg = design_rec["score"]
    scorer = early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], cfg["interval"])
    m = {name: scorer.mse(name) for name in rows[0]["pred"]}
    tol = rule["invariant_tolerance"]
    worst = {k: max(c["checks"][k] for sh in shards for c in sh["cells"]) for k in shards[0]["cells"][0]["checks"]}
    validity = {"V1_full_vs_joint": worst["full_vs_joint"] <= tol,
                "V2_masks": max(worst["mask_all_true_vs_partial_gate_pair"],
                                worst["mask_all_false_vs_partial_gate_none"]) <= tol,
                "V3_native_decomposed": worst["native_decomposed_vs_native"] <= tol,
                "V4_sealed_predictions": True, "V5_complete": True}

    def est(values):
        return dict(zip(("mean", "ci"), scorer.mean_ci(values)))

    full_gain = est(m["additive"] - m["full"])
    pair_gain = est(m["stem_only"] - m["pair_full"])
    informative = {"I1_full_stem_gain": bool(full_gain["ci"][0] > 0 and full_gain["mean"]
                                             >= rule["min_full_gain_fraction"] * m["additive"].mean()),
                   "I2_pair_gain": bool(pair_gain["ci"][0] > 0)}
    h1 = scorer.stats(m["pair_full"], m["additive"], m["full"])
    h2 = scorer.stats(m["pair_switch"], m["stem_only"], m["pair_full"])
    h3 = est(m["pair_nonswitch"] - m["pair_switch"])
    tests = {"H1_compact_fraction": {"estimate": h1["fraction"], "ci": h1["fraction_ci"],
                                     "bar": rule["compact_fraction_lower"]},
             "H2_switch_fraction": {"estimate": h2["fraction"], "ci": h2["fraction_ci"],
                                    "bar": rule["switch_fraction_lower"]},
             "H3_nonswitch_minus_switch_mse": {"estimate": h3["mean"], "ci": h3["ci"],
                                               "bar": rule["switch_minus_nonswitch_lower"]}}
    for name, t in tests.items():
        t["pass"] = bool(t["ci"] is not None and (t["ci"][0] > t["bar"] if name.startswith("H3")
                                                  else t["ci"][0] >= t["bar"]))
    if not all(validity.values()):
        verdict = "invalid: " + ", ".join(k for k, v in validity.items() if not v)
    elif not all(informative.values()):
        verdict = "uninformative: " + ", ".join(k for k, v in informative.items() if not v)
    elif all(t["pass"] for t in tests.values()):
        verdict = "transfers"
    else:
        verdict = "fails: " + ", ".join(k for k, t in tests.items() if not t["pass"])
    gain = {k: m["stem_only"] - m[k] for k in ("pair_full", "pair_switch", "pair_nonswitch")}
    summary, frac, e_sw, e_on = switch_replay.switching_summary(rows, scorer)
    compact, detailed, association = switch_replay.phase_profile(rows, scorer, frac, e_sw, e_on)
    result = {
        "images": len(scorer.ids), "arms": len(rows), "interval": cfg["interval"], "verdict": verdict,
        "validity": validity, "checks_worst": worst, "informative": informative,
        "full_stem_gain": full_gain, "pair_gain": pair_gain, "tests": tests,
        "mse": {k: est(v) for k, v in m.items()},
        "r2": {k: dict(zip(("point", "ci"), scorer.r2(v))) for k, v in m.items()},
        "fraction_of_full_stem_gain": {k: scorer.stats(m[k], m["additive"], m["full"])
                                       for k in ("stem_only", "pair_switch", "pair_nonswitch", "pair_full",
                                                 "native")},
        "fraction_of_pair_gain": {k: scorer.stats(m[k], m["stem_only"], m["pair_full"])
                                  for k in ("pair_switch", "pair_nonswitch", "native")},
        "pair_partition_interaction": est(gain["pair_full"] - gain["pair_switch"] - gain["pair_nonswitch"]),
        "gap_to_native_closed": {k: scorer.stats(m[k], m["pair_full"], m["native"])
                                 for k in ("pair_rest_switch", "pair_rest_nonswitch")},
        "switching": summary, "phase_association": association, "phase_profile": compact,
    }
    return result, detailed


def write_score(run_dir, result, detailed, smoke):
    text = json.dumps(result, indent=2) + "\n"
    path = run_dir / "score.json"
    if path.exists() and path.read_text() != text and not smoke:
        raise SystemExit(f"{rel(path)} exists with different content")
    path.write_text(text)
    with (run_dir / "phase_profile.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed[0]))
        writer.writeheader()
        writer.writerows(detailed)
    (run_dir / "report.md").write_text(report(result, smoke))


def report(r, smoke):
    fmt, fci = switch_replay.fmt, switch_replay.fci
    pct = round(r["interval"] * 100, 1)
    lines = [f"# Fresh-image transfer of the six-channel replay and block 1 switching{' (SMOKE)' if smoke else ''}",
             "", f"{r['images']} images, {r['arms']} arms, overlapping 24/48 px pair, channel 229 pre-ReLU6 gate. "
             f"Image-weighted phase-centered MSE; {pct}% paired image bootstraps.", "",
             f"**Verdict: {r['verdict']}**", "", "| test | estimate | interval | bar | pass |", "|---|---|---|---|---|"]
    for k, t in r["tests"].items():
        lines.append(f"| {k} | {fmt(t['estimate'])} | {fci(t['ci'])} | {t['bar']} | {t['pass']} |")
    lines += ["", "Validity: " + ", ".join(f"{k} {v}" for k, v in r["validity"].items()) + ". Informative: "
              + ", ".join(f"{k} {v}" for k, v in r["informative"].items()) + ".", "",
              "| check | worst |", "|---|---|"] + [f"| {k} | {fmt(v)} |" for k, v in r["checks_worst"].items()]
    lines += ["", "## Raw MSE", "", "| condition | MSE | R² | fraction of full-stem gain |", "|---|---|---|---|"]
    for k, v in r["mse"].items():
        fs = r["fraction_of_full_stem_gain"].get(k)
        lines.append(f"| {k} | {fmt(v['mean'])} {fci(v['ci'])} | {fmt(r['r2'][k]['point'])} | "
                     f"{fmt(fs['fraction']) + ' ' + fci(fs['fraction_ci']) if fs else ''} |")
    lines += ["", "## Pair gain and the remaining gap (descriptive)", "", "| quantity | estimate |", "|---|---|"]
    for k, v in r["fraction_of_pair_gain"].items():
        lines.append(f"| {k} fraction of pair gain | {fmt(v['fraction'])} {fci(v['fraction_ci'])} |")
    x = r["pair_partition_interaction"]
    lines.append(f"| pair gain minus switch and non-switch gains | {fmt(x['mean'])} {fci(x['ci'])} |")
    for k, v in r["gap_to_native_closed"].items():
        lines.append(f"| {k} fraction of pair → native gap | {fmt(v['fraction'])} {fci(v['fraction_ci'])} |")
    lines += ["", "## Switching in the driven window", "",
              "| channels | switching fraction | correction energy at switching positions |", "|---|---|---|"]
    for k in ("3", "15", "pair", "rest"):
        s = r["switching"][k]
        lines.append(f"| {k} | {fmt(s['switching_fraction_driven']['mean'])} "
                     f"{fci(s['switching_fraction_driven']['ci'])} | "
                     f"{fmt(s['correction_energy_share_switching']['mean'])} "
                     f"{fci(s['correction_energy_share_switching']['ci'])} |")
    lines += ["", "## Phase profile (pooled over phase A and cells)", "",
              "| contrast | rel8 | switch 3 | switch 15 | energy share | stem_only | switch | nonswitch | pair | native "
              "| switch recovered |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for b in r["phase_profile"]:
        lines.append(" | ".join(["", str(b["contrast"]), str(b["rel8"])] + [fmt(b[k], 3) for k in (
            "switch_frac_3", "switch_frac_15", "pair_energy_share_switching", "sq_stem_only", "sq_pair_switch",
            "sq_pair_nonswitch", "sq_pair_full", "sq_native", "switch_recovered")] + [""]).strip())
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ commands
def cmd_smoke(args):
    if not args.tag.startswith("smoke"):
        raise SystemExit("Smoke tags start with 'smoke'")
    proto, rule = early.load(), load_rule()
    rec, grid = design(proto, rule)
    run_dir = store.RUNS / f"{PREFIX}__{args.tag}"
    manifest = {**identity(proto), "stage": "smoke", "smoke": True, "image_ids": [SMOKE_IMAGE],
                "image_note": "far-background discovery image; earlier smokes measured 24/48 px on it",
                "design": rec}
    run = run_measurement(run_dir, manifest, grid, [SMOKE_IMAGE], rec["cells"], "smoke", rec["tolerance"])
    del run
    _, shards = load_shards(run_dir, [SMOKE_IMAGE], rec["cells"])
    result, detailed = score_shards(shards, rec, rule)
    write_score(run_dir, result, detailed, smoke=True)
    cells = shards[0]["cells"]
    summary = {"image": SMOKE_IMAGE, "cells": len(cells), "arms": sum(len(c["arms"]) for c in cells),
               "checks_worst": result["checks_worst"], "validity": result["validity"],
               "seconds_per_cell": [c["seconds"] for c in cells],
               "passed": all(result["validity"].values()) and result["checks_worst"]["all_off_correction"] == 0
               and result["checks_worst"]["undriven_switching_positions"] == 0,
               "identity": identity(proto),
               "design_sha256": hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()}
    (run_dir / "smoke.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("checks_worst", "validity", "seconds_per_cell", "passed")}, indent=1))
    print(f"Saved {rel(run_dir)}")
    if not summary["passed"]:
        raise SystemExit("Smoke failed")


def cmd_freeze(args):
    proto, rule = early.load(), load_rule()
    out = store.RUNS / f"{PREFIX}__frozen__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{rel(out)} exists; use a fresh --tag")
    audit_path = Path(args.audit).resolve()
    audit = json.loads(audit_path.read_text())
    ids = audit["image_ids"]
    if audit_tools.ids_sha(ids) != audit["image_ids_sha256"] or len(ids) != N_IMAGES or len(set(ids)) != N_IMAGES:
        raise SystemExit("Audit image list is inconsistent")
    smoke_dir = Path(args.smoke).resolve()
    smoke = json.loads((smoke_dir / "smoke.json").read_text())
    if not smoke["passed"]:
        raise SystemExit("Smoke did not pass")
    require_identity(smoke["identity"], proto, "smoke")
    coco = audit_tools.load_coco()
    all_ids, pos, shuffle = audit_tools.slice_map(coco)
    if not (shuffle["confirmation_slice_sha_matches"] and shuffle["sealed_slice_sha_matches"]):
        raise SystemExit("Slice order does not reproduce the recorded hashes")
    if any(not CANDIDATE[0] <= pos[i] < CANDIDATE[1] for i in ids):
        raise SystemExit("An audited image lies outside the candidate slice")
    explicit = known_exclusions(pos)
    overlap = {k: sorted(set(ids) & v) for k, v in explicit.items() if set(ids) & v}
    _, hits, coverage = exposure_scan(set(all_ids), set(ids), [audit_path, audit_path.with_suffix(".md")])
    if overlap or hits:
        raise SystemExit(f"Audited images were exposed after the audit: {overlap} {sorted(hits)}")
    rec, _ = design(proto, rule)
    frozen = {
        **identity(proto), "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "audit": rel(audit_path), "audit_sha256": store.sha256(audit_path),
        "audit_md_sha256": store.sha256(audit_path.with_suffix(".md")),
        "smoke": rel(smoke_dir), "smoke_sha256": store.sha256(smoke_dir / "smoke.json"),
        "image_ids": ids, "image_ids_sha256": audit["image_ids_sha256"], "positions": [pos[i] for i in ids],
        "freeze_rescan": {"text_files_scanned": coverage["text_files_scanned"], "supplement": coverage["supplement"],
                          "hits": 0},
        "design": rec, "rule_text": RULE.read_text(), "rule_values": rule,
        "measure_dir": rel(store.RUNS / f"{PREFIX}__measure__{args.tag}"),
    }
    write_new(out, frozen)
    print(f"Frozen {rel(out)}: {len(ids)} images, rescan hits 0, rule {rel(RULE)}")


def load_frozen(path, proto):
    path = Path(path).resolve()
    frozen = json.loads(path.read_text())
    require_identity(frozen, proto, "freeze")
    rec, _ = design(proto, load_rule())
    if rec != frozen["design"] or RULE.read_text() != frozen["rule_text"]:
        raise SystemExit("Design or rule differs from the freeze")
    if store.sha256(store.REPO / frozen["audit"]) != frozen["audit_sha256"]:
        raise SystemExit("Audit changed after the freeze")
    return path, frozen


def cmd_measure(args):
    proto = early.load()
    path, frozen = load_frozen(args.frozen, proto)
    rec = frozen["design"]
    _, grid = design(proto, load_rule())
    if [c["id"] for c in grid["grid"]] != rec["condition_ids"]:
        raise SystemExit("Stimulus conditions differ from the freeze")
    manifest = {**identity(proto), "stage": "measure", "smoke": False, "frozen": rel(path),
                "frozen_sha256": store.sha256(path), "image_ids": frozen["image_ids"], "design": rec}
    run_measurement(store.REPO / frozen["measure_dir"], manifest, grid, frozen["image_ids"], rec["cells"],
                    store.sha256(path), rec["tolerance"])
    print(f"Measured {frozen['measure_dir']}")


def cmd_score(args):
    proto = early.load()
    path, frozen = load_frozen(args.frozen, proto)
    run_dir = store.REPO / frozen["measure_dir"]
    man, shards = load_shards(run_dir, frozen["image_ids"], frozen["design"]["cells"])
    if man["frozen_sha256"] != store.sha256(path):
        raise SystemExit("Measurement used a different freeze")
    result, detailed = score_shards(shards, frozen["design"], frozen["rule_values"])
    write_score(run_dir, result, detailed, smoke=False)
    print(json.dumps({k: result[k] for k in ("verdict", "tests", "validity", "informative")}, indent=1))
    print(f"Saved {rel(run_dir / 'score.json')}, report.md and phase_profile.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "smoke"):
        sub.add_parser(name).add_argument("--tag", required=True)
    p = sub.add_parser("freeze")
    for flag in ("--audit", "--smoke", "--tag"):
        p.add_argument(flag, required=True)
    for name in ("measure", "score"):
        sub.add_parser(name).add_argument("--frozen", required=True)
    args = parser.parse_args()
    {"audit": cmd_audit, "smoke": cmd_smoke, "freeze": cmd_freeze, "measure": cmd_measure,
     "score": cmd_score}[args.command](args)


if __name__ == "__main__":
    main()
