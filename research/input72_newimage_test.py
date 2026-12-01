"""Frozen new-image test: do the measured contributions of the fixed eight-channel shortlist account for input 72's
natural-versus-shuffle type-5 width change on images never used in this study?

This is a channel-accounting test on measured activations, not a pixel-to-width forecast.

Steps (run in order; every step refuses to overwrite and checks the previous step's hashes)
  audit   --tag T                    records only: choose a disjoint, locally available image group, scan every saved
                                     record for its IDs, document exposure; opens no image
  parity  --tag T                    records only: the scorer used here reproduces input72_width_shortlist eval__v2
  smoke   --tag T                    two already-used discovery images: pixel gate, stimulus regeneration against the
                                     saved width-channel smoke, gain provenance, patch geometry, width reconstruction;
                                     refuses while the b9 grid evaluation runs
  freeze  --audit A --smoke S --parity P --tag T
  gate    --frozen F                 pixel only, resumable per image
  measure --frozen F                 detector, resumable per image; requires a passed gate
  score   --frozen F                 once

Reused unchanged: natural_surround_headroom_gate.assess (shared-headroom rule, 64 draws, 0.06 fed-RMS floor),
natural_surround_width_channels.pixels / cell_test (input-72 3x3 swap with fixed SE gains, 672-channel accounting),
input72_width_shortlist_eval.predictions / score (reciprocal-mean error, LOIO image-weighted median, sign agreement).
"""
import argparse
import contextlib
import gzip
import hashlib
import io
import json
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve()
OUT = REPO / "research/audit/input72_newimage"
GUIDE = REPO / "research/spatial_trace_protocols/input72_newimage_test.md"
COCO_ROOT = Path.home() / "data/coco"
ROME = REPO / "research/audit/rome_fresh_manifest_v1.json"
SPLIT = REPO / "research/audit/far_background_cues_pilot.json"
EVAL_V2 = REPO / "research/audit/input72_width_shortlist/eval__v2.json"
SAVED_V1 = REPO / "research/audit/natural_surround_runs/headroom_width_channels__v1"
SMOKE_CHANNELS = REPO / "research/audit/natural_surround_runs/headroom_width_channels__smoke_v1"
SMOKE_ROUTES = REPO / "research/audit/natural_surround_runs/headroom_width_routes__smoke_v1"
FINE3 = REPO / "research/audit/spatial_trace_runs/input53_surround_trace__trace_discovery__fine3_v1"
REUSED = ["research/natural_surround_headroom_gate.py", "research/natural_surround_pixel_gate.py",
          "research/natural_surround_controls.py", "research/natural_surround_width_channels.py",
          "research/input72_width_shortlist_eval.py", "research/block89_transfer.py",
          "research/block4_relu_interaction.py", "research/visual_runner/families.py",
          "research/visual_runner/measure.py", "research/far_background_cues.py",
          "research/spatial_trace_runner/measure.py", "research/spatial_trace_runner/hooks.py",
          "research/se_gain_runner/gains.py", "research/spatial_trace_protocols/block89_transfer.toml"]

# Audit choices, fixed before scanning.
CANDIDATE_SLICE = (500, 1500)        # original held-out detector test: AP-level evaluations only
N_IMAGES = 100
SEALED = (4000, 5000)
SLICE_ROLES = {
    (0, 500): "detector tuning, channel ranking, intervention calibration, ROME tuning",
    (500, 1500): "original held-out detector test (baseline AP; AP of the channel-146 x1.5 edit; CPU AP rerun)",
    (1500, 2500): "independent audit reserve (AP rechecks; ablation of a ranked list containing 6 shortlist channels)",
    (2500, 2600): "fixed-anchor group ablation of channels 255, 229, 43, 173",
    (2600, 2700): "occlusion and patching pilot", (2700, 2800): "height-donor pilot",
    (2800, 2900): "foreground cue discovery/validation",
    (2900, 3000): "boundary pilot: the 46 discovery and 46 validation images of this surround study",
    (3000, 3200): "fresh test of the regression shortlist (joint 53/72 swaps)",
    (3200, 4000): "ROME confirmation", (4000, 5000): "SEALED: fitted rank-one edit evaluation"}
SCAN_ROOTS = ["research", "detector", "comparison", "tracking", "harness", "notes", "skills", "breakout_replication"]
EXTRA_ROOTS = [Path.home() / "Projects/weight-space-programming"]
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".md", ".csv", ".log", ".toml", ".py", ".yaml", ".yml", ".tsv",
                 ".html", ".svg", ".sh", ".css", ".ipynb", ""}
BROAD = re.compile(rb"(?<![\w.\-])\d{1,6}(?![\w.])")
NAME_ID = re.compile(r"(?:image|img)[_\-]?(\d{1,6})", re.I)

# Frozen comparison (unchanged from eval__v2 except that it is now prespecified).
BARS = {"cell_pass_fraction": 0.9, "min_images": 40, "min_cells": 250, "reconstruction": 1e-5}
DECISION = ("The shortlist passes only if the upper bound of each paired 95% image-bootstrap MAE difference is below "
            "0: shortlist - control, shortlist - zero, shortlist - constant (direction-specific, image-weighted median "
            "fitted leaving out the entire scored image). All three must pass (intersection-union; no multiplicity "
            "correction). Otherwise it fails. MAE per cell is the mean of the two directions' absolute errors, then "
            "averaged within image and across images. Sign agreement (|x| < 0.05 is zero) and the largest misses are "
            "secondary.")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def write_json(path, obj):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"{rel(path)} exists; use a fresh --tag")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str) + "\n")
    tmp.replace(path)


def code_hashes():
    return {p: sha(REPO / p) for p in REUSED} | {rel(SCRIPT): sha(SCRIPT)}


def b9_active():
    out = subprocess.run(["pgrep", "-af", "b9_flip_predictor.py evaluate"], capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if "pgrep" not in l]


# ------------------------------------------------------------------------------------------------ audit
def load_coco():
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))


def slice_map(coco):
    """The project's slice order. Only position lookups and hashes leave this function; sealed IDs are not stored."""
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    rome = json.loads(ROME.read_text())
    a, b = rome["split"]["slice"] if "slice" in rome["split"] else (3200, 4000)
    checks = {"confirmation_slice_sha_matches": ids_sha(ids[a:b]) == rome["split"]["sha256"],
              "sealed_slice_sha_matches": ids_sha(ids[SEALED[0]:SEALED[1]])
              == rome["reserved_for_fitted_edit_evaluation"]["sha256"],
              "n_val2017": len(ids)}
    pos = {iid: k for k, iid in enumerate(ids)}
    return ids, pos, checks


def walk_ids(obj, hits, id_key, count_key):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if id_key.search(str(k)) and not count_key.search(str(k)):
                stack = [v]
                while stack:
                    x = stack.pop()
                    if isinstance(x, bool):
                        continue
                    if isinstance(x, int):
                        hits.add(x)
                    elif isinstance(x, list):
                        stack.extend(x)
            walk_ids(v, hits, id_key, count_key)
    elif isinstance(obj, list):
        for x in obj:
            walk_ids(x, hits, id_key, count_key)


def scan(valid, pool):
    """Strict rule (rome_fresh_confirm's JSON-key and text rules, extended to gzip), broad rule (any standalone
    integer that is a val2017 ID, in any text or gzip text), and file names. Returns per-file hits in `pool`."""
    from rome_fresh_confirm import COUNT_KEY, ID_KEY, TEXT_ID
    roots = [REPO / r for r in SCAN_ROOTS] + [p for p in EXTRA_ROOTS if p.exists()]
    per_file, skipped, unreadable, n_text, any_valid = {}, {}, [], 0, set()
    for root in roots:
        for f in sorted(root.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts or ".venv" in f.parts or ".git" in f.parts:
                continue
            if f.is_relative_to(OUT) or f.name.endswith(".tmp"):
                continue
            name = f.name[:-3] if f.name.endswith(".gz") else f.name
            suffix = Path(name).suffix
            strict, broad = set(), set()
            names = {int(m) for m in NAME_ID.findall(str(f))} & valid
            if suffix in TEXT_SUFFIXES:
                try:
                    data = gzip.open(f).read() if f.name.endswith(".gz") else f.read_bytes()
                except (OSError, EOFError) as e:
                    unreadable.append(f"{f}: {e}")
                    continue
                n_text += 1
                broad = {int(t) for t in set(BROAD.findall(data))} & valid
                text = data.decode("utf-8", errors="replace")
                if suffix in (".json", ".jsonl"):
                    try:
                        objs = [json.loads(text)] if suffix == ".json" else [json.loads(l) for l in text.splitlines() if l.strip()]
                        for o in objs:
                            walk_ids(o, strict, ID_KEY, COUNT_KEY)
                    except json.JSONDecodeError as e:
                        unreadable.append(f"{f}: {e}")
                else:
                    strict = {int(m) for m in TEXT_ID.findall(text)}
                strict &= valid
            else:
                skipped[suffix or "(none)"] = skipped.get(suffix or "(none)", 0) + 1
            any_valid |= strict | broad | names
            hit = {"strict": sorted(strict & pool), "broad": sorted(broad & pool), "name": sorted(names & pool)}
            if any(hit.values()):
                per_file[str(f) if not f.is_relative_to(REPO) else rel(f)] = hit
    return per_file, {"roots": [str(r) for r in roots], "text_files_scanned": n_text, "binary_or_other_skipped": skipped,
                      "unreadable": unreadable, "valid_ids_seen_anywhere": len(any_valid)}


def cmd_audit(args):
    out = OUT / f"audit__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{rel(out)} exists")
    coco = load_coco()
    ids, pos, shuffle_checks = slice_map(coco)
    if not (shuffle_checks["confirmation_slice_sha_matches"] and shuffle_checks["sealed_slice_sha_matches"]):
        raise SystemExit(f"slice order does not reproduce the recorded hashes: {shuffle_checks}")
    split = json.loads(SPLIT.read_text())
    scored = sorted(split["validation_images"])
    discovery = sorted(split["discovery_images"])
    a, b = CANDIDATE_SLICE
    pool_order = ids[a:b]
    pool = set(pool_order)
    valid = set(ids)
    used_positions = sorted({pos[i] for i in scored + discovery})
    per_file, coverage = scan(valid, pool)
    hits = {}
    for f, h in per_file.items():
        for rule, found in h.items():
            for i in found:
                hits.setdefault(i, {}).setdefault(rule, []).append(f)
    chosen, rejected = [], {"exposure_hit": 0, "missing_file": 0}
    for iid in pool_order:
        if iid in hits:
            rejected["exposure_hit"] += 1
            continue
        if not (COCO_ROOT / "val2017" / coco.imgs[iid]["file_name"]).exists():
            rejected["missing_file"] += 1
            continue
        chosen.append(iid)
        if len(chosen) == N_IMAGES:
            break
    if len(chosen) < N_IMAGES:
        raise SystemExit(f"only {len(chosen)} clean images in {CANDIDATE_SLICE}; stopping before measurement")
    files_by_hits = sorted(((f, sum(len(v) for v in h.values())) for f, h in per_file.items()), key=lambda x: -x[1])
    rec = {
        "candidate_slice": list(CANDIDATE_SLICE), "slice_role": SLICE_ROLES[CANDIDATE_SLICE],
        "slice_roles": {f"[{a}:{b}]": r for (a, b), r in SLICE_ROLES.items()}, "shuffle_checks": shuffle_checks,
        "sealed": f"[{SEALED[0]}:{SEALED[1]}] positions excluded by construction; its IDs are hashed in memory to verify "
                  "the order and never written; no image opened",
        "previously_scored_positions": [used_positions[0], used_positions[-1]], "previously_scored_count": len(used_positions),
        "previously_scored_overlap": sorted(set(chosen) & set(scored + discovery)),
        "scan": coverage, "files_with_pool_hits": len(per_file), "pool_ids_with_hits": len(hits),
        "files_by_pool_hits": files_by_hits[:40], "rejected_before_n": rejected,
        "selection_rule": f"first {N_IMAGES} IDs of [{a}:{b}] in shuffle order with no strict, broad or file-name hit "
                          "in any scanned record and a local image file",
        "image_ids": chosen, "image_ids_sha256": ids_sha(chosen),
        "image_files_present": True, "images_opened": 0,
        "exposure": {
            "slice_level": SLICE_ROLES[CANDIDATE_SLICE] + ". Those runs ran every image of the slice through the "
                           "detector and saved only aggregate AP, so per-image records do not exist for them.",
            "checkpoint": "torchvision SSDLite320_MobileNet_V3_Large COCO_V1 was trained on COCO train2017; val2017 is "
                          "its standard evaluation set and may have informed the published checkpoint choice. No "
                          "val2017 image was used to train it.",
            "dissection_and_fine_tune": "Dissection used a 5,000-image train2017 subset and the comparison fine-tune "
                                        "used train2017 images; COCO train and val IDs are disjoint.",
            "this_study": "No surround stimulus, SE clamp, activation patch or width readout has been run on these "
                          "images, by the scan below."},
        "audit_covers": "Text-like files (incl. gzip) under " + ", ".join(SCAN_ROOTS) + " and "
                        + ", ".join(str(p) for p in EXTRA_ROOTS) + ", with the strict rule of rome_fresh_confirm, a "
                        "broad standalone-integer rule and file names, including HTML, SVG, shell, CSS and "
                        "extensionless files. It does not cover binary arrays (npz, pt, raster images, PDFs, EPUB "
                        "archives), runs whose per-image records were never saved (the AP evaluations), other "
                        "machines, or how torchvision chose the checkpoint.",
    }
    write_json(out, rec)
    md = [f"# Image audit for the input 72 new-image test ({args.tag})", "",
          f"Candidate slice [{a}:{b}]: {SLICE_ROLES[CANDIDATE_SLICE]}.", "",
          f"- Slice order reproduces the recorded hashes: confirmation {shuffle_checks['confirmation_slice_sha_matches']}, "
          f"sealed {shuffle_checks['sealed_slice_sha_matches']}. [4000:5000] stays sealed: positions excluded by construction, "
          "IDs never written, no image opened.",
          f"- The 92 boundary-pilot images (46 scored + 46 discovery) sit at positions {used_positions[0]}–{used_positions[-1]}, "
          f"outside the candidate slice; overlap with the chosen group: {rec['previously_scored_overlap'] or 'none'}.",
          f"- Scan: {coverage['text_files_scanned']} text files; skipped binaries by type {coverage['binary_or_other_skipped']}; "
          f"unreadable {len(coverage['unreadable'])}. {len(per_file)} files mention {len(hits)} IDs of the candidate slice "
          f"(any rule); those IDs were rejected.",
          f"- Chosen: first {N_IMAGES} clean IDs in shuffle order (rejected before reaching {N_IMAGES}: {rejected}). "
          f"SHA-256 of the list {rec['image_ids_sha256'][:16]}.", "",
          "## Exposure", ""] + [f"- **{k.replace('_', ' ')}**: {v}" for k, v in rec["exposure"].items()] + [
          "", "## What the audit covers", "", rec["audit_covers"], "",
          "## Files that mention candidate-slice IDs (top 40 by count)", "", "| File | IDs |", "|---|---:|"] + [
          f"| `{f}` | {n} |" for f, n in files_by_hits[:40]] + [""]
    out.with_suffix(".md").write_text("\n".join(md))
    print(json.dumps({k: rec[k] for k in ("shuffle_checks", "files_with_pool_hits", "pool_ids_with_hits",
                                           "rejected_before_n", "image_ids_sha256")}, indent=1))
    print(rel(out))


# ------------------------------------------------------------------------------------------------ records and scoring
def load_rows(run_dir, ids=None):
    """Shards in the width-channels format -> rows for input72_width_shortlist_eval."""
    import input72_width_shortlist_eval as E
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "manifest.json").read_text())
    rows = []
    for iid in ids or man["image_ids"]:
        p = run_dir / "shards" / f"image_{iid}.json.gz"
        if not p.exists():
            continue
        with gzip.open(p, "rt") as fh:
            payload = json.load(fh)
        for u in payload["units"]:
            rows.append({"image_id": payload["image_id"], "cell": tuple(u["cell"]), "error": u["error"],
                         "v": {d: np.asarray(u["channels"][E.KEY[d]], dtype=np.float64) for d in E.DIRS},
                         "y": {d: float(u["width"][E.KEY[d]]) for d in E.DIRS}})
    return rows


def score_rows(rows):
    import input72_width_shortlist_eval as E
    lists = E.frozen_lists()
    recon = max(abs(r["v"][d].sum() - r["y"][d]) for r in rows for d in E.DIRS)
    E.predictions(rows, lists)
    res = E.score(rows)
    diffs = {k: res["primary_differences"][k] for k in ("shortlist-control", "shortlist-zero", "shortlist-constant")}
    verdict = {k: v["ci95"][1] < 0 for k, v in diffs.items()}
    return {"lists": {"shortlist": lists[0], "control": lists[1]}, "reconstruction_max_abs": recon,
            "images": len({r["image_id"] for r in rows}), "cells": len(rows), "results": res,
            "decision": {"each_upper_below_zero": verdict, "pass": all(verdict.values())}}


def cmd_parity(args):
    """Records only: this scorer reproduces eval__v2 on the saved v1 records."""
    import input72_width_shortlist_eval as E
    out = OUT / f"parity__{args.tag}.json"
    ref = json.loads(EVAL_V2.read_text())
    rows = load_rows(SAVED_V1)
    got = score_rows(rows)
    same = json.loads(json.dumps(got["results"])) == ref["results"]
    rec = {"reference": rel(EVAL_V2), "reference_sha256": sha(EVAL_V2), "records": rel(SAVED_V1),
           "results_identical": same, "cells": got["cells"], "images": got["images"],
           "reconstruction_max_abs": got["reconstruction_max_abs"], "decision_on_reference_records": got["decision"],
           "scorer_sha256": sha(REPO / "research/input72_width_shortlist_eval.py"), "script_sha256": sha(SCRIPT),
           "pass": bool(same and got["cells"] == 333 and got["images"] == 46 and got["reconstruction_max_abs"] <= BARS["reconstruction"])}
    write_json(out, rec)
    print(json.dumps({k: rec[k] for k in ("results_identical", "cells", "images", "reconstruction_max_abs",
                                           "decision_on_reference_records", "pass")}, indent=1))


# ------------------------------------------------------------------------------------------------ measurement
def detector_env():
    import block89_transfer as transfer
    proto, trace, ctx, grid, keys = transfer.setup(2)
    return proto, trace, ctx, grid


def gain_and_geometry(ctx, batches, cell, saved_gains=None):
    """Gain provenance and the exact footprint of the input-72 swap, outside the reused accounting."""
    import torch
    from block4_relu_interaction import replay
    from spatial_trace_runner import measure
    from visual_runner.measure import Detector
    gains = {}
    for name, imgs in batches.items():
        _, gh, _ = measure.forward(ctx, imgs, [{} for _ in range(4)])
        gains[name] = {n: gh.computed[n][0].clone() for n in ctx.names}
    chk = {"ctrl_gain_nat_vs_shuf_batch": max(float((gains["nat"][n] - gains["shuf"][n]).abs().max()) for n in ctx.names)}
    if saved_gains is not None:
        chk["ctrl_gain_vs_saved"] = max(float(np.abs(gains["nat"][n].numpy() - saved_gains[n]).max()) for n in ctx.names)
    clamp = [gains["nat"]] * 4
    outs = {n: replay(ctx, imgs, clamp)[0] for n, imgs in batches.items()}     # asserts applied gains == clamp
    chk["ctrl_center_arms_identical"] = max(float((outs["nat"][k][:2] - outs["shuf"][k][:2]).abs().max())
                                            for k in ("x", "reg", "cls"))
    ys, xs = Detector.window(cell)
    inside = torch.zeros_like(outs["nat"]["x"][0], dtype=torch.bool)
    inside[72, ys, xs] = True
    worst_out, worst_in, size = 0.0, 0.0, int(inside.sum())
    for recipient, donor in (("shuf", "nat"), ("nat", "shuf")):
        for i in (2, 3):
            base, target = outs[recipient]["x"][i], outs[donor]["x"][i]
            combo = Detector.patch(base, target, cell, [72])
            worst_out = max(worst_out, float((combo - base)[~inside].abs().max()))
            worst_in = max(worst_in, float((combo - target)[inside].abs().max()))
    chk |= {"patch_window_positions": size, "patch_outside_changed": worst_out, "patch_inside_vs_donor": worst_in,
            "patch_window_rows_cols": [[ys.start, ys.stop - 1], [xs.start, xs.stop - 1]]}
    chk["pass"] = bool(chk["ctrl_gain_nat_vs_shuf_batch"] == 0 and chk.get("ctrl_gain_vs_saved", 0.0) == 0
                       and chk["ctrl_center_arms_identical"] == 0 and size == 9 and worst_out == 0 and worst_in == 0)
    return chk


def measure_image(env, iid, rows, refs=None, saved_gains=None):
    import natural_surround_width_channels as W
    proto, trace, ctx, grid = env
    import torch
    with torch.no_grad():
        raw = ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid)
        image = {"image_id": iid, "raw": raw, "cache": {}}
        units = []
        for row in rows:
            cell = tuple(row["cell"])
            row = json.loads(json.dumps(row))
            batches = W.pixels(grid, image, cell, row, proto["protocol"]["seed"])     # asserts pixel stats replay
            ref = (refs or {}).get(cell)
            rec = W.cell_test(ctx, batches, cell, ref)                                 # asserts reconstruction < 1e-5
            rec["image_id"], rec["cell"] = iid, list(cell)
            rec["checks"] = gain_and_geometry(ctx, batches, cell, (saved_gains or {}).get(cell))
            rec["checks"]["reconstruction_max_abs"] = max(
                abs(sum(rec["channels"][k]) - rec["width"][k]) for k in ("nat", "shuf"))
            rec["checks"]["pass"] &= rec["checks"]["reconstruction_max_abs"] <= BARS["reconstruction"]
            units.append(rec)
    return units


def cmd_smoke(args):
    if active := b9_active():
        raise SystemExit("the b9 grid evaluation is running; records-only steps only:\n" + "\n".join(active))
    import natural_surround_controls as controls
    from natural_surround_headroom_gate import assess
    from spatial_trace_runner import store
    root = OUT / f"smoke__{args.tag}"
    if root.exists():
        raise SystemExit(f"{rel(root)} exists")
    env = detector_env()
    proto, trace, ctx, grid = env
    ids = store.split_ids(trace, "discovery")[0][:2]
    saved_man = json.loads((SMOKE_CHANNELS / "manifest.json").read_text())
    if saved_man["image_ids"] != ids:
        raise SystemExit("saved width-channel smoke covers different images")
    _, route_payloads, _ = store.read_run(SMOKE_ROUTES)
    saved = {r["image_id"]: r for r in load_rows(SMOKE_CHANNELS)}
    saved_rows = {(r["image_id"], r["cell"]): r for r in load_rows(SMOKE_CHANNELS)}
    units, gate_rows = [], []
    t0 = time.monotonic()
    for iid in ids:
        raw = ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid)
        image = {"image_id": iid, "raw": raw, "cache": {}}
        rows = [json.loads(json.dumps(assess({"grid": grid, "b89": proto}, image, tuple(c)))) for c in trace["units"]["cells"]]
        gate_rows += rows
        refs = {tuple(u["cell"]): u for p in route_payloads for u in p["units"] if u["image_id"] == iid}
        with np.load(FINE3 / "shards" / f"image_{iid}.npz") as z:
            saved_gains = {tuple(c): {n: z[f"r{c[0]}c{c[1]}|gain|ctrl|{n}"] for n in ctx.names}
                           for c in trace["units"]["cells"]}
        units += measure_image(env, iid, [r for r in rows if r["accepted"] is not None], refs, saved_gains)
        print(f"image {iid}: {sum(r['accepted'] is not None for r in rows)} accepted cells, {time.monotonic() - t0:.0f}s",
              flush=True)
    import input72_width_shortlist_eval as E
    regen = []
    for u in units:
        s = saved_rows.get((u["image_id"], tuple(u["cell"])))
        if s is None:
            regen.append(None)
            continue
        regen.append(max(max(float(np.abs(np.asarray(u["channels"][E.KEY[d]]) - s["v"][d]).max()),
                             abs(u["width"][E.KEY[d]] - s["y"][d])) for d in E.DIRS))
    root.mkdir(parents=True)
    (root / "shards").mkdir()
    for iid in ids:
        with gzip.open(root / "shards" / f"image_{iid}.json.gz", "wt") as fh:
            json.dump({"image_id": iid, "units": [u for u in units if u["image_id"] == iid]}, fh)
    (root / "manifest.json").write_text(json.dumps({"image_ids": ids, "smoke": True}, indent=1))
    scored = score_rows(load_rows(root))
    summary = {
        "images": ids, "gate_cells": len(gate_rows), "gate_accepted": sum(r["accepted"] is not None for r in gate_rows),
        "measured_cells": len(units), "saved_smoke_cells": len(saved_rows),
        "cells_match_saved_smoke": sorted((u["image_id"], tuple(u["cell"])) for u in units) == sorted(saved_rows),
        "regeneration_vs_saved_smoke_max_abs": max((x for x in regen if x is not None), default=None),
        "reconstruction_max_abs": max(u["checks"]["reconstruction_max_abs"] for u in units),
        "producer_error_max": max(u["error"] for u in units),
        "ctrl_gain_vs_saved_fine3_max_abs": max(u["checks"]["ctrl_gain_vs_saved"] for u in units),
        "ctrl_gain_nat_vs_shuf_max_abs": max(u["checks"]["ctrl_gain_nat_vs_shuf_batch"] for u in units),
        "ctrl_center_arms_identical_max_abs": max(u["checks"]["ctrl_center_arms_identical"] for u in units),
        "patch_outside_changed_max": max(u["checks"]["patch_outside_changed"] for u in units),
        "patch_inside_vs_donor_max": max(u["checks"]["patch_inside_vs_donor"] for u in units),
        "patch_window_positions": sorted({u["checks"]["patch_window_positions"] for u in units}),
        "scorer_runs_on_smoke": {"cells": scored["cells"], "reconstruction_max_abs": scored["reconstruction_max_abs"]},
        "seconds": round(time.monotonic() - t0, 1)}
    summary["pass"] = bool(all(u["checks"]["pass"] for u in units) and summary["cells_match_saved_smoke"]
                           and summary["regeneration_vs_saved_smoke_max_abs"] == 0
                           and summary["reconstruction_max_abs"] <= BARS["reconstruction"])
    rec = {"summary": summary, "code_sha256": code_hashes(), "gate_rows": gate_rows, "units": units}
    (root / "smoke.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    (root / "report.md").write_text(smoke_markdown(summary))
    print(json.dumps(summary, indent=1))


def smoke_markdown(s):
    return "\n".join([
        "# Input 72 new-image test: detector smoke", "",
        f"Two already-used discovery images {s['images']}. Pixel gate rerun with the frozen rule, then the reused "
        "input-72 swap and 672-channel accounting. Nothing here is a result about new images.", "",
        f"- Pixel gate: {s['gate_accepted']}/{s['gate_cells']} cells accepted; measured {s['measured_cells']}; the "
        f"accepted set equals the saved width-channel smoke's cells: {s['cells_match_saved_smoke']}.",
        f"- Stimulus regeneration: channel vectors and widths vs `headroom_width_channels__smoke_v1`, max |Δ| "
        f"{s['regeneration_vs_saved_smoke_max_abs']}. The reused `pixels()` also asserts every pixel statistic, and "
        "`cell_test()` compares widths with the saved width-route smoke readouts.",
        f"- Gain provenance: control gains vs the saved fine-trace control gains {s['ctrl_gain_vs_saved_fine3_max_abs']}; "
        f"natural vs shuffle batch control gains {s['ctrl_gain_nat_vs_shuf_max_abs']}; applied gains equal the clamp in "
        f"every forward (asserted); control and centre arms identical across textures {s['ctrl_center_arms_identical_max_abs']}.",
        f"- Patch geometry: window positions {s['patch_window_positions']} (input 72 only, 3×3); outside the window "
        f"changed by {s['patch_outside_changed_max']}; inside vs donor {s['patch_inside_vs_donor_max']}.",
        f"- Width reconstruction (672-channel sum vs measured change): max {s['reconstruction_max_abs']:.2e}, bar 1e-5.",
        f"- The frozen scorer ran on these {s['scorer_runs_on_smoke']['cells']} cells; parity with the saved scorer is "
        "checked separately on all 333 saved cells (`parity`).",
        f"- **{'PASSED' if s['pass'] else 'FAILED'}** in {s['seconds']} s.", ""])


def cmd_freeze(args):
    out = OUT / f"frozen__{args.tag}.json"
    audit, smoke, parity = (json.loads(Path(p).read_text()) for p in (args.audit, Path(args.smoke) / "smoke.json", args.parity))
    if not smoke["summary"]["pass"] or not parity["pass"]:
        raise SystemExit("smoke or parity did not pass")
    if smoke["code_sha256"] != code_hashes():
        raise SystemExit("code changed since the smoke; rerun it with a fresh tag")
    import natural_surround_controls as controls
    import natural_surround_headroom_gate as G
    import input72_width_shortlist_eval as E
    from natural_surround_pixel_gate import BUDGET
    trace_cells = [[5, 5], [5, 14], [14, 5], [14, 14], [8, 8], [8, 11], [11, 8], [11, 11]]
    rec = {"question": "Do the measured contributions of the fixed eight-channel shortlist account for input 72's "
                       "natural-versus-shuffle type-5 width change on new images? A channel-accounting test on measured "
                       "activations; a pixel-to-width forecast is a separate experiment.",
           "image_ids": audit["image_ids"], "image_ids_sha256": ids_sha(audit["image_ids"]),
           "audit": rel(args.audit), "audit_sha256": sha(args.audit), "cells": trace_cells,
           "gate": {"rule": "natural_surround_headroom_gate.assess: match unclipped RMS, one shared RGB headroom scale "
                            "over S and CS for both textures", "retry_budget": BUDGET, "min_fed_annulus_rms": G.MIN_RMS,
                    "scale_safety": G.SAFETY, "pixel_bars": controls.CONFIG["bars"], "contrast": controls.CONFIG["contrast"]},
           "bars": BARS, "lists": dict(zip(("shortlist", "control"), E.frozen_lists())),
           "comparison": {"swap": "input 72's 3x3 window at the final projection input, S and CS arms, both reciprocal "
                                  "directions, ctrl and C unchanged", "gains": "all five SE gain vectors fixed to the "
                                  "matched control's natural values for all four arms",
                          "readout": "type-5 width at level 0, the cell's anchor; 672 post-ReLU6 contributions times the "
                                     "fixed width readout", "orientation": "natural minus shuffle",
                          "zero_band": E.ZERO_BAND, "bootstrap": {"reps": E.REPS, "seed": E.SEED}},
           "decision": DECISION, "smoke": rel(args.smoke), "smoke_sha256": sha(Path(args.smoke) / "smoke.json"),
           "parity": rel(args.parity), "parity_sha256": sha(args.parity), "code_sha256": code_hashes(),
           "guide_sha256": sha(GUIDE), "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_json(out, rec)
    print(f"frozen {rel(out)} sha256 {sha(out)}; no new image opened")


def frozen_ok(path):
    fz = json.loads(Path(path).read_text())
    if fz["code_sha256"] != code_hashes():
        raise SystemExit("code changed since freeze")
    return fz, sha(path)


def cmd_gate(args):
    import natural_surround_controls as controls
    from natural_surround_headroom_gate import assess
    from spatial_trace_runner import store
    fz, fsha = frozen_ok(args.frozen)
    env = controls.pixel_env()
    st = store.RunStore(OUT / f"gate__{Path(args.frozen).stem.split('__')[-1]}")
    st.open({"frozen_sha256": fsha, "image_ids": fz["image_ids"], "cells": fz["cells"], "detector_forwards": 0})
    try:
        for k, iid in enumerate(fz["image_ids"], 1):
            if st.done(iid):
                continue
            image = env["load"](iid)
            rows = [json.loads(json.dumps(assess(env, image, tuple(c)))) for c in fz["cells"]]
            st.write(iid, {"image_id": iid, "rows": rows}, {})
            print(f"[{k}/{len(fz['image_ids'])}] {iid}: {sum(r['accepted'] is not None for r in rows)}/8", flush=True)
    finally:
        st.close()
    _, payloads, _ = store.read_run(st.dir)
    if len(payloads) == len(fz["image_ids"]) and not (st.dir / "result.json").exists():
        rows = [r for p in payloads for r in p["rows"]]
        acc = [r for r in rows if r["accepted"] is not None]
        imgs = len({r["image_id"] for r in acc})
        frac = len(acc) / len(rows)
        stops = {}
        for r in rows:
            if r["accepted"] is None:
                stops[r.get("stop", "?")] = stops.get(r.get("stop", "?"), 0) + 1
        res = {"cells": len(rows), "accepted": len(acc), "pass_fraction": frac, "images_with_eligible_cells": imgs,
               "rejected_by_reason": stops,
               "bars": {"pass_fraction": frac >= BARS["cell_pass_fraction"], "images": imgs >= BARS["min_images"],
                        "cells": len(acc) >= BARS["min_cells"]}}
        res["passed"] = all(res["bars"].values())
        write_json(st.dir / "result.json", {"frozen_sha256": fsha, "shards_sha256": store.shard_hashes(st.dir),
                                            "summary": res})
        print(json.dumps(res, indent=1))
        if not res["passed"]:
            print("GATE FAILED: stop before detector measurement")


def cmd_measure(args):
    if active := b9_active():
        raise SystemExit("the b9 grid evaluation is running:\n" + "\n".join(active))
    from spatial_trace_runner import store
    fz, fsha = frozen_ok(args.frozen)
    tag = Path(args.frozen).stem.split("__")[-1]
    gdir = OUT / f"gate__{tag}"
    gres = json.loads((gdir / "result.json").read_text())
    if gres["frozen_sha256"] != fsha or gres["shards_sha256"] != store.shard_hashes(gdir) or not gres["summary"]["passed"]:
        raise SystemExit("pixel gate missing, changed or failed; no detector measurement")
    _, payloads, _ = store.read_run(gdir)
    accepted = {p["image_id"]: [r for r in p["rows"] if r["accepted"] is not None] for p in payloads}
    env = detector_env()
    st = store.RunStore(OUT / f"measure__{tag}")
    st.open({"frozen_sha256": fsha, "gate_result_sha256": sha(gdir / "result.json"), "image_ids": fz["image_ids"],
             "shortlist": fz["lists"]["shortlist"], "magnitude_control": fz["lists"]["control"]})
    try:
        for k, iid in enumerate(fz["image_ids"], 1):
            if st.done(iid):
                continue
            t0 = time.monotonic()
            units = measure_image(env, iid, accepted.get(iid, []))
            st.write(iid, {"image_id": iid, "units": units}, {})
            bad = [u["cell"] for u in units if not u["checks"]["pass"]]
            print(f"[{k}/{len(fz['image_ids'])}] {iid}: {len(units)} cells in {time.monotonic() - t0:.1f}s"
                  + (f"; CHECKS FAILED at {bad}" if bad else "; checks pass"), flush=True)
    finally:
        st.close()


def cmd_score(args):
    from spatial_trace_runner import store
    fz, fsha = frozen_ok(args.frozen)
    tag = Path(args.frozen).stem.split("__")[-1]
    gdir, mdir = OUT / f"gate__{tag}", OUT / f"measure__{tag}"
    out = OUT / f"score__{tag}.json"
    if out.exists():
        raise SystemExit("scored already; scoring runs once")
    _, gp, _ = store.read_run(gdir)
    planned = {(r["image_id"], tuple(r["cell"])) for p in gp for r in p["rows"] if r["accepted"] is not None}
    _, mp, _ = store.read_run(mdir)
    if len(mp) != len(fz["image_ids"]):
        raise SystemExit(f"{len(mp)}/{len(fz['image_ids'])} images measured")
    units = [u for p in mp for u in p["units"]]
    if {(u["image_id"], tuple(u["cell"])) for u in units} != planned or len(units) != len(planned):
        raise SystemExit("measured cells differ from the gate's accepted cells")
    if not all(u["checks"]["pass"] for u in units):
        raise SystemExit("cell checks failed; do not score")
    rows = load_rows(mdir)
    got = score_rows(rows)
    if got["reconstruction_max_abs"] > BARS["reconstruction"]:
        raise SystemExit("reconstruction bar failed")
    if got["images"] < BARS["min_images"] or got["cells"] < BARS["min_cells"]:
        raise SystemExit("too few eligible images or cells")
    write_json(out, {"frozen_sha256": fsha, "measure_shards_sha256": store.shard_hashes(mdir), **got})
    print(json.dumps(got["decision"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "parity", "smoke"):
        sub.add_parser(name).add_argument("--tag", required=True)
    f = sub.add_parser("freeze")
    for a in ("--audit", "--smoke", "--parity", "--tag"):
        f.add_argument(a, required=True)
    for name in ("gate", "measure", "score"):
        sub.add_parser(name).add_argument("--frozen", required=True)
    args = ap.parse_args()
    {"audit": cmd_audit, "parity": cmd_parity, "smoke": cmd_smoke, "freeze": cmd_freeze, "gate": cmd_gate,
     "measure": cmd_measure, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
