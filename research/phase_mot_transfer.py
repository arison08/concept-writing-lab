"""Prospective MOT17 transfer of the fixed early-channel restoration."""
import argparse
from collections import defaultdict
from copy import copy
import io
import json
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import pil_to_tensor

import phase_fresh_transfer as fresh
from phase_engine import score, store
from phase_engine.device import backend, make_detector


ARCHIVE = Path.home() / "data/mot17/MOT17.zip"
SMOKE_SEQUENCE = "MOT17-02"
MEMBER = re.compile(r"(?:MOT17/)?(?:train|test)/(MOT17-\d+)-FRCNN/img1/(\d+)\.jpg")


def cohort(archive, smoke=False):
    listed = defaultdict(list)
    with ZipFile(archive) as z:
        for item in z.infolist():
            match = MEMBER.fullmatch(item.filename)
            if match:
                listed[match[1]].append((int(match[2]), item.filename, item.CRC, item.file_size))
    if len(listed) != 14 or SMOKE_SEQUENCE not in listed:
        raise SystemExit("Expected the standard 14 MOT17 sequences")
    # Scan repository experiment records for named MOT17 sequences, including untracked outputs.
    import subprocess
    paths = subprocess.check_output(
        ["rg", "-il", "--glob", "*.py", "--glob", "*.md", "--glob", "*.json", "--glob", "*.html",
         r"MOT17-[0-9]{2}", "tracking", "research", "notes"], cwd=store.REPO, text=True).splitlines()
    evidence = defaultdict(list)
    for path in paths:
        if path == "research/phase_mot_transfer.py" or path.startswith("research/audit/phase_runs/phase_mot_transfer__"):
            continue
        for sequence in sorted(set(re.findall(r"MOT17-\d{2}", (store.REPO / path).read_text(errors="replace")))):
            if sequence in listed:
                evidence[sequence].append(path)
    if SMOKE_SEQUENCE not in evidence:
        raise SystemExit("Could not verify the known tracking exposure")
    frames = []
    for sequence, entries in sorted(listed.items()):
        if (sequence != SMOKE_SEQUENCE if smoke else sequence in evidence):
            continue
        entries.sort()
        for numerator in ([4] if smoke else [1, 3, 5, 7]):
            frame, member, crc, size = entries[len(entries) * numerator // 8]
            frames.append({"id": int(sequence[-2:]) * 10000 + frame, "sequence": sequence,
                           "frame": frame, "member": member, "crc": crc, "bytes": size})
    if not smoke and len(frames) != 52:
        raise SystemExit(f"Expected 13 eligible sequences, found {len(frames) // 4}: {dict(evidence)}")
    return frames, {key: sorted(value) for key, value in sorted(evidence.items())}


def identity(archive, smoke):
    proto, rule = fresh.early.load(), fresh.load_rule()
    design, grid = fresh.design(proto, rule)
    frames, evidence = cohort(archive, smoke)
    frozen = {"identity": fresh.identity(proto), "mot_runner_sha256": store.sha256(Path(__file__)),
              "archive": str(archive.resolve()), "archive_bytes": archive.stat().st_size,
              "exposure_sources": evidence, "frames": frames, "design": design, "rule": rule,
              "independent_unit": "MOT17 sequence", "smoke": smoke}
    return frozen, grid


def load_frame(model, archive, frame):
    members = archive.getinfo(frame["member"])
    if (members.CRC, members.file_size) != (frame["crc"], frame["bytes"]):
        raise SystemExit(f"Archive member changed: {frame['member']}")
    with Image.open(io.BytesIO(archive.read(members))) as image:
        raw = pil_to_tensor(image.convert("RGB")).float() / 255.0
    batch, _ = model.transform([raw])
    mean = torch.tensor(model.transform.image_mean).view(3, 1, 1)
    std = torch.tensor(model.transform.image_std).view(3, 1, 1)
    return (batch.tensors[0] * std + mean).clamp(0, 1)


@torch.inference_mode()
def measure(run_dir, frozen, grid, device, digest):
    proto = fresh.early.load()
    ids = [frame["id"] for frame in frozen["frames"]]
    cells = frozen["design"]["cells"]
    manifest = {"frozen_sha256": digest, "execution": backend(device), "image_ids": ids, "cells": cells}
    output = fresh.early.open_run(run_dir, manifest)
    if all(output.done(iid) for iid in ids):
        return
    det = make_detector(proto["measure"]["threads"], device)
    sites = fresh.early.Sites(det, fresh.CHUNK)
    with ZipFile(frozen["archive"]) as archive:
        for index, frame in enumerate(frozen["frames"], 1):
            iid = frame["id"]
            if output.done(iid):
                continue
            raw = load_frame(det.model, archive, frame)
            # Adapt only the replay's image lookup. The detector, transforms and measurement path are shared.
            reader = copy(det)
            reader.hinge = SimpleNamespace(fb=SimpleNamespace(image_tensor=lambda *_: raw))
            shard = fresh.measure_image(reader, sites, grid, iid, cells, output, digest, frozen["design"]["tolerance"])
            output.write_shard(iid, shard)
            print(f"[{index}/{len(ids)}] {frame['sequence']} frame {frame['frame']}", flush=True)


def summarize(run_dir, frozen, digest):
    ids = [frame["id"] for frame in frozen["frames"]]
    man, shards = fresh.load_shards(run_dir, ids, frozen["design"]["cells"])
    if man["frozen_sha256"] != digest:
        raise SystemExit("Measurement used a different freeze")
    for iid, shard in zip(ids, shards, strict=True):
        if shard["image_id"] != iid or any(
            [arm["id"] for arm in cell["arms"]] != frozen["design"]["condition_ids"] for cell in shard["cells"]
        ):
            raise SystemExit(f"Inconsistent shard {iid}")
    rows = fresh.switch_replay.collect(shards)
    cfg, rule = frozen["design"]["score"], frozen["rule"]
    scorer = fresh.early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], cfg["interval"])
    by_id = {frame["id"]: frame["sequence"] for frame in frozen["frames"]}
    sequences = sorted(set(by_id.values()))
    groups = [np.array([by_id[iid] == seq for iid in scorer.ids]) for seq in sequences]

    def by_sequence(values):
        return np.array([values[mask].mean() for mask in groups])

    names = ("additive", "full", "stem_only", "pair_switch", "pair_nonswitch", "pair_full", "native")
    mse = {name: by_sequence(scorer.mse(name)) for name in names}
    pair = fresh.PAIR
    sw = np.array([r["switch"]["energy_switch"] for r in rows])[:, pair].sum(axis=1)
    on = np.array([r["switch"]["energy_on"] for r in rows])[:, pair].sum(axis=1)
    _, sw_frame = score.per_image(sw, rows)
    _, total_frame = score.per_image(sw + on, rows)
    energy_sw, energy_total = by_sequence(sw_frame), by_sequence(total_frame)
    boot = np.random.default_rng(cfg["bootstrap_seed"]).integers(
        len(sequences), size=(cfg["bootstrap_reps"], len(sequences)))
    bounds = [(1 - cfg["interval"]) * 50, (1 + cfg["interval"]) * 50]

    def estimate(num, den=None):
        point, draws = num.mean(), num[boot].mean(axis=1)
        if den is not None:
            sampled_den = den[boot].mean(axis=1)
            if den.mean() <= 0 or (sampled_den <= 0).any():
                return {"estimate": None, "ci": None}
            point, draws = point / den.mean(), draws / sampled_den
        return {"estimate": float(point), "ci": np.percentile(draws, bounds).tolist()}

    full = mse["additive"] - mse["full"]
    pair_gain = mse["stem_only"] - mse["pair_full"]
    tests = {
        "H1_compact_fraction": estimate(mse["additive"] - mse["pair_full"], full),
        "H2_switch_fraction": estimate(mse["stem_only"] - mse["pair_switch"], pair_gain),
        "H3_nonswitch_minus_switch_mse": estimate(mse["pair_nonswitch"] - mse["pair_switch"]),
    }
    bars = [rule["compact_fraction_lower"], rule["switch_fraction_lower"], rule["switch_minus_nonswitch_lower"]]
    for i, (test, bar) in enumerate(zip(tests.values(), bars, strict=True)):
        test["bar"] = bar
        test["pass"] = test["ci"] is not None and (test["ci"][0] > bar if i == 2 else test["ci"][0] >= bar)
    worst = {key: max(c["checks"][key] for sh in shards for c in sh["cells"]) for key in fresh.CHECK_KEYS}
    informative = (estimate(full)["ci"][0] > 0 and full.mean() >= rule["min_full_gain_fraction"] * mse["additive"].mean()
                   and estimate(pair_gain)["ci"][0] > 0)
    failed = [name for name, test in tests.items() if not test["pass"]]
    verdict = ("smoke" if frozen["smoke"] else "invalid" if max(worst.values()) > frozen["design"]["tolerance"]
               else "uninformative" if not informative else "fails: " + ", ".join(failed) if failed else "transfers")
    result = {"verdict": verdict, "frames": len(ids), "sequences": len(sequences), "arms": len(rows),
              "interval": cfg["interval"], "tests": tests, "max_checks": worst,
              "mse": {name: estimate(values) for name, values in mse.items()},
              "switch_correction_energy_fraction": estimate(energy_sw, energy_total),
              "by_sequence": {seq: {name: float(values[i]) for name, values in mse.items()}
                              for i, seq in enumerate(sequences)}}
    fresh.early.write_json(run_dir / "score.json", result)
    print(json.dumps({k: result[k] for k in ("verdict", "frames", "sequences", "arms", "tests", "max_checks")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("smoke", "freeze", "measure", "score"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    smoke = args.command == "smoke"
    frozen, grid = identity(args.archive, smoke)
    path = store.RUNS / f"phase_mot_transfer__frozen__{args.tag}.json"
    run_dir = store.RUNS / f"phase_mot_transfer__{args.tag}"
    if smoke:
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "design.json"
    if args.command in ("freeze", "smoke"):
        fresh.early.write_json(path, frozen)
        print(f"Saved {store.rel(path)}", flush=True)
    elif json.loads(path.read_text()) != frozen:
        raise SystemExit("Archive cohort, code, design or exposure records differ from the freeze")
    digest = store.sha256(path)
    if args.command in ("measure", "smoke"):
        measure(run_dir, frozen, grid, args.device, digest)
    if args.command in ("score", "smoke"):
        summarize(run_dir, frozen, digest)


if __name__ == "__main__":
    main()
