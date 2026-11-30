"""Resumable CPU sweep of matched horizontal and vertical stimuli across natural contexts."""

import argparse
import fcntl
import hashlib
import itertools
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from natural_orientation_cue import SPLIT
from natural_orientation_multihead import LABELS
from upstream_visual_transfer import window_patch
from upstream_visual_tuning import extract


PERIODS = (16, 24, 32, 48, 64)
CONTRASTS = (0.08, 0.24)
PHASES = (0, 1, 2, 3)
FILLS = 0.75
RADIUS = 64
CELLS = tuple(itertools.product(range(4, 16), repeat=2))
CONDITIONS = tuple(itertools.product(PERIODS, CONTRASTS, PHASES))
CHANNELS = (53, 72)
MODES = ("direct", "via53", "via72")


class BudgetReached(Exception):
    """Stop without publishing a partially measured image."""


def read_heads(circuit, x, cell, categories, anchor_categories=None):
    r, c = cell
    features = circuit.block[-1](x[None])
    head = circuit.model.head.classification_head.module_list[0]
    logits = head(features)[0, :, r, c].reshape(6, 91)
    if anchor_categories is None:
        anchor_categories = categories[logits[:, categories].argmax(1)]
    offsets = circuit.head_seq(features)[0, :, r, c].reshape(6, 4)
    margins = torch.stack((logits[:, 1] - logits[:, 0],
                           logits.gather(1, anchor_categories[:, None]).flatten() - logits[:, 0]), dim=1)
    gate = circuit.gate_bn(circuit.gate_dw(features))[0, 229, r, c]
    route_width = gate.clamp(0, 6) * circuit.W_out[5 * 4 + 2, 229]
    return torch.cat((offsets, margins), dim=1).numpy(), np.array([float(gate), float(route_width)]), anchor_categories


def textures():
    coords = torch.arange(2 * RADIUS, dtype=torch.float32) - RADIUS + 0.5
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    radius = torch.hypot(y, x)
    aperture = torch.where(radius < RADIUS, (1 + torch.cos(math.pi * radius / RADIUS)) / 2, 0)
    wave_map = {}
    for period, contrast, phase in CONDITIONS:
        wave = torch.cos(2 * math.pi * y / period + phase * math.pi / 2)
        wave -= (aperture * wave).sum() / aperture.sum()
        wave *= contrast / ((aperture * wave.square()).sum() / aperture.sum()).sqrt()
        if float(wave.abs().max()) > 0.5:
            raise ValueError("Stimulus would clip")
        wave_map[period, contrast, phase] = (wave, wave.T)
    return FILLS * aperture, wave_map


@torch.inference_mode()
def measure(circuit, coco, iid, cells, aperture, waves, deadline):
    image = hinge.fb.image_tensor(circuit.model, coco, iid)
    categories = torch.tensor(sorted(coco.getCatIds()))
    shape = (len(PERIODS), len(CONTRASTS))
    responses = np.zeros((*shape, 2, 2))
    head_effect = np.zeros((*shape, 2, len(MODES), 6, len(LABELS)))
    gate_effect = np.zeros((*shape, 2, len(MODES), 2))
    for r, c in cells:
        if time.monotonic() >= deadline:
            raise BudgetReached
        cell = (r, c)
        y, x = 16 * r + 8, 16 * c + 8
        ys, xs = slice(y - RADIUS, y + RADIUS), slice(x - RADIUS, x + RADIUS)
        local = (1 - aperture) * image[:, ys, xs] + 0.5 * aperture
        gray = image.clone()
        gray[:, ys, xs] = local
        base = extract(circuit, gray)
        baseline, base_gate, labels = read_heads(circuit, base, cell, categories)
        window = (slice(r - 1, r + 2), slice(c - 1, c + 2))
        for (period, contrast, phase), pair in waves.items():
            key = (PERIODS.index(period), CONTRASTS.index(contrast))
            for k, wave in enumerate(pair):
                donor = gray.clone()
                donor[:, ys, xs] += aperture * wave
                upstream = extract(circuit, donor)
                responses[key + (k,)] += [
                    float((upstream[ch] - base[ch])[window].mean()) for ch in CHANNELS
                ]
                sources = (upstream, *(window_patch(base, upstream, ch, window) for ch in CHANNELS))
                for mode, features in enumerate(sources):
                    measured, route, _ = read_heads(circuit, features, cell, categories, labels)
                    head_effect[key + (k, mode)] += measured - baseline
                    gate_effect[key + (k, mode)] += route - base_gate
    n = len(cells) * len(PHASES)
    data = {"image_id": iid, "cells": len(cells), "activations": (responses / n).tolist(),
            "heads": (head_effect / n).tolist(), "gate_and_route": (gate_effect / n).tolist()}
    if not all(np.isfinite(data[k]).all() for k in ("activations", "heads", "gate_and_route")):
        raise ValueError(f"Nonfinite measurements for image {iid}")
    return data


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    temporary.replace(path)


def summarize(folder, done, total):
    results = [json.loads(path.read_text()) for path in done]
    if not results:
        return
    activations = np.array([r["activations"] for r in results])
    offsets = np.array([r["heads"] for r in results])
    gates = np.array([r["gate_and_route"] for r in results])
    rng = np.random.default_rng(hinge.BOOT_SEED)
    indices = rng.integers(0, len(done), (hinge.BOOT_REPS, len(done)))

    def stat(values):
        lo, hi = np.percentile(values[indices].mean(1), [2.5, 97.5])
        return f"{values.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]" if len(done) > 1 else f"{values.mean():+.4f}"

    lines = [
        "# Multi-head orientation context sweep", "",
        f"Completed {len(done)}/{total} images. All contrasts are horizontal minus vertical.",
        "Primary diagnostic: input 53 at the fixed 32 px, 0.24 RMS condition.",
        "Intervals are image bootstraps. Other conditions and the head readouts are descriptive.",
        "The source photos were previously used. Stimuli are newly inserted in this sweep. Neither reserve was opened.",
        "", "| Period (px) | RMS before blend | Input 53 | Input 72 | Width via 229, input-53 patch | Type-5 width, direct | Type-5 person margin, direct |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, period in enumerate(PERIODS):
        for j, contrast in enumerate(CONTRASTS):
            a = activations[:, i, j, 0] - activations[:, i, j, 1]
            full = offsets[:, i, j, 0, 0, 5] - offsets[:, i, j, 1, 0, 5]
            route = gates[:, i, j, 0, 1, 1] - gates[:, i, j, 1, 1, 1]
            cells = [stat(v) for v in (a[:, 0], a[:, 1], route, full[:, 2], full[:, 4])]
            lines.append("| " + " | ".join([str(period), str(contrast), *cells]) + " |")
    tmp = folder / "summary.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(folder / "summary.md")


def run(args, folder):
    split = json.loads(SPLIT.read_text())
    ids = sorted(split["validation_images"])
    if len(ids) != 46 or set(ids) & set(split["discovery_images"]):
        raise ValueError("Unexpected previously recorded image groups")
    ids = np.random.default_rng(20261208).permutation(ids).tolist()
    cells = CELLS[:1] if args.smoke else CELLS
    if args.smoke:
        ids = ids[:1]
    manifest = {
        "ids": ids, "cells": [list(c) for c in cells], "periods": list(PERIODS), "contrast": list(CONTRASTS),
        "phases": list(PHASES), "modes": list(MODES), "labels": list(LABELS),
        "head_axes": ["period", "contrast", "orientation(horizontal,vertical)", "mode", "anchor", "label"],
        "seed": 20261208, "split_sha256": hinge.sha256(SPLIT), "threads": args.threads,
        "code_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                        for name in (Path(__file__).name, "natural_orientation_cue.py",
                                     "upstream_visual_transfer.py", "upstream_visual_tuning.py",
                                     "shortlist_fresh_test.py", "far_background_cues.py")},
    }
    m = folder / "manifest.json"
    if m.exists():
        if json.loads(m.read_text()) != manifest:
            raise ValueError("Resume settings or inputs differ. Use a fresh tag.")
    else:
        atomic_json(m, manifest)
    finished = [folder / f"image_{iid}.json" for iid in ids if (folder / f"image_{iid}.json").exists()]
    summarize(folder, finished, len(ids))
    deadline = time.monotonic() + args.hours * 3600
    torch.set_num_threads(args.threads)
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    aperture, waves = textures()
    for iid in ids:
        path = folder / f"image_{iid}.json"
        if path.exists():
            continue
        start = time.monotonic()
        try:
            data = measure(circuit, coco, iid, cells, aperture, waves, deadline)
        except BudgetReached:
            print(f"Time budget reached. {len(finished)}/{len(ids)} complete images retained.", flush=True)
            break
        atomic_json(path, data)
        finished.append(path)
        summarize(folder, finished, len(ids))
        print(f"{len(finished)}/{len(ids)} images, {iid} saved in {time.monotonic() - start:.1f}s", flush=True)
    print(f"Summary: {folder / 'summary.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--hours", type=float, default=4.9)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0 or args.threads < 1:
        parser.error("hours and threads must be positive")
    if not args.tag.replace("_", "").replace("-", "").isalnum():
        parser.error("tag must contain only letters, numbers, underscores, or hyphens")
    folder = hinge.AUDIT / f"orientation_context_sweep_{args.tag}"
    folder.mkdir(exist_ok=True)
    with (folder / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another process is using this tag")
        run(args, folder)


if __name__ == "__main__":
    main()
