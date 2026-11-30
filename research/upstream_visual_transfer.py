"""Test frozen grating orientations at new cells and in natural-image contexts."""

import argparse
from collections import defaultdict
import json
import math

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from upstream_visual_tuning import CONTRASTS, INPUTS, extract


PILOT = hinge.AUDIT / "upstream_visual_tuning_v1.json"
CELLS = ((5, 5), (5, 14), (14, 5), (14, 14))
PHASES = (1, 3, 5, 7)
PERIOD = 32
CONTRAST = CONTRASTS[-1]
RADIUS = 80
BLEND = 0.75


def stimuli(cell):
    r, c = cell
    p = torch.arange(320, dtype=torch.float32) - 7.5
    y, x = torch.meshgrid(p - r * 16, p - c * 16, indexing="ij")
    distance = (x.square() + y.square()).sqrt()
    window = torch.where(distance < RADIUS, (1 + torch.cos(math.pi * distance / RADIUS)) / 2, 0)
    patterns = {}
    for orientation, coordinate in (("horizontal", y), ("vertical", x)):
        for phase in PHASES:
            wave = torch.cos(2 * math.pi * coordinate / PERIOD + phase * math.pi / 4)
            wave -= (window * wave).sum() / window.sum()
            wave *= CONTRAST / (window * wave.square()).sum().div(window.sum()).sqrt()
            texture = 0.5 + wave
            if texture.min() < 0 or texture.max() > 1:
                raise ValueError("grating clipped")
            patterns[orientation, phase] = texture
    return BLEND * window, patterns


def readout(circuit, features, cell):
    r, c = cell
    _, gate, post, _ = circuit.explicit(features)
    _, actual = circuit.real(features)
    oi = hinge.ANCHOR_TYPE * 4 + hinge.OFFSETS["dw"]
    ch = hinge.CHANNEL
    return np.array([float(gate[ch, r, c]), float(post[ch, r, c] * circuit.W_out[oi, ch]),
                     float(actual[oi, r, c])])


def window_patch(base, donor, channel, window):
    patched = base.clone()
    patched[channel, window[0], window[1]] = donor[channel, window[0], window[1]]
    return patched


def run_image(circuit, image, image_id, designs):
    for cell, (alpha, patterns) in designs.items():
        r, c = cell
        window = (slice(r - 1, r + 2), slice(c - 1, c + 2))
        # The gray-aperture recipient controls for the blending and local background replacement.
        recipient = (1 - alpha) * image + alpha * 0.5
        base = extract(circuit, recipient)
        baseline = readout(circuit, base, cell)
        for (orientation, phase), texture in patterns.items():
            donor = extract(circuit, (1 - alpha) * image + alpha * texture)
            responses, patches = {}, {}
            for ch in INPUTS:
                delta = donor[ch, window[0], window[1]] - base[ch, window[0], window[1]]
                responses[ch] = float(delta.mean())
                patched = window_patch(base, donor, ch, window)
                patches[ch] = (readout(circuit, patched, cell) - baseline).tolist()
            yield {"image_id": image_id, "cell": cell, "phase": phase, "orientation": orientation,
                   "responses": responses, "single_patch": patches, "baseline_gate": float(baseline[0])}


def comparisons(rows, preferred, channel):
    per_pair = defaultdict(dict)
    for r in rows:
        per_pair[(r["image_id"], tuple(r["cell"]), r["phase"])][r["orientation"]] = r
    metrics = defaultdict(list)
    for (iid, cell, _), pair in per_pair.items():
        a = pair[preferred]
        b = pair["vertical" if preferred == "horizontal" else "horizontal"]
        a_gate, a_route, a_width = a["single_patch"][channel]
        b_gate, b_route, b_width = b["single_patch"][channel]
        metrics[iid].append([a["responses"][channel] - b["responses"][channel],
                             a_gate - b_gate, a_route - b_route, a_width - b_width,
                             float(a["baseline_gate"] <= 0 < a["baseline_gate"] + a_gate),
                             float(b["baseline_gate"] <= 0 < b["baseline_gate"] + b_gate)])
    return metrics


def summarize(rows, preferred, channel, natural):
    metrics = comparisons(rows, preferred, channel)
    per_image = np.array([np.mean(values, axis=0) for values in metrics.values()])
    result = {"mean": per_image.mean(axis=0).tolist(),
              "positive_activation_images": int((per_image[:, 0] > 0).sum()), "images": len(per_image)}
    if natural:
        draws = np.random.default_rng(hinge.BOOT_SEED).integers(
            0, len(per_image), size=(hinge.BOOT_REPS, len(per_image))
        )
        result["ci95"] = np.percentile(per_image[draws].mean(axis=1), [2.5, 97.5], axis=0).T.tolist()
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stem = hinge.AUDIT / f"upstream_visual_transfer_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")

    pilot = json.loads(PILOT.read_text())["scores"]
    if any(pilot[str(ch)]["preferred"] != [angle, PERIOD, CONTRAST]
           for ch, angle in ((53, 90), (72, 0))):
        raise ValueError("Frozen pilot settings differ")
    # Use every image from the earlier upstream discovery only. No val2017 shuffle.
    saved, _ = hinge.saved_discovery_records()
    ids = sorted({r["image_id"] for r in saved})
    if len(ids) != 46:
        raise ValueError("Expected exactly 46 prior discovery images")
    if args.smoke:
        ids = ids[:2]

    torch.set_num_threads(2)
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    designs = {cell: stimuli(cell) for cell in CELLS}
    gray = list(run_image(circuit, torch.full((3, 320, 320), 0.5), "gray", designs))
    natural = []
    for n, iid in enumerate(ids, 1):
        image = hinge.fb.image_tensor(circuit.model, coco, iid)
        natural.extend(run_image(circuit, image, iid, designs))
        if n % 10 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} discovery backgrounds", flush=True)
    assert len(natural) == len(ids) * len(CELLS) * len(PHASES) * 2

    scores = {}
    lines = [
        f"# Orientation transfer ({args.tag})", "",
        "Fixed pilot orientations, 32 px period, matched 0.24 RMS contrast before blending.",
        "Four new interior cells, four matched phases, circular tapered aperture.",
        "Natural backgrounds are reused discovery images. The gray-aperture recipient is the patch control.",
        "All differences are preferred minus orthogonal, with paired image-bootstrap intervals for natural contexts.",
        "", "| Context and input | Upstream activation | 229 gate | Width via 229 | Full width | Opening rate, preferred / orthogonal | Positive activation images |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rows in (("gray", gray), ("natural", natural)):
        scores[label] = {}
        for ch, preferred in ((53, "horizontal"), (72, "vertical")):
            result = summarize(rows, preferred, ch, label == "natural")
            scores[label][ch] = result
            values = []
            for k, mean in enumerate(result["mean"][:4]):
                if label == "natural":
                    lo, hi = result["ci95"][k]
                    values.append(f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                else:
                    values.append(f"{mean:+.4f}")
            rates = " / ".join(f"{v:.1%}" for v in result["mean"][4:])
            lines.append(f"| {label}, {ch} | " + " | ".join(values) +
                         f" | {rates} | {result['positive_activation_images']}/{result['images']} |")
    lines += ["", "Gray results summarize four cells on a single image. Natural results measure responses to "
              "inserted gratings, with no test of naturally occurring stripe content. [4000:5000] stayed sealed."]
    with jf.open("x") as f:
        json.dump({"image_ids": ids, "cells": CELLS, "pilot_sha256": hinge.sha256(PILOT),
                   "scores": scores, "gray": gray, "natural": natural}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
