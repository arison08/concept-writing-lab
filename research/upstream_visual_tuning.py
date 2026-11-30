"""Measure synthetic grating tuning and patch the corresponding upstream feature windows."""

import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from channel229_hinge_fresh import AUDIT, ANCHOR_TYPE, CHANNEL, OFFSETS, Circuit, swap_window


INPUTS = (53, 72)
ANGLES = tuple(range(0, 180, 15))
PERIODS = (16, 32, 64, 128)
CONTRASTS = (0.12, 0.24)
CELL = (10, 10)
# Grating angle is the stripe normal. The complement is the stripe orientation.
POINTS = torch.arange(320, dtype=torch.float32) - 167.5
Y, X = torch.meshgrid(POINTS, POINTS, indexing="ij")


def grating(angle, period, phase, contrast):
    theta = math.radians(angle)
    wave = torch.cos((X * math.cos(theta) + Y * math.sin(theta)) * (2 * math.pi / period) + phase)
    wave = wave - wave.mean()
    image = 0.5 + contrast * wave / wave.square().mean().sqrt()
    if image.min() < 0 or image.max() > 1:
        raise ValueError("grating contrast clipped")
    return image.expand(3, -1, -1)


def extract(circ, image):
    il, _ = circ.model.transform([image])
    return circ.block[:-1](il.tensors)[0]


def centre_readout(circ, x):
    r, c = CELL
    _, gate, post, _ = circ.explicit(x)
    _, real = circ.real(x)
    width_row = ANCHOR_TYPE * 4 + OFFSETS["dw"]
    return np.array([float(gate[CHANNEL, r, c]),
                     float(post[CHANNEL, r, c] * circ.W_out[width_row, CHANNEL]),
                     float(real[width_row, r, c])])


def patch(dst, src, channels):
    r, c = CELL
    # Insert donor windows at a second location in the padded grid, then use the same
    # swap helper and crop the replacement at CELL back onto the original recipient.
    padded = F.pad(dst, (1, 1, 1, 1))
    source = F.pad(src, (1, 1, 1, 1))
    padded[list(channels), :3, :3] = source[list(channels), r:r + 3, c:c + 3]
    swapped = swap_window(padded, CELL, (0, 0), channels)
    result = dst.clone()
    result[:, r-1:r+2, c-1:c+2] = swapped[:, r-1:r+2, c-1:c+2]
    return result


def phase_statistics(rows, channel, split):
    groups = {}
    for row in rows:
        if row["split"] != split:
            continue
        key = (row["angle"], row["period"], row["contrast"])
        groups.setdefault(key, []).append(row)
    results = {}
    for key, group in groups.items():
        results[key] = {
            "response": float(np.mean([r["responses"][str(channel)] for r in group])),
            "gate_route_width": np.mean([r["single_patch"][str(channel)] for r in group], axis=0).tolist(),
        }
    return results


def summarize(rows):
    results = {}
    for channel in INPUTS:
        discovery = phase_statistics(rows, channel, "discovery")
        check = phase_statistics(rows, channel, "phase_check")
        # Choose the largest signed activation increase on discovery, then compare with
        # its orthogonal stimulus at identical period and RMS contrast on both sets.
        preferred = max(discovery, key=lambda key: discovery[key]["response"])
        angle, period, contrast = preferred
        orthogonal = ((angle + 90) % 180, period, contrast)
        results[str(channel)] = {
            "preferred": preferred,
            "orthogonal": orthogonal,
            "discovery": [discovery[key] for key in (preferred, orthogonal)],
            "phase_check": [check[key] for key in (preferred, orthogonal)],
        }
    return results


@torch.inference_mode()
def run(limit):
    torch.set_num_threads(2)
    circ = Circuit()
    baseline = extract(circ, torch.full((3, 320, 320), 0.5))
    base_readout = centre_readout(circ, baseline)
    if not torch.equal(patch(baseline, baseline, INPUTS), baseline):
        raise ValueError("identity patch changed the baseline tensor")
    rows = []
    conditions = [(angle, period, contrast) for angle in ANGLES for period in PERIODS for contrast in CONTRASTS]
    if limit:
        conditions = conditions[:limit]
        if len(conditions) == 1:
            angle, period, contrast = conditions[0]
            conditions.append(((angle + 90) % 180, period, contrast))
    r, c = CELL
    for angle, period, contrast in conditions:
        for p in range(8):
            image = grating(angle, period, p * math.pi / 4, contrast)
            x = extract(circ, image)
            responses = {str(ch): float((x[ch] - baseline[ch])[r-1:r+2, c-1:c+2].mean()) for ch in INPUTS}
            single = {str(ch): (centre_readout(circ, patch(baseline, x, (ch,))) - base_readout).tolist()
                      for ch in INPUTS}
            rows.append({"angle": angle, "period": period, "contrast": contrast, "phase": p,
                         "split": "discovery" if p % 2 == 0 else "phase_check",
                         "responses": responses, "single_patch": single,
                         "joint_patch": (centre_readout(circ, patch(baseline, x, INPUTS)) - base_readout).tolist(),
                         "whole_stimulus": (centre_readout(circ, x) - base_readout).tolist()})
    return rows, base_readout.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stem = AUDIT / f"upstream_visual_tuning_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    rows, baseline = run(1 if args.smoke else None)
    scores = summarize(rows)
    lines = [
        f"# Upstream visual tuning ({args.tag})", "",
        f"{len(rows)} synthetic grayscale stimuli. No COCO images loaded.",
        "At one interior grid cell, select the largest mean 3×3 activation increase on four discovery phases.",
        "Compare with its orthogonal orientation at matched period and RMS contrast on four interleaved phases.",
        "The phase check varies phase only. The result has no natural-image or other-location validation.",
        f"Gray baseline [229 pre-ReLU6, 229 width contribution, total width] = {baseline}.", "",
        "| Input | Stripe normal | Period | RMS contrast | Phase-check activation (preferred / orthogonal) |",
        "|---|---|---:|---:|---:|",
    ]
    for key, result in scores.items():
        angle, period, contrast = result["preferred"]
        pref, orth = result["phase_check"]
        lines.append(f"| {key} | {angle}° vs {(angle + 90) % 180}° | {period} px | {contrast} | "
                     f"{pref['response']:+.4f} / {orth['response']:+.4f} |")
    lines += ["", "## Single-channel patch into gray baseline, phase check", "",
              "| Input and condition | Δ pre-ReLU6 | Δ width via 229 | Δ full width |",
              "|---|---:|---:|---:|"]
    for key, result in scores.items():
        for label, entry in zip(("preferred", "orthogonal"), result["phase_check"]):
            gate, route, width = entry["gate_route_width"]
            lines.append(f"| {key}, {label} | {gate:+.5f} | {route:+.5f} | {width:+.5f} |")
    with jf.open("x") as f:
        json.dump({"baseline": baseline, "scores": scores, "rows": rows}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
