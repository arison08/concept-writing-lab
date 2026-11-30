"""Measure signed natural texture perturbations on both first-level SSDLite heads."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from natural_orientation_attenuation import ARM_NAMES, CHANNEL, HEADROOM, RADIUS, spectral_design, texture_edits
from natural_orientation_signed import SOURCE
from upstream_visual_transfer import window_patch
from upstream_visual_tuning import extract


LABELS = ("dx", "dy", "dw", "dh", "person_margin", "baseline_top_class_margin")
MODES = ("direct", "via53")


def heads(circuit, features, cell, classes, fixed_category=None):
    r, c = cell
    feat, box = circuit.real(features)
    cls = circuit.model.head.classification_head.module_list[0](feat[None])[0]
    offsets = box[:, r, c].reshape(6, 4)
    logits = cls[:, r, c].reshape(6, 91)
    if fixed_category is None:
        fixed_category = classes[logits[:, classes].argmax(1)]
    bg = logits[:, 0]
    margins = torch.stack((logits[:, 1] - bg, logits.gather(1, fixed_category[:, None])[:, 0] - bg), 1)
    return torch.cat((offsets, margins), 1).numpy(), fixed_category


@torch.inference_mode()
def measure(by_image):
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    categories = torch.tensor(sorted(coco.getCatIds()))
    luminance_weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    design = spectral_design()
    out = []
    max_rms_error = 0.0
    for n, (iid, source_rows) in enumerate(sorted(by_image.items()), start=1):
        image = HEADROOM + (1 - 2 * HEADROOM) * hinge.fb.image_tensor(circuit.model, coco, iid)
        baseline = extract(circuit, image)
        luminance = (image * luminance_weights).sum(0).numpy()
        for saved in source_rows:
            cell = tuple(saved["cell"])
            r, c = cell
            y, x = 16*r + 8, 16*c + 8
            ys, xs = slice(y-RADIUS, y+RADIUS), slice(x-RADIUS, x+RADIUS)
            window = (slice(r-1, r+2), slice(c-1, c+2))
            perturbations = texture_edits(luminance[ys, xs], design).astype(np.float32)
            peak = float(np.abs(perturbations).max())
            perturbations *= min(2.0, HEADROOM / peak) if peak else 2.0
            base, category = heads(circuit, baseline, cell, categories)
            effects = {}
            for arm, perturbation in zip(ARM_NAMES, perturbations):
                rms = float(np.sqrt(np.mean(perturbation**2)))
                max_rms_error = max(max_rms_error, abs(rms - saved["arms"][arm]["rms"]))
                for sign, scale in (("add", -1), ("remove", 1)):
                    edited = image.clone()
                    edited[:, ys, xs] += scale * torch.from_numpy(perturbation)
                    if edited.min() < -1e-6 or edited.max() > 1 + 1e-6:
                        raise ValueError("Image edit clipped")
                    features = extract(circuit, edited)
                    patched = window_patch(baseline, features, CHANNEL, window)
                    effects[f"{arm}:{sign}"] = {
                        mode: (heads(circuit, tensor, cell, categories, category)[0] - base).tolist()
                        for mode, tensor in (("direct", features), ("via53", patched))
                    }
            out.append({"image_id": iid, "cell": cell, "baseline_top_categories": category.tolist(),
                        "effects": effects})
        if n % 10 == 0 or n == len(by_image):
            print(f"{n}/{len(by_image)} multi-head images", flush=True)
    if max_rms_error > 1e-7:
        raise ValueError("Replayed RMS differs from saved 2× dose")
    return out, max_rms_error


def score(rows, ids):
    draws = np.random.default_rng(hinge.BOOT_SEED).integers(0, len(ids), (hinge.BOOT_REPS, len(ids)))
    all_results = {}
    for mode in MODES:
        for sign in ("add", "remove"):
            per = defaultdict(list)
            for row in rows:
                h, v = (np.asarray(row["effects"][f"{arm}:{sign}"][mode]) for arm in ARM_NAMES)
                per[row["image_id"]].append(h - v)
            values = np.stack([np.mean(per[i], axis=0) for i in ids])
            draws_mean = values[draws].mean(axis=1)
            all_results[f"{mode}:{sign}"] = {
                "mean": values.mean(axis=0).tolist(),
                "ci95": np.moveaxis(np.percentile(draws_mean, (2.5, 97.5), axis=0), 0, -1).tolist(),
            }
    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    stem = hinge.AUDIT / f"natural_orientation_multihead_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    source = json.loads(SOURCE.read_text())
    by_image = defaultdict(list)
    for row in source["doses"]["2.0"]["rows"]:
        by_image[row["image_id"]].append(row)
    if len(by_image) != 38 or sum(map(len, by_image.values())) != 184:
        raise ValueError("Unexpected source population")
    torch.set_num_threads(2)
    rows, replay_error = measure(by_image)
    scores = score(rows, sorted(by_image))
    lines = [
        f"# Signed orientation multi-head check ({args.tag})", "",
        "184 windows on 38 previously evaluated images. Largest matched signed dose only.",
        "Entries are horizontal minus vertical changes. The direct edit can change all input channels.",
        "Via 53 patches just its 3×3 feature window into the baseline.",
        "The foreground category is chosen from baseline logits and held fixed for each anchor.",
        "Intervals are descriptive pointwise image bootstraps. No final detections or AP were scored.",
        f"Maximum RMS replay error {replay_error:.2e}. [4000:5000] stayed sealed.", "",
    ]
    for name, stats in scores.items():
        lines += [f"## {name}", "", "| Anchor type | " + " | ".join(LABELS) + " |",
                  "|---|" + "---:|" * len(LABELS)]
        for anchor, (means, intervals) in enumerate(zip(stats["mean"], stats["ci95"])):
            cells = [hinge.ci({"mean": m, "ci95": bounds}) for m, bounds in zip(means, intervals)]
            lines.append("| " + " | ".join([str(anchor), *cells]) + " |")
        lines.append("")
    with jf.open("x") as f:
        json.dump({"labels": LABELS, "scores": scores, "max_rms_replay_error": replay_error,
                   "source_sha256": hinge.sha256(SOURCE), "rows": rows}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
