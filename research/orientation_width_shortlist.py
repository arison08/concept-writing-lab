"""Test frozen regression channel sets on horizontal-minus-vertical pixel-edit contrasts."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from orientation_context_sweep import CONTRASTS, PERIODS, PHASES, RADIUS, extract, textures


SWEEP = hinge.AUDIT / "orientation_context_sweep_office_v1" / "manifest.json"
REVERSALS = hinge.AUDIT / "reversal_channels_manifest_v1.json"
CELLS = ((5, 5), (5, 14), (14, 5), (14, 14))
RAW = [229, 173, 43]


def group_lists():
    frozen = json.loads(REVERSALS.read_text())["nomination"]
    return {"raw": RAW, "extended": RAW + frozen["frozen_list"], "control": RAW + frozen["frozen_control"]}


@torch.inference_mode()
def measure(ids, lists):
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    aperture, waves = textures()
    width_index = hinge.ANCHOR_TYPE * 4 + hinge.OFFSETS["dw"]
    weight = circuit.W_out[width_index].double()
    rows, reconstruction = [], 0.0

    def width(x, r, c):
        features = circuit.block[-1](x[None])
        post = circuit.head_seq[0](features)
        measured = float(circuit.head_seq[1](post)[0, width_index, r, c])
        return measured, post[0, :, r, c].double()

    for n, iid in enumerate(ids, 1):
        image = hinge.fb.image_tensor(circuit.model, coco, iid)
        for r, c in CELLS:
            y, x = 16*r + 8, 16*c + 8
            ys, xs = slice(y-RADIUS, y+RADIUS), slice(x-RADIUS, x+RADIUS)
            gray = image.clone()
            gray[:, ys, xs] = (1 - aperture) * image[:, ys, xs] + 0.5 * aperture
            per_condition = defaultdict(list)
            for (period, contrast, _phase), pair in waves.items():
                readings = []
                for wave in pair:
                    edited = gray.clone()
                    edited[:, ys, xs] += aperture * wave
                    readings.append(width(extract(circuit, edited), r, c))
                measured = readings[0][0] - readings[1][0]
                contribution = (readings[0][1] - readings[1][1]) * weight
                error = abs(float(contribution.sum()) - measured)
                if not np.isfinite(error) or error > hinge.TOL:
                    raise ValueError(f"Image {iid}, cell {(r,c)}: width reconstruction error {error}")
                reconstruction = max(reconstruction, error)
                predictions = [float(contribution[chans].sum()) for chans in lists.values()]
                per_condition[period, contrast].append([measured, *predictions])
            for (period, contrast), phase_rows in per_condition.items():
                if len(phase_rows) != len(PHASES):
                    raise ValueError("Incomplete phase coverage")
                values = np.array(phase_rows)
                rows.append({"image_id": iid, "cell": [r, c], "period": period, "contrast": contrast,
                             "phase_values": values.tolist()})
        if n % 5 == 0 or n == len(ids):
            print(f"{n}/{len(ids)} images complete", flush=True)
    return rows, reconstruction


def category(x):
    return np.where(np.abs(x) < hinge.SIGN_ZERO, 0, np.sign(x))


def analyze(rows, ids, lists):
    result = {}
    rng = np.random.default_rng(hinge.BOOT_SEED)
    draws = rng.integers(0, len(ids), (hinge.BOOT_REPS, len(ids)))
    for period in PERIODS:
        for contrast in CONTRASTS:
            group = [r for r in rows if r["period"] == period and r["contrast"] == contrast]
            predictions = []
            for row in group:
                for values in row["phase_values"]:
                    predictions.append((row["image_id"], values))
            ma = defaultdict(list)
            sg = defaultdict(list)
            for iid, values in predictions:
                actual, *pred = values
                for name, value in zip(lists, pred):
                    ma[name].append((iid, abs(value - actual)))
                    sg[name].append((iid, float(category(value) == category(actual))))
            scores = {}
            for metric, data in (("mae", ma), ("sign_agreement", sg)):
                per = {name: hinge._per_image(vals) for name, vals in data.items()}
                for comparison in ("raw", "control"):
                    per[f"extended_minus_{comparison}"] = {
                        i: per["extended"][i] - per[comparison][i] for i in ids
                    }
                scores[metric] = {k: hinge._boot(v, ids, draws) for k, v in per.items()}
            scores["measured_mean"] = hinge._boot(
                hinge._per_image([(iid, vals[0]) for iid, vals in predictions]), ids, draws)
            result[f"{period}:{contrast}"] = scores
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stem = hinge.AUDIT / f"orientation_width_shortlist_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    sweep = json.loads(SWEEP.read_text())
    ids = sweep["ids"]
    if (len(ids) != 46 or len(set(ids)) != 46 or sweep["periods"] != list(PERIODS)
            or sweep["phases"] != list(PHASES) or sweep["contrast"] != list(CONTRASTS)
            or not set(CELLS) <= {tuple(c) for c in sweep["cells"]}):
        raise ValueError("Does not match the saved sweep")
    if args.smoke:
        ids = ids[:2]
    ids = sorted(ids)
    lists = group_lists()
    if lists["extended"][3:] != [621, 255, 554, 596, 135] or lists["control"][3:] != [653, 484, 65, 331, 402]:
        raise ValueError("Unexpected frozen lists")

    torch.set_num_threads(2)
    rows, err = measure(ids, lists)
    result = analyze(rows, ids, lists)
    lines = [
        f"# Eight-channel transfer to pixel edits ({args.tag})", "",
        f"{len(ids)} previously studied images, four fixed sites and four phases per spacing and contrast.",
        "Target is the paired horizontal-minus-vertical type-5 width effect, before decoding.",
        "Channel lists are unchanged from the activation-swap study. Exact signed sums use both edited activations.",
        "Primary comparison is 32 px / 0.24 RMS. Other comparisons are descriptive.",
        "MAE and sign agreement are averaged within image before bootstrapping images.",
        f"Largest full-channel reconstruction error {err:.2e}. Neither reserve was accessed.", "",
    ]
    for metric in ("mae", "sign_agreement"):
        lines += [f"## {metric}", "",
                  "| Period:RMS | Raw | Eight channels | Control | Eight − raw | Eight − control |",
                  "|---|---:|---:|---:|---:|---:|"]
        for condition, scores in result.items():
            lines.append("| " + " | ".join([condition, *(hinge.ci(v) for v in scores[metric].values())]) + " |")
        lines.append("")
    with jf.open("x") as f:
        json.dump({"image_ids": ids, "cells": CELLS, "lists": lists, "sum_error": err, "scores": result,
                   "source_sha256": {p.name if p == REVERSALS else "sweep_manifest": hinge.sha256(p)
                                     for p in (SWEEP, REVERSALS)}, "rows": rows}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("\n".join(lines).rstrip())


if __name__ == "__main__":
    main()
