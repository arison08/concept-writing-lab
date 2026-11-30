"""Evaluate frozen channel lists under single-input swaps on previously used pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import channel229_hinge_fresh as hinge


HINGE_RESULTS = hinge.AUDIT / "channel229_hinge_v1.json"
REVERSAL_MANIFEST = hinge.AUDIT / "reversal_channels_manifest_v1.json"
RAW = [229, 173, 43]
INPUTS = ("53", "72")


def score(rows):
    ids = sorted({row["image_id"] for row in rows})
    draws = np.random.default_rng(hinge.BOOT_SEED).integers(
        0, len(ids), size=(hinge.BOOT_REPS, len(ids))
    )
    scores = {}
    for channel in INPUTS:
        for direction in hinge.DIRECTIONS:
            subset = [r for r in rows if r["input"] == channel and r["direction"] == direction]
            metrics = {}
            for metric in ("mae", "sign_agreement"):
                per = {}
                for name in ("raw", "extended", "control"):
                    values = []
                    for r in subset:
                        p, m = r[name], r["measured"]
                        value = abs(p - m) if metric == "mae" else category(p) == category(m)
                        values.append((r["image_id"], value))
                    per[name] = hinge._per_image(values)
                for base in ("raw", "control"):
                    per[f"extended_minus_{base}"] = {
                        i: per["extended"][i] - per[base][i] for i in ids
                    }
                metrics[metric] = {name: hinge._boot(v, ids, draws) for name, v in per.items()}
            scores[f"{direction}:{channel}"] = metrics
    return scores


def category(value):
    return 0 if abs(value) < hinge.SIGN_ZERO else np.sign(value)


@torch.inference_mode()
def measure(by_image, lists):
    circ, coco = hinge.Circuit(), hinge.load_coco()
    weight = circ.W_out[hinge.ANCHOR_TYPE * 4 + hinge.OFFSETS["dw"]]
    output = []
    max_error = dict(gate=0.0, channel229=0.0, full_sum=0.0)
    for number, (iid, saved) in enumerate(sorted(by_image.items()), 1):
        img = hinge.fb.image_tensor(circ.model, coco, iid)
        il, _ = circ.model.transform([img])
        x = circ.block[:-1](il.tensors)[0]
        _, h_base, post_base, _ = circ.explicit(x)
        xpad = F.pad(x, (1, 1, 1, 1))
        for row in saved:
            r, c = row["recipient"]
            g0 = float(h_base[229, r, c])
            for name in INPUTS:
                key = row["cfg"][name]
                _, h, post, _ = circ.explicit(
                    hinge.swap_window(xpad, tuple(row["recipient"]), tuple(row["donor"]), [int(name)])
                )
                contribution = (post[:, r, c] - post_base[:, r, c]) * weight
                measured = key["total_dw"]
                errors = {
                    "gate": abs(float(h[229, r, c]) - g0 - key["d_gate"]),
                    "channel229": abs(float(contribution[229]) - key["route_dw"]),
                    "full_sum": abs(float(contribution.double().sum()) - measured),
                }
                for check, error in errors.items():
                    if not np.isfinite(error) or error > hinge.TOL:
                        raise ValueError(f"Image {iid}, swap {name}: {check} replay error {error}")
                    max_error[check] = max(max_error[check], error)
                output.append({
                    "image_id": iid, "direction": row["direction"], "input": name,
                    "recipient": row["recipient"], "donor": row["donor"], "measured": measured,
                    **{label: float(contribution[channels].double().sum()) for label, channels in lists.items()},
                })
        if number % 20 == 0 or number == len(by_image):
            print(f"{number}/{len(by_image)} images, {len(output)} swap rows", flush=True)
    return output, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--limit", type=int, help="Smoke check on that many evaluation images")
    args = parser.parse_args()
    stem = hinge.AUDIT / f"shortlist_single_swap_transfer_{args.tag}"
    paths = [Path(f"{stem}{suffix}") for suffix in (".json", "_summary.md")]
    if any(path.exists() for path in paths):
        parser.error("output tag already exists")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    nom = json.loads(REVERSAL_MANIFEST.read_text())["nomination"]
    lists = {"raw": RAW, "extended": RAW + nom["frozen_list"], "control": RAW + nom["frozen_control"]}
    if lists["extended"][3:] != [621, 255, 554, 596, 135] or lists["control"][3:] != [653, 484, 65, 331, 402]:
        raise ValueError("Channel lists differ from the frozen reversal comparison")

    ids, pairs, _ = hinge.evaluation_pairs()
    expected = {
        (p["image_id"], direction, tuple(p[recipient]), tuple(p[donor]))
        for p in pairs
        for direction, recipient, donor in (
            ("into_active", "active", "inactive"), ("into_inactive", "inactive", "active")
        )
    }
    saved = json.loads(HINGE_RESULTS.read_text())["rows"]
    observed = {(r["image_id"], r["direction"], tuple(r["recipient"]), tuple(r["donor"])) for r in saved}
    if len(saved) != 2 * len(pairs) or observed != expected:
        raise ValueError("Saved hinge rows do not cover exactly the frozen pair-directions")
    by_image = defaultdict(list)
    chosen = set(sorted({r["image_id"] for r in saved})[:args.limit]) if args.limit else set(ids)
    for row in saved:
        if row["image_id"] in chosen:
            by_image[row["image_id"]].append(row)

    rows, checks = measure(by_image, lists)
    scores = score(rows)
    label = ("Post hoc intervention transfer on previously used [3000:3200] images. "
             "Channel lists fixed from the joint-swap reversal study. "
             "Single swaps were previously scored for the channel-229 hinge endpoint.")
    md = [
        f"# Single-swap shortlist transfer ({args.tag})", "", label,
        f"\n{len(by_image)} images, {len(rows)} rows across two inputs and two directions.",
        f"Replay maximum absolute errors {checks}. [4000:5000] was sealed.",
    ]
    for metric in ("mae", "sign_agreement"):
        md += ["", f"## {metric}", "",
               "| Direction and input | Raw | Extended | Control | Extended − raw | Extended − control |",
               "|---|---:|---:|---:|---:|---:|"]
        for condition, data in scores.items():
            cells = [hinge.ci(v) for v in data[metric].values()]
            md.append("| " + " | ".join([condition, *cells]) + " |")
    with paths[0].open("x") as out:
        json.dump({"label": label, "channels": lists, "checks_max": checks, "scores": scores,
                   "inputs_sha256": {p.name: hinge.sha256(p) for p in (HINGE_RESULTS, REVERSAL_MANIFEST)},
                   "rows": rows}, out, separators=(",", ":"))
    with paths[1].open("x") as out:
        out.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
