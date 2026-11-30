"""Decompose the vertical-phase person-margin contrast in the first classification head."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from natural_orientation_attenuation import HEADROOM, RADIUS, spectral_design
from natural_orientation_phase_control import matched_edits
from upstream_visual_transfer import window_patch
from upstream_visual_tuning import extract


SOURCE = hinge.AUDIT / "natural_orientation_phase_control_v1.json"
TOP_K = 8
ANCHOR = 5
CLASSES = 91


def post_and_margin(circuit, head, x, cell):
    r, c = cell
    feat0 = circuit.block[-1](x[None])
    post = head[0](feat0)
    logits = head[1](post)[0, :, r, c]
    start = ANCHOR * CLASSES
    return post[0, :, r, c], float(logits[start + 1] - logits[start])


@torch.inference_mode()
def replay(saved):
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    head = circuit.model.head.classification_head.module_list[0]
    weights = head[1].weight[:, :, 0, 0].double()
    start = ANCHOR * CLASSES
    readout = weights[start + 1] - weights[start]
    rng = np.random.default_rng(hinge.BOOT_SEED)
    design = spectral_design()
    rgb_weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    checks = {"saved_direct": 0.0, "saved_isolated": 0.0, "channel_sum": 0.0, "rms": 0.0}
    rows = []
    for n, (iid, cells) in enumerate(sorted(saved.items()), 1):
        raw = hinge.fb.image_tensor(circuit.model, coco, iid)
        image = HEADROOM + (1 - 2 * HEADROOM) * raw
        base = extract(circuit, image)
        lum = (image * rgb_weights).sum(0).numpy()
        for stored in cells:
            r, c = cell = tuple(stored["cell"])
            y, x = 16 * r + 8, 16 * c + 8
            ys, xs = slice(y - RADIUS, y + RADIUS), slice(x - RADIUS, x + RADIUS)
            window = (slice(r - 1, r + 2), slice(c - 1, c + 2))
            _, base_margin = post_and_margin(circuit, head, base, cell)
            edits = matched_edits(lum[ys, xs], design, rng)
            rms = float(np.sqrt(np.mean(edits**2, axis=(1, 2))).mean())
            checks["rms"] = max(checks["rms"], abs(rms - stored["rms"]))
            route_vectors, effects, isolated_effects = [], [], []
            for name, edit in zip(("aligned_vertical", "shuffled_vertical"), edits[2:]):
                for sign in (1, -1):
                    changed = image.clone()
                    changed[:, ys, xs] += sign * torch.from_numpy(edit)
                    donor = extract(circuit, changed)
                    post, margin = post_and_margin(circuit, head, donor, cell)
                    _, isolated_margin = post_and_margin(
                        circuit, head, window_patch(base, donor, 53, window), cell)
                    direct, isolated = margin - base_margin, isolated_margin - base_margin
                    expected = stored["effects"][name][str(sign)]
                    checks["saved_direct"] = max(checks["saved_direct"], abs(direct - expected["direct"][5][4]))
                    checks["saved_isolated"] = max(checks["saved_isolated"], abs(isolated - expected["via53"][5][4]))
                    route_vectors.append(post.double())
                    effects.append(direct)
                    isolated_effects.append(isolated)
            per_channel = (route_vectors[0] + route_vectors[1] - route_vectors[2] - route_vectors[3]) * readout / 2
            measured = (effects[0] + effects[1] - effects[2] - effects[3]) / 2
            via53 = (isolated_effects[0] + isolated_effects[1] - isolated_effects[2] - isolated_effects[3]) / 2
            checks["channel_sum"] = max(checks["channel_sum"], abs(float(per_channel.sum()) - measured))
            rows.append({"image_id": iid, "cell": cell, "measured": measured, "via53": via53,
                         "contributions": per_channel.tolist()})
        if n % 10 == 0 or n == len(saved):
            print(f"{n}/{len(saved)} images", flush=True)
    if max(checks.values()) > 1e-4 or not np.isfinite(list(checks.values())).all():
        raise ValueError(f"Failed replay or decomposition {checks}")
    return rows, checks, readout.numpy()


def analysis(rows, weight):
    ids = sorted({r["image_id"] for r in rows})
    shuffled = np.random.default_rng(hinge.BOOT_SEED).permutation(ids)
    train, test = sorted(shuffled[:len(ids)//2].tolist()), sorted(shuffled[len(ids)//2:].tolist())
    train_set, test_set = set(train), set(test)
    fit = [r for r in rows if r["image_id"] in train_set]
    eval_rows = [r for r in rows if r["image_id"] in test_set]
    magnitude = np.mean(np.stack([
        np.mean([np.abs(r["contributions"]) for r in fit if r["image_id"] == iid], axis=0)
        for iid in train
    ]), axis=0)
    chosen = np.argsort(-magnitude, kind="stable")[:TOP_K]
    control = np.argsort(-np.abs(weight), kind="stable")[:TOP_K]
    draws = np.random.default_rng(hinge.BOOT_SEED).integers(0, len(test), (hinge.BOOT_REPS, len(test)))

    def stats(values):
        return hinge._boot(hinge._per_image(values), test, draws)

    # Equal image weight in the discovery median for the constant-only baseline.
    counts = {i: sum(r["image_id"] == i for r in fit) for i in train}
    ranked = sorted([(r["measured"], 1 / counts[r["image_id"]]) for r in fit])
    cum = np.cumsum([mass for _, mass in ranked])
    constant = ranked[np.searchsorted(cum, cum[-1] / 2)][0]
    mae = defaultdict(list)
    contrasts = defaultdict(list)
    for r in eval_rows:
        v = np.array(r["contributions"])
        preds = {"eight": v[chosen].sum(), "weight_control": v[control].sum(),
                 "zero": 0.0, "constant": constant, "via53": r["via53"]}
        err = {name: abs(pred - r["measured"]) for name, pred in preds.items()}
        for name, val in err.items():
            mae[name].append((r["image_id"], val))
            if name != "eight":
                contrasts[name].append((r["image_id"], err["eight"] - val))
    return {"chosen": chosen.tolist(), "control": control.tolist(), "discovery": train, "evaluation": test,
            "constant": constant, "mae": {k: stats(v) for k, v in mae.items()},
            "eight_minus": {k: stats(v) for k, v in contrasts.items()},
            "evaluation_mean": {k: stats([(r["image_id"], r[k]) for r in eval_rows])
                                for k in ("measured", "via53")},
            "evaluation_signed_contributions": {
                int(ch): stats([(r["image_id"], r["contributions"][ch]) for r in eval_rows]) for ch in chosen
            }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    stem = hinge.AUDIT / f"natural_phase_classification_trace_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    source = json.loads(SOURCE.read_text())
    saved = defaultdict(list)
    for row in source["rows"]:
        saved[row["image_id"]].append(row)
    if len(source["rows"]) != 184 or len(saved) != 38:
        raise ValueError("Unexpected phase-control population")
    torch.set_num_threads(2)
    rows, checks, weights = replay(saved)
    results = analysis(rows, weights)
    lines = [
        f"# Vertical phase classification trace ({args.tag})", "",
        "Previously evaluated patches from 38 images. Type-5 person-minus-background logit at the fixed cell.",
        "Contrast is the average response across both signs of aligned vertical edits minus the same shuffled average.",
        "Post-depthwise activations times the person-minus-background readout weights sum to the measured contrast.",
        "An upstream input-53 patch is measured separately from classification-head readout channels.",
        f"Replay checks {checks}. [4000:5000] stayed sealed.", "",
        "The original effect was selected from the phase study. The 19/19 split tests shortlist transfer "
        "within these previously exposed images. It does not independently confirm the original signal.", "",
        f"Eight channels chosen on discovery by mean absolute contribution: {results['chosen']}.",
        f"Weight-only control: {results['control']}. Discovery median constant: {results['constant']:+.5f}.",
        "", "| Evaluation margin change | Image-weighted mean [95% interval] |", "|---|---:|",
    ]
    for name, val in results["evaluation_mean"].items():
        lines.append(f"| {name} | {hinge.ci(val)} |")
    lines += ["", "| Prediction | MAE | Eight minus this MAE |", "|---|---:|---:|"]
    for name, val in results["mae"].items():
        delta = results["eight_minus"].get(name)
        lines.append(f"| {name} | {hinge.ci(val)} | {hinge.ci(delta)} |")
    lines += ["", "| Selected channel | Evaluation signed contribution |", "|---|---:|"]
    for ch, val in results["evaluation_signed_contributions"].items():
        lines.append(f"| {ch} | {hinge.ci(val)} |")
    with jf.open("x") as f:
        json.dump({"source_sha256": hinge.sha256(SOURCE), "checks": checks, "results": results,
                   "rows": rows}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
