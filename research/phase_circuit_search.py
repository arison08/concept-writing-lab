"""ACDC-style backward pruning of early channel corrections, with matched-budget replay."""
import argparse
import json
import re
from pathlib import Path
from time import monotonic

import numpy as np
import torch

import phase_early_channels as early
from phase_engine import score, store
from phase_engine.device import backend, make_detector


SCRIPT = Path(__file__).resolve()
DEFAULT_FREEZE = store.RUNS / "phase_early_channels__frozen__v1.json"


def candidates(active):
    return {
        site: [sorted(set(channels) - {channel}) for channel in channels]
        for site, channels in active.items()
    }


def select(options, losses):
    return {
        site: min(sets, key=lambda channels: (losses[early.setkey(site, channels)], channels))
        for site, sets in options.items()
    }


def identify(proto, frozen_path):
    return {
        **early.identity(proto),
        "search_sha256": store.sha256(SCRIPT),
        "frozen": store.rel(frozen_path),
        "frozen_sha256": store.sha256(frozen_path),
    }


def execution(args):
    return {**backend(args.device), "state_batch": args.state_batch, "image_batch": args.image_batch}


def anchors(proto):
    return {
        site: {"empty": [], "full": list(range(proto["sites"]["channels"]))}
        for site in early.SITES
    }


def discover(args, proto, frozen, identity):
    src = early.Source(proto["sources"]["discovery"], proto["sources"]["pair"])
    if src.man["split"] != "discovery" or set(src.man["image_ids"]) & set(frozen["image_ids"]):
        raise SystemExit("Discovery source must be disjoint from validation")
    ids = proto["smoke"]["images"][:1] if args.smoke else src.man["image_ids"]
    cells = proto["smoke"]["cells"] if args.smoke else src.man["cells"]
    sizes = [1, 2] if args.smoke else proto["sets"]["sizes"]
    active = {site: list(range(3 if args.smoke else proto["sites"]["channels"])) for site in early.SITES}
    manifest = {
        **identity, "stage": "discovery", "smoke": args.smoke,
        "source_digest": src.digest, "source_manifest_sha256": store.sha256(src.dir / "manifest.json"),
        "images": ids, "cells": cells, "sizes": sizes, "execution": execution(args),
    }
    run = early.open_run(args.directory, manifest)
    det = make_detector(proto["measure"]["threads"], args.device)
    sites = early.Sites(det, args.state_batch)
    grid = src.grid()
    history = []
    while len(active[early.SITES[0]]) > min(sizes):
        options = candidates(active)
        labels = anchors(proto)
        for site, sets in options.items():
            labels[site].update({f"candidate_{i}": channels for i, channels in enumerate(sets)})
        count = len(active[early.SITES[0]]) - 1
        variants = early.variants_of(labels)
        losses = {}
        round_dir = run.dir / f"keep_{count}"
        round_dir.mkdir(exist_ok=True)
        # Each image has equal weight. Store the per-image losses so resuming a
        # search never repeats GPU work for a finished image.
        for index, iid in enumerate(ids, 1):
            path = round_dir / f"image_{iid}.json"
            if not path.exists():
                start = monotonic()
                sh = early.source_image(det, sites, src, grid, iid, cells, variants,
                                        args.image_batch, proto["measure"]["tolerance"])
                scorer = early.Scorer(early.rows_of([sh]), 1, 0)
                early.write_json(path, {key: float(scorer.mse(key)[0]) for key in variants})
                print(f"[keep {count}, image {index}/{len(ids)}] {iid}: {len(variants)} sets, "
                      f"{monotonic() - start:.1f}s", flush=True)
            for key, value in json.loads(path.read_text()).items():
                losses.setdefault(key, []).append(value)
        means = {key: float(np.mean(values)) for key, values in losses.items()}
        active = select(options, means)
        history.append({"size": count, "selected": active, "candidate_mse": means})
    result = {"manifest_sha256": store.sha256(run.dir / "manifest.json"), "history": history}
    early.write_json(run.dir / "selection.json", result)
    print(f"Saved {store.rel(run.dir / 'selection.json')}")


def comparison(rows, labels, proto, level):
    cfg = proto["score"]
    scorer = early.Scorer(rows, cfg["bootstrap_reps"], cfg["bootstrap_seed"], level)
    result = {}
    for site in early.SITES:
        existing = scorer.site(site, labels, proto["sets"]["sizes"], cfg["little_gain_fraction"])
        lab = labels[site]
        empty = scorer.mse(early.setkey(site, lab["empty"]))
        full = scorer.mse(early.setkey(site, lab["full"]))
        for size, entry in existing["sizes"].items():
            channels = lab[f"pruned_{size}"]
            pruned = scorer.mse(early.setkey(site, channels))
            controls = ([n for n in lab if n.startswith("single_")] if size == "1" else
                        [n for n in lab if n.startswith(f"random_{size}_")])
            baselines = {
                "random_mean": np.mean([scorer.mse(early.setkey(site, lab[n])) for n in controls], axis=0),
                **{name: scorer.mse(early.setkey(site, lab[f"{name}_{size}"])) for name in ("ranked", "magnitude")},
            }
            entry["pruned"] = {"channels": channels, **scorer.stats(pruned, empty, full)}
            entry["paired_mse_reduction"] = {
                name: dict(zip(("mean", "ci"), scorer.mean_ci(values - pruned)))
                for name, values in baselines.items()
            }
        result[site] = existing
    return result


def attach_targets(predicted, reference, variants, tol):
    if predicted["cell"] != reference["cell"] or predicted["iso"].keys() != reference["iso"].keys():
        raise SystemExit("Replay cell or isolated keys differ")
    if any(abs(v - reference["iso"][k]) > tol for k, v in predicted["iso"].items()):
        raise SystemExit("Isolated gates differ from reference")
    for arm, saved in zip(predicted["arms"], reference["arms"], strict=True):
        if arm["id"] != saved["id"] or arm["params"] != saved["params"]:
            raise SystemExit("Replay arm differs from reference")
        if any(abs(value - saved["pred"][key]) > tol
               for key, value in arm["pred"].items() if key in saved["pred"]):
            raise SystemExit("Replay prediction differs from reference")
        arm["pred"] = {**arm["pred"], **saved["pred"]}
        if variants.keys() - arm["pred"].keys():
            raise SystemExit("Comparison variants are missing")
        arm["target"] = saved["target"]


def evaluate(args, proto, frozen, identity, source):
    search_manifest = args.directory / "manifest.json"
    selection_path = args.directory / "selection.json"
    if not search_manifest.is_file() or not selection_path.is_file():
        raise SystemExit(f"Discovery is incomplete for tag {args.tag}. Finish discover before evaluating.")
    search = json.loads(search_manifest.read_text())
    selection = json.loads(selection_path.read_text())
    if (search["smoke"] or selection["manifest_sha256"] != store.sha256(search_manifest)
            or any(search[k] != v for k, v in identity.items())):
        raise SystemExit("Evaluation requires a full discovery selection under the same code and freeze")

    source_manifest = source / "manifest.json"
    if not source_manifest.is_file():
        raise SystemExit(f"No measurement manifest in {source}")
    man = json.loads(source_manifest.read_text())
    if (man["stage"] not in {"measure_prior", "measure_new"} or man["smoke"]
            or man["frozen_sha256"] != identity["frozen_sha256"]
            or man["image_ids"] != frozen["image_ids"] or man["cells"] != frozen["cells"]):
        raise SystemExit("Expected a full prior or new measurement for the same freeze")
    missing = [iid for iid in man["image_ids"] if not (source / "shards" / f"image_{iid}.json.gz").exists()]
    if missing:
        raise SystemExit(f"{source.name}: {len(missing)} images still need the original measurement")
    _, refs = early.load_measured(source)

    labels = {site: dict(frozen["labels"][site]) for site in early.SITES}
    for step in selection["history"]:
        if step["size"] in proto["sets"]["sizes"]:
            for site in early.SITES:
                labels[site][f"pruned_{step['size']}"] = step["selected"][site]
    variants = early.variants_of(labels)
    original = early.variants_of(frozen["labels"])
    replay = {k: v for k, v in variants.items() if k not in original}
    # Replay the full stem as an invariant, retaining the original baseline for scoring.
    full_stem = early.setkey("stem", range(proto["sites"]["channels"]))
    replay[full_stem] = original[full_stem]
    pair, = man["stimulus"]["pairs"]
    grid = early.grid_for(man["stimulus"], man["phases"], pair)
    manifest = {
        **identity, "stage": man["stage"], "selection_sha256": store.sha256(selection_path),
        "source": store.rel(source), "source_manifest_sha256": store.sha256(source_manifest),
        "source_digest": store.digest_of_shards(source), "labels": labels,
        "execution": execution(args), "images": man["image_ids"], "cells": man["cells"],
    }
    run = early.open_run(args.directory / man["stage"], manifest)
    det = make_detector(proto["measure"]["threads"], args.device)
    sites = early.Sites(det, args.state_batch)
    tol = proto["measure"]["tolerance"]
    for index, (iid, ref) in enumerate(zip(man["image_ids"], refs, strict=True), 1):
        if run.done(iid):
            continue
        if ref["image_id"] != iid or [c["cell"] for c in ref["cells"]] != man["cells"]:
            raise SystemExit("Reference image or cells differ from manifest")
        ctx = {"image_id": iid, "raw": det.hinge.fb.image_tensor(det.model, det.coco, iid), "cache": {}}
        cells = []
        for saved in ref["cells"]:
            if max(saved["checks"].values()) > tol:
                raise SystemExit("Original replay checks failed")
            pc, state = early.predict_cell(det, sites, grid, ctx, saved["cell"], replay, args.image_batch)
            del state
            attach_targets(pc, saved, variants, tol)
            cells.append(pc)
        run.write_shard(iid, {"image_id": iid, "cells": cells})
        print(f"[{man['stage']} {index}/{len(refs)}] {iid}: {len(replay)} replay sets", flush=True)
    shards = [store.read_json_gz(run.shards / f"image_{iid}.json.gz") for iid in man["image_ids"]]
    rows = early.rows_of(shards)
    if len(rows) != len(man["image_ids"]) * len(man["cells"]) * len(grid["grid"]):
        raise SystemExit("Incomplete evaluation grid")
    result = comparison(rows, labels, proto, frozen["rule"]["interval"])
    early.write_json(run.dir / "comparison.json", {"images": len(refs), "arms": len(rows),
                                                  "interval": frozen["rule"]["interval"], "sites": result})
    lines = [
        "# Early circuit search comparison", "",
        f"Saved {pair['a']['period']}/{pair['b']['period']} px joint targets on {len(refs)} validation images.",
        "Lower image-weighted phase MSE is better.", "",
        "| Site | Channels | Pruned set | Pruned MSE | Solo rank | Magnitude | Random mean |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for site, values in result.items():
        for size, entry in values["sizes"].items():
            channels = ", ".join(map(str, entry["pruned"]["channels"]))
            mses = " | ".join(f"{entry[name]['mse']:.6f}" for name in ("pruned", "ranked", "magnitude", "random_mean"))
            lines.append(f"| {site} | {size} | {channels} | {mses} |")
    lines += ["", "The JSON includes paired image-bootstrap intervals for each comparison."]
    (run.dir / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {store.rel(run.dir / 'report.md')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    for stage in ("discover", "evaluate"):
        cmd = sub.add_parser(stage)
        cmd.add_argument("--tag", required=True)
        cmd.add_argument("--frozen", type=Path, default=DEFAULT_FREEZE)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        cmd.add_argument("--state-batch", type=int, default=10, help="Downstream arms per batch (default: 10)")
        cmd.add_argument("--image-batch", type=int, default=8, help="Isolated images per batch (default: 8)")
        if stage == "discover":
            cmd.add_argument("--smoke", action="store_true")
        else:
            cmd.add_argument("--source", type=Path, action="append", required=True,
                             help="Completed early-channel measurement directory. Repeat to compare both pairs.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("--tag must use letters, digits, underscores or hyphens")
    if min(args.state_batch, args.image_batch) < 1:
        parser.error("batch sizes must be positive")
    args.directory = store.RUNS / f"phase_circuit_search__{args.tag}"
    proto = early.load()
    frozen = early.load_frozen(args.frozen, proto)
    identity = identify(proto, args.frozen)
    try:
        with torch.inference_mode():
            if args.stage == "discover":
                discover(args, proto, frozen, identity)
            else:
                for source in args.source:
                    evaluate(args, proto, frozen, identity, source.resolve())
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            f"CUDA ran out of memory with --state-batch {args.state_batch} and --image-batch {args.image_batch}. "
            "Let the other GPU job finish and retry with the same tag. "
            "Use a fresh tag for discovery if you reduce either batch size."
        ) from None


if __name__ == "__main__":
    main()
