"""Pixel gate for shared headroom scaling of natural and shuffled surrounds."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

import natural_surround_controls as controls
from natural_surround_pixel_gate import BUDGET, manifest as base_manifest
from spatial_trace_runner import store

MIN_RMS = 0.06
SAFETY = 0.999


def max_scale(baselines, perturbation):
    """Largest scale that keeps each RGB channel in range in both arms."""
    bound = torch.where(perturbation > 0, (1 - baselines) / perturbation,
                        torch.where(perturbation < 0, -baselines / perturbation, torch.inf))
    return min(1.0, max(0.0, SAFETY * float(bound.min())))


def assess(env, image, cell):
    grid = env["grid"]
    _, ys, xs = grid._geom(cell)
    _, mask = grid.masks()
    iid = image["image_id"]
    w, native = grid.texture(image, cell, "nat", controls.CONFIG["contrast"],
                             env["b89"]["protocol"]["seed"])
    natural = mask * w
    arms = ("S", "CS")
    empty = torch.zeros_like(natural)
    base = torch.stack([controls.render(grid, image, cell, a, empty)[0][:, ys, xs] for a in arms])
    row = dict(image_id=iid, cell=cell, native_rms=native, attempts=[], accepted=None)
    if native < controls.CONFIG["bars"]["min_native_rms"]:
        return row | dict(stop="native_rms")
    if bool(((base < 0) | (base > 1)).any()):
        return row | dict(stop="center_baseline_clips")
    region = mask > 0.5
    rms = lambda p: float(p[region].square().mean().sqrt())
    target = rms(natural)
    natural_cap = max_scale(base, natural)
    row["natural_scale_cap"] = natural_cap
    if target * natural_cap < MIN_RMS:
        return row | dict(stop="natural_headroom_floor")
    for k in range(BUDGET):
        seed = controls.seeds(iid, cell, "annulus_matched", k)
        shuffled = mask * controls.annulus_matched(grid, image, cell, seed, w)
        shuf_rms = rms(shuffled)
        if shuf_rms == 0:
            row["attempts"].append(dict(seed=seed, failures=["zero_shuffle"]))
            continue
        matched = shuffled * (target / shuf_rms)
        scale = min(natural_cap, max_scale(base, matched))
        if target * scale < MIN_RMS:
            row["attempts"].append(dict(seed=seed, scale=scale, failures=["shared_headroom_floor"]))
            continue
        rendered = {name: {a: controls.render(grid, image, cell, a, scale * p) for a in arms}
                    for name, p in (("nat", natural), ("shuf", matched))}
        stats = controls.pair_stats(grid, cell, rendered, native)
        fed = [stats["arms"][name]["S"]["fed"]["rms_annulus"] for name in ("nat", "shuf")]
        if min(fed) < MIN_RMS:
            stats["failures"].append("fed_headroom_floor")
        row["attempts"].append(dict(seed=seed, scale=scale, shuffled_rms_scale=target / shuf_rms,
                                    fed_rms=fed, stats=stats, failures=stats["failures"]))
        if not stats["failures"]:
            row["accepted"] = k
            return row
    return row | dict(stop="retry_budget")


def manifest():
    m = base_manifest()
    m["hashes"][store.rel(Path(__file__))] = store.sha256(__file__)
    m["hashes"][store.rel(controls.REPO / "research/natural_surround_pixel_gate.py")] = store.sha256(
        controls.REPO / "research/natural_surround_pixel_gate.py")
    m["exposure"] += " The prior pixel gate also used these images, with unscaled natural stimuli."
    m["min_fed_annulus_rms"] = MIN_RMS
    m["scale_safety_factor"] = SAFETY
    m["scale_rule"] = "Match unclipped surround RMS, then apply one shared RGB headroom cap over S and CS."
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "run"))
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    root = controls.OUT / f"headroom_gate__{args.tag}"
    planned = manifest()
    path = root / "manifest.json"
    if args.step == "freeze":
        root.mkdir()
        store.write_json(path, planned)
        print(f"Frozen {path} before reading pixels")
        return
    if json.loads(path.read_text()) != planned:
        raise SystemExit("Frozen inputs or settings changed")
    out = root / "result.json"
    if out.exists():
        raise SystemExit(f"{out} already exists")
    env = controls.pixel_env()
    rows = []
    for i, iid in enumerate(planned["image_ids"], 1):
        img = env["load"](iid)
        rows.extend(assess(env, img, tuple(cell)) for cell in planned["cells"])
        print(f"[{i}/{len(planned['image_ids'])}] {iid}", flush=True)
    accepted = [r["attempts"][r["accepted"]] for r in rows if r["accepted"] is not None]
    failures = Counter(r["stop"] for r in rows if r["accepted"] is None)
    failed_draws = Counter(f for r in rows if r["accepted"] is None for a in r["attempts"] for f in a["failures"])
    rate = len(accepted) / len(rows)
    summary = dict(cells=len(rows), accepted=len(accepted), pass_fraction=rate,
                   passed=rate >= controls.CONFIG["bars"]["min_pass_fraction"],
                   failed_cells=failures, failed_draws_in_rejected_cells=failed_draws,
                   scale=controls.q([a["scale"] for a in accepted]),
                   fed_natural_rms=controls.q([a["fed_rms"][0] for a in accepted]),
                   max_clipping=max((a["stats"]["max_clip_fraction"] for a in accepted), default=None))
    store.write_json(out, dict(manifest_sha256=store.sha256(path), detector_forwards=0,
                               summary=summary, rows=rows))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
