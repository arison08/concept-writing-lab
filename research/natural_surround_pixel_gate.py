"""Freeze and run the pixel-only natural surround feasibility gate."""

import argparse
import json
from pathlib import Path

import natural_surround_controls as controls
from spatial_trace_runner import store

BUDGET = 64
EXPOSURE = ("Boundary validation images, disjoint from control development. "
            "Block89 v1 measured and reported the identical natural arm and old shuffle. "
            "The redesigned shuffle is new on this group. Both reserved slices remain sealed.")


def manifest():
    trace_path = controls.REPO / "research/spatial_trace_protocols/input53_surround_trace.toml"
    trace = store.load_protocol(trace_path)
    ids, provenance = store.split_ids(trace, "evaluation")
    disc, _ = store.split_ids(trace, "discovery")
    if len(ids) != 46 or len(set(ids)) != len(ids) or set(ids) & set(disc):
        raise SystemExit("Expected 46 unique evaluation images disjoint from discovery")
    files = [Path(__file__), controls.SCRIPT, controls.B89_TOML, trace_path,
             controls.REPO / "research/block89_transfer.py",
             controls.REPO / "research/visual_runner/families.py",
             controls.REPO / "research/far_background_cues.py",
             controls.REPO / "research/audit/natural_surround_runs/comparison__v3.md"]
    return dict(image_ids=ids, provenance=provenance, cells=trace["units"]["cells"],
                exposure=EXPOSURE, retry_budget=BUDGET,
                tuning="64 selected post hoc on the discovery subset; fixed before this pixel run",
                denominator="all prespecified cells including natural-arm failures",
                detector_forwards=0, config=controls.CONFIG,
                hashes={store.rel(p): store.sha256(p) for p in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "run"))
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    root = controls.OUT / f"pixel_gate__{args.tag}"
    planned = manifest()
    path = root / "manifest.json"
    if args.step == "freeze":
        root.mkdir()
        store.write_json(path, planned)
        print(f"Frozen {path} ({len(planned['image_ids'])} images, no pixels read)")
        return
    if json.loads(path.read_text()) != planned:
        raise SystemExit("Frozen inputs or settings changed")
    out = root / "result.json"
    if out.exists():
        raise SystemExit(f"{out} already exists")
    env = controls.pixel_env()
    controls.ENV_B89_SEED[0] = env["b89"]["protocol"]["seed"]
    controls.BUDGET[0] = BUDGET
    rows = []
    for i, iid in enumerate(planned["image_ids"], 1):
        image = env["load"](iid)
        rows.extend(controls.cell_record(env, image, tuple(cell)) for cell in planned["cells"])
        print(f"[{i}/{len(planned['image_ids'])}] {iid}", flush=True)
    summary = controls.summarise(rows)
    if not all(summary["checks"].values()):
        raise SystemExit("Pixel replay check failed")
    scored = summary["annulus_matched"]
    store.write_json(out, dict(manifest_sha256=store.sha256(path), detector_forwards=0,
                               passed=scored["meets_cell_bar"], summary=summary, rows=rows))
    print(json.dumps(dict(cells=summary["cells"], accepted=scored["accepted"],
                          clean=summary["natural_arm_eligible"],
                          clean_pass=scored["pass_fraction_eligible"],
                          passed=scored["meets_cell_bar"],
                          unaccepted=scored["unaccepted_best_failures"]), indent=1))


if __name__ == "__main__":
    main()
