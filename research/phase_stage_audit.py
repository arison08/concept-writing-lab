"""Locate changes in phase prediction error using sealed phase-run records."""
import argparse
import json
from pathlib import Path

import numpy as np

from phase_engine import score, store
from phase_engine.engine import check_failures


def audit(run, label):
    manifest = json.loads((run / "manifest.json").read_text())
    protocol = store.load_protocol(manifest["protocol_path"])
    if store.sha256(protocol["_path"]) != manifest["protocol_sha256"]:
        raise SystemExit("Protocol hash mismatch")
    _, images = store.read_run(run, expected_ids=manifest["image_ids"])
    if any(check_failures(image, protocol["checks"]["tolerance"]) for image in images):
        raise SystemExit("Measurement checks failed")
    records = [row for row in score.assemble(images) if not row["clipped"]]
    taps = manifest["taps"]
    k = manifest["readout_keys"].index("g229_pre")
    measured = np.array([row["J"][k] for row in records])
    reference, keep = score.center(measured, records, score.group)
    reference, records = reference[keep], [row for row, use in zip(records, keep) if use]
    previous = None
    lines = ["# Where two-grating phase predictions lose accuracy", "",
             f"Post hoc audit of {len(records):,} unclipped joint arms across {len(images)} discovery images. "
             "Every prediction is the saved sum of isolated responses at a tap, propagated through the remaining detector. "
             "Errors are centered within image, cell, grating pair, contrast and absolute A phase.", "",
             "| Tap | Phase-profile R² | Change in phase MSE from preceding tap [95% CI] |",
             "|---|---:|---:|"]
    for tap in taps:
        pred = np.array([row["pred"][f"tap:{tap}"][k] for row in records])
        centered, _ = score.center(pred, records, score.group)
        error = centered - reference
        squared = error ** 2
        delta = "—"
        if previous is not None:
            _, paired = score.per_image(squared - previous, records)
            low, high = score.boot(paired, 5000, 20261201)
            delta = f"{paired.mean():+.5f} [{low:+.5f}, {high:+.5f}]"
        lines.append(f"| {tap} | {score.r2(error, reference):.3f} | {delta} |")
        previous = squared
    lines.extend(["", "Differences are image-weighted with paired image bootstraps. Intervals are pointwise. "
                  "Each difference includes interactions with errors already present at the preceding tap. "
                  "It measures the cost of imposing additivity at a later stage and does not isolate a block's causal effect.",
                  "", f"Source shard and prediction digest `{store.digest_of_shards(run)}`."])
    out = run / f"stage_audit__{label}.md"
    with out.open("x") as fh:
        fh.write("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    audit(args.run, args.label)
