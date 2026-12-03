"""Compare a saved FCOS person-row edit with its patch teacher on test images."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import fcos_aug_pilot as pilot
import fcos_fpn_direction as fpn
import fcos_mechanism as mech
from fcos_person_row_edit import fit_image, hashes


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    if hashes() != manifest["code_sha256"] or pilot.sha(pilot.CHECKPOINT) != manifest["weights_sha256"]:
        raise SystemExit("Edit provenance differs")
    if set(manifest["test"]) & (set(manifest["fit"]) | set(manifest["calibration"])):
        raise SystemExit("Fit, calibration and test cohorts overlap")
    fit = json.loads((args.run / "fit.json").read_text())
    row = torch.tensor(fit["row"])
    device = torch.device(args.device)
    coco, _, _, _ = pilot.coco_and_order()
    model = pilot.load_model(device, mech.FLOOR)
    rows = []
    for iid in manifest["test"]:
        sample = fit_image(model, coco, device, iid)
        if sample is None:
            continue
        x, y, preserve = sample
        pred = x @ row
        rows.append({"image_id": iid, "teacher": y.tolist(), "prediction": pred.tolist(),
                     "error_mse": float((pred - y).square().mean()), "zero_mse": float(y.square().mean()),
                     "preservation_rms": float((preserve @ row).square().mean().sqrt()) if len(preserve) else None})
    if not rows:
        raise SystemExit("No eligible test targets")
    a = np.array([[x["error_mse"], x["zero_mse"]] for x in rows])
    indices = np.random.default_rng(fpn.SEED).integers(0, len(a), (5000, len(a)))
    draws = a[indices].mean(1)
    r2 = 1 - a[:, 0].mean() / a[:, 1].mean()
    ci = np.percentile(1 - draws[:, 0] / draws[:, 1], [2.5, 97.5]).tolist()
    score = {"n_images": len(rows), "n_candidates": sum(len(x["teacher"]) for x in rows),
             "image_weighted_mse": a.mean(0).tolist(), "r2_vs_zero": float(r2), "ci": ci,
             "diagnostic_sha256": pilot.sha(Path(__file__)),
             "manifest_sha256": pilot.sha(args.run / "manifest.json"), "fit_sha256": pilot.sha(args.run / "fit.json")}
    pilot.write_new(args.run / "teacher_diagnostic.json", {**score, "rows": rows})
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main()
