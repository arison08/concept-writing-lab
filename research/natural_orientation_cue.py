"""Test whether directional texture predicts input 53 in unmodified photographs."""

import argparse
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from upstream_visual_tuning import extract


SPLIT = hinge.AUDIT / "far_background_cues_pilot.json"
TRANSFER = hinge.AUDIT / "upstream_visual_transfer_v1.json"
CELLS = [(r, c) for r in (5, 8, 11, 14) for c in (5, 8, 11, 14)]
RADIUS = 80
CHANNEL = 53


def spectral_design():
    coords = np.arange(2 * RADIUS, dtype=float) - RADIUS + 0.5
    distance = np.hypot(coords[:, None], coords[None, :])
    aperture = np.where(distance < RADIUS, (1 + np.cos(np.pi * distance / RADIUS)) / 2, 0)
    freq = np.fft.fftfreq(len(coords))
    dy, dx = np.meshgrid(freq, freq, indexing="ij")
    magnitude = np.hypot(dy, dx)
    band = (magnitude >= 1 / 48) & (magnitude <= 1 / 24)
    slope = np.tan(np.pi / 8)
    horizontal = band & (np.abs(dx) <= slope * np.abs(dy))
    vertical = band & (np.abs(dy) <= slope * np.abs(dx))
    return aperture, band, horizontal, vertical


def cues(patch, design):
    aperture, band, horizontal, vertical = design
    average = float(np.sum(aperture * patch) / aperture.sum())
    centered = patch - average
    rms = float(np.sqrt(np.sum(aperture * centered**2) / aperture.sum()))
    power = np.abs(np.fft.fft2(aperture * centered)) ** 2
    h, v = power[horizontal].sum(), power[vertical].sum()
    balance = (h - v) / (h + v) if h + v > 0 else 0.0
    return [average, np.log1p(100 * rms), np.log1p(power[band].sum() / aperture.sum()), balance]


@torch.inference_mode()
def extract_split(circuit, coco, ids):
    design = spectral_design()
    rows = []
    for iid in ids:
        image = hinge.fb.image_tensor(circuit.model, coco, iid)
        upstream = extract(circuit, image)[CHANNEL]
        rgb_weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
        lum = (image * rgb_weights).sum(0).numpy()
        for cell_id, (r, c) in enumerate(CELLS):
            y, x = 16 * r + 8, 16 * c + 8
            patch = lum[y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS]
            rows.append({"image_id": iid, "cell": [r, c], "cell_id": cell_id, "cues": cues(patch, design),
                         "activation": float(upstream[r - 1:r + 2, c - 1:c + 2].mean())})
    return rows


def matrices(rows):
    x = np.array([r["cues"] for r in rows]).reshape(-1, len(CELLS), 4)
    y = np.array([r["activation"] for r in rows]).reshape(-1, len(CELLS))
    location = np.broadcast_to(np.eye(len(CELLS))[1:].T, (*y.shape, len(CELLS) - 1))
    x = np.concatenate([location, x], axis=2)
    return x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)


def fit_and_score(fit, test):
    xf, yf = matrices(fit)
    xt, yt = matrices(test)
    per_image = {}
    slopes = {}
    for name, x, x_eval in (("baseline", xf[:, :, :-1], xt[:, :, :-1]), ("orientation", xf, xt)):
        weights, *_ = np.linalg.lstsq(x.reshape(-1, x.shape[-1]), yf.ravel(), rcond=None)
        slopes[name] = weights.tolist()
        prediction = x_eval @ weights
        per_image[name] = np.abs(yt - prediction).mean(axis=1)
    diffs = per_image["orientation"] - per_image["baseline"]
    rng = np.random.default_rng(hinge.BOOT_SEED)
    draws = rng.integers(0, len(diffs), size=(hinge.BOOT_REPS, len(diffs)))
    return {"mae": {name: float(values.mean()) for name, values in per_image.items()},
            "difference": float(diffs.mean()), "ci95": np.percentile(diffs[draws].mean(1), [2.5, 97.5]).tolist(),
            "improved_images": int((diffs < 0).sum()), "weights": slopes}


def verify_cue():
    aperture, *_ = design = spectral_design()
    horizontal = np.broadcast_to(np.cos(2 * np.pi * np.arange(len(aperture))[:, None] / 32), aperture.shape)
    if not (cues(horizontal, design)[-1] > 0.99 and cues(horizontal.T, design)[-1] < -0.99):
        raise ValueError("Directional energy failed the synthetic orientation check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stem = hinge.AUDIT / f"natural_orientation_cue_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    verify_cue()
    split = json.loads(SPLIT.read_text())
    discovery = sorted(split["discovery_images"])
    validation = sorted(split["validation_images"])
    transfer_ids = json.loads(TRANSFER.read_text())["image_ids"]
    if (len(discovery) != 46 or len(validation) != 46 or set(discovery) & set(validation)
            or discovery != sorted(transfer_ids)):
        raise ValueError("Saved discovery and validation IDs do not match the expected split")
    if args.smoke:
        discovery, validation = discovery[:4], validation[:3]

    torch.set_num_threads(2)
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    fit, test = (extract_split(circuit, coco, ids) for ids in (discovery, validation))
    stats = fit_and_score(fit, test)
    if not np.isfinite([stats["difference"], *stats["ci95"]]).all():
        raise ValueError("Nonfinite evaluation")
    lo, hi = stats["ci95"]
    summary = f"""# Natural orientation cue for input 53 ({args.tag})

Fit on {len(discovery)} discovery images and scored on {len(validation)} disjoint validation images from the prior boundary pilot.
Photos were resized normally and contained no inserted stimuli. The validation images were used for other detector analyses.
Each image contributes 16 fixed interior cells. The outcome is mean input-53 activation over its 3×3 feature window, centered within image.

Baseline fits location, mean luminance, luminance RMS and total spectral energy at 24–48 px wavelength.
The orientation model adds one feature, (horizontal energy − vertical energy) / (horizontal energy + vertical energy).
The directional bands are within 22.5° of the corresponding stripe orientation, measured through a tapered circular aperture.
Coefficients are fitted on discovery only. MAE compares within-image activation differences, with the observed image mean removed.
This is an observational association test. [4000:5000] stayed sealed.

| Validation metric | Value |
|---|---:|
| Baseline image-weighted MAE | {stats['mae']['baseline']:.5f} |
| Orientation image-weighted MAE | {stats['mae']['orientation']:.5f} |
| Orientation minus baseline (95% paired image bootstrap) | {stats['difference']:+.5f} [{lo:+.5f}, {hi:+.5f}] |
| Images with lower MAE | {stats['improved_images']}/{len(validation)} |
| Fitted directional-balance slope | {stats['weights']['orientation'][-1]:+.5f} |
"""
    with jf.open("x") as f:
        json.dump({"discovery_ids": discovery, "validation_ids": validation, "stats": stats,
                   "discovery_rows": fit, "validation_rows": test,
                   "split_sha256": hinge.sha256(SPLIT)}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
