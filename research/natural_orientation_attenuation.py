"""Compare matched attenuation of horizontal and vertical texture in natural photos."""

import argparse
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from natural_orientation_cue import CELLS, CHANNEL, RADIUS, SPLIT, spectral_design
from upstream_visual_transfer import readout, window_patch
from upstream_visual_tuning import extract


# The same reduced pixel range is used for baseline and both edits.
HEADROOM = 0.1
MAX_RMS = 0.03
ARM_NAMES = ("horizontal", "vertical")
METRICS = ("input53", "gate_via53", "width_via229", "head_width_via53", "head_width_direct")


def texture_edits(lum, design):
    aperture, _, horizontal, vertical = design
    mean = (aperture * lum).sum() / aperture.sum()
    spectrum = np.fft.fft2(aperture * (lum - mean))
    components = np.array([np.fft.ifft2(spectrum * mask).real * aperture
                           for mask in (horizontal, vertical)])
    # Keep the additive perturbation itself at zero mean while preserving its tapered support.
    components -= components.sum(axis=(1, 2), keepdims=True) * aperture / aperture.sum()
    rms = (components**2).mean(axis=(1, 2))**0.5
    if np.any(rms < 1e-10):
        edits = np.zeros_like(components)
    else:
        unit = components / rms[:, None, None]
        common = min(float(rms.min()), MAX_RMS, HEADROOM / np.max(np.abs(unit)))
        edits = -common * unit
    return edits


def band_energy(lum, design):
    aperture, _, horizontal, vertical = design
    centered = lum - (aperture * lum).sum() / aperture.sum()
    power = np.abs(np.fft.fft2(aperture * centered))**2
    return np.array([power[horizontal].sum(), power[vertical].sum()])


@torch.inference_mode()
def run(ids, cells_by_image=None, dose=1.0):
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    design = spectral_design()
    rgb_weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    rows, checks = [], {"rms_mismatch": 0.0, "absolute_edit_mean": 0.0, "identity_patch": 0.0, "range_error": 0.0}
    for counter, iid in enumerate(ids, start=1):
        image = HEADROOM + (1 - 2 * HEADROOM) * hinge.fb.image_tensor(circuit.model, coco, iid)
        base = extract(circuit, image)
        _, baseline_head = circuit.real(base)
        luminance = (image * rgb_weights).sum(0).numpy()
        cells = CELLS if cells_by_image is None else cells_by_image[iid]
        for cell in cells:
            r, c = cell
            y, x = 16 * r + 8, 16 * c + 8
            py, px = slice(y - RADIUS, y + RADIUS), slice(x - RADIUS, x + RADIUS)
            window = (slice(r - 1, r + 2), slice(c - 1, c + 2))
            if counter == 1:
                identity = window_patch(base, base, CHANNEL, window)
                checks["identity_patch"] = max(checks["identity_patch"], float((identity - base).abs().max()))
            local = luminance[py, px]
            edits = texture_edits(local, design).astype(np.float32)
            if dose != 1.0:
                peak = float(np.abs(edits).max())
                scale = min(abs(dose), HEADROOM / peak) if peak else abs(dose)
                edits *= np.copysign(scale, dose)
            energy = band_energy(local, design)
            rms = np.sqrt((edits**2).mean(axis=(1, 2)))
            checks["rms_mismatch"] = max(checks["rms_mismatch"], float(abs(rms[0] - rms[1])))
            checks["absolute_edit_mean"] = max(checks["absolute_edit_mean"], float(np.abs(edits.mean((1, 2))).max()))
            anchor_width_row = hinge.ANCHOR_TYPE * 4 + hinge.OFFSETS["dw"]
            baseline = readout(circuit, base, cell)
            arms = {}
            for name, edit, amplitude in zip(ARM_NAMES, edits, rms):
                edited = image.clone()
                edited[:, py, px] += torch.from_numpy(edit)
                checks["range_error"] = max(checks["range_error"], -float(edited.min()), float(edited.max()) - 1)
                donor = extract(circuit, edited)
                local_change = donor[CHANNEL, window[0], window[1]] - base[CHANNEL, window[0], window[1]]
                routed = readout(circuit, window_patch(base, donor, CHANNEL, window), cell) - baseline
                _, edited_head = circuit.real(donor)
                direct = edited_head[anchor_width_row, r, c] - baseline_head[anchor_width_row, r, c]
                actual_energy = band_energy(local + edit, design)
                energy_change = np.divide(actual_energy - energy, energy, out=np.zeros(2), where=energy > 0)
                arms[name] = {"values": [float(local_change.mean()), *routed.tolist(), float(direct)],
                              "rms": float(amplitude), "relative_band_energy_change": energy_change.tolist()}
            rows.append({"image_id": iid, "cell": cell, "arms": arms})
        if counter % 10 == 0 or counter == len(ids):
            print(f"{counter}/{len(ids)} images", flush=True)
    if max(checks.values()) > 1e-6 or not np.isfinite(list(checks.values())).all():
        raise ValueError(f"Edit checks failed: {checks}")
    return rows, checks


def score(rows, ids):
    per = {}
    rng = np.random.default_rng(hinge.BOOT_SEED)
    draws = rng.integers(0, len(ids), (hinge.BOOT_REPS, len(ids)))
    for index, metric in enumerate(METRICS):
        means = []
        for arm in ARM_NAMES:
            values = [(r["image_id"], r["arms"][arm]["values"][index]) for r in rows]
            means.append(hinge._per_image(values))
        contrast = {i: means[0][i] - means[1][i] for i in ids}
        per[metric] = {"horizontal": hinge._boot(means[0], ids, draws),
                       "vertical": hinge._boot(means[1], ids, draws),
                       "horizontal_minus_vertical": hinge._boot(contrast, ids, draws),
                       "negative_images": sum(value < 0 for value in contrast.values())}
    return per


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stem = hinge.AUDIT / f"natural_orientation_attenuation_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    # Smoke checks use discovery only. The full test uses the fixed, disjoint boundary validation IDs.
    split = json.loads(SPLIT.read_text())
    discovery, validation = sorted(split["discovery_images"]), sorted(split["validation_images"])
    if len(discovery) != 46 or len(validation) != 46 or set(discovery) & set(validation):
        raise ValueError("Unexpected image split")
    ids = discovery[:2] if args.smoke else validation
    torch.set_num_threads(2)
    rows, checks = run(ids)
    scores = score(rows, ids)
    energy = {arm: np.mean([r["arms"][arm]["relative_band_energy_change"] for r in rows], axis=0).tolist()
              for arm in ARM_NAMES}
    rms = float(np.mean([r["arms"]["horizontal"]["rms"] for r in rows]))
    lines = [
        f"# Matched attenuation of natural orientation ({args.tag})", "",
        f"{len(ids)} previously used boundary {'discovery' if args.smoke else 'validation'} images, {len(rows)} cells.",
        "Matched RMS, zero-mean perturbations. Both edits and the baseline share the same RGB headroom.",
        "Primary comparison is horizontal minus vertical for mean input-53 activation over its 3×3 window.",
        "Head-width-via-53 changes only that feature window. Direct width reads the fully edited image.",
        f"Mean edit RMS {rms:.6f}. Mean relative changes in horizontal and vertical band energy {energy}.",
        f"Integrity checks {checks}. [4000:5000] stayed sealed.", "",
        "| Metric | Horizontal attenuation | Vertical attenuation | Horizontal − vertical | Negative images |",
        "|---|---:|---:|---:|---:|",
    ]
    for metric, result in scores.items():
        cells = [hinge.ci(result[key]) for key in (*ARM_NAMES, "horizontal_minus_vertical")]
        lines.append("| " + " | ".join([metric, *cells, f"{result['negative_images']}/{len(ids)}"]) + " |")
    with jf.open("x") as f:
        json.dump({"image_ids": ids, "checks": checks, "scores": scores, "mean_relative_energy_change": energy,
                   "mean_rms": rms, "rows": rows}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
