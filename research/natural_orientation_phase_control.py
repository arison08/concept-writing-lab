"""Compare aligned and phase-shuffled signed edits at matched RMS on both heads."""

import argparse
from collections import defaultdict
import json

import numpy as np
import torch

import channel229_hinge_fresh as hinge
from natural_orientation_attenuation import CHANNEL, HEADROOM, RADIUS, spectral_design, texture_edits
from natural_orientation_multihead import LABELS, heads
from natural_orientation_signed import SOURCE
from upstream_visual_transfer import window_patch
from upstream_visual_tuning import extract


ARMS = ("aligned_horizontal", "shuffled_horizontal", "aligned_vertical", "shuffled_vertical")
ROUTES = ("direct", "via53")
CONTRASTS = {
    "vertical_phase": ("aligned_vertical", "shuffled_vertical"),
    "horizontal_phase": ("aligned_horizontal", "shuffled_horizontal"),
    "aligned_orientation": ("aligned_horizontal", "aligned_vertical"),
    "shuffled_orientation": ("shuffled_horizontal", "shuffled_vertical"),
}


def matched_edits(lum, design, rng):
    aperture, _, horizontal, vertical = design
    aligned = -texture_edits(lum, design)
    mean = (aperture * lum).sum() / aperture.sum()
    spectrum = np.fft.fft2(aperture * (lum - mean))
    noise = np.fft.fft2(rng.standard_normal(lum.shape))
    phase = np.exp(1j * np.angle(noise))
    shuffled = np.array([np.fft.ifft2(np.abs(spectrum * mask) * phase).real * aperture
                         for mask in (horizontal, vertical)])
    shuffled -= shuffled.sum(axis=(1, 2), keepdims=True) * aperture / aperture.sum()
    edits = np.stack((aligned[0], shuffled[0], aligned[1], shuffled[1]))
    rms = np.sqrt(np.mean(edits**2, axis=(1, 2)))
    if np.any(rms < 1e-10):
        return np.zeros_like(edits, dtype=np.float32)
    unit = edits / rms[:, None, None]
    target = min(2 * rms[0], HEADROOM / np.abs(unit).max())
    return (unit * target).astype(np.float32)


@torch.inference_mode()
def replay(saved):
    circuit, coco = hinge.Circuit(), hinge.load_coco()
    categories = torch.tensor(sorted(coco.getCatIds()))
    rgb_weights = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]
    design = spectral_design()
    rng = np.random.default_rng(hinge.BOOT_SEED)
    rows = []
    checks = {"rms_spread": 0.0, "absolute_edit_mean": 0.0, "range_error": 0.0}
    for count, (iid, cells) in enumerate(sorted(saved.items()), start=1):
        raw = hinge.fb.image_tensor(circuit.model, coco, iid)
        image = HEADROOM + (1 - 2 * HEADROOM) * raw
        base = extract(circuit, image)
        lum = (image * rgb_weights).sum(0).numpy()
        for r, c in cells:
            y, x = 16 * r + 8, 16 * c + 8
            ys, xs = slice(y - RADIUS, y + RADIUS), slice(x - RADIUS, x + RADIUS)
            window = (slice(r - 1, r + 2), slice(c - 1, c + 2))
            baseline, category = heads(circuit, base, (r, c), categories)
            edits = matched_edits(lum[ys, xs], design, rng)
            rms = np.sqrt(np.mean(edits**2, axis=(1, 2)))
            checks["rms_spread"] = max(checks["rms_spread"], float(np.ptp(rms)))
            checks["absolute_edit_mean"] = max(checks["absolute_edit_mean"],
                                                float(np.abs(edits.mean((1, 2))).max()))
            power = np.abs(np.fft.fft2(edits)) ** 2
            band_fraction = [
                float(p[mask].sum() / p.sum()) if p.sum() else 0.0
                for p, mask in zip(power, (design[2], design[2], design[3], design[3]))
            ]
            effects = {}
            for arm, edit in zip(ARMS, edits):
                responses = {}
                for sign in (1, -1):
                    changed = image.clone()
                    changed[:, ys, xs] += sign * torch.from_numpy(edit)
                    checks["range_error"] = max(checks["range_error"], -float(changed.min()), float(changed.max()) - 1)
                    donor = extract(circuit, changed)
                    response = float((donor[CHANNEL] - base[CHANNEL])[window].mean())
                    isolated = window_patch(base, donor, CHANNEL, window)
                    responses[str(sign)] = {
                        "input53": response,
                        **{mode: (heads(circuit, value, (r, c), categories, category)[0] - baseline).tolist()
                           for mode, value in (("direct", donor), ("via53", isolated))},
                    }
                effects[arm] = responses
            rows.append({"image_id": iid, "cell": [r, c], "rms": float(rms.mean()),
                         "edit_band_fraction": dict(zip(ARMS, band_fraction)), "effects": effects})
        if count % 10 == 0 or count == len(saved):
            print(f"{count}/{len(saved)} images", flush=True)
    if max(checks.values()) > 1e-6 or not np.isfinite(list(checks.values())).all():
        raise ValueError(f"Integrity check failed: {checks}")
    return rows, checks


def score(rows):
    ids = sorted({r["image_id"] for r in rows})
    draws = np.random.default_rng(hinge.BOOT_SEED).integers(0, len(ids), (hinge.BOOT_REPS, len(ids)))
    results = {}
    for mode in ("input53", *ROUTES):
        for part, sign in (("even", 1), ("odd", -1)):
            by = defaultdict(lambda: defaultdict(list))
            for row in rows:
                terms = {arm: (np.asarray(r["1"][mode]) + sign * np.asarray(r["-1"][mode])) / 2
                         for arm, r in row["effects"].items()}
                contrasts = {k: terms[a] - terms[b] for k, (a, b) in CONTRASTS.items()}
                for name, value in {**terms, **contrasts}.items():
                    by[name][row["image_id"]].append(value)
            out = {}
            for name, per in by.items():
                values = np.array([np.mean(per[i], axis=0) for i in ids])
                reps = values[draws].mean(axis=1)
                out[name] = {"mean": values.mean(axis=0).tolist(),
                             "ci95": np.moveaxis(np.percentile(reps, [2.5, 97.5], axis=0), 0, -1).tolist()}
            results[f"{mode}:{part}"] = out
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    stem = hinge.AUDIT / f"natural_orientation_phase_control_{args.tag}"
    jf, md = stem.with_suffix(".json"), stem.with_name(stem.name + "_summary.md")
    if jf.exists() or md.exists():
        parser.error("output tag already exists")
    source = json.loads(SOURCE.read_text())
    saved = defaultdict(list)
    for row in source["doses"]["2.0"]["rows"]:
        saved[row["image_id"]].append(row["cell"])
    if len(saved) != 38 or sum(map(len, saved.values())) != 184:
        raise ValueError("Unexpected saved population")
    if args.smoke:
        saved = {iid: saved[iid] for iid in sorted(saved)[:2]}
    torch.set_num_threads(2)
    rows, checks = replay(saved)
    result = score(rows)
    band = {arm: float(np.mean([r["edit_band_fraction"][arm] for r in rows])) for arm in ARMS}
    lines = [
        f"# Natural texture phase control ({args.tag})", "",
        f"{len(rows)} windows from {len(saved)} reused images. Mean matched pixel RMS "
        f"{np.mean([r['rms'] for r in rows]):.5f}.",
        "Aligned edits use the patch's own Fourier phase. Shuffled edits keep the band magnitudes "
        "before retapering and use a deterministic random phase. All four arms share a no-clipping RMS cap.",
        "The even component averages the positive and negative changes. The odd component is half their difference.",
        "Primary diagnostic: aligned minus shuffled vertical even response of input 53.",
        "All intervals are paired image bootstraps. Head comparisons are exploratory and pointwise.",
        "Readouts are raw anchor offsets and class margins, with no decoding or AP. [4000:5000] stayed sealed.",
        f"Mean fraction of final edit power inside the targeted band {band}.",
        f"Integrity checks {checks}.", "",
        "| Input-53 contrast | Even | Odd |", "|---|---:|---:|",
    ]
    for term in (*ARMS, *CONTRASTS):
        cells = [hinge.ci(result[f"input53:{part}"][term]) for part in ("even", "odd")]
        lines.append("| " + " | ".join([term, *cells]) + " |")
    lines += ["", "## Width and classification at anchor type 5", "",
              "| Route and component | Contrast | dw | Person margin | Baseline top-class margin |",
              "|---|---|---:|---:|---:|"]
    for mode in ROUTES:
        for part in ("even", "odd"):
            for term in CONTRASTS:
                stats = result[f"{mode}:{part}"][term]
                vals = [hinge.ci({"mean": stats["mean"][5][j], "ci95": stats["ci95"][5][j]}) for j in (2, 4, 5)]
                lines.append("| " + " | ".join([f"{mode}:{part}", term, *vals]) + " |")
    with jf.open("x") as f:
        json.dump({"scores": result, "checks": checks, "head_labels": LABELS, "mean_edit_band_fraction": band,
                   "source_sha256": hinge.sha256(SOURCE), "rows": rows}, f, separators=(",", ":"))
    with md.open("x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
