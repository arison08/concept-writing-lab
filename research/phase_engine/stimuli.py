"""Two-grating stimuli in the visual runner's gray-filled tapered aperture, with per-arm pixel accounting.

Geometry, control image and waveform are those of visual_runner.families.ApertureGrating (unchanged and imported):
the control is the photo blended toward 0.5 by `fill * cosine_aperture(radius)`, and each component adds
`fill * cosine_aperture(radius) * wave`, where `wave` is mean-free and has aperture-weighted RMS equal to the nominal
contrast. A single component therefore renders exactly as an aperture_grating edit of the visual pilot.

Four arms per condition: control C, component A alone, component B alone, and the joint J = C + field_A + field_B.
Phases are in eighths of a cycle at the aperture centre. B's phase is `(period_A / period_B) * phase_A + rel`, so a
common translation of a same-orientation harmonic pair leaves `rel` unchanged. Components are deduplicated by
(angle, period, contrast, phase mod 8), so an isolated arm shared by several conditions is forwarded once.
"""
import numpy as np

from visual_runner.families import LUM, ApertureGrating, cid, cosine_aperture, lum, pixel_stats

FAMILY = "two_grating"


def band(period):
    """The visual runner's band convention for a grating of this period."""
    return (period / 1.25, period * 1.25)


def norm8(phase8):
    v = round(float(phase8) % 8.0, 9)
    return 0.0 if v == 8.0 else v + 0.0


def component(spec, contrast, phase8):
    return {"angle": spec["angle"], "period": spec["period"], "contrast": contrast, "phase8": norm8(phase8)}


def ckey(c):
    return f"a{c['angle']}|p{c['period']}|c{c['contrast']}|ph{c['phase8']:g}"


def conditions(stim, phases):
    """Joint conditions for the given phase sets: {"phase_a8": [...], "rel8": [...]}."""
    out = []
    for pair in stim["pairs"]:
        ratio = pair["a"]["period"] / pair["b"]["period"]
        for c in stim["contrasts"]:
            for pa in phases["phase_a8"]:
                for rel in phases["rel8"]:
                    a = component(pair["a"], c, pa)
                    b = component(pair["b"], c, ratio * pa + rel)
                    params = {"pair": pair["name"], "contrast": c, "phase_a8": norm8(pa), "rel8": norm8(rel)}
                    out.append({"id": cid(FAMILY, params), "params": params, "a": a, "b": b,
                                "a_key": ckey(a), "b_key": ckey(b)})
    return out


class TwoGrating(ApertureGrating):
    """Reuses ApertureGrating's geometry, control image and wave; adds two-component composition."""
    name = FAMILY

    def __init__(self, stim):
        super().__init__({"radius": stim["radius"], "fill": stim["fill"]}, 0)

    def field(self, comp):
        """The additive change of one component on the aperture square, in the exact operation order of
        ApertureGrating.render (fill * aperture, then * wave)."""
        p = {"angle": comp["angle"], "period": comp["period"], "contrast": comp["contrast"],
             "phase4": comp["phase8"] / 2}
        return self.cfg["fill"] * cosine_aperture(self.cfg["radius"]) * self.wave(p)

    def compose(self, base, cell, fields):
        """Unclamped image: base plus the sum of the given fields on the aperture square."""
        _, ys, xs = self._geom(cell)
        img = base.clone()
        if len(fields) == 1:
            img[:, ys, xs] += fields[0]
        elif len(fields) == 2:
            img[:, ys, xs] += fields[0] + fields[1]
        elif fields:
            raise ValueError("at most two components")
        return img


# ------------------------------------------------------------------------------------------------ pixel accounting
def _square(cell, R):
    r, c = cell
    y, x = 16 * r + 8, 16 * c + 8
    return slice(max(y - R, 0), min(y + R, 320)), slice(max(x - R, 0), min(x + R, 320))


def arm_pixels(img, control, cell, R, bands):
    """Accounting on the image actually fed (clamped) and on the unclamped render, relative to the control.

    Standard visual-runner fields come from pixel_stats with the first band. Added: final power (mean squared
    luminance change over the aperture square), the same before clamping, the power the clamp removed, the
    taper-weighted RMS (the definition of nominal contrast), worst pre-clamp excursion, and per-band power."""
    st = pixel_stats(img, control, cell, R, bands[next(iter(bands))], R)
    ys, xs = _square(cell, R)
    fed = img.clamp(0, 1)
    d = lum(fed - control)[ys, xs].numpy().astype(np.float64)
    du = lum(img - control)[ys, xs].numpy().astype(np.float64)
    ap = cosine_aperture(R).numpy().astype(np.float64)
    if ap.shape != d.shape:
        raise ValueError(f"cell {cell} puts the aperture square outside the image")
    power = np.abs(np.fft.fft2(d)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(d.shape[0]), np.fft.fftfreq(d.shape[1]), indexing="ij")
    f = np.hypot(fy, fx)
    tot = power.sum()
    bp = {}
    for name, (lo, hi) in bands.items():
        m = (f >= 1 / hi) & (f <= 1 / lo)
        bp[name] = {"band_px": [lo, hi], "per_pixel": float(power[m].sum() / d.size ** 2),
                    "fraction": float(power[m].sum() / tot) if tot > 0 else 0.0}
    over = (img - 1).clamp(min=0).max()
    under = (-img).clamp(min=0).max()
    st.update({
        "power": float((d ** 2).mean()), "power_unclamped": float((du ** 2).mean()),
        "clip_power_loss": float((du ** 2).mean() - (d ** 2).mean()),
        "rms_taper_weighted": float(np.sqrt((ap * d ** 2).sum() / ap.sum())),
        "max_excursion_beyond_range": float(max(over, under)),
        "bands": bp})
    return st


def joint_mismatch(pj, pa, pb, fa, fb):
    """Power bookkeeping for a joint arm. For distinct frequencies the cross term of an infinite field is zero;
    the finite tapered aperture leaves 2 * mean(field_A * field_B), which depends on relative phase. Clipping
    changes the fed power further. All powers are per pixel over the aperture square. Fields are gray (equal in
    R, G, B), so their luminance is the field times the luminance weights' sum."""
    w = float(LUM.sum())
    fa64 = fa.numpy().astype(np.float64) * w
    fb64 = fb.numpy().astype(np.float64) * w
    taper_cross = float(2 * (fa64 * fb64).mean())
    iso = pa["power"] + pb["power"]
    return {
        "isolated_power_sum": iso,
        "power_mismatch": pj["power"] - iso,                       # final joint power minus summed final isolated power
        "power_mismatch_fraction": (pj["power"] - iso) / iso if iso > 0 else None,
        "taper_cross_term": taper_cross,                           # analytic cross term of the unclamped fields
        "taper_cross_fraction": taper_cross / iso if iso > 0 else None,
        "clip_component": pj["power"] - pj["power_unclamped"],     # what clamping changed in the joint arm
        "isolated_power_ratio_b_over_a": pb["power"] / pa["power"] if pa["power"] > 0 else None,
        "isolated_clip_power_loss": pa["clip_power_loss"] + pb["clip_power_loss"],
    }


def any_clipped(*stats):
    return any(s["clipped_fraction"] > 0 for s in stats)
