"""Registered intervention families. Each condition has a stable id and a matched control image.

Every rendered arm reports pixel accounting on the image actually fed to the detector (clamped to [0, 1]):
RMS of the luminance change over the aperture and over the bounding square, in-band power (absolute and as a
fraction of the change's power), clipping (fraction of pixel values that had to be clamped, worst excursion),
aperture radius and position.
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

LUM = torch.tensor([0.2126, 0.7152, 0.0722])[:, None, None]


def lum(img):
    return (img * LUM).sum(0)


def stable_seed(*parts, base=0):
    return (int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) ^ int(base)) & 0x7FFFFFFF


def cid(family, params):
    return family + "|" + "|".join(f"{k}={params[k]}" for k in sorted(params))


def cosine_aperture(radius, size=None, edge=None):
    """Raised-cosine disk of the existing scripts (edge=None) or a disk with a cosine edge of width `edge`."""
    size = size or 2 * radius
    coords = torch.arange(size, dtype=torch.float32) - size / 2 + 0.5
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.hypot(y, x)
    if edge is None:
        return torch.where(rr < radius, (1 + torch.cos(math.pi * rr / radius)) / 2, torch.zeros(()))
    t = ((rr - (radius - edge / 2)) / edge).clamp(0, 1)
    return (1 + torch.cos(math.pi * t)) / 2


def pixel_stats(edited, control, cell, radius, band_px, aperture_radius):
    """Accounting for one arm. `edited` is the unclamped render; the detector sees its clamp."""
    fed = edited.clamp(0, 1)
    r, c = cell
    y, x = 16 * r + 8, 16 * c + 8
    R = int(radius)
    ys, xs = slice(max(y - R, 0), min(y + R, 320)), slice(max(x - R, 0), min(x + R, 320))
    d = lum(fed - control)[ys, xs].numpy().astype(np.float64)
    hh, ww = d.shape
    yy, xx = np.meshgrid(np.arange(ys.start, ys.stop) + 0.5 - y, np.arange(xs.start, xs.stop) + 0.5 - x, indexing="ij")
    inside = np.hypot(yy, xx) < aperture_radius
    power = np.abs(np.fft.fft2(d)) ** 2
    fy, fx = np.meshgrid(np.fft.fftfreq(hh), np.fft.fftfreq(ww), indexing="ij")
    f = np.hypot(fy, fx)
    band = (f >= 1 / band_px[1]) & (f <= 1 / band_px[0])
    tot = power.sum()
    out_of_range = (edited < 0) | (edited > 1)
    return {"rms_aperture": float(np.sqrt((d[inside] ** 2).mean())) if inside.any() else 0.0,
            "rms_square": float(np.sqrt((d ** 2).mean())), "band_px": list(band_px),
            "band_power_per_pixel": float(power[band].sum() / d.size ** 2),
            "band_power_fraction": float(power[band].sum() / tot) if tot > 0 else 0.0,
            "clipped_fraction": float(out_of_range.float().mean()),
            "clip_excursion": float(max(-float(edited.min()), float(edited.max()) - 1, 0.0)) + 0.0,
            "aperture_radius_px": float(aperture_radius) if math.isfinite(aperture_radius) else None,
            "square_px": [hh, ww],
            "cell": list(cell), "center_px": [y, x]}


class Family:
    name = ""
    canvas = "photo"          # "photo": COCO image units; "gray": a uniform 0.5 canvas (image id 0)

    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed

    def control_ids(self):
        return sorted({c["control"] for c in self.conditions()})


# ------------------------------------------------------------------------------------------------ gratings on gray
class GratingFull(Family):
    """Full-field gratings on gray, exactly upstream_visual_tuning.grating (angle = stripe normal)."""
    name, canvas = "grating_full", "gray"

    def conditions(self):
        out = []
        for a in self.cfg["angles"]:
            for p in self.cfg["periods"]:
                for k in self.cfg["contrasts"]:
                    for ph in self.cfg["phases"]:
                        params = {"angle": a, "period": p, "contrast": k, "phase8": ph}
                        out.append({"id": cid(self.name, params), "params": params, "control": "gray_canvas"})
        return out

    def control_image(self, ctx, cell, control):
        return torch.full((3, 320, 320), 0.5)

    def render(self, ctx, cell, cond):
        from upstream_visual_tuning import grating
        p = cond["params"]
        img = grating(p["angle"], p["period"], p["phase8"] * math.pi / 4, p["contrast"])
        per = p["period"]
        return img, pixel_stats(img, self.control_image(ctx, cell, None), cell, 160, (per / 1.25, per * 1.25),
                                math.inf)


# ------------------------------------------------------------------------------------------------ natural texture
class NaturalSignedTexture(Family):
    """Matched removal/addition of horizontal or vertical natural texture (natural_orientation_attenuation /
    _dose / _signed). Shared baseline: the headroom-scaled photo. Addition is the exact opposite of removal."""
    name = "natural_signed_texture"

    def conditions(self):
        out = []
        for arm in self.cfg["arms"]:
            for sign in self.cfg["signs"]:
                for dose in self.cfg["doses"]:
                    params = {"arm": arm, "sign": sign, "dose": dose}
                    out.append({"id": cid(self.name, params), "params": params, "control": "headroom_photo"})
        return out

    def control_image(self, ctx, cell, control):
        return ctx["headroom"]

    def perturbation(self, ctx, cell, arm, sign, dose):
        from natural_orientation_attenuation import ARM_NAMES, HEADROOM, RADIUS, spectral_design, texture_edits
        key = ("nst", tuple(cell))
        if key not in ctx["cache"]:
            r, c = cell
            y, x = 16 * r + 8, 16 * c + 8
            local = lum(ctx["headroom"]).numpy()[y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS]
            ctx["cache"][key] = texture_edits(local, spectral_design()).astype(np.float32)
        edits = ctx["cache"][key][ARM_NAMES.index(arm)].copy()
        signed = dose if sign == "remove" else -dose
        if signed != 1.0:                         # identical to natural_orientation_attenuation.run(dose=...)
            peak = float(np.abs(ctx["cache"][key]).max())
            scale = min(abs(signed), HEADROOM / peak) if peak else abs(signed)
            edits = edits * np.float32(math.copysign(scale, signed))
        return edits, RADIUS

    def render(self, ctx, cell, cond):
        p = cond["params"]
        edit, R = self.perturbation(ctx, cell, p["arm"], p["sign"], p["dose"])
        r, c = cell
        y, x = 16 * r + 8, 16 * c + 8
        img = ctx["headroom"].clone()
        img[:, y - R:y + R, x - R:x + R] += torch.from_numpy(edit)
        st = pixel_stats(img, ctx["headroom"], cell, R, (24, 48), R)
        other = "add" if p["sign"] == "remove" else "remove"
        opp, _ = self.perturbation(ctx, cell, p["arm"], other, p["dose"])
        st["opposite_pair_max_abs_sum"] = float(np.abs(edit + opp).max())     # 0 when add = -remove exactly
        st["perturbation_rms"] = float(np.sqrt((edit.astype(np.float64) ** 2).mean()))
        return img, st


# ------------------------------------------------------------------------------------------------ aperture gratings
class ApertureGrating(Family):
    """Grating in a gray-filled tapered aperture on the photo (orientation_context_sweep), any angle/period/phase/
    contrast. angle = stripe normal: 90 = horizontal stripes (the sweep's 'horizontal'), 0 = vertical."""
    name = "aperture_grating"

    def conditions(self):
        out = []
        for a in self.cfg["angles"]:
            for p in self.cfg["periods"]:
                for k in self.cfg["contrasts"]:
                    for ph in self.cfg["phases"]:
                        params = {"angle": a, "period": p, "contrast": k, "phase4": ph}
                        out.append({"id": cid(self.name, params), "params": params, "control": "gray_aperture"})
        return out

    def _geom(self, cell):
        R = self.cfg["radius"]
        r, c = cell
        y, x = 16 * r + 8, 16 * c + 8
        return R, slice(y - R, y + R), slice(x - R, x + R)

    def control_image(self, ctx, cell, control):
        R, ys, xs = self._geom(cell)
        A = self.cfg["fill"] * cosine_aperture(R)
        img = ctx["raw"].clone()
        img[:, ys, xs] = (1 - A) * img[:, ys, xs] + 0.5 * A
        return img

    def wave(self, p):
        R = self.cfg["radius"]
        coords = torch.arange(2 * R, dtype=torch.float32) - R + 0.5
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        ap = cosine_aperture(R)
        th = math.radians(p["angle"])
        if p["angle"] == 90:
            arg = y
        elif p["angle"] == 0:
            arg = x
        else:
            arg = x * math.cos(th) + y * math.sin(th)
        w = torch.cos(2 * math.pi * arg / p["period"] + p["phase4"] * math.pi / 2)
        w = w - (ap * w).sum() / ap.sum()
        return w * (p["contrast"] / ((ap * w.square()).sum() / ap.sum()).sqrt())

    def render(self, ctx, cell, cond):
        R, ys, xs = self._geom(cell)
        base = self.control_image(ctx, cell, None)
        img = base.clone()
        img[:, ys, xs] += self.cfg["fill"] * cosine_aperture(R) * self.wave(cond["params"])
        per = cond["params"]["period"]
        return img, pixel_stats(img, base, cell, R, (per / 1.25, per * 1.25), R)


# ------------------------------------------------------------------------------------------------ phase controls
class PhaseShuffle(Family):
    """Aligned natural oriented texture vs the same band magnitudes with seeded random phases (seed from the unit's
    stable id), both tapered by the same aperture and scaled to the same RMS; signs +/- around the headroom photo.
    The final in-band power of both arms is measured after tapering and the residual mismatch is reported."""
    name = "phase_shuffle"

    def conditions(self):
        out = []
        for arm in self.cfg["arms"]:
            for kind in ("aligned", "shuffled"):
                for sign in self.cfg["signs"]:
                    params = {"arm": arm, "kind": kind, "sign": sign, "dose": self.cfg["dose"]}
                    out.append({"id": cid(self.name, params), "params": params, "control": "headroom_photo"})
        return out

    def control_image(self, ctx, cell, control):
        return ctx["headroom"]

    def pair(self, ctx, cell, arm):
        from natural_orientation_attenuation import HEADROOM, RADIUS, spectral_design
        key = ("ps", tuple(cell), arm)
        if key in ctx["cache"]:
            return ctx["cache"][key]
        aperture, band, horizontal, vertical = spectral_design()
        mask = horizontal if arm == "horizontal" else vertical
        r, c = cell
        y, x = 16 * r + 8, 16 * c + 8
        local = lum(ctx["headroom"]).numpy()[y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS].astype(np.float64)
        mean = (aperture * local).sum() / aperture.sum()
        spectrum = np.fft.fft2(aperture * (local - mean))
        rng = np.random.default_rng(stable_seed(ctx["image_id"], cell[0], cell[1], arm, base=self.seed))
        phase = np.exp(1j * np.angle(np.fft.fft2(rng.standard_normal(local.shape))))
        comps = [np.fft.ifft2(spectrum * mask).real * aperture, np.fft.ifft2(np.abs(spectrum * mask) * phase).real * aperture]
        comps = [cc - cc.sum() * aperture / aperture.sum() for cc in comps]
        rms = [np.sqrt((cc ** 2).mean()) for cc in comps]
        if min(rms) < 1e-10:
            res = (np.zeros_like(comps[0]), np.zeros_like(comps[0]), {"degenerate": True})
        else:
            # both arms start at the aligned RMS x dose; "band_power" (default) then rescales the shuffled arm so its
            # final in-band power after tapering equals the aligned arm's; one shared headroom cap keeps the match
            match = self.cfg.get("match", "band_power")
            final = [cc / s * self.cfg["dose"] * rms[0] for cc, s in zip(comps, rms)]
            band = lambda f: float((np.abs(np.fft.fft2(f)) ** 2)[mask].sum())
            if match == "band_power" and band(final[1]) > 0:
                final[1] = final[1] * np.sqrt(band(final[0]) / band(final[1]))
            cap = min(1.0, HEADROOM / max(np.abs(f).max() for f in final))
            final = [f * cap for f in final]
            pw = [band(f) for f in final]
            rr = [float(np.sqrt((f ** 2).mean())) for f in final]
            res = (final[0].astype(np.float32), final[1].astype(np.float32),
                   {"match": match, "aligned_band_power": pw[0], "shuffled_band_power": pw[1],
                    "residual_band_power_mismatch": pw[1] / pw[0] - 1 if pw[0] > 0 else None,
                    "aligned_rms": rr[0], "shuffled_rms": rr[1],
                    "residual_rms_mismatch": rr[1] / rr[0] - 1 if rr[0] > 0 else None, "headroom_cap": cap})
        ctx["cache"][key] = res
        return res

    def render(self, ctx, cell, cond):
        from natural_orientation_attenuation import RADIUS
        p = cond["params"]
        aligned, shuffled, info = self.pair(ctx, cell, p["arm"])
        edit = (aligned if p["kind"] == "aligned" else shuffled) * (1 if p["sign"] == "+" else -1)
        r, c = cell
        y, x = 16 * r + 8, 16 * c + 8
        img = ctx["headroom"].clone()
        img[:, y - RADIUS:y + RADIUS, x - RADIUS:x + RADIUS] += torch.from_numpy(edit)
        st = pixel_stats(img, ctx["headroom"], cell, RADIUS, (24, 48), RADIUS)
        st.update({k: v for k, v in info.items()})
        return img, st


# ------------------------------------------------------------------------------------------------ surround normalization
class Surround(Family):
    """Centre grating held fixed; surround annulus contrast varied; surround-only and centre-only arms; all on a
    gray-filled aperture of the photo. Interaction at surround s: CS(s) - S(s) - C + control."""
    name = "surround"

    def conditions(self):
        out = [{"id": cid(self.name, {"arm": "center"}), "params": {"arm": "center"}, "control": "gray_surround_aperture"}]
        for a in self.cfg["surround_angles"]:
            for s in self.cfg["surround_contrasts"]:
                if s == 0:
                    continue
                for arm in ("center+surround", "surround"):
                    params = {"arm": arm, "surround_angle": a, "surround_contrast": s}
                    out.append({"id": cid(self.name, params), "params": params, "control": "gray_surround_aperture"})
        return out

    def _geom(self, cell):
        R = self.cfg["radius_out"]
        r, c = cell
        y, x = 16 * r + 8, 16 * c + 8
        return R, slice(y - R, y + R), slice(x - R, x + R)

    def control_image(self, ctx, cell, control):
        R, ys, xs = self._geom(cell)
        A = self.cfg["fill"] * cosine_aperture(R, edge=self.cfg["edge"])
        img = ctx["raw"].clone()
        img[:, ys, xs] = (1 - A) * img[:, ys, xs] + 0.5 * A
        return img

    def masks(self):
        R = self.cfg["radius_out"]
        center = cosine_aperture(self.cfg["radius_center"], size=2 * R, edge=self.cfg["edge"])
        outer = cosine_aperture(R, edge=self.cfg["edge"])
        inner = cosine_aperture(self.cfg["radius_in"], size=2 * R, edge=self.cfg["edge"])
        return center, (outer - inner).clamp(min=0)

    def grating(self, angle, period, contrast, mask):
        R = self.cfg["radius_out"]
        coords = torch.arange(2 * R, dtype=torch.float32) - R + 0.5
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        th = math.radians(angle)
        arg = y if angle == 90 else x if angle == 0 else x * math.cos(th) + y * math.sin(th)
        w = torch.cos(2 * math.pi * arg / period)
        w = w - (mask * w).sum() / mask.sum()
        return w * (contrast / ((mask * w.square()).sum() / mask.sum()).sqrt())

    def render(self, ctx, cell, cond):
        R, ys, xs = self._geom(cell)
        base = self.control_image(ctx, cell, None)
        center, surround = self.masks()
        p = cond["params"]
        add = torch.zeros(2 * R, 2 * R)
        cc = self.cfg["center"]
        if p["arm"] in ("center", "center+surround"):
            add += center * self.grating(cc["angle"], cc["period"], cc["contrast"], center)
        if p["arm"] in ("surround", "center+surround"):
            add += surround * self.grating(p["surround_angle"], cc["period"], p["surround_contrast"], surround)
        img = base.clone()
        img[:, ys, xs] += add
        per = cc["period"]
        st = pixel_stats(img, base, cell, R, (per / 1.25, per * 1.25), R)
        st["center_radius_px"], st["surround_radii_px"] = self.cfg["radius_center"], [self.cfg["radius_in"], R]
        return img, st


FAMILIES = {f.name: f for f in (GratingFull, NaturalSignedTexture, ApertureGrating, PhaseShuffle, Surround)}
