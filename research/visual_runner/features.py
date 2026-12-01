"""Explicit pixel features at a cell, from the luminance of the image the detector sees (nested sets A ⊂ B ⊂ C).

A  natural_orientation_cue.cues on the radius-80 tapered patch: mean luminance, log RMS, log 24-48 px band energy,
   horizontal-vs-vertical directional balance (location one-hots are added at fitting time).
B  A + local quadrature oriented energy: for each orientation theta (stripe normal, as in the gratings) and period
   p, a zero-mean complex Gabor exp(-|r|^2 / 2 sigma^2) exp(i 2 pi (n.r) / p), sigma = sigma_cycles * p, convolved
   with the mean-removed patch; energy |even|^2 + |odd|^2 pooled with a Gaussian window (pool_sigma px) at the
   cell centre; feature log(E + e0).
C  B + the same energies divided by local surround contrast: log((E + e0) / (c50^2 + S^2)), S^2 = luminance
   variance in the annulus surround_in..surround_out px around the cell centre.
L  A + the signed quadrature responses before squaring: Gaussian-pooled cosine (even) and sine (odd) filter
   outputs, sum_r w(r) Re(conv) and sum_r w(r) Im(conv). They are linear in the image, so they flip sign exactly
   when an edit is reversed; the energies do not.
"""
import math
import sys
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

E0 = 1e-8


class FeatureBank:
    def __init__(self, cfg):
        from natural_orientation_cue import RADIUS, cues, spectral_design
        self.cfg = cfg
        self.R = RADIUS
        self.cues, self.design = cues, spectral_design()
        o = cfg["oriented"]
        self.bank = [(t, p) for t in o["orientations"] for p in o["periods"]]
        n = 2 * self.R
        coords = np.arange(n) - n / 2 + 0.5
        yy, xx = np.meshgrid(coords, coords, indexing="ij")
        self.kernels = []
        for t, p in self.bank:
            th = math.radians(t)
            sigma = o["sigma_cycles"] * p
            env = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
            k = env * np.exp(1j * 2 * math.pi * (xx * math.cos(th) + yy * math.sin(th)) / p)
            k -= env * (k.sum() / env.sum())                       # exactly zero DC
            self.kernels.append(np.fft.fft2(np.fft.ifftshift(k)))
        ps = o["pool_sigma"]
        self.pool = np.exp(-(xx ** 2 + yy ** 2) / (2 * ps ** 2))
        self.pool /= self.pool.sum()
        nm = cfg["normalization"]
        rr = np.hypot(xx, yy)
        self.annulus = (rr >= nm["surround_in"]) & (rr < nm["surround_out"])
        self.c50 = nm["c50"]
        self.names = {"A": ["mean_luminance", "log_rms", "log_band_energy", "directional_balance"],
                      "B": [f"log_energy_t{t}_p{p}" for t, p in self.bank],
                      "C": [f"log_norm_energy_t{t}_p{p}" for t, p in self.bank],
                      "L": [f"even_t{t}_p{p}" for t, p in self.bank] + [f"odd_t{t}_p{p}" for t, p in self.bank]}

    def __call__(self, lum_img, cell):
        r, c = cell
        y, x = 16 * r + 8, 16 * c + 8
        patch = np.asarray(lum_img, dtype=np.float64)[y - self.R:y + self.R, x - self.R:x + self.R]
        a = [float(v) for v in self.cues(patch, self.design)]
        f = np.fft.fft2(patch - patch.mean())
        resp = [np.fft.ifft2(f * k) for k in self.kernels]
        energies = [float((self.pool * np.abs(z) ** 2).sum()) for z in resp]
        even = [float((self.pool * z.real).sum()) for z in resp]
        odd = [float((self.pool * z.imag).sum()) for z in resp]
        s2 = float(patch[self.annulus].var())
        b = [math.log(e + E0) for e in energies]
        cc = [math.log((e + E0) / (self.c50 ** 2 + s2)) for e in energies]
        return {"A": a, "B": b, "C": cc, "L": even + odd, "surround_variance": s2}


def self_test(bank):
    """A horizontal-stripe image must give more energy at theta = 90 than 0 at the matching period, and dividing by
    surround contrast must lower C when the surround is textured."""
    t = sorted({t for t, _ in bank.bank})
    p = sorted({p for _, p in bank.bank})[len({p for _, p in bank.bank}) // 2]
    yy = np.arange(320)[:, None] + np.zeros((1, 320))
    stripes = 0.5 + 0.2 * np.cos(2 * math.pi * yy / p)
    f = bank(stripes, (10, 10))
    e = dict(zip([(tt, pp) for tt, pp in bank.bank], f["B"]))
    ok_orient = (90 in t and 0 in t) and e[(90, p)] > e[(0, p)] + 2.0
    flat_surround = stripes.copy()
    cy = 16 * 10 + 8
    yy2, xx2 = np.meshgrid(np.arange(320), np.arange(320), indexing="ij")
    far = np.hypot(yy2 - cy, xx2 - cy) >= bank.cfg["normalization"]["surround_in"]
    flat_surround[far] = 0.5
    g = bank(flat_surround, (10, 10))
    ok_norm = g["C"][0] - g["B"][0] > f["C"][0] - f["B"][0]
    return {"orientation_selectivity_ok": bool(ok_orient), "normalization_direction_ok": bool(ok_norm),
            "energy_90_vs_0": [e.get((90, p)), e.get((0, p))]}
