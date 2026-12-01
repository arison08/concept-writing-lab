"""Scalar toy checks for the analyzer (research/optics_and_signal_reading.md, section 1).

Pushes a = 0.6 cos(phi_A), b = 0.5 cos(phi_B) on a baseline z = -0.15 pass through an activation f, and the four-arm
interaction is I = f(z+a+b) - f(z+a) - f(z+b) + f(z).
  affine     f(x) = 2x + 1: I = 0 at the numerical floor (a pre-activation tap)
  hardswish  all four inputs lie in |x| < 3, where f(x) = x^2/6 + x/2, so I = ab/3 = 0.1 cos(phi_A) cos(phi_B):
             exactly four mixed coefficients (±1, ±1) of magnitude 0.025 and nothing else
  relu       pushes cross zero, so I has more harmonics; RMS outside the four mixed coefficients 0.0999
Also: an exact check of the alias formula with a band-limited trigonometric polynomial, and for each named grid the
estimate of every resolvable bin versus the dense truth (leakage from harmonics the grid cannot separate).
"""
import numpy as np

from phase_tagging import grid as G

A_AMP, B_AMP, Z0 = 0.6, 0.5, -0.15
ACTIVATIONS = {
    "affine": lambda x: 2.0 * x + 1.0,
    "hardswish": lambda x: x * np.clip(x + 3.0, 0.0, 6.0) / 6.0,
    "relu": lambda x: np.maximum(x, 0.0),
}


def interaction(f, pa, pb):
    a, b = A_AMP * np.cos(pa), B_AMP * np.cos(pb)
    return f(Z0 + a + b) - f(Z0 + a) - f(Z0 + b) + f(Z0)


def dense(f, n):
    ph = G.TWO_PI * np.arange(n) / n
    PA, PB = np.meshgrid(ph, ph, indexing="ij")
    I = interaction(f, PA, PB)
    C = np.fft.fft2(I) / n ** 2
    return PA, PB, I, C


def note_checks():
    """The scalar engineering check stated in the reading note, on a 32 x 32 sweep."""
    out = {}
    pts = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    for name, f in ACTIVATIONS.items():
        PA, PB, I, C = dense(f, 32)
        m = np.zeros(C.shape, bool)
        for i, j in pts:
            m[i % 32, j % 32] = True
        r = {"max_abs_interaction": float(np.abs(I).max()),
             "mixed_pm1_abs": [float(abs(C[i % 32, j % 32])) for i, j in pts],
             "rms_outside_mixed_pm1": float(np.sqrt((np.abs(C[~m]) ** 2).sum()))}
        if name == "hardswish":
            r["max_abs_minus_ab_over_3"] = float(np.abs(I - A_AMP * np.cos(PA) * B_AMP * np.cos(PB) / 3).max())
            lo, hi = Z0 - A_AMP - B_AMP, Z0 + A_AMP + B_AMP
            r["inputs_in_quadratic_region"] = bool(-3 < lo and hi < 3)
        out[name] = r
    hs, af, rl = out["hardswish"], out["affine"], out["relu"]
    out["pass"] = {
        "affine_at_floor": af["max_abs_interaction"] <= 1e-12,
        "hardswish_equals_ab_over_3": hs["max_abs_minus_ab_over_3"] <= 1e-14 and hs["inputs_in_quadratic_region"],
        "hardswish_mixed_0.025": all(abs(v - 0.025) <= 1e-14 for v in hs["mixed_pm1_abs"]),
        "hardswish_nothing_else": hs["rms_outside_mixed_pm1"] <= 1e-14,
        "relu_rms_outside_0.0999": abs(rl["rms_outside_mixed_pm1"] - 0.0999) < 5e-5,
    }
    return out


def alias_check(points, seed=0, order=6):
    """Band-limited real trig polynomial with known coefficients: the grid DFT must equal the alias formula."""
    rng = np.random.default_rng(seed)
    g = G.grid_of(points)
    if not g["dft_ok"]:
        return None
    ks = [(a, b) for a in range(-order, order + 1) for b in range(-order, order + 1)]
    c = {}
    for k in ks:
        if k in c:
            continue
        v = complex(rng.normal(), rng.normal()) if k != (0, 0) else complex(rng.normal(), 0)
        c[k], c[(-k[0], -k[1])] = v, v.conjugate()
    pa = np.array([p[0] for p in points])
    pb = np.array([p[1] for p in points])
    vals = sum(v * np.exp(1j * (k[0] * pa + k[1] * pb)) for k, v in c.items()).real
    est = G.dft(points, vals)
    oa, ob, na, nb = g["A"]["offset"], g["B"]["offset"], g["A"]["n"], g["B"]["n"]
    worst = 0.0
    for (ra, rb), e in est.items():
        expect = sum(v * np.exp(1j * ((k[0] - ra) * oa + (k[1] - rb) * ob)) for k, v in c.items()
                     if G.rep_of(k[0], na) == ra and G.rep_of(k[1], nb) == rb)
        worst = max(worst, abs(e - expect))
    return worst


def grid_toys(points, dense_n=512):
    """Each toy on this grid: energy split, and for resolvable mixed bins the estimate versus the dense truth."""
    g = G.grid_of(points)
    if not g["dft_ok"]:
        return {"dft_ok": False}
    sup = G.support(g)
    pa = np.array([p[0] for p in points])
    pb = np.array([p[1] for p in points])
    res = {"grid": G.describe(g), "alias_formula_max_abs": alias_check(points)}
    for name, f in ACTIVATIONS.items():
        est = G.dft(points, interaction(f, pa, pb))
        _, _, _, C = dense(f, dense_n)
        truth = lambda k: complex(C[k[0] % dense_n, k[1] % dense_n])
        rows = {}
        for fam in ("mixed (±1, ±1): second order", "mixed (±2, ∓1), (±2, ±1): third order"):
            if sup["families"][fam]["status"].startswith("unobservable"):
                rows[fam] = {"status": sup["families"][fam]["status"]}
                continue
            bins = G.family_bins(g, fam)
            # what the bin would hold if only this family existed (merged sign pairs summed with offset phases)
            ideal = {}
            for k in [tuple(x) for x in G.NAMED[fam]]:
                r = (G.rep_of(k[0], g["A"]["n"]), G.rep_of(k[1], g["B"]["n"]))
                ideal[r] = ideal.get(r, 0) + truth(k) * np.exp(1j * ((k[0] - r[0]) * g["A"]["offset"]
                                                                      + (k[1] - r[1]) * g["B"]["offset"]))
            err = [abs(est[r] - ideal[r]) for r in bins]
            mag = [abs(ideal[r]) for r in bins]
            rows[fam] = {"status": sup["families"][fam]["status"], "estimate_abs": [abs(est[r]) for r in bins],
                         "family_only_abs": mag, "leakage_max_abs": max(err),
                         "leakage_relative": max(err) / max(mag) if max(mag) > 1e-15 else None}
        res[name] = {"energy": G.energy_split(g, est), "families": rows}
    return res


def run_all(grids):
    out = {"note_checks": note_checks(), "grids": {}}
    for name, pts in grids.items():
        out["grids"][name] = {"support": G.support(G.grid_of(pts)), "toys": grid_toys(pts)}
    ok = all(out["note_checks"]["pass"].values())
    ok &= all((v["toys"].get("alias_formula_max_abs") or 0) <= 1e-12 for v in out["grids"].values())
    for v in out["grids"].values():                       # hardswish has only (±1, ±1): no leakage on any grid
        fam = v["toys"].get("hardswish", {}).get("families", {}).get("mixed (±1, ±1): second order", {})
        if "leakage_max_abs" in fam:
            ok &= fam["leakage_max_abs"] <= 1e-14
        if "affine" in v["toys"]:
            ok &= v["toys"]["affine"]["energy"]["total"] <= 1e-24
    out["pass"] = bool(ok)
    return out

