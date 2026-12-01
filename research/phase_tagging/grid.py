"""What a set of experimental phase settings can resolve, and the DFT over those settings.

Two different Fourier transforms appear in this study and must not be confused:
  spatial FFT   over pixel coordinates of one rendered image (stimulus.py). It checks carriers, rendered phases,
                taper leakage and clipping products. It says nothing about the detector.
  phase DFT     over the experimental phase settings (phi_A, phi_B) of one readout (this module). Its mixed
                coefficients c(kA, kB), kA != 0 and kB != 0, measure how the detector combines the two gratings.

A response R(phi_A, phi_B) on a uniform axis with N samples phi_n = o + 2*pi*n/N gives, for representative r,
    c_hat(r) = mean_n R(phi_n) exp(-i r phi_n) = sum over k = r (mod N) of c(k) exp(i (k - r) o).
So k and k' alias exactly when k = k' (mod N). On a Cartesian product of two uniform axes this factorizes. A real
response has c(-k) = conj(c(k)); with N = 2 the bins +1 and -1 coincide, so only c(1) + c(-1) (the cosine part
relative to the offset) is visible; with N = 1 the axis carries no phase information at all.
"""
import math

import numpy as np

TWO_PI = 2 * math.pi
TOL = 1e-9


def wrap(phi):
    v = float(phi) % TWO_PI
    return 0.0 if abs(v - TWO_PI) < TOL else v


def reps(n):
    """Signed representatives of the n DFT bins: n=1 -> [0]; 2 -> [0, 1]; 4 -> [-1, 0, 1, 2]; 5 -> [-2..2]."""
    return list(range(-((n - 1) // 2), n // 2 + 1))


def rep_of(k, n):
    r = k % n
    return r - n if r > n // 2 else r


def axis(values):
    """Distinct settings on one axis (rounded only to decide equality; the exact phases are kept)."""
    exact = {}
    for v in values:
        exact.setdefault(round(wrap(v), 9), wrap(v))
    vals = [exact[k] for k in sorted(exact)]
    n = len(vals)
    if n == 1:
        return {"n": 1, "offset": vals[0], "step": None, "uniform": True, "values": vals}
    gaps = np.diff(vals + [vals[0] + TWO_PI])
    uniform = bool(np.allclose(gaps, TWO_PI / n, atol=1e-7))
    return {"n": n, "offset": vals[0], "step": TWO_PI / n if uniform else None, "uniform": uniform, "values": vals}


def grid_of(points):
    """points: iterable of (phi_A, phi_B) in radians."""
    points = list(points)
    pts = {(round(wrap(a), 9), round(wrap(b), 9)) for a, b in points}
    ax_a, ax_b = axis([p[0] for p in points]), axis([p[1] for p in points])
    cartesian = len(pts) == ax_a["n"] * ax_b["n"]
    return {"A": ax_a, "B": ax_b, "points": len(pts), "cartesian": cartesian,
            "dft_ok": cartesian and ax_a["uniform"] and ax_b["uniform"]}


# --------------------------------------------------------------------------------------------- support table
NAMED = {
    "mean": [(0, 0)],
    "A first harmonic": [(1, 0), (-1, 0)],
    "B first harmonic": [(0, 1), (0, -1)],
    "A second harmonic": [(2, 0), (-2, 0)],
    "B second harmonic": [(0, 2), (0, -2)],
    "mixed (±1, ±1): second order": [(1, 1), (1, -1), (-1, 1), (-1, -1)],
    "mixed (±2, ∓1), (±2, ±1): third order": [(2, 1), (2, -1), (-2, 1), (-2, -1)],
    "mixed (±1, ±2): third order": [(1, 2), (1, -2), (-1, 2), (-1, -2)],
}


def support(g, max_order=6):
    """For each named family: are its bins distinct from each other and from every other harmonic with
    |kA| + |kB| <= max_order? Lists the lowest-order intruders when not."""
    if not g["dft_ok"]:
        return {"dft_ok": False, "note": "not a uniform Cartesian grid; use least squares on an explicit basis"}
    na, nb = g["A"]["n"], g["B"]["n"]
    lattice = [(a, b) for a in range(-max_order, max_order + 1) for b in range(-max_order, max_order + 1)
               if abs(a) + abs(b) <= max_order]
    bins = {}
    for k in lattice:
        bins.setdefault((rep_of(k[0], na), rep_of(k[1], nb)), []).append(k)
    out = {}
    for name, ks in NAMED.items():
        own = {(rep_of(a, na), rep_of(b, nb)) for a, b in ks}
        merged_within = len(own) < len(ks)
        intruders = sorted({k for r in own for k in bins[r] if k not in ks}, key=lambda k: (abs(k[0]) + abs(k[1]), k))
        lowest = abs(intruders[0][0]) + abs(intruders[0][1]) if intruders else None
        order = abs(ks[0][0]) + abs(ks[0][1])
        if (na == 1 and any(a for a, _ in ks)) or (nb == 1 and any(b for _, b in ks)):
            status = "unobservable (axis has one setting)"
        elif lowest is not None and lowest <= order:
            status = f"confounded with order-{lowest} harmonics (same or lower order)"
        elif merged_within:
            status = f"merged sign pairs: only their sum (cosine part) is visible; nearest alias order {lowest}"
        elif (na == 1 or nb == 1) and lowest is not None:
            status = (f"resolved only at the single {'A' if na == 1 else 'B'} setting (every harmonic of that axis "
                      f"folds in); nearest alias order {lowest}")
        elif lowest is not None:
            status = f"resolved; nearest alias order {lowest}" + (" (adjacent)" if lowest == order + 1 else "")
        else:
            status = f"resolved up to order {max_order}"
        out[name] = {"bins": [list(k) for k in ks], "grid_bins": sorted(list(r) for r in own), "status": status,
                     "lowest_intruders": [list(k) for k in intruders[:6]]}
    return {"dft_ok": True, "families": out}


# --------------------------------------------------------------------------------------------- phase DFT
def dft(points, values):
    """2D DFT over a uniform Cartesian phase grid with arbitrary offsets. Returns {(rA, rB): complex}, using the
    actual phases (not indices), so every coefficient is referenced to phase zero."""
    g = grid_of([p for p in points])
    if not g["dft_ok"]:
        raise ValueError("phase DFT needs a uniform Cartesian grid")
    pa = np.array([wrap(p[0]) for p in points])
    pb = np.array([wrap(p[1]) for p in points])
    v = np.asarray(values, dtype=np.float64)
    if len(v) != g["points"]:
        raise ValueError("one value per distinct grid point is required")
    na, nb = g["A"]["n"], g["B"]["n"]
    return {(ra, rb): complex(np.mean(v * np.exp(-1j * (ra * pa + rb * pb))))
            for ra in reps(na) for rb in reps(nb)}


def family_bins(g, name):
    na, nb = g["A"]["n"], g["B"]["n"]
    return sorted({(rep_of(a, na), rep_of(b, nb)) for a, b in NAMED[name]})


def energy_split(g, coef):
    """Parseval split of mean(R^2) over the grid's own bins. Nyquist and merged bins are counted once."""
    tot = sum(abs(c) ** 2 for c in coef.values())
    mixed2 = set(family_bins(g, "mixed (±1, ±1): second order")) if g["A"]["n"] > 1 and g["B"]["n"] > 1 else set()
    out = {"total": tot, "mean": abs(coef[(0, 0)]) ** 2,
           "A_only": sum(abs(c) ** 2 for (a, b), c in coef.items() if a and not b),
           "B_only": sum(abs(c) ** 2 for (a, b), c in coef.items() if b and not a),
           "mixed": sum(abs(c) ** 2 for (a, b), c in coef.items() if a and b),
           "mixed_pm1": sum(abs(coef[r]) ** 2 for r in mixed2)}
    out["mixed_other"] = out["mixed"] - out["mixed_pm1"]
    return out


def describe(g):
    f = lambda ax: (f"{ax['n']} setting{'s' if ax['n'] > 1 else ''} "
                    + (f"from {math.degrees(ax['offset']):.1f}° every {math.degrees(ax['step']):.1f}°" if ax["step"]
                       else f"at {math.degrees(ax['offset']):.1f}°"))
    return f"A: {f(g['A'])}; B: {f(g['B'])}; {'Cartesian' if g['cartesian'] else 'not Cartesian'}"

