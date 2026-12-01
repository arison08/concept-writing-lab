"""Frozen stimulus transfer of the block 8-9 sign flip in input 53's regenerated interaction.

Commands (protocol and reading guide: research/spatial_trace_protocols/block89_transfer.{toml,md}):
  smoke   --tag T                   two discovery images: replay against the saved boundary reset, render identity,
                                    patch geometry, all grid and natural conditions, and the scoring path
  freeze  --smoke DIR --tag T       record the protocol, code, smoke and evaluation ids before any evaluation forward
  run     --manifest FROZEN --tag T evaluation images, resumable per image (--hours limits one invocation)
  score   --run DIR                 complete evaluation run only; writes score.json and report.md

Every four-arm comparison uses one set of gains: the matched control's natural vectors at all five SE blocks, applied
to ctrl, C, S and CS. Each condition starts from the full-receptive-field additive block 3 patch in a common control
context; b8 and b9 are reset independently, and a b12 reset must zero the input-53 interaction.
"""
import argparse
import gzip
import hashlib
import json
import math
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

import block_boundary_reset as bbr
from block3_activation_interaction import interaction
from block3_downstream_regeneration import patch
from block4_relu_interaction import replay
from se_gain_runner.analysis import summarize
from se_gain_runner.gains import hooks_left
from spatial_trace_runner import cli, measure, store
from visual_runner.families import Surround, lum, pixel_stats, stable_seed

PROTOCOL = store.REPO / "research/spatial_trace_protocols/block89_transfer.toml"
SCRIPT = Path(__file__).resolve()
START, RESETS, TERMINAL = "b3", ("b8", "b9"), "b12"
STATS = ("intact", "baseline", "b8", "b9", "b12")
NATURAL = ("nat", "shuf")
SMOKE_IMAGES = 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol():
    with PROTOCOL.open("rb") as f:
        proto = tomllib.load(f)
    bad = [p for p, h in proto["source"]["pins"].items() if sha(store.REPO / p) != h]
    if bad:
        raise SystemExit(f"pinned inputs changed: {bad}")
    return proto


def code_hashes():
    own = [SCRIPT, PROTOCOL]      # the reading guide is recorded at freeze but does not gate the run
    return {**store.code_hashes(), **{store.rel(p): sha(p) for p in own}}


# ------------------------------------------------------------------------------------------------ stimuli
class SurroundGrid(Surround):
    """The pilot's surround family with a surround period, phase and a natural-texture surround. The centre, masks,
    aperture fill and summation order are the parent's, so the replay grating renders bit-identically."""

    def wave(self, angle, period, contrast, mask, phase):
        if phase == 0:
            return self.grating(angle, period, contrast, mask)
        R = self.cfg["radius_out"]
        coords = torch.arange(2 * R, dtype=torch.float32) - R + 0.5
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        th = math.radians(angle)
        arg = y if angle == 90 else x if angle == 0 else x * math.cos(th) + y * math.sin(th)
        w = torch.cos(2 * math.pi * arg / period + math.radians(phase))
        w = w - (mask * w).sum() / mask.sum()
        return w * (contrast / ((mask * w.square()).sum() / mask.sum()).sqrt())

    @staticmethod
    def normalise(t, mask, contrast):
        t = t - (mask * t).sum() / mask.sum()
        native = float(((mask * t.square()).sum() / mask.sum()).sqrt())
        return t * (contrast / native), native

    def texture(self, image_ctx, cell, kind, contrast, seed):
        """Centred photo luminance under the disk (the pixels the gray fill replaces), or its phase-shuffled twin."""
        _, ys, xs = self._geom(cell)
        _, mask = self.masks()
        t = lum(image_ctx["raw"])[ys, xs].double()
        t = t - (mask * t).sum() / mask.sum()
        native = float(((mask * t.square()).sum() / mask.sum()).sqrt())
        if kind == "shuf":
            rng = np.random.default_rng(stable_seed(image_ctx["image_id"], *cell, "natural_shuffle", base=seed))
            amp = np.abs(np.fft.fft2(t.numpy()))
            ph = np.angle(np.fft.fft2(rng.standard_normal(amp.shape)))
            t = torch.from_numpy(np.real(np.fft.ifft2(amp * np.exp(1j * ph))))
        w, _ = self.normalise(t, mask.double(), contrast)
        return w.float(), native

    def render_arm(self, image_ctx, cell, arm, spec, seed):
        R, ys, xs = self._geom(cell)
        base = self.control_image(image_ctx, cell, None)
        center, surround = self.masks()
        cc = self.cfg["center"]
        add = torch.zeros(2 * R, 2 * R)
        extra = {}
        if arm in ("C", "CS"):
            add += center * self.grating(cc["angle"], cc["period"], cc["contrast"], center)
        if arm in ("S", "CS"):
            if spec["kind"] == "grating":
                w = self.wave(spec["angle"], spec["period"], spec["contrast"], surround, spec["phase"])
            else:
                w, extra["native_rms"] = self.texture(image_ctx, cell, spec["kind"], spec["contrast"], seed)
            add += surround * w
        img = base.clone()
        img[:, ys, xs] += add
        st = pixel_stats(img, base, cell, R, (cc["period"] / 1.25, cc["period"] * 1.25), R)
        st["center_radius_px"], st["surround_radii_px"] = self.cfg["radius_center"], [self.cfg["radius_in"], R]
        st["surround"] = surround_stats(img, base, ys, xs, surround, spec["band"]) | extra
        return img, st


def surround_stats(img, ctrl, ys, xs, mask, band):
    """Actual delta of the image the detector sees (clipped) and of the unclipped construction, in the 128 px square:
    annulus RMS (mask > 0.5), power per pixel in the band and in total, clipping."""
    fed = img.clamp(0, 1)
    region = (mask > 0.5).numpy()
    out = {"band_px": list(band)}
    for name, x in (("fed", fed), ("unclipped", img)):
        d = lum(x - ctrl)[ys, xs].numpy().astype(np.float64)
        power = np.abs(np.fft.fft2(d)) ** 2
        fy, fx = np.meshgrid(np.fft.fftfreq(d.shape[0]), np.fft.fftfreq(d.shape[1]), indexing="ij")
        f = np.hypot(fy, fx)
        inband = (f >= 1 / band[1]) & (f <= 1 / band[0])
        tot = power.sum()
        out[name] = {"rms_annulus": float(np.sqrt((d[region] ** 2).mean())),
                     "rms_square": float(np.sqrt((d ** 2).mean())),
                     "power_per_pixel": float(tot / d.size ** 2),
                     "band_power_per_pixel": float(power[inband].sum() / d.size ** 2),
                     "band_power_fraction": float(power[inband].sum() / tot) if tot > 0 else 0.0}
    sq = img[:, ys, xs]
    out["clip_fraction_square"] = float(((sq < 0) | (sq > 1)).float().mean())
    out["clip_excursion"] = float(max(-float(sq.min()), float(sq.max()) - 1, 0.0)) + 0.0
    u = out["unclipped"]["rms_annulus"]
    out["rms_fed_over_unclipped"] = out["fed"]["rms_annulus"] / u if u > 0 else None
    return out


def conditions(proto):
    st = proto["stimulus"]
    period = 32
    out = {"replay": dict(kind="grating", **st["replay"], band=[period / 1.25, period * 1.25])}
    for g in st["grid"]:
        spec = {k: g[k] for k in ("angle", "period", "phase", "contrast")}
        out[g["name"]] = dict(kind="grating", **spec, band=[g["period"] / 1.25, g["period"] * 1.25])
    for kind in NATURAL:
        out[kind] = dict(kind=kind, contrast=st["natural"]["contrast"], band=list(st["natural"]["band_px"]))
    return out


# ------------------------------------------------------------------------------------------------ measurement
def four_arm(ctx, imgs, clamp, cell, classes, keys, tol):
    """Intact clamped arms, additive block 3 baseline, independent b8 and b9 resets and the terminal b12 reset."""
    T, maps = replay(ctx, imgs, clamp, capture=[START])
    ctrl, center, surround, _ = maps[START]
    rf3 = ctx.geom.window(START, cell)["rf"]
    start = {START: [None, patch(center, rf3), patch(surround, rf3), patch(center + surround - ctrl, rf3)]}
    common = [imgs[0]] * 4
    base, maps = replay(ctx, common, clamp, start, capture=RESETS + (TERMINAL,))
    checks = {"base_ctrl_vs_intact_ctrl": measure.full_diff(base, T, 0, 0)}
    reads = {"intact": measure.readouts(ctx, T, cell, classes), "baseline": measure.readouts(ctx, base, cell, classes)}
    windows = {START: rf3}
    for tap in RESETS + (TERMINAL,):
        c0, c1, c2, joint = maps[tap]
        g = ctx.geom.window(tap, cell)
        rf = g["rf"]
        windows[tap] = rf
        if not (0 <= rf[0] <= rf[1] < g["shape"][1] and 0 <= rf[2] <= rf[3] < g["shape"][2]):
            raise RuntimeError(f"{tap}: rf {rf} outside map {g['shape']}")
        if tap in RESETS:
            same, _ = replay(ctx, common, clamp, start | {tap: [None, None, None, patch(joint, rf)]})
            checks[f"identity_{tap}"] = measure.full_diff(same, base)
        out, _ = replay(ctx, common, clamp, start | {tap: [None, None, None, patch(c1 + c2 - c0, rf)]})
        checks[f"other_arms_{tap}"] = measure.full_diff(out, base, slice(0, 3), slice(0, 3))
        reads[tap] = measure.readouts(ctx, out, cell, classes)
    checks["terminal_abs_I53"] = abs(interaction(reads[TERMINAL], "x53"))
    checks["pass"] = bool(checks["base_ctrl_vs_intact_ctrl"] == 0 and checks["terminal_abs_I53"] < tol
                          and all(checks[f"identity_{t}"] == 0 for t in RESETS)
                          and all(checks[f"other_arms_{t}"] == 0 for t in RESETS + (TERMINAL,)))
    inter = {s: {k: interaction(reads[s], k) for k in keys} for s in STATS}
    inter["D"] = {k: inter["b9"][k] - inter["b8"][k] for k in keys}
    return dict(readouts=reads, interactions=inter, windows=windows, checks=checks), (common, start, base)


def geometry_check(ctx, common, clamp, start, base, cell, classes, seed):
    """At b8 and b9 (with the block 3 start in place): noise outside input 53's rf must leave x53 unchanged on all
    four arms, and noise on the rf's outer ring must move it."""
    gen = torch.Generator().manual_seed(seed + 1000 * cell[0] + cell[1])
    ref = measure.readouts(ctx, base, cell, classes)
    _, maps = replay(ctx, common, clamp, start, capture=RESETS)
    res = {}
    for tap in RESETS:
        g = ctx.geom.window(tap, cell)
        m = maps[tap]
        C, H, W = g["shape"]
        ry0, ry1, rx0, rx1 = g["rf"]
        rf = torch.zeros(H, W, dtype=torch.bool)
        rf[ry0:ry1 + 1, rx0:rx1 + 1] = True
        inner = torch.zeros(H, W, dtype=torch.bool)
        inner[ry0 + 1:ry1, rx0 + 1:rx1] = True
        pert = m + m.std() * torch.randn(m.shape, generator=gen)
        row = {"rf": g["rf"], "map": [H, W]}
        for name, mask in (("outside_rf", ~rf), ("outer_ring", rf & ~inner)):
            if not mask.any():
                row[name] = None
                continue
            out, _, _ = measure.forward(ctx, common, clamp, patches={
                START: start[START], tap: [{"mask": mask, "values": pert[b]} for b in range(4)]})
            r = measure.readouts(ctx, out, cell, classes)
            row[name] = max(abs(a["x53"] - b["x53"]) for a, b in zip(r, ref))
        res[tap] = row
    res["pass"] = all((res[t]["outside_rf"] is None or res[t]["outside_rf"] <= 1e-6) and res[t]["outer_ring"] > 1e-6
                      for t in RESETS)
    return res


def natural_controls(cond_rows, ctl):
    nat, shuf = cond_rows["nat"]["pixel"], cond_rows["shuf"]["pixel"]
    native = nat["S"]["surround"]["native_rms"]
    arms = [p[a]["surround"] for p in (nat, shuf) for a in ("S", "CS")]
    lo, hi = ctl["band_ratio"]
    b_nat = nat["S"]["surround"]["fed"]["band_power_fraction"]
    ratio = shuf["S"]["surround"]["fed"]["band_power_fraction"] / b_nat if b_nat > 0 else None
    res = {"native_rms": native, "band_ratio": ratio,
           "max_clip_fraction": max(a["clip_fraction_square"] for a in arms),
           "min_rms_fed_over_unclipped": min(a["rms_fed_over_unclipped"] for a in arms),
           "max_rms_fed_over_unclipped": max(a["rms_fed_over_unclipped"] for a in arms)}
    res["pass"] = bool(native >= ctl["min_native_rms"] and res["max_clip_fraction"] <= ctl["max_clip_fraction"]
                       and abs(res["min_rms_fed_over_unclipped"] - 1) <= ctl["rms_tolerance"]
                       and abs(res["max_rms_fed_over_unclipped"] - 1) <= ctl["rms_tolerance"]
                       and ratio is not None and lo <= ratio <= hi)
    return res


@torch.no_grad()
def measure_image(proto, ctx, grid, iid, keys, smoke=None):
    det = ctx.det
    seed = proto["protocol"]["seed"]
    tol = proto["measure"]["tolerance"]
    conds = conditions(proto)
    raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
    image_ctx = {"image_id": iid, "raw": raw, "cache": {}}
    units, arrays = [], {}
    for cell in map(tuple, proto["units"]["cells"]):
        key = f"r{cell[0]}c{cell[1]}"
        orig, orig_pixel = measure.render(ctx, image_ctx, cell)
        imgs = [orig[a] for a in measure.ARMS]
        N, gN, _ = measure.forward(ctx, imgs, [{} for _ in imgs])
        plain = det.forward(imgs, batch=4)
        gains = {n: gN.computed[n][0].clone() for n in ctx.names}
        clamp = [gains] * 4
        classes = det.fixed_classes(N, 0, cell, measure.ANCHORS)
        chk = {"capture_vs_unhooked": measure.full_diff(N, plain)}
        for n in ctx.names:
            arrays[f"{key}|gain|ctrl|{n}"] = gains[n].numpy().astype(np.float32)
        unit = {"image_id": iid, "cell": list(cell), "classes": classes, "conditions_pilot": ctx.cond_ids,
                "natural": dict(zip(measure.ARMS, measure.readouts(ctx, N, cell, classes))),
                "pixel_pilot": orig_pixel, "conditions": {}}
        chk["render_identity_max_abs"] = 0.0
        for name, spec in conds.items():
            images, pixel = {"ctrl": orig["ctrl"]}, {}
            for arm in ("C", "S", "CS"):
                im, pixel[arm] = grid.render_arm(image_ctx, cell, arm, spec, seed)
                images[arm] = im.clamp(0, 1)
            chk["render_identity_max_abs"] = max(chk["render_identity_max_abs"],
                                                 float((images["C"] - orig["C"]).abs().max()))
            if name == "replay":
                for arm in ("S", "CS"):
                    chk["render_identity_max_abs"] = max(chk["render_identity_max_abs"],
                                                         float((images[arm] - orig[arm]).abs().max()))
            row, ctxs = four_arm(ctx, [images[a] for a in measure.ARMS], clamp, cell, classes, keys, tol)
            row["pixel"] = pixel
            row["spec"] = spec
            row["image_sha256"] = {a: measure.tensor_sha(images[a]) for a in measure.ARMS}
            if name == "replay":
                chk["clamped_ctrl_vs_natural_ctrl"] = measure.full_diff(
                    replay(ctx, imgs, clamp)[0], N, 0, 0)
                if smoke is not None:
                    common, start, base = ctxs
                    unit["geometry"] = geometry_check(ctx, common, clamp, start, base, cell, classes, seed)
                    unit["smoke_replay"] = smoke(iid, cell, row, gains, classes, imgs, clamp, keys, ctx)
            unit["conditions"][name] = row
        unit["natural_controls"] = natural_controls(unit["conditions"], proto["stimulus"]["natural"]["controls"])
        N2, _, _ = measure.forward(ctx, imgs, [{} for _ in imgs])
        chk["sentinel"] = measure.full_diff(N2, N)
        chk["hooks_left"] = hooks_left(det.model)
        chk["pass"] = bool(chk["capture_vs_unhooked"] == 0 and chk["render_identity_max_abs"] == 0
                           and chk["clamped_ctrl_vs_natural_ctrl"] <= tol and chk["sentinel"] == 0
                           and chk["hooks_left"] == 0
                           and all(r["checks"]["pass"] for r in unit["conditions"].values())
                           and unit.get("geometry", {"pass": True})["pass"]
                           and unit.get("smoke_replay", {"pass": True})["pass"])
        unit["checks"] = chk
        units.append(unit)
    return units, arrays


# ------------------------------------------------------------------------------------------------ discovery replay
class DiscoveryReplay:
    """Smoke only: saved fine3 gains and classes, the saved boundary reset rows, and block_boundary_reset.reset_cell
    recomputed on the same inputs."""

    def __init__(self, proto, trace_proto, keys):
        self.tol = proto["measure"]["replay_tolerance"]
        src = store.REPO / proto["source"]["discovery_gains"]
        self.dir = src
        _, payloads, _ = store.read_run(src, arrays=False)
        self.units = {(u["image_id"], tuple(u["cell"])): u for p in payloads for u in p["units"]}
        saved = json.loads((store.REPO / proto["source"]["discovery_reset"]).read_text())
        self.reset = {(r["image_id"], tuple(r["cell"])): r for r in saved["rows"]}
        ref = store.RUNS / "block3_downstream_regeneration__trace_discovery_v1.json"
        self.refs = {(r["image_id"], tuple(r["cell"])): r["readouts"]["rf_additive"]
                     for r in json.loads(ref.read_text())["rows"]}

    def __call__(self, iid, cell, row, gains, classes, imgs, clamp, keys, ctx):
        unit = self.units[iid, cell]
        saved = self.reset[iid, cell]
        with np.load(self.dir / "shards" / f"image_{iid}.npz") as z:
            g_err = max(float(np.abs(gains[n].numpy() - z[f"r{cell[0]}c{cell[1]}|gain|ctrl|{n}"]).max())
                        for n in ctx.names)
        rk = list(saved["readouts"]["baseline"][0])
        def err(a, b):
            return max(abs(x[k] - y[k]) for x, y in zip(a, b, strict=True) for k in rk)
        fresh = bbr.reset_cell(ctx, imgs, clamp, unit, self.refs[iid, cell], keys)
        res = {"gain_max_abs": g_err, "classes_equal": classes == unit["classes"],
               "windows_equal": all(row["windows"][t] == saved["windows"][t] for t in RESETS + (TERMINAL,)),
               "saved_max_abs": max(err(row["readouts"][s], saved["readouts"][s]) for s in ("baseline",) + RESETS
                                    + (TERMINAL,)),
               "reset_cell_max_abs": max(err(row["readouts"][s], fresh["readouts"][s]) for s in ("baseline",) + RESETS
                                         + (TERMINAL,)),
               "saved_I53": {s: saved["interactions"][s]["x53"] for s in ("baseline",) + RESETS},
               "fresh_I53": {s: row["interactions"][s]["x53"] for s in ("baseline",) + RESETS}}
        res["pass"] = bool(res["gain_max_abs"] <= self.tol and res["classes_equal"] and res["windows_equal"]
                           and res["saved_max_abs"] <= self.tol and res["reset_cell_max_abs"] <= self.tol)
        return res


# ------------------------------------------------------------------------------------------------ scoring
def verdict(s, sign):
    ci = s.get("ci95")
    if ci is None:
        return "no interval"
    if sign == "negative":
        return "holds" if ci[1] < 0 else "fails" if ci[0] > 0 else "inconclusive"
    return "holds" if ci[0] > 0 else "fails" if ci[1] < 0 else "inconclusive"


def score(proto, units, keys):
    reps, bseed = proto["prediction"]["bootstrap_reps"], proto["prediction"]["bootstrap_seed"]
    signs = proto["prediction"]["signs"]
    grid = [g["name"] for g in proto["stimulus"]["grid"]]
    names = ["replay"] + grid + list(NATURAL)
    fields = {"I_intact": "intact", "I_baseline": "baseline", "I_b8": "b8", "I_b9": "b9", "D": "D"}

    def table(rows):
        return {f: summarize(rows, f, reps, bseed) for f in fields}

    out = {"conditions": {}, "keys": keys}
    for k in keys:
        per = {}
        for name in names:
            rows = [dict(image_id=u["image_id"], **{f: u["conditions"][name]["interactions"][s][k]
                                                    for f, s in fields.items()}) for u in units]
            per[name] = table(rows)
        pooled = [dict(image_id=u["image_id"], **{f: float(np.mean([u["conditions"][g]["interactions"][s][k]
                                                                    for g in grid])) for f, s in fields.items()})
                  for u in units]
        per["pooled_grid"] = table(pooled)
        out["conditions"][k] = per
    x = out["conditions"][proto["prediction"]["readout"]]
    primary = {f: verdict(x["pooled_grid"][f], signs[f]) for f in ("I_b8", "I_b9", "D")}
    vals = set(primary.values())
    out["primary"] = {"statistics": primary,
                      "verdict": "transfer holds" if vals == {"holds"} else
                      "transfer fails" if "fails" in vals else "inconclusive" if vals != {"no interval"} else
                      "no interval (smoke)"}
    per_cond = {}
    for name in ["replay"] + grid:
        v = {f: verdict(x[name][f], signs[f]) for f in ("I_b8", "I_b9", "D")}
        ci = x[name]["I_baseline"]["ci95"]
        per_cond[name] = {"statistics": v, "all_hold": set(v.values()) == {"holds"},
                          "baseline_separable": bool(ci and (ci[1] < 0 or ci[0] > 0))}
    out["per_condition"] = per_cond
    out["grid_conditions_all_hold"] = sum(per_cond[g]["all_hold"] for g in grid)
    # natural texture: only if the matched controls pass in enough units, scored on passing units
    ctl = proto["stimulus"]["natural"]["controls"]
    passing = [u for u in units if u["natural_controls"]["pass"]]
    frac = len(passing) / len(units) if units else 0.0
    nat = {"pass_units": len(passing), "units": len(units), "pass_fraction": frac,
           "pass_images": len({u["image_id"] for u in passing}), "included": frac >= ctl["min_pass_fraction"],
           "failures": {c: sum(1 for u in units if not crit(u["natural_controls"], ctl)) for c, crit in CRITERIA.items()}}
    if nat["included"]:
        rows = []
        for u in passing:
            r = {"image_id": u["image_id"]}
            for kind in NATURAL:
                for f, s in fields.items():
                    r[f"{kind}:{f}"] = u["conditions"][kind]["interactions"][s]["x53"]
            for f in fields:
                r[f"nat_minus_shuf:{f}"] = r[f"nat:{f}"] - r[f"shuf:{f}"]
            rows.append(r)
        nat["x53"] = {f: summarize(rows, f, reps, bseed) for f in rows[0] if f != "image_id"}
    out["natural"] = nat
    out["pixels"] = pixel_summary(units, names)
    return out


CRITERIA = {
    "native_rms": lambda r, c: r["native_rms"] >= c["min_native_rms"],
    "clipping": lambda r, c: r["max_clip_fraction"] <= c["max_clip_fraction"],
    "rms_match": lambda r, c: max(abs(r["min_rms_fed_over_unclipped"] - 1),
                                  abs(r["max_rms_fed_over_unclipped"] - 1)) <= c["rms_tolerance"],
    "band_ratio": lambda r, c: r["band_ratio"] is not None and c["band_ratio"][0] <= r["band_ratio"] <= c["band_ratio"][1],
}


def pixel_summary(units, names):
    res = {}
    for name in names:
        row = {}
        for arm in ("C", "S", "CS"):
            ps = [u["conditions"][name]["pixel"][arm] for u in units]
            sv = [p["surround"] for p in ps]
            row[arm] = {"rms_annulus_fed_mean": float(np.mean([s["fed"]["rms_annulus"] for s in sv])),
                        "rms_aperture_mean": float(np.mean([p["rms_aperture"] for p in ps])),
                        "power_per_pixel_mean": float(np.mean([s["fed"]["power_per_pixel"] for s in sv])),
                        "band_power_fraction_mean": float(np.mean([s["fed"]["band_power_fraction"] for s in sv])),
                        "clip_fraction_square_max": float(np.max([s["clip_fraction_square"] for s in sv])),
                        "units_clipped": int(sum(s["clip_fraction_square"] > 0 for s in sv)),
                        "clip_excursion_max": float(np.max([s["clip_excursion"] for s in sv]))}
        res[name] = row
    return res


# ------------------------------------------------------------------------------------------------ report
def fmt(s):
    ci = s.get("ci95")
    return f"{s['mean']:+.4f}" + (f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "")


def report(proto, title, man, units, sc, extra_lines=()):
    x = sc["conditions"]["x53"]
    imgs = sorted({u["image_id"] for u in units})
    L = [f"# {title}", "",
         f"Protocol `{store.rel(PROTOCOL)}` (sha256 {man['protocol_sha256'][:12]}). Split `{man['split']}`, "
         f"{len(imgs)} images, {len(units)} cells. Every four-arm comparison uses the matched control's natural "
         "gains at all five SE blocks. Each condition starts from the full-receptive-field additive block 3 patch; "
         "b8 and b9 are reset independently. Intervals are image-bootstrap 95% intervals, pointwise.", "",
         f"Exposure: {man['exposure']}", "", "## Checks", "",
         f"- Per-cell checks passed: {sum(u['checks']['pass'] for u in units)}/{len(units)}.",
         f"- Replay-grating render identical to the pilot family: max |Δ| "
         f"{max(u['checks']['render_identity_max_abs'] for u in units):.1e}.",
         f"- Identity resets at b8/b9 equal the baseline: max "
         f"{max(c['checks'][f'identity_{t}'] for u in units for c in u['conditions'].values() for t in RESETS):.1e}; "
         f"unpatched arms unchanged: max "
         f"{max(c['checks'][f'other_arms_{t}'] for u in units for c in u['conditions'].values() for t in RESETS + (TERMINAL,)):.1e}.",
         f"- Terminal b12 reset |I53|: max "
         f"{max(c['checks']['terminal_abs_I53'] for u in units for c in u['conditions'].values()):.2e}.",
         f"- Clamped vs natural control arm: max {max(u['checks']['clamped_ctrl_vs_natural_ctrl'] for u in units):.1e}; "
         f"sentinel {max(u['checks']['sentinel'] for u in units):.1e}; hooks left "
         f"{max(u['checks']['hooks_left'] for u in units)}.", *extra_lines, "",
         "## Frozen prediction (input 53)", "",
         f"Pooled grid verdict: **{sc['primary']['verdict']}** "
         f"({', '.join(f'{k}: {v}' for k, v in sc['primary']['statistics'].items())}). "
         f"Grid conditions meeting all three pointwise: {sc['grid_conditions_all_hold']}/{len(proto['stimulus']['grid'])}.",
         "", "| Condition | Intact clamped I | Additive baseline I | I after b8 reset | I after b9 reset | b9 − b8 |",
         "|---|---:|---:|---:|---:|---:|"]
    for name in ["replay"] + [g["name"] for g in proto["stimulus"]["grid"]] + ["pooled_grid"] + list(NATURAL):
        r = x[name]
        L.append(f"| {name} | {fmt(r['I_intact'])} | {fmt(r['I_baseline'])} | {fmt(r['I_b8'])} | "
                 f"{fmt(r['I_b9'])} | {fmt(r['D'])} |")
    n = sc["natural"]
    L += ["", f"The natural rows above are unconditional descriptions. Natural matched controls passed in "
          f"{n['pass_units']}/{n['units']} cells ({n['pass_fraction']:.0%}, {n['pass_images']} images); failures by "
          f"criterion {n['failures']}. Included in the report: **{'yes' if n['included'] else 'no'}** "
          f"(bar {proto['stimulus']['natural']['controls']['min_pass_fraction']:.0%})."]
    if n["included"]:
        L += ["", "| Natural, passing cells | value |", "|---|---:|"]
        L += [f"| {f} | {fmt(s)} |" for f, s in n["x53"].items()]
    L += ["", "## Pixels (detector input, clipped; luminance delta from the control)", "",
          "| Condition | arm | annulus RMS | aperture RMS | power/px | in-band fraction | cells clipped | max clip fraction | max excursion |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in sc["pixels"].items():
        for arm, p in row.items():
            L.append(f"| {name} | {arm} | {p['rms_annulus_fed_mean']:.4f} | {p['rms_aperture_mean']:.4f} | "
                     f"{p['power_per_pixel_mean']:.5f} | {p['band_power_fraction_mean']:.3f} | {p['units_clipped']} | "
                     f"{p['clip_fraction_square_max']:.2e} | {p['clip_excursion_max']:.3f} |")
    L += ["", "Annulus RMS is over the surround mask > 0.5 and includes the centre grating's edge only where masks "
          "overlap; aperture RMS is the pilot's whole-disk statistic. In-band fraction uses each condition's surround "
          "period ±25% (24–48 px for natural). Secondary readouts are in score.json and are descriptive.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------ commands
def setup(threads):
    proto = load_protocol()
    trace_proto = store.load_protocol(store.REPO / proto["source"]["trace_protocol"])
    if errors := cli.validate(trace_proto):
        raise SystemExit("\n".join(errors))
    trace_proto["measure"]["threads"] = threads
    for split in ("discovery", "evaluation"):
        if trace_proto["split"][split]["group"] != proto["split"][split]["group"]:
            raise SystemExit(f"{split}: group differs from the trace protocol")
    if trace_proto["units"]["cells"] != proto["units"]["cells"]:
        raise SystemExit("cells differ from the trace protocol")
    det, mods, _ = cli.load(trace_proto)
    ctx = cli.make_ctx(trace_proto, det, mods, [])
    r, p = proto["stimulus"]["replay"], trace_proto["stimulus"]["primary"]
    cc = ctx.fam.cfg["center"]
    if (r["angle"], r["contrast"], r["period"], r["phase"]) != (p["surround_angle"], p["surround_contrast"], cc["period"], 0):
        raise SystemExit("replay grating differs from the nominating surround")
    grid = SurroundGrid(ctx.fam.cfg, ctx.fam.seed)
    return proto, trace_proto, ctx, grid, cli.keys_of(trace_proto)


def base_manifest(proto, trace_proto, split, ids, prov, threads, extra=None):
    return {"protocol_sha256": sha(PROTOCOL), "split": split, "image_ids": ids, "split_provenance": prov,
            "exposure": " ".join(proto["split"][split]["exposure"].split()), "cells": proto["units"]["cells"],
            "conditions": conditions(proto), "threads": threads, "code_sha256": code_hashes(),
            "pins": proto["source"]["pins"], "sealed": store.SEALED, **(extra or {})}


def measure_all(proto, ctx, grid, keys, st, man, hours, smoke=None):
    deadline = time.monotonic() + hours * 3600 if hours else None
    for k, iid in enumerate(man["image_ids"], 1):
        if st.done(iid):
            continue
        if deadline and time.monotonic() >= deadline:
            print("time budget reached; rerun the same command to resume", flush=True)
            return False
        t0 = time.monotonic()
        units, arrays = measure_image(proto, ctx, grid, iid, keys, smoke)
        st.write(iid, {"image_id": iid, "units": units}, arrays)
        bad = [u["cell"] for u in units if not u["checks"]["pass"]]
        print(f"[{k}/{len(man['image_ids'])}] image {iid}: {len(units)} cells in {time.monotonic() - t0:.1f}s"
              + (f"; CHECKS FAILED at {bad}" if bad else "; checks pass"), flush=True)
    return True


def cmd_smoke(args):
    proto, trace_proto, ctx, grid, keys = setup(args.threads)
    ids, prov = store.split_ids(trace_proto, "discovery")
    ids = ids[:SMOKE_IMAGES]
    st = store.RunStore(store.RUNS / f"block89_transfer__smoke__{args.tag}")
    man = base_manifest(proto, trace_proto, "discovery", ids, prov, args.threads, {"stage": "smoke"})
    st.open(man, fresh_only=True)
    try:
        measure_all(proto, ctx, grid, keys, st, man, 0, DiscoveryReplay(proto, trace_proto, keys))
    finally:
        st.close()
    _, payloads, _ = store.read_run(st.dir)
    units = [u for p in payloads for u in p["units"]]
    sc = score(proto, units, keys)
    sr = [u["smoke_replay"] for u in units]
    geo = [u["geometry"] for u in units]
    summary = {"cells": len(units), "cells_pass": sum(u["checks"]["pass"] for u in units),
               "replay_gain_max_abs": max(r["gain_max_abs"] for r in sr),
               "replay_saved_max_abs": max(r["saved_max_abs"] for r in sr),
               "replay_reset_cell_max_abs": max(r["reset_cell_max_abs"] for r in sr),
               "classes_equal": all(r["classes_equal"] for r in sr), "windows_equal": all(r["windows_equal"] for r in sr),
               "geometry_outside_rf_max": max(g[t]["outside_rf"] or 0.0 for g in geo for t in RESETS),
               "geometry_outer_ring_min": min(g[t]["outer_ring"] for g in geo for t in RESETS),
               "windows": {t: units[0]["conditions"]["replay"]["windows"][t] for t in (START,) + RESETS + (TERMINAL,)}}
    summary["pass"] = summary["cells_pass"] == summary["cells"]
    store.write_json(st.dir / "smoke.json", {"summary": summary, "score": sc})
    lines = [f"- Discovery replay vs saved `block_boundary_reset__discovery_v1` rows (baseline, b8, b9, b12; all readouts): "
             f"max |Δ| {summary['replay_saved_max_abs']:.1e}; vs `reset_cell` recomputed: "
             f"{summary['replay_reset_cell_max_abs']:.1e}; control gains vs fine3 shards: "
             f"{summary['replay_gain_max_abs']:.1e}; classes equal {summary['classes_equal']}; windows equal "
             f"{summary['windows_equal']}.",
             f"- Patch geometry at b8/b9: noise outside input 53's rf moved x53 by at most "
             f"{summary['geometry_outside_rf_max']:.1e}; noise on the rf's outer ring moved it by at least "
             f"{summary['geometry_outer_ring_min']:.2e}. Windows (cell {units[0]['cell']}): {summary['windows']}."]
    md = report(proto, "Block 8–9 transfer: discovery smoke", man, units, sc, lines)
    md += ("\nSmoke on two discovery images. Intervals need at least five images, so none are reported and no "
           "prediction is scored. The rows check that every condition runs and show the magnitudes involved.\n")
    (st.dir / "report.md").write_text(md)
    print(json.dumps(summary, indent=1))
    print(f"smoke {'PASSED' if summary['pass'] else 'FAILED'}: {store.rel(st.dir)}/report.md")


def cmd_freeze(args):
    proto, trace_proto, _, _, _ = setup(args.threads)
    out = store.RUNS / f"block89_transfer__frozen__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    smoke_dir = Path(args.smoke)
    sm = json.loads((smoke_dir / "smoke.json").read_text())
    if not sm["summary"]["pass"]:
        raise SystemExit("the smoke did not pass")
    sman = json.loads((smoke_dir / "manifest.json").read_text())
    if sman["code_sha256"] != code_hashes() or sman["protocol_sha256"] != sha(PROTOCOL):
        raise SystemExit("code or protocol changed since the smoke; rerun the smoke with a fresh tag")
    ids, prov = store.split_ids(trace_proto, "evaluation")
    disc, _ = store.split_ids(trace_proto, "discovery")
    if set(ids) & set(disc):
        raise SystemExit("evaluation overlaps discovery")
    rec = base_manifest(proto, trace_proto, "evaluation", ids, prov, args.threads,
                        {"stage": "frozen", "prediction": proto["prediction"],
                         "guide_sha256": sha(PROTOCOL.with_suffix(".md")), "smoke": store.rel(smoke_dir), "smoke_json_sha256": sha(smoke_dir / "smoke.json"),
                         "smoke_shards_sha256": store.shard_hashes(smoke_dir),
                         "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    store.write_json(out, rec)
    print(f"frozen: {store.rel(out)} ({len(ids)} evaluation images; nothing measured on them)")


def cmd_run(args):
    frozen = json.loads(Path(args.manifest).read_text())
    proto, trace_proto, ctx, grid, keys = setup(frozen["threads"])
    if frozen["protocol_sha256"] != sha(PROTOCOL) or frozen["code_sha256"] != code_hashes():
        raise SystemExit("protocol or code differs from the frozen manifest")
    ids, prov = store.split_ids(trace_proto, "evaluation")
    if ids != frozen["image_ids"]:
        raise SystemExit("evaluation ids differ from the frozen manifest")
    man = base_manifest(proto, trace_proto, "evaluation", ids, prov, frozen["threads"],
                        {"stage": "run", "frozen": store.rel(args.manifest), "frozen_sha256": sha(args.manifest)})
    st = store.RunStore(store.RUNS / f"block89_transfer__evaluation__{args.tag}")
    st.open(man)
    try:
        done = measure_all(proto, ctx, grid, keys, st, man, args.hours)
    finally:
        st.close()
    print(f"run in {store.rel(st.dir)}" + ("; complete, score it next" if done else " (incomplete)"))


def cmd_score(args):
    proto = load_protocol()
    run = Path(args.run)
    man, payloads, _ = store.read_run(run)
    if man["stage"] != "run" or len(payloads) != len(man["image_ids"]):
        raise SystemExit(f"{len(payloads)}/{len(man['image_ids'])} images measured; finish the run first")
    frozen = json.loads((store.REPO / man["frozen"]).read_text())
    if sha(store.REPO / man["frozen"]) != man["frozen_sha256"] or frozen["protocol_sha256"] != sha(PROTOCOL):
        raise SystemExit("frozen manifest or protocol changed")
    units = [u for p in payloads for u in p["units"]]
    failed = [(u["image_id"], u["cell"]) for u in units if not u["checks"]["pass"]]
    if failed:
        raise SystemExit(f"checks failed at {failed[:5]}; do not score")
    keys = cli.keys_of(store.load_protocol(store.REPO / proto["source"]["trace_protocol"]))
    sc = score(proto, units, keys)
    if (run / "score.json").exists():
        raise SystemExit("score.json exists; scoring runs once")
    store.write_json(run / "score.json", {"manifest_sha256": sha(run / "manifest.json"),
                                          "shards_sha256": store.shard_hashes(run), "score": sc})
    (run / "report.md").write_text(report(proto, "Block 8–9 transfer: frozen evaluation", man, units, sc))
    print(json.dumps(sc["primary"], indent=1))
    print(f"report: {store.rel(run)}/report.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=2)
    f = sub.add_parser("freeze")
    f.add_argument("--smoke", required=True)
    f.add_argument("--tag", required=True)
    f.add_argument("--threads", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--hours", type=float, default=0.0)
    c = sub.add_parser("score")
    c.add_argument("--run", required=True)
    args = ap.parse_args()
    {"smoke": cmd_smoke, "freeze": cmd_freeze, "run": cmd_run, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
