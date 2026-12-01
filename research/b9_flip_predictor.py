"""Compact predictor of the block 8-9 sign flip from surround stimulus descriptors.

Development uses the scored block89_transfer v1 evaluation records (grating conditions only; the natural and shuffled
rows are never loaded) and pixel features of the rendered surround perturbation. No detector forward.

Commands
  develop  --tag T              leave-one-condition-out comparison of three models on the 7 grating conditions
  freeze   --dev JSON --tag T   final fits on all 7 conditions, numerical predictions for the new grid, saved before
                                any detector run on that grid
  selftest --tag T              evaluation machinery on one discovery image with the replay grating only (no new-grid
                                condition is rendered into the detector); must equal block89 smoke_v3 exactly
  evaluate --frozen F --tag T   new grid on the 46 validation images, resumable (--hours)
  score    --run DIR            once, against the frozen predictions

Models (each predicts a condition mean; every unit of a condition gets that value):
  constant   mean of the fit conditions' means
  params     ridge on cos 2(theta - 90), sin 2(theta - 90), log2(period / 32), cos phase, sin phase
  pixels     ridge on features measured from the rendered surround perturbation with a fixed quadrature Gabor bank:
             cardinal and oblique orientation-energy contrasts, energy-weighted log period, and the signed even/odd
             responses of the dominant filter centred on the cell
Secondary variant (+offset): adds a per-unit offset, the unit's mean deviation from the condition means over the fit
conditions only. Ridge strength is chosen by inner leave-one-condition-out on the fit conditions.
"""
import argparse
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from se_gain_runner.analysis import summarize
from spatial_trace_runner import store

REPO = store.REPO
SCRIPT = Path(__file__).resolve()
GUIDE = REPO / "research/spatial_trace_protocols/b9_flip_predictor.md"
EVAL_RUN = REPO / "research/audit/spatial_trace_runs/block89_transfer__evaluation__v1"
B89_SMOKE = REPO / "research/audit/spatial_trace_runs/block89_transfer__smoke__smoke_v3"
OUT = REPO / "research/audit/b9_flip_predictor"
DEV = ["replay", "a45", "a135", "p16", "p48", "ph90", "ph180"]
TARGETS = {"b9": "I_b9", "D": "D"}            # interaction keys in the block89 records -> report names
MODELS = ("constant", "params", "pixels")
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
CONSTANT_TOL = 1e-6
CONTRAST = 0.24
BANK = {"orientations": [0, 22.5, 45, 67.5, 90, 112.5, 135, 157.5], "periods": [16, 24, 32, 48, 64],
        "sigma_cycles": 0.5}
REPS, SEED = 5000, 20261205
# Proposed new grid: orientations between and beyond the tested ones, new phases, and two orientation x phase
# crossings. All at period 32 and contrast 0.24. Angle 90 (iso-oriented) was rendered in the visual pilot without
# resets and never in this design.
NEW_GRID = [
    {"name": "a22", "angle": 22.5, "period": 32, "phase": 0},
    {"name": "a67", "angle": 67.5, "period": 32, "phase": 0},
    {"name": "a90", "angle": 90, "period": 32, "phase": 0},
    {"name": "a112", "angle": 112.5, "period": 32, "phase": 0},
    {"name": "a157", "angle": 157.5, "period": 32, "phase": 0},
    {"name": "ph45", "angle": 0, "period": 32, "phase": 45},
    {"name": "ph270", "angle": 0, "period": 32, "phase": 270},
    {"name": "a45ph180", "angle": 45, "period": 32, "phase": 180},
    {"name": "a135ph180", "angle": 135, "period": 32, "phase": 180},
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ records
def load_records():
    """Grating rows of the scored block89 evaluation; verifies the score's recorded hashes first."""
    score = json.loads((EVAL_RUN / "score.json").read_text())
    if sha(EVAL_RUN / "manifest.json") != score["manifest_sha256"] or store.shard_hashes(EVAL_RUN) != score["shards_sha256"]:
        raise SystemExit("block89 evaluation records differ from those it scored")
    man = json.loads((EVAL_RUN / "manifest.json").read_text())
    units, specs = [], {}
    for iid in man["image_ids"]:
        with gzip.open(EVAL_RUN / "shards" / f"image_{iid}.json.gz", "rt") as fh:
            payload = json.load(fh)
        for u in payload["units"]:
            row = {"image_id": iid, "cell": tuple(u["cell"]), "y": {}}
            for c in DEV:
                cond = u["conditions"][c]
                specs.setdefault(c, {k: cond["spec"][k] for k in ("angle", "period", "phase", "contrast")})
                row["y"][c] = {t: cond["interactions"][k]["x53"] for t, k in (("b9", "b9"), ("D", "D"), ("b8", "b8"))}
            units.append(row)
    return units, specs, {"run": store.rel(EVAL_RUN), "score_sha256": sha(EVAL_RUN / "score.json"),
                          "manifest_sha256": score["manifest_sha256"], "images": len(man["image_ids"]),
                          "units": len(units), "conditions_loaded": DEV}


def condition_means(units, conds, target):
    """Image-weighted mean per condition."""
    out = {}
    for c in conds:
        by = {}
        for u in units:
            by.setdefault(u["image_id"], []).append(u["y"][c][target])
        out[c] = float(np.mean([np.mean(v) for v in by.values()]))
    return out


# ------------------------------------------------------------------------------------------------ features
_GRID = [None]


def surround_grid():
    if _GRID[0] is None:
        from block89_transfer import SurroundGrid
        b89 = store.load_protocol(REPO / "research/spatial_trace_protocols/input53_surround_trace.toml")
        fam = store.family(b89)
        _GRID[0] = SurroundGrid(fam.cfg, fam.seed)
    return _GRID[0]


def perturbation(spec):
    """The S-arm surround perturbation exactly as rendered (image independent: the aperture is gray-filled)."""
    g = surround_grid()
    _, surround = g.masks()
    w = g.wave(spec["angle"], spec["period"], spec.get("contrast", CONTRAST), surround, spec["phase"])
    return (surround * w).double().numpy(), surround.double().numpy()


def gabor(size, theta, period, centre=None):
    c = (size - 1) / 2 if centre is None else centre
    y, x = np.meshgrid(np.arange(size) - c, np.arange(size) - c, indexing="ij")
    th = math.radians(theta)
    arg = 2 * math.pi * (x * math.cos(th) + y * math.sin(th)) / period
    env = np.exp(-(x ** 2 + y ** 2) / (2 * (BANK["sigma_cycles"] * period) ** 2))
    ev, od = env * np.cos(arg), env * np.sin(arg)
    ev -= env * ev.sum() / env.sum()                     # zero-mean even filter
    return ev / np.linalg.norm(ev), od / np.linalg.norm(od)


def pixel_features(spec):
    d, m = perturbation(spec)
    n = d.shape[0]
    pad = np.zeros((2 * n, 2 * n))
    pad[:n, :n] = d
    D = np.fft.fft2(pad)
    energy = {}
    for th in BANK["orientations"]:
        for p in BANK["periods"]:
            ev, od = gabor(2 * n, th, p)
            ev, od = np.fft.ifftshift(ev), np.fft.ifftshift(od)
            re = np.real(np.fft.ifft2(D * np.fft.fft2(ev)))[:n, :n]
            ro = np.real(np.fft.ifft2(D * np.fft.fft2(od)))[:n, :n]
            energy[(th, p)] = float((m * (re ** 2 + ro ** 2)).sum() / m.sum())
    tot = sum(energy.values())
    E_th = {th: sum(energy[(th, p)] for p in BANK["periods"]) / tot for th in BANK["orientations"]}
    E_p = {p: sum(energy[(th, p)] for th in BANK["orientations"]) / tot for p in BANK["periods"]}
    th_s, p_s = max(energy, key=energy.get)
    ev, od = gabor(n, th_s, p_s, centre=(n - 1) / 2)          # centred on the cell centre (between pixels 63, 64)
    amp = math.sqrt(energy[(th_s, p_s)])
    feats = {"c_card": E_th[0] - E_th[90], "c_obl": E_th[45] - E_th[135],
             "log_period": sum(math.log2(p / 32) * w for p, w in E_p.items()),
             "q_even": float((d * ev).sum()) / amp, "q_odd": float((d * od).sum()) / amp}
    return feats, {"dominant": [th_s, p_s], "orientation_energy": E_th, "period_energy": E_p}


def param_features(spec):
    dth = math.radians(2 * (spec["angle"] - 90))
    ph = math.radians(spec["phase"])
    return {"cos2dtheta": math.cos(dth), "sin2dtheta": math.sin(dth), "log_period": math.log2(spec["period"] / 32),
            "cos_phase": math.cos(ph), "sin_phase": math.sin(ph)}


def features(specs):
    out = {}
    for name, spec in specs.items():
        px, detail = pixel_features(spec)
        out[name] = {"params": param_features(spec), "pixels": px, "pixel_detail": detail}
    return out


# ------------------------------------------------------------------------------------------------ models
def ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0)
    active = X.std(0) > CONSTANT_TOL                   # FFT noise (~1e-10) counts as constant
    sd = np.where(active, sd, 1.0)
    Z = np.where(active, (X - mu) / sd, 0.0)
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return {"mu": mu.tolist(), "sd": sd.tolist(), "active": active.tolist(), "beta": beta.tolist(),
            "intercept": float(y.mean()), "lambda": lam, "active_tol": CONSTANT_TOL}


def ridge_predict(fit, x):
    z = (np.asarray(x) - np.asarray(fit["mu"])) / np.asarray(fit["sd"])
    z = np.where(fit["active"], z, 0.0)
    return float(fit["intercept"] + z @ np.asarray(fit["beta"]))


def matrix(feats, conds, model):
    keys = list(feats[conds[0]][model])
    return np.array([[feats[c][model][k] for k in keys] for c in conds]), keys


def fit_model(model, feats, means, conds):
    """Constant, or ridge with lambda chosen by inner leave-one-condition-out on `conds`."""
    y = np.array([means[c] for c in conds])
    if model == "constant":
        return {"intercept": float(y.mean()), "lambda": None, "keys": [], "inner": None}
    X, keys = matrix(feats, conds, model)
    inner = {}
    for lam in LAMBDAS:
        errs = []
        for i in range(len(conds)):
            keep = [j for j in range(len(conds)) if j != i]
            f = ridge_fit(X[keep], y[keep], lam)
            errs.append(abs(ridge_predict(f, X[i]) - y[i]))
        inner[lam] = float(np.mean(errs))
    best = min(LAMBDAS, key=lambda l: (round(inner[l], 12), -l))        # ties -> stronger shrinkage
    fit = ridge_fit(X, y, best)
    return fit | {"keys": keys, "inner": {str(k): v for k, v in inner.items()}}


def predict(model, fit, feats_row):
    if model == "constant":
        return fit["intercept"]
    return ridge_predict(fit, [feats_row[model][k] for k in fit["keys"]])


def unit_offsets(units, means, conds, target):
    return {(u["image_id"], u["cell"]): float(np.mean([u["y"][c][target] - means[c] for c in conds])) for u in units}


# ------------------------------------------------------------------------------------------------ development
def sign_hit(p, o):
    return 0.5 if p == 0 or o == 0 else float((p > 0) == (o > 0))


def develop(units, specs, feats):
    res = {}
    for target in TARGETS:
        means = condition_means(units, DEV, target)
        rows, folds = [], {}
        for held in DEV:
            train = [c for c in DEV if c != held]
            tm = {c: means[c] for c in train}
            fits = {m: fit_model(m, feats, tm, train) for m in MODELS}
            preds = {m: predict(m, fits[m], feats[held]) for m in MODELS}
            off = unit_offsets(units, tm, train, target)
            folds[held] = {"observed_mean": means[held], "predicted_mean": preds,
                           "lambda": {m: fits[m]["lambda"] for m in MODELS},
                           "observed_positive_fraction": float(np.mean([u["y"][held][target] > 0 for u in units]))}
            for u in units:
                o = u["y"][held][target]
                r = {"image_id": u["image_id"], "condition": held}
                for m in MODELS:
                    for var, p in ((m, preds[m]), (m + "+offset", preds[m] + off[(u["image_id"], u["cell"])])):
                        r[f"ae:{var}"] = abs(p - o)
                        r[f"sign:{var}"] = sign_hit(p, o)
                rows.append(r)
        variants = [m for m in MODELS] + [m + "+offset" for m in MODELS]
        for r in rows:
            for v in variants:
                if v != "constant":
                    r[f"dae:{v}"] = r[f"ae:{v}"] - r["ae:constant"]
                    r[f"dsign:{v}"] = r[f"sign:{v}"] - r["sign:constant"]
        summ = {v: {"mae": summarize(rows, f"ae:{v}", REPS, SEED), "sign": summarize(rows, f"sign:{v}", REPS, SEED)}
                for v in variants}
        for v in variants:
            if v != "constant":
                summ[v]["mae_minus_constant"] = summarize(rows, f"dae:{v}", REPS, SEED)
                summ[v]["sign_minus_constant"] = summarize(rows, f"dsign:{v}", REPS, SEED)
        per_cond = {}
        for held in DEV:
            rr = [r for r in rows if r["condition"] == held]
            per_cond[held] = {v: {"mae": float(np.mean([r[f"ae:{v}"] for r in rr])),
                                  "sign": float(np.mean([r[f"sign:{v}"] for r in rr]))} for v in variants}
        cond_level = {m: {"mean_abs_error": float(np.mean([abs(folds[c]["predicted_mean"][m] - folds[c]["observed_mean"])
                                                           for c in DEV])),
                          "mean_sign_correct": int(sum((folds[c]["predicted_mean"][m] > 0) == (folds[c]["observed_mean"] > 0)
                                                       for c in DEV))} for m in MODELS}
        # ceiling: each held-out condition predicted by its own observed mean (unattainable for a condition-level model)
        oracle = [abs(u["y"][c][target] - means[c]) for c in DEV for u in units]
        # descriptive: outer leave-one-condition-out at each fixed lambda (no inner selection)
        curve = {}
        for m in ("params", "pixels"):
            X, _ = matrix(feats, DEV, m)
            y = np.array([means[c] for c in DEV])
            curve[m] = {}
            for lam in LAMBDAS:
                cell = []
                for i, held in enumerate(DEV):
                    keep = [j for j in range(len(DEV)) if j != i]
                    pr = ridge_predict(ridge_fit(X[keep], y[keep], lam), X[i])
                    cell += [abs(pr - u["y"][held][target]) for u in units]
                curve[m][str(lam)] = float(np.mean(cell))
        res[target] = {"lambda_curve_cell_mae": curve, "condition_means": means, "folds": folds, "summary": summ, "per_condition": per_cond,
                       "condition_level": cond_level, "oracle_condition_mean_unit_mae": float(np.mean(oracle))}
    return res


def dev_markdown(rec):
    L = ["# Block 8–9 flip predictor: development (records only)", "",
         f"Records: `{rec['records']['run']}` (score sha256 {rec['records']['score_sha256'][:12]}), "
         f"{rec['records']['images']} validation images, {rec['records']['units']} cells, grating conditions "
         f"{', '.join(DEV)} only. Natural and shuffled rows were not loaded. No detector forward was run.", "",
         "Each fold holds out one whole stimulus condition; the models are fitted to the other six condition means "
         "(ridge strength by inner leave-one-condition-out). Every cell of the held-out condition receives the "
         "model's condition-mean prediction; `+offset` adds the cell's mean deviation from the fitted conditions' "
         "means (no held-out data). Errors and sign agreement are image-weighted over held-out cells; intervals are "
         "5,000-replicate image bootstraps, pointwise, and folds share images, so they are descriptive.", "",
         "## Features per condition", "",
         "| Condition | angle | period | phase | c_card | c_obl | log period | q_even | q_odd | dominant filter |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in DEV:
        s, f = rec["specs"][c], rec["features"][c]
        px = f["pixels"]
        L.append(f"| {c} | {s['angle']} | {s['period']} | {s['phase']} | {px['c_card']:+.3f} | {px['c_obl']:+.3f} | "
                 f"{px['log_period']:+.3f} | {px['q_even']:+.3f} | {px['q_odd']:+.3f} | "
                 f"{f['pixel_detail']['dominant'][0]}°, {f['pixel_detail']['dominant'][1]} px |")
    for t, name in TARGETS.items():
        r = rec["results"][t]
        L += ["", f"## Target: {'block 9 reset interaction' if t == 'b9' else 'block 9 minus block 8'} (input 53)", "",
              "| Held-out condition | observed mean | positive cells | constant | params | pixels |",
              "|---|---:|---:|---:|---:|---:|"]
        for c in DEV:
            f = r["folds"][c]
            p = f["predicted_mean"]
            L.append(f"| {c} | {f['observed_mean']:+.3f} | {f['observed_positive_fraction']:.0%} | {p['constant']:+.3f} | "
                     f"{p['params']:+.3f} (λ {f['lambda']['params']}) | {p['pixels']:+.3f} (λ {f['lambda']['pixels']}) |")
        cl = r["condition_level"]
        L += ["", "Condition level: mean |predicted − observed| and held-out conditions with the correct mean sign — "
              + "; ".join(f"{m} {cl[m]['mean_abs_error']:.3f}, {cl[m]['mean_sign_correct']}/7" for m in MODELS) + ".", "",
              "| Model | cell MAE | Δ MAE vs constant | cell sign agreement | Δ sign vs constant |", "|---|---:|---:|---:|---:|"]
        for v, s in r["summary"].items():
            dm = s.get("mae_minus_constant")
            ds = s.get("sign_minus_constant")
            L.append(f"| {v} | {fmt(s['mae'])} | {fmt(dm) if dm else '—'} | {fmt(s['sign'], pct=True)} | "
                     f"{fmt(ds, pct=True) if ds else '—'} |")
        L += ["", f"Ceiling for any condition-level model (each condition's own observed mean): cell MAE "
                  f"{r['oracle_condition_mean_unit_mae']:.3f}.", "",
              "Descriptive: held-out cell MAE at each fixed λ, without inner selection (unweighted over cells) — "
              + "; ".join(f"{m}: " + ", ".join(f"λ {l} {v:.3f}" for l, v in c.items())
                          for m, c in r["lambda_curve_cell_mae"].items()) + ".", ""]
    L += ["## Reading", "", rec["reading"], ""]
    return "\n".join(L)


def fmt(s, pct=False):
    k = 100 if pct else 1
    u = "%" if pct else ""
    ci = s.get("ci95")
    return f"{k * s['mean']:+.3f}{u}" + (f" [{k * ci[0]:+.3f}, {k * ci[1]:+.3f}]" if ci else "")


def cmd_develop(args):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"development__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    units, specs, prov = load_records()
    feats = features(specs)
    results = develop(units, specs, feats)
    rec = {"records": prov, "specs": specs, "features": feats, "bank": BANK, "lambdas": LAMBDAS,
           "script_sha256": sha(SCRIPT), "results": results, "reading": args.reading or "(to be written)"}
    store.write_json(out, rec)
    out.with_suffix(".md").write_text(dev_markdown(rec))
    for t in TARGETS:
        print(t, json.dumps({v: [round(s["mae"]["mean"], 4), round(s["sign"]["mean"], 3)]
                             for v, s in results[t]["summary"].items()}))
    print(store.rel(out))


# ------------------------------------------------------------------------------------------------ freeze
PRIMARY = {
    "target": "b9",
    "comparisons": ["params-constant", "pixels-constant"],
    "metric": "image-weighted cell MAE pooled over the nine new conditions; paired image bootstrap, 5,000 replicates",
    "level": 0.975,
    "rule": "Each stimulus model beats the constant if the upper bound of its 97.5% interval (Bonferroni over the two "
            "comparisons) for model minus constant is below 0; the constant is at least as good if the lower bound is "
            "above 0; otherwise inconclusive.",
    "revision": "Revised after development and before freezing; no detector output on the new grid existed. The first "
                "declaration (pixels minus constant only, 95%) is kept as `original` because the final pixel fit for b9 "
                "shrank to within 0.003 of the constant, which would make that comparison uninformative by construction.",
    "original": "pixels minus constant, b9 cell MAE, 95% paired image bootstrap",
    "secondary": ["pixels minus params (b9)", "the three comparisons on D", "cell sign agreement for every model and "
                  "target", "per-condition predicted vs observed means and mean signs", "+offset variants",
                  "replay control equal to the development records"],
}


def interval(rows, field, level):
    from se_gain_runner.analysis import per_image
    ids, a = per_image([(r["image_id"], r[field]) for r in rows])
    rng = np.random.default_rng(SEED)
    b = a[rng.integers(0, len(ids), size=(REPS, len(ids)))].mean(1)
    lo = (1 - level) / 2 * 100
    return {"mean": float(a.mean()), "ci": [float(np.percentile(b, lo)), float(np.percentile(b, 100 - lo))],
            "level": level, "images": len(ids)}


def cmd_freeze(args):
    out = OUT / f"frozen__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    run = Path(store.REPO / "research/audit/spatial_trace_runs") / f"b9_flip_grid__evaluation__{args.tag}"
    if run.exists():
        raise SystemExit("an evaluation run with this tag exists; freezing must come first")
    dev = json.loads(Path(args.dev).read_text())
    if dev["script_sha256"] != sha(SCRIPT):
        raise SystemExit("the development record came from a different script version")
    units, specs, prov = load_records()
    feats = features(specs)
    grid = {g["name"]: {k: g[k] for k in ("angle", "period", "phase")} | {"contrast": CONTRAST} for g in NEW_GRID}
    gfeats = features(grid)
    frozen = {"script_sha256": sha(SCRIPT), "guide_sha256": sha(GUIDE), "development": store.rel(args.dev),
              "development_sha256": sha(args.dev), "records": prov, "new_grid": grid, "new_grid_features": gfeats,
              "bank": BANK, "primary": PRIMARY, "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "models": {}, "predictions": {}}
    for target in TARGETS:
        means = condition_means(units, DEV, target)
        fits = {m: fit_model(m, feats, means, DEV) for m in MODELS}
        off = unit_offsets(units, means, DEV, target)
        frozen["models"][target] = {"condition_means": means, "fits": fits}
        cond_pred = {g: {m: predict(m, fits[m], gfeats[g]) for m in MODELS} for g in grid}
        frozen["predictions"][target] = {
            "condition_mean": cond_pred,
            "unit_offset": {f"{i}|{c[0]},{c[1]}": v for (i, c), v in off.items()},
        }
    store.write_json(out, frozen)
    L = [f"# Frozen predictions for the new grid ({args.tag})", "",
         f"Saved {frozen['frozen_utc']} before any detector run on these conditions. Record: `{store.rel(out)}` "
         f"(sha256 {sha(out)}). Development: `{frozen['development']}`.", "",
         "Condition-mean predictions of input 53's interaction, image-weighted over the 46 validation images. "
         "Cell-level `+offset` predictions add the per-cell offsets saved in the JSON.", ""]
    for t in TARGETS:
        f = frozen["models"][t]["fits"]
        L += [f"## {'Block 9 reset interaction' if t == 'b9' else 'Block 9 minus block 8'}", "",
              f"Ridge strength: params λ {f['params']['lambda']}, pixels λ {f['pixels']['lambda']}.", "",
              "| Condition | angle | phase | constant | params | pixels |", "|---|---:|---:|---:|---:|---:|"]
        for g, spec in grid.items():
            p = frozen["predictions"][t]["condition_mean"][g]
            L.append(f"| {g} | {spec['angle']} | {spec['phase']} | {p['constant']:+.3f} | {p['params']:+.3f} | "
                     f"{p['pixels']:+.3f} |")
        L.append("")
    out.with_suffix(".md").write_text("\n".join(L))
    print(json.dumps({t: frozen["predictions"][t]["condition_mean"] for t in TARGETS}, indent=1))
    print(f"frozen: {store.rel(out)} sha256 {sha(out)}")


# ------------------------------------------------------------------------------------------------ evaluation
def eval_setup():
    import block89_transfer as b89
    proto, trace, ctx, grid, keys = b89.setup(2)
    return b89, trace, ctx, grid, keys


@torch.no_grad()
def measure_image(b89, ctx, grid, keys, iid, cells, conds, seed):
    from se_gain_runner.gains import hooks_left
    from spatial_trace_runner import measure
    det = ctx.det
    raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
    image_ctx = {"image_id": iid, "raw": raw, "cache": {}}
    units = []
    for cell in map(tuple, cells):
        orig, _ = measure.render(ctx, image_ctx, cell)
        imgs = [orig[a] for a in measure.ARMS]
        N, gN, _ = measure.forward(ctx, imgs, [{} for _ in imgs])
        chk = {"capture_vs_unhooked": measure.full_diff(N, det.forward(imgs, batch=4))}
        gains = {n: gN.computed[n][0].clone() for n in ctx.names}
        classes = det.fixed_classes(N, 0, cell, measure.ANCHORS)
        unit = {"image_id": iid, "cell": list(cell), "classes": classes, "conditions": {}}
        for name, spec in conds.items():
            images, pixel = {"ctrl": orig["ctrl"]}, {}
            for arm in ("C", "S", "CS"):
                im, pixel[arm] = grid.render_arm(image_ctx, cell, arm, spec, seed)
                images[arm] = im.clamp(0, 1)
            row, _ = b89.four_arm(ctx, [images[a] for a in measure.ARMS], [gains] * 4, cell, classes, keys, 1e-5)
            row["pixel"], row["spec"] = pixel, spec
            row["image_sha256"] = {a: measure.tensor_sha(images[a]) for a in measure.ARMS}
            unit["conditions"][name] = row
        chk["hooks_left"] = hooks_left(det.model)
        chk["pass"] = bool(chk["capture_vs_unhooked"] == 0 and chk["hooks_left"] == 0
                           and all(r["checks"]["pass"] for r in unit["conditions"].values()))
        unit["checks"] = chk
        units.append(unit)
    return units


def grid_specs(frozen, include_replay=True):
    conds = {}
    if include_replay:
        conds["replay"] = {"kind": "grating", "angle": 0, "period": 32, "phase": 0, "contrast": CONTRAST,
                           "band": [32 / 1.25, 32 * 1.25]}
    for name, g in (frozen["new_grid"].items() if frozen else []):
        conds[name] = {"kind": "grating", **g, "band": [g["period"] / 1.25, g["period"] * 1.25]}
    return conds


def cmd_selftest(args):
    """Replay grating only, first discovery image: every readout must equal block89 smoke_v3 exactly."""
    b89, trace, ctx, grid, keys = eval_setup()
    out = OUT / f"selftest__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a fresh --tag")
    ids, _ = store.split_ids(trace, "discovery")
    iid = ids[0]
    seed = b89.load_protocol()["protocol"]["seed"]
    units = measure_image(b89, ctx, grid, keys, iid, trace["units"]["cells"], grid_specs(None), seed)
    _, payloads, _ = store.read_run(B89_SMOKE)
    ref = {tuple(u["cell"]): u for p in payloads for u in p["units"] if u["image_id"] == iid}
    worst, sha_ok = 0.0, True
    for u in units:
        r = ref[tuple(u["cell"])]["conditions"]["replay"]
        mine = u["conditions"]["replay"]
        for s in ("intact", "baseline", "b8", "b9", "b12"):
            for a, b in zip(mine["readouts"][s], r["readouts"][s]):
                worst = max(worst, max(abs(a[k] - b[k]) for k in a))
        sha_ok &= mine["image_sha256"] == r["image_sha256"]
    res = {"image_id": iid, "cells": len(units), "checks_pass": all(u["checks"]["pass"] for u in units),
           "readouts_vs_block89_smoke_max_abs": worst, "images_identical": sha_ok,
           "new_grid_rendered_into_detector": False}
    res["pass"] = res["checks_pass"] and worst == 0 and sha_ok
    store.write_json(out, res)
    print(json.dumps(res, indent=1))


def cmd_evaluate(args):
    frozen_path = Path(args.frozen)
    frozen = json.loads(frozen_path.read_text())
    if frozen["script_sha256"] != sha(SCRIPT):
        raise SystemExit("script changed since freeze")
    b89, trace, ctx, grid, keys = eval_setup()
    ids, prov = store.split_ids(trace, "evaluation")
    if ids != json.loads((EVAL_RUN / "manifest.json").read_text())["image_ids"]:
        raise SystemExit("evaluation ids differ from the development records")
    seed = b89.load_protocol()["protocol"]["seed"]
    conds = grid_specs(frozen)
    man = {"frozen": store.rel(frozen_path), "frozen_sha256": sha(frozen_path), "script_sha256": sha(SCRIPT),
           "split": "evaluation", "image_ids": ids, "split_provenance": prov, "cells": trace["units"]["cells"],
           "conditions": conds, "code_sha256": store.code_hashes(), "sealed": store.SEALED}
    st = store.RunStore(store.RUNS / f"b9_flip_grid__evaluation__{args.tag}")
    st.open(man)
    deadline = time.monotonic() + args.hours * 3600 if args.hours else None
    try:
        for k, iid in enumerate(ids, 1):
            if st.done(iid):
                continue
            if deadline and time.monotonic() >= deadline:
                print("time budget reached; rerun the same command to resume", flush=True)
                break
            t0 = time.monotonic()
            units = measure_image(b89, ctx, grid, keys, iid, trace["units"]["cells"], conds, seed)
            st.write(iid, {"image_id": iid, "units": units}, {})
            bad = [u["cell"] for u in units if not u["checks"]["pass"]]
            print(f"[{k}/{len(ids)}] image {iid}: {time.monotonic() - t0:.1f}s"
                  + (f"; CHECKS FAILED at {bad}" if bad else "; checks pass"), flush=True)
    finally:
        st.close()


def cmd_score(args):
    run = Path(args.run)
    man, payloads, _ = store.read_run(run)
    if len(payloads) != len(man["image_ids"]):
        raise SystemExit(f"{len(payloads)}/{len(man['image_ids'])} images measured")
    if (run / "score.json").exists():
        raise SystemExit("score.json exists; scoring runs once")
    frozen = json.loads((REPO / man["frozen"]).read_text())
    if sha(REPO / man["frozen"]) != man["frozen_sha256"]:
        raise SystemExit("frozen predictions changed")
    units = [u for p in payloads for u in p["units"]]
    if not all(u["checks"]["pass"] for u in units):
        raise SystemExit("checks failed; do not score")
    # replay control: the new run's replay must equal the development records for the same cells
    dev = {(u["image_id"], u["cell"]): u for u in load_records()[0]}
    replay_err = max(abs(u["conditions"]["replay"]["interactions"][t]["x53"] - dev[(u["image_id"], tuple(u["cell"]))]["y"]["replay"][t])
                     for u in units for t in ("b9", "D"))
    names = list(frozen["new_grid"])
    res = {"replay_vs_development_max_abs": replay_err, "targets": {}}
    for target in TARGETS:
        P = frozen["predictions"][target]
        rows = []
        for u in units:
            off = P["unit_offset"][f"{u['image_id']}|{u['cell'][0]},{u['cell'][1]}"]
            for c in names:
                o = u["conditions"][c]["interactions"][target]["x53"]
                r = {"image_id": u["image_id"], "condition": c}
                for m in MODELS:
                    for v, p in ((m, P["condition_mean"][c][m]), (m + "+offset", P["condition_mean"][c][m] + off)):
                        r[f"ae:{v}"], r[f"sign:{v}"] = abs(p - o), sign_hit(p, o)
                rows.append(r)
        variants = list(MODELS) + [m + "+offset" for m in MODELS]
        for r in rows:
            for a, b in (("pixels", "constant"), ("params", "constant"), ("pixels", "params")):
                r[f"dae:{a}-{b}"] = r[f"ae:{a}"] - r[f"ae:{b}"]
                r[f"dsign:{a}-{b}"] = r[f"sign:{a}"] - r[f"sign:{b}"]
        t = {"models": {v: {"mae": summarize(rows, f"ae:{v}", REPS, SEED), "sign": summarize(rows, f"sign:{v}", REPS, SEED)}
                        for v in variants},
             "contrasts": {k[4:]: {"mae": summarize(rows, k, REPS, SEED),
                                   "sign": summarize(rows, "dsign:" + k[4:], REPS, SEED)}
                           for k in rows[0] if k.startswith("dae:")},
             "conditions": {}}
        for c in names:
            by = {}
            for u in units:
                by.setdefault(u["image_id"], []).append(u["conditions"][c]["interactions"][target]["x53"])
            obs = float(np.mean([np.mean(v) for v in by.values()]))
            t["conditions"][c] = {"observed_mean": obs, "predicted_mean": P["condition_mean"][c],
                                  "sign_correct": {m: (P["condition_mean"][c][m] > 0) == (obs > 0) for m in MODELS}}
        res["targets"][target] = t
        if target == "b9":
            res["_rows_b9"] = rows
    b9rows = res.pop("_rows_b9")
    res["primary"] = {}
    for comp in PRIMARY["comparisons"]:
        iv = interval(b9rows, f"dae:{comp}", PRIMARY["level"])
        lo, hi = iv["ci"]
        res["primary"][comp] = iv | {"verdict": f"{comp.split('-')[0]} better" if hi < 0 else
                                     "constant at least as good" if lo > 0 else "inconclusive"}
    store.write_json(run / "score.json", {"frozen_sha256": man["frozen_sha256"], "manifest_sha256": sha(run / "manifest.json"),
                                          "shards_sha256": store.shard_hashes(run), "score": res})
    print(json.dumps(res["primary"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("develop")
    d.add_argument("--tag", required=True)
    d.add_argument("--reading", default=None)
    f = sub.add_parser("freeze")
    f.add_argument("--dev", required=True)
    f.add_argument("--tag", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--tag", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--frozen", required=True)
    e.add_argument("--tag", required=True)
    e.add_argument("--hours", type=float, default=0.0)
    c = sub.add_parser("score")
    c.add_argument("--run", required=True)
    args = ap.parse_args()
    {"develop": cmd_develop, "freeze": cmd_freeze, "selftest": cmd_selftest, "evaluate": cmd_evaluate,
     "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
