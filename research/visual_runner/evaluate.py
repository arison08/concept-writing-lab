"""Common evaluator for explicit pixel-feature sets.

Feature sets (location one-hots + ...):
  A   existing cue predictor: mean luminance, log RMS, log band energy, directional balance
  B   A + local quadrature oriented energy            C   B + energy normalized by surround contrast
  L   A + signed quadrature responses (pooled cosine and sine outputs before squaring)
  CL  C + L
Training rows (discovery images only; gray-canvas rows excluded; aperture gratings only at `fit_phases`):
  edits   edit-minus-control: delta features -> delta target (no intercept; location cancels)
  photos  unedited photo cells, features and target centred within image (location one-hots kept)
Ridge on columns scaled by their training standard deviation: w = (Z'Z + lambda n I)^-1 Z'y; lambda chosen per set and
target by grouped cross-validation over discovery images (fold = position in a seeded permutation mod `folds`),
minimising pooled squared error, ties to the larger lambda. Scales, lambda and coefficients are frozen to a file with
protocol, code and discovery-shard hashes before any held-out row is read.
Held-out groups: photos; every edit family; aperture gratings at phases not used for fitting; and derived contrasts:
  aligned_minus_shuffled       per (unit, arm, sign): delta(aligned) - delta(shuffled)
  across_phase                 per (unit, angle, period, contrast): delta - mean over phases
  reversal_odd / reversal_even matched opposite edits (natural add/remove, phase-shuffle +/-):
                               odd = (delta(+) - delta(-)) / 2 flips sign under reversal; even = (delta(+) + delta(-)) / 2 persists
  center_surround_interaction  delta(CS) - delta(S) - delta(C)
  center_effect_in_surround    E(s) = delta(CS at s) - delta(S at s); E(0) = delta(C) (the suppression curve)
Metrics: image-weighted MAE (percentile image bootstrap), pooled R^2, paired MAE differences between sets.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from visual_runner import store

SETS = ("A", "B", "C", "L", "CL")
CONTRASTS = (("B", "A"), ("C", "B"), ("L", "A"), ("CL", "C"))
MIN_IMAGES_FOR_VERDICT = 5


def feature_vector(f, which, loc):
    parts = {"A": ["A"], "B": ["A", "B"], "C": ["A", "B", "C"], "L": ["A", "L"], "CL": ["A", "B", "C", "L"]}[which]
    return np.array(list(loc) + [x for k in parts for x in f[k]], dtype=np.float64)


def build(rows, proto, targets, training):
    cells = [tuple(c) for c in proto["units"]["cells"]]
    fit_phases = set(proto["evaluate"].get("fit_phases", []))

    def loc(cell):
        z = np.zeros(len(cells) - 1)
        i = cells.index(tuple(cell)) if tuple(cell) in cells else 0
        if i > 0:
            z[i - 1] = 1
        return z
    nl = len(cells) - 1
    ctrl = {(r["unit"], r["family"], r["condition"]): r for r in rows if r["role"] == "control"}
    data = {s: [] for s in SETS}
    meta = []
    for r in rows:
        if r["role"] != "edit" or r["route"] != "full" or r["image_id"] == 0:
            continue
        held_phase = r["family"] == "aperture_grating" and fit_phases and r["params"]["phase4"] not in fit_phases
        if training and held_phase:
            continue
        c = ctrl[(r["unit"], r["family"], r["control"])]
        for s in SETS:
            data[s].append(feature_vector(r["features"], s, np.zeros(nl)) - feature_vector(c["features"], s, np.zeros(nl)))
        meta.append({"kind": "edit", "image_id": r["image_id"], "unit": r["unit"], "family": r["family"],
                     "params": r["params"], "held_phase": bool(held_phase),
                     "y": {t: r["readouts"][t] - c["readouts"][t] for t in targets}})
    photos = defaultdict(list)
    for r in rows:
        if r["role"] == "photo":
            photos[r["image_id"]].append(r)
    for iid, rs in photos.items():
        for s in SETS:
            X = np.stack([feature_vector(r["features"], s, loc(r["cell"])) for r in rs])
            data[s] += list(X - X.mean(0))
        Y = {t: np.array([r["readouts"][t] for r in rs]) for t in targets}
        for k, r in enumerate(rs):
            meta.append({"kind": "photo", "image_id": iid, "unit": r["unit"], "family": "photo", "params": {},
                         "held_phase": False, "y": {t: float(Y[t][k] - Y[t].mean()) for t in targets}})
    return {s: np.array(v) for s, v in data.items()}, meta


def ridge(Z, y, lam):
    n, d = Z.shape
    return np.linalg.solve(Z.T @ Z + lam * n * np.eye(d), Z.T @ y)


def checked_run(proto, run_dir, split, smoke):
    from visual_runner.runner import expected_manifest

    recorded = json.loads((Path(run_dir) / "manifest.json").read_text())
    expected = expected_manifest(proto, split, smoke)
    mismatches = store.manifest_mismatches(recorded, expected)
    if mismatches:
        raise SystemExit(f"{split} manifest mismatch in {store.rel(run_dir)}: {', '.join(mismatches)}")
    rows = store.read_rows(run_dir, expected_ids=expected["image_ids"])
    return recorded, rows


def training_scale(x):
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return scale


def fit(proto, run_dir, tag, *, smoke=False):
    ev = proto["evaluate"]
    _, rows = checked_run(proto, run_dir, "discovery", smoke)
    targets = ev["targets"]
    X, meta = build(rows, proto, targets, training=True)
    imgs = sorted({m["image_id"] for m in meta})
    perm = np.random.default_rng(ev["fold_seed"]).permutation(imgs)
    fold = {int(i): k % ev["folds"] for k, i in enumerate(perm)}
    rf = np.array([fold[m["image_id"]] for m in meta])
    fold_masks = [(rf != k, rf == k) for k in sorted(set(rf))]
    if len(fold_masks) < 2:
        raise SystemExit("ridge selection requires at least two discovery image folds")
    frozen = {"smoke": smoke, "protocol_path": store.rel(proto["_path"]), "protocol_sha256": store.sha256(proto["_path"]),
              "code_sha256": store.code_hashes(), "discovery_run": store.rel(run_dir),
              "discovery_shards_digest": store.shard_digest(run_dir), "discovery_images": imgs,
              "fit_phases": ev.get("fit_phases", []),
              "rows": {"edit": sum(m["kind"] == "edit" for m in meta), "photo": sum(m["kind"] == "photo" for m in meta)},
              "targets": targets, "lambdas": ev["lambdas"], "folds": ev["folds"], "fold_seed": ev["fold_seed"],
              "models": {}}
    for s in SETS:
        x = X[s]
        scale = training_scale(x)
        Z = x / scale
        folds = []
        for train, val in fold_masks:
            fold_scale = training_scale(x[train])
            folds.append((train, val, x[train] / fold_scale, x[val] / fold_scale))
        frozen["models"][s] = {"scale": scale.tolist(), "columns": int(Z.shape[1])}
        for t in targets:
            y = np.array([m["y"][t] for m in meta])
            cv = {}
            for lam in ev["lambdas"]:
                err = [(x_val @ ridge(x_train, y[train], lam) - y[val]) ** 2
                       for train, val, x_train, x_val in folds]
                cv[str(lam)] = float(np.concatenate(err).mean())
            best = min(ev["lambdas"], key=lambda l: (cv[str(l)], -l))
            frozen["models"][s][t] = {"lambda": best, "cv_mse": cv, "coef": ridge(Z, y, best).tolist()}
    path = store.RUNS / f"{proto['protocol']['id']}__frozen__{tag}.json"
    with path.open("x") as fh:
        json.dump(frozen, fh, indent=1)
    print(f"frozen {store.rel(path)} sha256 {store.sha256(path)}")
    return path


def _boot(vals_by_img, ids, idx):
    a = np.array([vals_by_img[i] for i in ids])
    b = a[idx].mean(1)
    return {"mean": float(a.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            "images": len(ids)}


def _iid(unit):
    return int(unit.split(":")[0])


def derived_groups(meta, pred, targets):
    """Contrasts built from several edits of one unit. Values are (image, measured, {set: predicted})."""
    groups = defaultdict(lambda: defaultdict(list))
    curves = defaultdict(lambda: defaultdict(list))
    for t in targets:
        bucket = defaultdict(dict)
        for n, m in enumerate(meta):
            if m["kind"] != "edit":
                continue
            p, val = m["params"], (m["y"][t], {s: pred[s][t][n] for s in SETS})
            f = m["family"]
            if f == "phase_shuffle":
                bucket[("ams", m["unit"], p["arm"], p["sign"])][p["kind"]] = val
                bucket[("rev", m["unit"], f, p["arm"], p["kind"])][p["sign"]] = val
            elif f == "natural_signed_texture":
                bucket[("rev", m["unit"], f, p["arm"], p["dose"])]["+" if p["sign"] == "add" else "-"] = val
            elif f == "aperture_grating":
                bucket[("phase", m["unit"], p["angle"], p["period"], p["contrast"])][p["phase4"]] = val
            elif f == "surround":
                key = "C" if p["arm"] == "center" else (p["arm"], p["surround_angle"], p["surround_contrast"])
                bucket[("sur", m["unit"])][key] = val
        for key, d in bucket.items():
            unit = key[1]
            if key[0] == "ams" and {"aligned", "shuffled"} <= set(d):
                a, b = d["aligned"], d["shuffled"]
                groups["aligned_minus_shuffled"][t].append((_iid(unit), a[0] - b[0], {s: a[1][s] - b[1][s] for s in SETS}))
            elif key[0] == "rev" and {"+", "-"} <= set(d):
                a, b = d["+"], d["-"]
                groups["reversal_odd"][t].append((_iid(unit), (a[0] - b[0]) / 2, {s: (a[1][s] - b[1][s]) / 2 for s in SETS}))
                groups["reversal_even"][t].append((_iid(unit), (a[0] + b[0]) / 2, {s: (a[1][s] + b[1][s]) / 2 for s in SETS}))
            elif key[0] == "phase" and len(d) > 1:
                ym = np.mean([v[0] for v in d.values()])
                pm = {s: np.mean([v[1][s] for v in d.values()]) for s in SETS}
                for v in d.values():
                    groups["across_phase"][t].append((_iid(unit), v[0] - ym, {s: v[1][s] - pm[s] for s in SETS}))
            elif key[0] == "sur" and "C" in d:
                curves[t][("center_alone", 0.0)].append((_iid(unit), d["C"][0], d["C"][1]))
                for k2, v in d.items():
                    if k2 != "C" and k2[0] == "center+surround" and ("surround", k2[1], k2[2]) in d:
                        so = d[("surround", k2[1], k2[2])]
                        e_meas, e_pred = v[0] - so[0], {s: v[1][s] - so[1][s] for s in SETS}
                        groups["center_surround_interaction"][t].append(
                            (_iid(unit), e_meas - d["C"][0], {s: e_pred[s] - d["C"][1][s] for s in SETS}))
                        groups["center_effect_in_surround"][t].append((_iid(unit), e_meas, e_pred))
                        curves[t][(k2[1], k2[2])].append((_iid(unit), e_meas, e_pred))
    return groups, curves


def score_group(vals, rng, reps):
    ids = sorted({v[0] for v in vals})
    idx = rng.integers(0, len(ids), size=(reps, len(ids)))
    y = np.array([v[1] for v in vals])
    res = {"points": len(vals), "images": len(ids), "target_mean_abs": float(np.abs(y).mean())}
    err = {}
    for s in SETS:
        p = np.array([v[2][s] for v in vals])
        per = defaultdict(list)
        for v, e in zip(vals, np.abs(y - p)):
            per[v[0]].append(e)
        err[s] = {i: float(np.mean(e)) for i, e in per.items()}
        sst = float(((y - y.mean()) ** 2).sum())
        res[s] = {"mae": _boot(err[s], ids, idx), "r2": 1 - float(((y - p) ** 2).sum()) / sst if sst > 0 else None,
                  "pearson_r": float(np.corrcoef(y, p)[0, 1]) if y.std() > 0 and p.std() > 0 else None}
    for a, b in CONTRASTS:
        res[f"{a}_minus_{b}_mae"] = _boot({i: err[a][i] - err[b][i] for i in ids}, ids, idx)
    return res


def suppression(curves, rng, reps):
    """Centre effect E(s) by surround orientation and contrast: measured and predicted image-weighted means, the
    ratio E(s)/E(0), and the paired change E(s_max) - E(0) (negative = the surround suppresses the centre)."""
    out = {}
    base = curves.get(("center_alone", 0.0), [])
    if not base:
        return out
    b_by = defaultdict(list)
    for i, y, p in base:
        b_by[i].append((y, p))
    for (angle, s), vals in sorted((k, v) for k, v in curves.items() if k[0] != "center_alone"):
        ids = sorted({v[0] for v in vals} & set(b_by))
        idx = rng.integers(0, len(ids), size=(reps, len(ids)))
        by = defaultdict(list)
        for i, y, p in vals:
            by[i].append((y, p))
        e = {i: float(np.mean([y for y, _ in by[i]])) for i in ids}
        e0 = {i: float(np.mean([y for y, _ in b_by[i]])) for i in ids}
        row = {"surround_angle": angle, "surround_contrast": s, "measured": _boot(e, ids, idx),
               "measured_center_alone": _boot(e0, ids, idx),
               "measured_change_vs_center_alone": _boot({i: e[i] - e0[i] for i in ids}, ids, idx)}
        m0 = np.mean(list(e0.values()))
        row["measured_ratio"] = float(np.mean(list(e.values())) / m0) if m0 else None
        for st in SETS:
            pe = {i: float(np.mean([p[st] for _, p in by[i]])) for i in ids}
            p0 = {i: float(np.mean([p[st] for _, p in b_by[i]])) for i in ids}
            row[f"pred_{st}"] = {"mean": float(np.mean(list(pe.values()))),
                                 "change_vs_center_alone": float(np.mean([pe[i] - p0[i] for i in ids]))}
        out[f"{angle}|{s}"] = row
    return out


def evaluate(proto, frozen_path, run_dir, tag, *, smoke=False):
    ev = proto["evaluate"]
    fz = json.loads(Path(frozen_path).read_text())
    if fz["protocol_sha256"] != store.sha256(proto["_path"]):
        raise SystemExit("protocol changed since the model was frozen")
    feat_code = {k: v for k, v in store.code_hashes().items() if k.endswith(("features.py", "evaluate.py"))}
    if any(fz["code_sha256"].get(k) != v for k, v in feat_code.items()):
        raise SystemExit("feature or evaluator code changed since the model was frozen")
    if fz.get("smoke") is not smoke:
        raise SystemExit("frozen model smoke mode does not match evaluation")
    man, rows = checked_run(proto, run_dir, "validation", smoke)
    ids_eval = sorted({r["image_id"] for r in rows if r["image_id"] != 0})
    if set(ids_eval) & set(fz["discovery_images"]):
        raise SystemExit("evaluation images overlap the discovery images used for fitting")
    targets = fz["targets"]
    X, meta = build(rows, proto, targets, training=False)
    pred = {s: {t: (X[s] / np.array(fz["models"][s]["scale"])) @ np.array(fz["models"][s][t]["coef"])
                for t in targets} for s in SETS}
    groups = defaultdict(lambda: defaultdict(list))
    for n, m in enumerate(meta):
        g = "photos" if m["kind"] == "photo" else m["family"]
        for t in targets:
            v = (m["image_id"], m["y"][t], {s: pred[s][t][n] for s in SETS})
            groups[g][t].append(v)
            if m["held_phase"]:
                groups["aperture_grating_heldout_phases"][t].append(v)
    dg, curves = derived_groups(meta, pred, targets)
    for g, by_t in dg.items():
        groups[g] = by_t
    rng = np.random.default_rng(ev["bootstrap_seed"])
    results = {g: {t: score_group(vals, rng, ev["bootstrap_reps"]) for t, vals in by_t.items() if vals}
               for g, by_t in groups.items()}
    supp = {t: suppression(curves[t], rng, ev["bootstrap_reps"]) for t in targets}
    out = {"frozen": store.rel(frozen_path), "frozen_sha256": store.sha256(frozen_path), "eval_run": store.rel(run_dir),
           "eval_shards_digest": store.shard_digest(run_dir), "eval_images": ids_eval,
           "exposure": man["split_provenance"].get("exposure", ""), "anchors": man["anchors"],
           "phase_shuffle_draws_per_unit_and_orientation": 1, "targets": targets, "groups": results,
           "surround_suppression": supp}
    path = store.RUNS / f"{proto['protocol']['id']}__evaluation__{tag}"
    path.mkdir(parents=True, exist_ok=False)
    (path / "result.json").write_text(json.dumps(out, indent=1) + "\n")
    write_eval_md(path / "report.md", out, fz)
    print(f"wrote {store.rel(path)}/report.md")
    return path


def write_eval_md(path, out, fz):
    fmt = lambda x: f"{x['mean']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}]"
    L = ["# Pixel-feature hypotheses for input 53 (and 72): held-out evaluation", "",
         f"Frozen model `{out['frozen']}` (sha256 {out['frozen_sha256'][:12]}), fitted on {len(fz['discovery_images'])} "
         f"discovery images ({fz['rows']['edit']} edit rows, {fz['rows']['photo']} photo rows; aperture gratings at "
         f"phases {fz['fit_phases']} only). Evaluated on {len(out['eval_images'])} held-out images. {out['exposure']}", "",
         "Anchor coverage (level, type): " + ", ".join(f"({l}, {a})" for l, a in out["anchors"]) + ".",
         "The phase control uses one deterministic shuffle per image, cell, and orientation.", "",
         "Primary predictive comparison: C versus B on signed natural edits. The center-by-surround interaction "
         "tests what the added normalization feature captures.", "",
         "Sets: A cue predictor; B + quadrature energy; C + surround-normalized energy; L A + signed cosine/sine "
         "responses; CL C + L. Edits are edit − matched control; photos are unedited cells centred within image. MAE is "
         "image-weighted with a percentile image bootstrap; differences are paired by image.", "",
         "Selected λ: " + "; ".join(f"{s}: " + ", ".join(f"{t} {fz['models'][s][t]['lambda']:g}" for t in fz["targets"])
                                    for s in SETS), ""]
    order = ["photos", "natural_signed_texture", "phase_shuffle", "aperture_grating", "aperture_grating_heldout_phases",
             "across_phase", "aligned_minus_shuffled", "reversal_odd", "reversal_even", "surround",
             "center_surround_interaction", "center_effect_in_surround", "grating_full"]
    for t in out["targets"]:
        L += [f"## Target `{t}`", "", "| group | points / images | mean abs target | MAE A | B | C | L | CL | R² A / B / C / L / CL "
              "| B − A | C − B | L − A | CL − C |", "|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|"]
        for g in order + [g for g in out["groups"] if g not in order]:
            r = out["groups"].get(g, {}).get(t)
            if not r:
                continue
            r2 = " / ".join("–" if r[s]["r2"] is None else f"{r[s]['r2']:+.2f}" for s in SETS)
            L.append(f"| {g} | {r['points']} / {r['images']} | {r['target_mean_abs']:.4f} | "
                     + " | ".join(f"{r[s]['mae']['mean']:.4f}" for s in SETS) + f" | {r2} | "
                     + " | ".join(fmt(r[f'{a}_minus_{b}_mae']) for a, b in CONTRASTS) + " |")
        L.append("")
        for a, b, label in (("C", "B", "separate normalization from plain energy (C − B)"),
                            ("L", "A", "show signed linear responses add information (L − A)")):
            hits = [g for g, by_t in out["groups"].items() if t in by_t and by_t[t]["images"] >= MIN_IMAGES_FOR_VERDICT
                    and (by_t[t][f"{a}_minus_{b}_mae"]["ci95"][1] < 0 or by_t[t][f"{a}_minus_{b}_mae"]["ci95"][0] > 0)]
            L.append(f"Groups that {label} with an interval excluding zero (≥ {MIN_IMAGES_FOR_VERDICT} images): {hits or 'none'}.")
        odd, even = out["groups"].get("reversal_odd", {}).get(t), out["groups"].get("reversal_even", {}).get(t)
        if odd and even:
            L += ["", "**Reversal.** Odd part flips sign when the edit is reversed; even part persists. Mean |target| "
                  f"odd {odd['target_mean_abs']:.4f}, even {even['target_mean_abs']:.4f}. R² on the odd part: "
                  + ", ".join(f"{s} {odd[s]['r2']:+.2f}" for s in SETS if odd[s]['r2'] is not None)
                  + "; on the even part: " + ", ".join(f"{s} {even[s]['r2']:+.2f}" for s in SETS if even[s]['r2'] is not None)
                  + ". The added signed filter responses are odd for exact opposite edits; the full L model also includes A features."]
        sup = out["surround_suppression"].get(t, {})
        if sup:
            L += ["", "**Surround suppression.** Centre effect E(s) = Δ(centre + surround s) − Δ(surround s alone); "
                  "E(0) = Δ(centre alone). A negative change means the surround lowers the signed centre effect.", "",
                  "| surround angle | contrast | measured E(s) | E(s) − E(0) [CI] | E(s)/E(0) | predicted change A / B / C / L / CL |",
                  "|---:|---:|---|---|---:|---|"]
            for k, r in sup.items():
                ratio = "–" if r["measured_ratio"] is None else f"{r['measured_ratio']:.3f}"
                L.append(f"| {r['surround_angle']} | {r['surround_contrast']} | {fmt(r['measured'])} | "
                         f"{fmt(r['measured_change_vs_center_alone'])} | {ratio} | "
                         + " / ".join(f"{r[f'pred_{s}']['change_vs_center_alone']:+.4f}" for s in SETS) + " |")
        L.append("")
    path.write_text("\n".join(L) + "\n")
