"""Target boost vs background drift for single-row person edits, with shrinkage toward the identity moment.

Tuning data only (ids[0:500], fit/check halves from rome_feasibility_split.json). [500:5000] stays sealed, including the
[4000:5000] edit-evaluation slice. Edit site, targets, strata and evaluation are those of research/rome_edit_tune.py
(row 456 of the level-0 classifier conv; person / L0 / tall 1:3 usable-box misses; 16 fit keys in 15 images).

Direction family. C is the stratum-weighted preservation moment from fit images. Let s = trace(C)/672 and
lambda0 = 0.01 (the tune_v1 ridge). Then
    A_alpha = (1 - alpha) (C + lambda0 s I) + alpha s I,     u_alpha = A_alpha^-1 k / (k^T A_alpha^-1 k)
alpha = 0 is the tune_v1 preservation edit and alpha = 1 is the identity edit k / (k.k). The update is
W[456] += delta u_alpha, so the nominal (in-sample) mean fit-target increase is delta. The bias edit is
b[456] += delta.

Within-fit transfer (leave one target image out of BOTH the key and the moment). For each of the 15 fit target
images g, refit with every vector from image g removed. That covers g's keys, its background, similar-class and
larger-person vectors, and its contribution to choosing the similar classes. Then score
  held-out boost   u_alpha^(-g) . k_j      for g's target keys j
  held-out drift   u_alpha^(-g) . p        for g's own background vectors (uniform and look-alike), which are
                                           outside that fold's moment
per unit of nominal delta. Everything is linear in delta, so each alpha traces a ray in the (drift, boost) plane.
The ratio of held-out boost to held-out drift measures the direction itself, independent of edit strength. The
fit figure plots these rays at NOMINAL_DELTAS for ALPHAS_FIT.

Check comparison at matched held-out boost. For each family (bias, identity, alpha in ALPHAS_CHECK) and each target
boost T in TARGET_BOOSTS, delta_family = T / (LOIO held-out boost per unit delta). The edit vector comes from the
full-fit key and moment. Calibration therefore uses fit only, and the boost achieved on the 8 check targets is
measured, not imposed. Every setting runs through model([image]) on all 250 check images. Reported per setting:
the boost achieved on check targets, drift on check preservation strata, recovered baseline misses, lost matches,
person false positives, and small-person recall at matched person-FP budgets (the no-change FP count at score >= tau).
Each setting is compared with no change, with identity at the same T, and with bias at the same T, each with a 95%
paired image bootstrap that recomputes budgets and thresholds every replicate. The check figure plots these against
the achieved check boost.

Usage:
  .venv/bin/python research/rome_edit_tradeoff.py --smoke --tag smoke
  .venv/bin/python research/rome_edit_tradeoff.py --tag tune_v1
"""
import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_edit_tune as ret  # noqa: E402
import rome_feasibility as rf  # noqa: E402

REPO, AUDIT = rf.REPO, rf.AUDIT
V1 = AUDIT / "rome_edit_tune_tune_v1.json"
PERSON, TYPE, ROW = ret.PERSON, ret.TYPE, ret.ROW
LAMBDA0 = ret.LAMBDA_REL
ALPHAS_FIT = [0.0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0]
ALPHAS_CHECK = [0.0, 0.5, 0.9, 0.99]
TARGET_BOOSTS = [0.25, 0.5, 1.0, 1.5]
NOMINAL_DELTAS = [0.5, 1.0, 1.5, 2.0, 3.0]
TAUS = ret.TAUS
FP_THRESHOLDS = [0.05, 0.1, 0.2, 0.3]
BOOT_REPS = 1000
SEED = 20261202
STRATA = ["background_uniform", "background_hard", "similar_fg", "larger_people"]


# ------------------------------------------------------------------------------------------------ fit data
def fit_vectors(model, preprocess, coco, fit_imgs, key_imgs):
    """Per-image preservation vectors, sampled exactly as rome_edit_tune.collect_strata (same rng order)."""
    rng = np.random.default_rng(ret.SEED)
    per = {}
    readout = 0.0
    for n, iid in enumerate(fit_imgs, 1):
        fw = ret.image_pass(model, preprocess, coco, iid)
        readout = max(readout, ret.readout_error(model, fw))
        s = ret.strata_for_image(fw, rng)
        cells = fw["cells"].double()
        rec = {"cells": cells if iid in key_imgs else None,
               "background_uniform": cells[s["background_uniform"]] if s["background_uniform"] else None,
               "background_hard": cells[s["background_hard"]] if s["background_hard"] else None,
               "larger_people": [], "fg": defaultdict(list), "cls_p": defaultdict(list)}
        for f in s["fg"]:
            if f["category_id"] == PERSON:
                if f["area"] > rf.SMALL_AREA_MAX:
                    rec["larger_people"].append(cells[f["cell"]])
            else:
                rec["fg"][f["category_id"]].append(cells[f["cell"]])
                rec["cls_p"][f["category_id"]].append(f["p_person"])
        rec["larger_people"] = torch.stack(rec["larger_people"]) if rec["larger_people"] else None
        rec["fg"] = {c: torch.stack(v) for c, v in rec["fg"].items()}
        per[iid] = rec
        if n % 50 == 0 or n == len(fit_imgs):
            print(f"[fit {n}/{len(fit_imgs)}]", flush=True)
    return per, readout


class Moments:
    """Stratum Gram sums over fit images, with exact removal of single images."""

    def __init__(self, per, names):
        self.per, self.names = per, names
        self.G = {n: torch.zeros(672, 672, dtype=torch.float64) for n in ("background_uniform", "background_hard",
                                                                          "larger_people")}
        self.N = Counter()
        self.Gc, self.Nc = {}, Counter()
        for rec in per.values():
            for n in self.G:
                X = rec[n]
                if X is not None:
                    self.G[n] += X.T @ X
                    self.N[n] += len(X)
            for c, X in rec["fg"].items():
                self.Gc.setdefault(c, torch.zeros(672, 672, dtype=torch.float64))
                self.Gc[c] += X.T @ X
                self.Nc[c] += len(X)

    def similar(self, exclude=()):
        stats = defaultdict(list)
        for iid, rec in self.per.items():
            if iid in exclude:
                continue
            for c, v in rec["cls_p"].items():
                stats[c] += v
        return ret.choose_similar(stats, self.names)[0]

    def moment(self, exclude=()):
        sim = self.similar(exclude)
        G = {n: self.G[n].clone() for n in self.G}
        N = dict(self.N)
        G["similar_fg"] = sum((self.Gc[c] for c in sim), torch.zeros(672, 672, dtype=torch.float64))
        N["similar_fg"] = sum(self.Nc[c] for c in sim)
        for iid in exclude:
            rec = self.per[iid]
            for n in ("background_uniform", "background_hard", "larger_people"):
                if rec[n] is not None:
                    G[n] -= rec[n].T @ rec[n]
                    N[n] -= len(rec[n])
            for c in sim:
                if c in rec["fg"]:
                    G["similar_fg"] -= rec["fg"][c].T @ rec["fg"][c]
                    N["similar_fg"] -= len(rec["fg"][c])
        C = torch.zeros(672, 672, dtype=torch.float64)
        wsum = 0.0
        for n, w in ret.STRATUM_WEIGHTS.items():
            if N.get(n):
                C += w * G[n] / N[n]
                wsum += w
        return C / wsum, sim, N

    def moment_from_scratch(self, exclude=()):
        sim = self.similar(exclude)
        S = defaultdict(list)
        for iid, rec in self.per.items():
            if iid in exclude:
                continue
            for n in ("background_uniform", "background_hard", "larger_people"):
                if rec[n] is not None:
                    S[n].append(rec[n])
            for c in sim:
                if c in rec["fg"]:
                    S["similar_fg"].append(rec["fg"][c])
        return ret.moment({n: torch.cat(v) for n, v in S.items()})[0]


def direction(C, k, alpha):
    s = float(torch.trace(C)) / C.shape[0]
    A = (1 - alpha) * (C + LAMBDA0 * s * torch.eye(672, dtype=torch.float64)) + alpha * s * torch.eye(
        672, dtype=torch.float64)
    z = torch.linalg.solve(A, k)
    return z / (z @ k)


def loio(M, keys_by_img, alphas):
    """Leave one target image out of key and moment. Per unit nominal delta."""
    out = {a: {"boost": [], "bg_uniform": [], "bg_hard": [], "folds": []} for a in alphas}
    for g in sorted(keys_by_img):
        C, sim, N = M.moment(exclude={g})
        k = torch.cat([v for i, v in keys_by_img.items() if i != g]).mean(0)
        Kg = keys_by_img[g]
        rec = M.per[g]
        for a in alphas:
            u = direction(C, k, a)
            o = out[a]
            o["boost"] += (Kg @ u).tolist()
            if rec["background_uniform"] is not None:
                o["bg_uniform"] += (rec["background_uniform"] @ u).tolist()
            if rec["background_hard"] is not None:
                o["bg_hard"] += (rec["background_hard"] @ u).tolist()
            o["folds"].append({"image_id": g, "boost_mean": float((Kg @ u).mean()), "similar": sim})
    summ = {}
    for a, o in out.items():
        b, hu, hh = np.array(o["boost"]), np.array(o["bg_uniform"]), np.array(o["bg_hard"])
        summ[a] = {"heldout_boost_per_unit": float(b.mean()), "heldout_boost_min": float(b.min()),
                   "heldout_boost_median": float(np.median(b)),
                   "bg_uniform_mean": float(hu.mean()), "bg_uniform_p95": float(np.quantile(hu, 0.95)),
                   "bg_uniform_mean_abs": float(np.abs(hu).mean()),
                   "bg_hard_mean": float(hh.mean()), "bg_hard_p95": float(np.quantile(hh, 0.95)),
                   "bg_hard_mean_abs": float(np.abs(hh).mean()),
                   "n_keys": len(b), "n_bg_uniform": len(hu), "n_bg_hard": len(hh), "folds": o["folds"]}
        summ[a]["boost_per_hard_drift"] = (summ[a]["heldout_boost_per_unit"] / summ[a]["bg_hard_mean"]
                                           if summ[a]["bg_hard_mean"] > 0 else None)
    return summ


# ------------------------------------------------------------------------------------------------ plotting
COLORS = ["#2a6fdb", "#d1495b", "#1b998b", "#edae49", "#7b2cbf", "#5c677d", "#00798c", "#e36414", "#6a994e",
          "#9e2a2b", "#3d405b"]


def svg_figure(path, panels, title):
    W, H, PW, PH, M = 1200, 470 if len(panels) <= 2 else 470, 0, 0, 60
    n = len(panels)
    PW = (W - M) / n - M
    PH = H - 2 * M - 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" '
           f'font-size="12"><rect width="100%" height="100%" fill="white"/>',
           f'<text x="{W / 2}" y="22" text-anchor="middle" font-size="15">{title}</text>']
    for pi, p in enumerate(panels):
        x0, y0 = M + pi * (PW + M), M
        pts = [(x, y) for s in p["series"] for x, y in s["points"]]
        pts += [(x, lo) for s in p["series"] for (x, _), (lo, _) in zip(s["points"], s.get("err", []))]
        pts += [(x, hi) for s in p["series"] for (x, _), (_, hi) in zip(s["points"], s.get("err", []))]
        xs = [x for x, _ in pts] + [0] * p.get("zero_x", 1)
        ys = [y for _, y in pts] + [0]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        xr, yr = (xmax - xmin) or 1, (ymax - ymin) or 1
        xmin, xmax, ymin, ymax = xmin - 0.04 * xr, xmax + 0.04 * xr, ymin - 0.06 * yr, ymax + 0.06 * yr

        def X(v):
            return x0 + (v - xmin) / (xmax - xmin) * PW

        def Y(v):
            return y0 + PH - (v - ymin) / (ymax - ymin) * PH
        out.append(f'<rect x="{x0}" y="{y0}" width="{PW}" height="{PH}" fill="none" stroke="#999"/>')
        for t in np.linspace(xmin, xmax, 6):
            out.append(f'<text x="{X(t)}" y="{y0 + PH + 16}" text-anchor="middle" fill="#444">{t:.3g}</text>')
        for t in np.linspace(ymin, ymax, 6):
            out.append(f'<text x="{x0 - 6}" y="{Y(t) + 4}" text-anchor="end" fill="#444">{t:.3g}</text>')
            out.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{Y(t)}" y2="{Y(t)}" stroke="#eee"/>')
        if ymin < 0 < ymax:
            out.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{Y(0)}" y2="{Y(0)}" stroke="#bbb" stroke-dasharray="4"/>')
        out.append(f'<text x="{x0 + PW / 2}" y="{y0 + PH + 34}" text-anchor="middle">{p["xlabel"]}</text>')
        out.append(f'<text x="{x0 - 46}" y="{y0 + PH / 2}" text-anchor="middle" '
                   f'transform="rotate(-90 {x0 - 46} {y0 + PH / 2})">{p["ylabel"]}</text>')
        out.append(f'<text x="{x0 + PW / 2}" y="{y0 - 8}" text-anchor="middle" font-size="13">{p["title"]}</text>')
        for si, s in enumerate(p["series"]):
            col = COLORS[si % len(COLORS)]
            P = sorted(zip(s["points"], s.get("err", [None] * len(s["points"]))), key=lambda t: t[0][0])
            if len(P) > 1:
                out.append('<polyline fill="none" stroke="{}" stroke-width="1.6" points="{}"/>'.format(
                    col, " ".join(f"{X(x):.1f},{Y(y):.1f}" for (x, y), _ in P)))
            for (x, y), e in P:
                if e:
                    out.append(f'<line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{Y(e[0]):.1f}" y2="{Y(e[1]):.1f}" '
                               f'stroke="{col}" stroke-width="1"/>')
                out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.2" fill="{col}"/>')
            ly = y0 + 14 + si * 15
            out.append(f'<rect x="{x0 + 8}" y="{ly - 9}" width="10" height="10" fill="{col}"/>'
                       f'<text x="{x0 + 22}" y="{ly}" fill="#222">{s["name"]}</text>')
    out.append("</svg>")
    path.write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="fit: the 15 target images + 10 other fit images; check: 3 images; 100 bootstrap reps")
    args = ap.parse_args()
    stem = AUDIT / f"rome_edit_tradeoff_{args.tag}"
    outs = [Path(f"{stem}.json"), Path(f"{stem}_summary.md"), Path(f"{stem}_fit.svg"), Path(f"{stem}_check.svg")]
    if any(p.exists() for p in outs):
        raise SystemExit(f"Output tag '{args.tag}' already exists. Choose a fresh --tag.")
    reps = 100 if args.smoke else BOOT_REPS
    torch.manual_seed(0)
    weights, model, preprocess, coco = ret.load()
    names = weights.meta["categories"]
    fit, check, tchk = ret.splits(coco)
    census = json.loads(ret.CENSUS.read_text())
    tgt = [o for o in census["objects"] if o["category_id"] == PERSON and o["anchor"]["level"] == 0
           and o["anchor"]["type"] == TYPE and o["usable"] and not o["final_hit"]]
    fit_t = [o for o in tgt if o["split"] == "fit"]
    chk_t = [o for o in tgt if o["split"] == "check"]
    fit_t_imgs = sorted({o["image_id"] for o in fit_t})
    chk_t_imgs = sorted({o["image_id"] for o in chk_t})
    if args.smoke:
        fit_imgs = [i for i in fit if i in set(fit_t_imgs)] + [i for i in fit if i not in set(fit_t_imgs)][:10]
        chk_imgs = chk_t_imgs[:2] + [next(i for i in check if i not in chk_t_imgs)]
    else:
        fit_imgs, chk_imgs = list(fit), list(check)
    assert set(fit_imgs) <= set(fit) and set(chk_imgs) <= set(check)
    t0 = time.time()
    checks = {"tuning_sha256": tchk["sha256"]}

    with torch.inference_mode():
        per, readout = fit_vectors(model, preprocess, coco, fit_imgs, set(fit_t_imgs))
        c0 = ret.conv0(model)
        keys_by_img, key_err = defaultdict(list), 0.0
        for o in fit_t:
            kv = per[o["image_id"]]["cells"][o["anchor"]["index"] // 6]
            key_err = max(key_err, abs(float(kv.float() @ c0.weight[ROW, :, 0, 0] + c0.bias[ROW])
                                       - o["logits"]["correct"]))
            keys_by_img[o["image_id"]].append(kv)
        keys_by_img = {i: torch.stack(v) for i, v in keys_by_img.items()}
        Kf = torch.cat([keys_by_img[i] for i in sorted(keys_by_img)])
        k = torch.stack([per[o["image_id"]]["cells"][o["anchor"]["index"] // 6] for o in fit_t]).mean(0)
        M = Moments(per, names)
        C, sim_full, N_full = M.moment()
        g0 = fit_t_imgs[0]
        checks["fold_moment_vs_scratch_max_abs"] = float((M.moment({g0})[0] - M.moment_from_scratch({g0})).abs().max())
        checks["full_moment_vs_scratch_max_abs"] = float((C - M.moment_from_scratch()).abs().max())
        checks["fit_key_readout_max_abs"] = key_err
        checks["l0_type5_readout_max_abs"] = readout
        u = {a: direction(C, k, a) for a in ALPHAS_FIT}
        checks["alpha1_equals_identity_max_abs"] = float((u[1.0] - k / (k @ k)).abs().max())
        checks["nominal_fit_mean_increase_per_unit"] = {str(a): float((Kf @ u[a]).mean()) for a in ALPHAS_FIT}
        if not args.smoke:
            v1 = json.loads(V1.read_text())["edit_vectors"]
            checks["alpha0_vs_tune_v1_preservation_max_abs"] = float(
                (ret.DELTA * u[0.0] - torch.tensor(v1["preservation"]["dw"], dtype=torch.float64)).abs().max())
            checks["alpha1_vs_tune_v1_identity_max_abs"] = float(
                (ret.DELTA * u[1.0] - torch.tensor(v1["identity"]["dw"], dtype=torch.float64)).abs().max())
        lo = loio(M, keys_by_img, ALPHAS_FIT)
        print(f"LOIO done {time.time() - t0:.0f}s", flush=True)
        insample = {}
        for a in ALPHAS_FIT:
            dr = {}
            for n in ("background_uniform", "background_hard"):
                X = torch.cat([r[n] for r in per.values() if r[n] is not None])
                d = X @ u[a]
                dr[n] = {"mean": float(d.mean()), "p95": float(d.quantile(0.95))}
            insample[str(a)] = {"update_norm_per_unit": float(u[a].norm()), "drift": dr}

        # ---------------- settings, calibrated on LOIO held-out boost
        settings = [{"name": "none", "family": "none", "T": 0.0, "dw": torch.zeros(672, dtype=torch.float64),
                     "db": 0.0, "nominal_delta": 0.0}]
        for T in TARGET_BOOSTS:
            settings.append({"name": f"bias@{T}", "family": "bias", "T": T,
                             "dw": torch.zeros(672, dtype=torch.float64), "db": T, "nominal_delta": T})
            for a in ALPHAS_CHECK + [1.0]:
                eff = lo[a]["heldout_boost_per_unit"]
                fam = "identity" if a == 1.0 else f"alpha={a:g}"
                if eff <= 0:
                    print(f"skip {fam}: non-positive held-out boost {eff}")
                    continue
                d = T / eff
                settings.append({"name": f"{fam}@{T}", "family": fam, "T": T, "alpha": a, "dw": d * u[a],
                                 "db": 0.0, "nominal_delta": d})
        names_set = [s["name"] for s in settings]
        del per

        # ---------------- check evaluation
        chk_rng = np.random.default_rng(ret.SEED + 1)
        chk_keys, chk_rows, per_image = {}, defaultdict(list), []
        evc = defaultdict(list)
        for n, iid in enumerate(chk_imgs, 1):
            fw = ret.image_pass(model, preprocess, coco, iid)
            for o in chk_t:
                if o["image_id"] == iid:
                    chk_keys[o["ann_id"]] = fw["cells"][o["anchor"]["index"] // 6].double()
            s = ret.strata_for_image(fw, chk_rng)
            for nm in ("background_uniform", "background_hard"):
                chk_rows[nm] += [fw["cells"][c] for c in s[nm]]
            for f in s["fg"]:
                if f["category_id"] == PERSON and f["area"] > rf.SMALL_AREA_MAX:
                    chk_rows["larger_people"].append(fw["cells"][f["cell"]])
                elif f["category_id"] in sim_full:
                    chk_rows["similar_fg"].append(fw["cells"][f["cell"]])
            res = {}
            for st in settings:
                r = ret.evaluate(model, fw, st["dw"], st["db"])
                for kk, v in r["checks"].items():
                    evc[kk].append(v)
                res[st["name"]] = {"matched": sorted(r["matched"]), "person_dets": r["person_dets"]}
            per_image.append({"image_id": iid, "anns": {a["id"]: {"category_id": a["category_id"], "area": a["area"]}
                                                       for a in fw["anns"]}, "settings": res})
            if n % 10 == 0 or n == len(chk_imgs):
                print(f"[check {n}/{len(chk_imgs)}] {time.time() - t0:.0f}s", flush=True)
        S_chk = {nm: torch.stack(v).double() for nm, v in chk_rows.items() if v}

    checks["edit_only_row_entries_changed_all"] = all(evc["only_row_entries_changed"])
    checks["edit_regression_unchanged_all"] = all(evc["regression_unchanged"])
    checks["edit_analytic_delta_max_abs"] = max(evc["analytic_delta_max_abs"])
    checks["traced_postprocess_equals_model_all"] = all(evc["postprocess_equal"])
    ok = (checks["fold_moment_vs_scratch_max_abs"] <= 1e-9 and checks["full_moment_vs_scratch_max_abs"] <= 1e-9
          and key_err <= ret.TOL and readout <= ret.TOL and checks["alpha1_equals_identity_max_abs"] <= 1e-12
          and all(abs(v - 1) <= 1e-9 for v in checks["nominal_fit_mean_increase_per_unit"].values())
          and checks["edit_only_row_entries_changed_all"] and checks["edit_regression_unchanged_all"]
          and checks["edit_analytic_delta_max_abs"] <= ret.TOL and checks["traced_postprocess_equals_model_all"])
    if not args.smoke:
        ok = ok and checks["alpha0_vs_tune_v1_preservation_max_abs"] <= 1e-6 \
            and checks["alpha1_vs_tune_v1_identity_max_abs"] <= 1e-6

    # ---------------- summaries
    chk_tid = sorted(a for a in chk_keys)
    ann_info = {aid: a for im in per_image for aid, a in im["anns"].items()}
    small_by_img = {im["image_id"]: {a for a, v in im["anns"].items() if v["category_id"] == PERSON
                                     and v["area"] <= rf.SMALL_AREA_MAX} for im in per_image}

    def kind(aid):
        a = ann_info[aid]
        if aid in chk_keys:
            return "check_target"
        if a["category_id"] == PERSON:
            return "small_person_other" if a["area"] <= rf.SMALL_AREA_MAX else "larger_person"
        return "other_class"

    rows = {}
    for st in settings:
        nm = st["name"]
        rec, lost = Counter(), Counter()
        for im in per_image:
            b, m = set(im["settings"]["none"]["matched"]), set(im["settings"][nm]["matched"])
            for aid in m - b:
                rec[kind(aid)] += 1
            for aid in b - m:
                lost[kind(aid)] += 1
        fp = {}
        for t in FP_THRESHOLDS:
            D = [d for im in per_image for d in im["settings"][nm]["person_dets"] if d[0] >= t]
            fp[str(t)] = {"person_fp": sum(d[2] is None and not d[3] for d in D),
                          "from_l0_type5": sum(d[2] is None and not d[3] and d[4] for d in D)}
        inc = [float(chk_keys[a] @ st["dw"] + st["db"]) for a in chk_tid]
        drift = {}
        for n_, X in S_chk.items():
            d = X @ st["dw"] + st["db"]
            drift[n_] = {"mean": float(d.mean()), "p95": float(d.quantile(0.95)), "mean_abs": float(d.abs().mean())}
        rows[nm] = {"family": st["family"], "T": st["T"], "alpha": st.get("alpha"),
                    "nominal_delta": st["nominal_delta"], "update_norm": float(st["dw"].norm()), "bias": st["db"],
                    "check_target_boost": {"mean": float(np.mean(inc)) if inc else None,
                                           "min": float(np.min(inc)) if inc else None,
                                           "max": float(np.max(inc)) if inc else None, "values": inc},
                    "check_drift": drift, "recovered": dict(rec), "lost": dict(lost), "person_fp": fp}

    # matched-FP-budget recall with paired bootstrap
    img_ids = [im["image_id"] for im in per_image]
    arrs = {nm: {} for nm in names_set}
    for im in per_image:
        sm = small_by_img[im["image_id"]]
        for nm in names_set:
            D = im["settings"][nm]["person_dets"]
            arrs[nm][im["image_id"]] = (np.array([d[0] for d in D], dtype=np.float64),
                                        np.array([d[2] is None and not d[3] for d in D], dtype=np.int64),
                                        np.array([d[2] in sm for d in D], dtype=np.int64))
    nsm_img = {i: len(small_by_img[i]) for i in img_ids}

    def table(ids):
        nsm = sum(nsm_img[i] for i in ids)
        srt = {nm: ret.sort_dets(*(np.concatenate([arrs[nm][i][j] for i in ids]) for j in range(3)))
               for nm in names_set}
        sc0 = np.concatenate([arrs["none"][i][0] for i in ids])
        fp0 = np.concatenate([arrs["none"][i][1] for i in ids])
        out = {}
        for tau in TAUS:
            B = int(fp0[sc0 >= tau].sum())
            out[tau] = {"budget": B, **{nm: ret.recall_at_budget(srt[nm], nsm, B) for nm in names_set}}
        return out

    point = table(img_ids)
    contrasts = []
    for st in settings[1:]:
        contrasts.append((st["name"], "none"))
        if st["family"] != "identity":
            contrasts.append((st["name"], f"identity@{st['T']}"))
        if st["family"] != "bias":
            contrasts.append((st["name"], f"bias@{st['T']}"))
    contrasts = [(a, b) for a, b in contrasts if b in arrs]
    boot = {tau: {c: [] for c in contrasts} for tau in TAUS}
    rng = np.random.default_rng(SEED)
    if len(img_ids) > 1:
        for _ in range(reps):
            ids = [img_ids[j] for j in rng.integers(0, len(img_ids), len(img_ids))]
            tb = table(ids)
            for tau in TAUS:
                for a, b in contrasts:
                    boot[tau][(a, b)].append(tb[tau][a][0] - tb[tau][b][0])
    budget = {}
    for tau in TAUS:
        budget[str(tau)] = {"budget_person_fp": point[tau]["budget"],
                            "recall": {nm: {"small_person_recall": point[tau][nm][0], "threshold": point[tau][nm][1]}
                                       for nm in names_set},
                            "contrasts": {f"{a} - {b}": {"diff": point[tau][a][0] - point[tau][b][0],
                                                         "ci95": [float(np.percentile(v, 2.5)),
                                                                  float(np.percentile(v, 97.5))] if v else None}
                                          for (a, b), v in boot[tau].items()}}

    meta = {"tag": args.tag, "smoke": args.smoke, "script": "research/rome_edit_tradeoff.py",
            "weights": str(weights), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "lambda0": LAMBDA0, "alphas_fit": ALPHAS_FIT, "alphas_check": ALPHAS_CHECK,
            "target_boosts": TARGET_BOOSTS, "nominal_deltas": NOMINAL_DELTAS, "taus": TAUS, "boot_reps": reps,
            "seed": SEED, "fit_images": fit_imgs, "check_images": chk_imgs,
            "fit_targets": [o["ann_id"] for o in fit_t], "check_targets": chk_tid,
            "similar_classes_full_fit": sim_full,
            "sealed": "only ids[0:500] loaded; [500:5000] including [4000:5000] untouched"}
    payload = {"meta": meta, "checks_passed": ok, "checks": checks,
               "loio": {str(a): v for a, v in lo.items()}, "insample": insample,
               "settings": rows, "budget_recall": budget, "n_small_person_check": sum(nsm_img.values()),
               "edit_vectors": {st["name"]: {"dw": st["dw"].tolist(), "db": st["db"]} for st in settings}}
    Path(f"{stem}.json").write_text(json.dumps(payload, indent=1, default=str) + "\n")
    plots(stem, lo, rows, budget, names)
    write_md(Path(f"{stem}_summary.md"), payload, names, stem)
    print(json.dumps(checks, indent=1, default=str))
    for a in ALPHAS_FIT:
        v = lo[a]
        print(f"alpha {a:<6g} held-out boost/unit {v['heldout_boost_per_unit']:.3f}  hard-bg drift/unit "
              f"{v['bg_hard_mean']:.3f}  ratio {rf.fmt(v['boost_per_hard_drift'])}")
    print(f"wrote {stem}.json, _summary.md, _fit.svg, _check.svg; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


def fam_of(rows):
    fams = defaultdict(list)
    for nm, r in rows.items():
        if r["family"] != "none":
            fams[r["family"]].append((nm, r))
    return fams


def plots(stem, lo, rows, budget, names):
    series_a, series_b = [], []
    series_a.append({"name": "bias", "points": [(d, d) for d in NOMINAL_DELTAS]})
    series_b.append({"name": "bias", "points": [(d, d) for d in NOMINAL_DELTAS]})
    for a in ALPHAS_FIT:
        v = lo[a]
        lab = "identity (α=1)" if a == 1.0 else f"α={a:g}"
        series_a.append({"name": lab, "points": [(d * v["bg_hard_mean"], d * v["heldout_boost_per_unit"])
                                                 for d in NOMINAL_DELTAS]})
        series_b.append({"name": lab, "points": [(d * v["bg_uniform_p95"], d * v["heldout_boost_per_unit"])
                                                 for d in NOMINAL_DELTAS]})
    svg_figure(Path(f"{stem}_fit.svg"), [
        {"title": "Held-out target boost vs look-alike background drift", "xlabel": "mean person-logit drift, "
         "held-out look-alike background", "ylabel": "held-out target boost (LOIO)", "series": series_a},
        {"title": "Held-out target boost vs background upper tail", "xlabel": "95th pct drift, held-out uniform "
         "background", "ylabel": "held-out target boost (LOIO)", "series": series_b}],
        f"Fit, leave one target image out of key and moment; points at nominal delta {NOMINAL_DELTAS}")
    fams = fam_of(rows)
    tau_main = "0.1"
    pan = []
    for tau in (tau_main, "0.05"):
        ser = []
        for fam, items in fams.items():
            pts, err = [], []
            for nm, r in items:
                c = budget[tau]["contrasts"].get(f"{nm} - none")
                if c is None or r["check_target_boost"]["mean"] is None:
                    continue
                pts.append((r["check_target_boost"]["mean"], c["diff"]))
                err.append(tuple(c["ci95"]) if c["ci95"] else (c["diff"], c["diff"]))
            ser.append({"name": fam, "points": pts, "err": err})
        pan.append({"title": f"Small-person recall change at matched FP budget (τ={tau})",
                    "xlabel": "achieved mean boost on check targets", "ylabel": "recall − no change", "series": ser})
    ser = []
    for fam, items in fams.items():
        base = rows["none"]["person_fp"]["0.1"]["person_fp"]
        ser.append({"name": fam, "points": [(r["check_target_boost"]["mean"],
                                             r["person_fp"]["0.1"]["person_fp"] - base)
                                            for _, r in items if r["check_target_boost"]["mean"] is not None]})
    pan.append({"title": "New person false positives at score ≥ 0.1", "xlabel": "achieved mean boost on check "
                "targets", "ylabel": "person FP − no change", "series": ser})
    svg_figure(Path(f"{stem}_check.svg"), pan, "Check: edits calibrated on fit to equal held-out boosts "
               f"{TARGET_BOOSTS}")


def write_md(path, P, names, stem):
    m, L = P["meta"], []
    L.append(f"# Boost vs drift trade-off and shrinkage toward identity ({m['tag']})")
    L.append("")
    L.append(f"Fit {len(m['fit_images'])} images ({len(m['fit_targets'])} keys), check {len(m['check_images'])} "
             f"images ({len(m['check_targets'])} targets, {P['n_small_person_check']} small persons). "
             f"A_α = (1−α)(C + {m['lambda0']} s I) + α s I. {m['sealed']}. "
             f"Figures: `{Path(str(stem) + '_fit.svg').name}`, `{Path(str(stem) + '_check.svg').name}`.")
    L += ["", f"## Checks: {'PASSED' if P['checks_passed'] else 'FAILED'}", ""]
    for k, v in P["checks"].items():
        L.append(f"- {k}: {v}")
    L += ["", "## Within-fit transfer, leaving each target image out of key and moment (per unit nominal δ)", "",
          "The ratio of boost to look-alike drift does not depend on edit strength, so it measures the direction "
          "itself. The bias edit has ratio 1.", "",
          "| α | held-out boost | min | look-alike bg mean | ratio | look-alike p95 | uniform bg mean | uniform p95 "
          "| in-sample norm |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a, v in P["loio"].items():
        L.append(f"| {a} | {v['heldout_boost_per_unit']:.3f} | {v['heldout_boost_min']:.3f} | "
                 f"{v['bg_hard_mean']:.3f} | {rf.fmt(v['boost_per_hard_drift'])} | {v['bg_hard_p95']:.3f} | "
                 f"{v['bg_uniform_mean']:.3f} | {v['bg_uniform_p95']:.3f} | "
                 f"{P['insample'][a]['update_norm_per_unit']:.3f} |")
    L += ["", "## Check at matched held-out boost (calibrated on fit)", "",
          "| setting | nominal δ | norm | check boost mean [min, max] | look-alike drift | uniform p95 | recovered "
          "| lost | person FP ≥0.1 (L0 t5) | FP ≥0.3 |", "|---|---:|---:|---|---:|---:|---|---|---:|---:|"]
    for nm, r in P["settings"].items():
        b = r["check_target_boost"]
        d = r["check_drift"]
        L.append(f"| {nm} | {r['nominal_delta']:.3g} | {r['update_norm']:.3f} | {rf.fmt(b['mean'])} "
                 f"[{rf.fmt(b['min'])}, {rf.fmt(b['max'])}] | {rf.fmt(d.get('background_hard', {}).get('mean'))} | "
                 f"{rf.fmt(d.get('background_uniform', {}).get('p95'))} | {r['recovered'] or '–'} | {r['lost'] or '–'} | "
                 f"{r['person_fp']['0.1']['person_fp']} ({r['person_fp']['0.1']['from_l0_type5']}) | "
                 f"{r['person_fp']['0.3']['person_fp']} |")
    for tau, B in P["budget_recall"].items():
        L += ["", f"### Small-person recall at matched person-FP budget, τ = {tau} (budget {B['budget_person_fp']})",
              "", "| setting | recall | − none [95% CI] | − identity same T | − bias same T |",
              "|---|---:|---|---|---|"]
        for nm, r in B["recall"].items():
            def c(other):
                x = B["contrasts"].get(f"{nm} - {other}")
                if not x:
                    return "–"
                ci = x["ci95"]
                return f"{x['diff']:+.4f}" + (f" [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "")
            T = P["settings"][nm]["T"]
            L.append(f"| {nm} | {r['small_person_recall']:.4f} | {c('none')} | {c(f'identity@{T}')} | "
                     f"{c(f'bias@{T}')} |")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
