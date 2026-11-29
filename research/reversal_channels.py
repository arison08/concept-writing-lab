"""Which omitted channels produce shortlist reversals? Nominate on discovery, freeze, then evaluate once.

Setting. into_active:dw (joint 53+72 window swapped from an inactive donor into an active recipient; type-5 width).
Every regression channel j contributes c_j = (post_swap_j - post_base_j) * W_out[22, j]. The full head change is
M = sum over all 672 channels. The shortlist prediction is S = c229 + c173 + c43, and the omitted remainder
R = M - S = sum over the 669 other channels. A reversal is a pair with cat(S) != 0, cat(M) != 0, cat(S) = -cat(M)
under the 0.05 zero rule, so R has the reversal's sign and |R| > |S|.

Question. Does R in reversals usually come from a few recurring channels, or from different channels in
different images?

Share of the remainder. a_pj = c_pj / R_p for omitted channel j in reversal pair p. Positive means j pushes toward
the reversal. Over j the shares sum to 1 up to float error. The share of a set L is sum_{j in L} a_pj. Shares are
signed, so a set's share can exceed 1 when the other channels oppose it, or be negative when the set opposes the reversal.

MODES (in order):
  --extract-discovery --tag T   Replay the 46 discovery images through the verified discovery path of
                                research/shortlist_fresh_test.py (cell_records, far_background, image_pairs,
                                Circuit). Save all 672 contributions of every into_active:dw pair. Checks:
                                |sum_j c_j - M| <= 1e-4, and S, c229, c173, c43 and M match
                                cancellation_discovery_rows_v1.json within 1e-4.
  --nominate --vectors F --tag T
                                Records only. Discovery reversal pairs. Writes the frozen nomination:
      image-mean share     m_ij = mean of a_pj over the reversal pairs of image i
      score_j              mean over reversal images of m_ij           (images weighted equally)
      consistency_j        fraction of reversal images with m_ij > 0
      eligible             consistency_j >= MIN_CONSISTENCY and score_j >= MIN_SCORE
      L (frozen list)      top K_MAX eligible channels by score_j (ties: lower channel index). It may be short or empty.
      control C            top K_MAX omitted channels by image-weighted mean |c_pj| over ALL discovery pairs, without
                           reversal labels, excluding L: channels that are simply large
    Diagnostics: per-pair concentration (channels needed to reach 50% / 80% of R), per-pair oracle top-K share,
    cross-image Jaccard of image top-10 sets, in-sample and leave-one-reversal-image-out (LOIO) list shares,
    LOIO list stability, list contribution in non-reversal pairs, and a split by reversal type (S-M+ / S+M-).
  --write-manifest --nomination F --tag T
                                Freezes the evaluation on [3000:3200]: nomination hash, script hashes, rule,
                                prior exposure. Reads no evaluation image.
  --manifest F --tag T          Replays the saved [3000:3200] into_active pairs (research/audit/shortlist_fresh_v1.json),
                                verifies them against the saved rows, and scores once.

FROZEN EVALUATION READOUTS (reversal pairs on [3000:3200], 95% paired image bootstrap, BOOT_REPS, seed BOOT_SEED):
  primary      E_L = image-weighted mean share of R explained by L
               "substantial" if the lower bound >= SUBSTANTIAL; "minor" if the upper bound < MINOR; else "partial"
  specificity  E_L - E_C (frozen magnitude control); "reversal-specific" if the lower bound > 0
  context      per-pair oracle top-|L| share O (upper bound for any |L| channels), E_L / O, fraction of reversal
               images with a positive list share, a split by reversal type, and list contribution in non-reversal
               pairs. All descriptive.
If L is empty, there is nothing to evaluate. The discovery answer is then "no recurring channels under this rule".

Usage:
  .venv/bin/python research/reversal_channels.py --extract-discovery --tag v1
  .venv/bin/python research/reversal_channels.py --nominate --vectors research/audit/reversal_channels_discovery_v1.npz --tag v1
  .venv/bin/python research/reversal_channels.py --write-manifest --nomination research/audit/reversal_channels_nomination_v1.json --tag v1
  .venv/bin/python research/reversal_channels.py --manifest research/audit/reversal_channels_manifest_v1.json --tag v1
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AUDIT = Path(__file__).resolve().parent / "audit"
REPO = AUDIT.parent.parent
FIT = AUDIT / "shortlist_validation_residual_fit_v1.json"
DISC_ROWS = AUDIT / "cancellation_discovery_rows_v1.json"
EVAL_ROWS = AUDIT / "shortlist_fresh_v1.json"
DISCOVERY_SLICE, EVAL_SLICE = (2900, 3000), (3000, 3200)
SEALED = {"rome_edit_evaluation_4000_5000": (4000, 5000)}
SHORTLIST = [229, 173, 43]
OMITTED = [j for j in range(672) if j not in SHORTLIST]
NEAR_ZERO = 0.05
K_MAX = 5
MIN_CONSISTENCY = 0.6
MIN_SCORE = 0.02
TOP_IMAGE_SET = 10
SUBSTANTIAL, MINOR = 0.25, 0.10
BOOT_REPS = 5000
BOOT_SEED = 20261206
TOL = 1e-4
EVAL_EXPOSURE = (
    "[3000:3200] rows were used by shortlist_fresh_v1 (MAE and aggregate sign agreement) and by the frozen "
    "cancellation test (cancellation_frozen_v1: reversal counts, 302 in 99 images, and flag performance from the "
    "three shortlist contributions). No contribution of any channel outside {229, 173, 43} has been saved or analysed "
    "on this slice; the fresh test computed the 672-channel sum only as a reconstruction check.")


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cat(x):
    return 0 if abs(x) < NEAR_ZERO else (1 if x > 0 else -1)


def rtype(S, M):
    if cat(S) and cat(M) and cat(S) == -cat(M):
        return "S-M+" if S < 0 else "S+M-"
    return None


def shuffled_ids():
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(Path.home() / "data/coco/annotations/instances_val2017.json"))
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    return coco, ids


# ------------------------------------------------------------------------------------------------ extraction
def replay(pairs_by_img, saved_by_key, label):
    """Full 672-channel contributions for into_active:dw through shortlist_fresh_test's verified code path."""
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shortlist_fresh_test as sft
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    fit = json.loads(FIT.read_text())
    swap, k = fit["frozen"]["swap"], fit["frozen"]["anchor_type"]
    assert fit["frozen"]["shortlist"] == SHORTLIST and k == 5
    oi = k * 4 + 2
    coco = sft.load_coco()
    circ = sft.Circuit()
    rows, V = [], []
    chk = {"sum_vs_measured_max_abs": 0.0, "explicit_vs_real_max_abs": 0.0, "S_vs_saved_max_abs": 0.0,
           "shortlist_channels_vs_saved_max_abs": 0.0, "M_vs_saved_max_abs": 0.0, "unmatched_pairs": 0}
    for n, iid in enumerate(sorted(pairs_by_img), 1):
        img = sft.fb.image_tensor(circ.model, coco, iid)
        il, _ = circ.model.transform([img])
        x = circ.block[:-1](il.tensors)[0]
        _, _, post_b, out_b = circ.explicit(x)
        _, out_rb = circ.real(x)
        x_pad = F.pad(x, (1, 1, 1, 1))
        for act, ina in pairs_by_img[iid]:
            rec, don = tuple(act), tuple(ina)
            xs = sft.swap_window(x_pad, rec, don, swap)
            _, _, post_s, out_s = circ.explicit(xs)
            _, out_rs = circ.real(xs)
            rr, cc = rec
            c = ((post_s[:, rr, cc] - post_b[:, rr, cc]) * circ.W_out[oi]).double().numpy()
            M = float(out_rs[oi, rr, cc] - out_rb[oi, rr, cc])
            Me = float(out_s[oi, rr, cc] - out_b[oi, rr, cc])
            S = float(c[SHORTLIST].sum())
            chk["sum_vs_measured_max_abs"] = max(chk["sum_vs_measured_max_abs"], abs(float(c.sum()) - M))
            chk["explicit_vs_real_max_abs"] = max(chk["explicit_vs_real_max_abs"], abs(Me - M))
            sv = saved_by_key.get((iid, rec, don))
            if sv is None:
                chk["unmatched_pairs"] += 1
            else:
                chk["S_vs_saved_max_abs"] = max(chk["S_vs_saved_max_abs"], abs(S - sv["pred_raw_shortlist"]))
                chk["M_vs_saved_max_abs"] = max(chk["M_vs_saved_max_abs"], abs(M - sv["measured"]))
                chk["shortlist_channels_vs_saved_max_abs"] = max(
                    chk["shortlist_channels_vs_saved_max_abs"],
                    max(abs(float(c[j]) - sv[f"contrib_{j}"]) for j in SHORTLIST))
            rows.append({"image_id": iid, "recipient": list(rec), "donor": list(don), "S": S, "M": M,
                         "R": M - S, "reversal": rtype(S, M)})
            V.append(c)
        print(f"[{label} {n}/{len(pairs_by_img)}] image {iid}: {len(pairs_by_img[iid])} pairs", flush=True)
    chk["pairs"] = len(rows)
    chk["saved_pairs"] = len(saved_by_key)
    chk["passed"] = (chk["unmatched_pairs"] == 0 and len(rows) == len(saved_by_key)
                     and all(chk[k] <= TOL for k in ("sum_vs_measured_max_abs", "explicit_vs_real_max_abs",
                                                     "S_vs_saved_max_abs", "shortlist_channels_vs_saved_max_abs",
                                                     "M_vs_saved_max_abs")))
    return rows, np.array(V), chk


def save_vectors(stem, rows, V, chk, meta):
    np.savez_compressed(f"{stem}.npz", contrib=V, image_id=np.array([r["image_id"] for r in rows]),
                        S=np.array([r["S"] for r in rows]), M=np.array([r["M"] for r in rows]))
    Path(f"{stem}.json").write_text(json.dumps({**meta, "checks": chk, "checks_passed": chk["passed"],
                                                "rows": rows}, indent=1) + "\n")


def mode_extract_discovery(args):
    stem = AUDIT / f"reversal_channels_discovery_{args.tag}"
    if Path(f"{stem}.npz").exists() or Path(f"{stem}.json").exists():
        raise SystemExit("output exists; choose a fresh --tag")
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shortlist_fresh_test as sft
    torch.set_grad_enabled(False)
    _, ids = shuffled_ids()
    fit = json.loads(FIT.read_text())
    disc = sorted(fit["discovery_images"])
    if args.limit:
        disc = disc[:args.limit]
    assert set(disc) <= set(ids[DISCOVERY_SLICE[0]:DISCOVERY_SLICE[1]])
    for name, (a, b) in SEALED.items():
        assert not set(disc) & set(ids[a:b]), name
    coco = sft.load_coco()
    circ = sft.Circuit()
    pairs_by_img = {}
    for iid in disc:
        recs, _ = sft.cell_records(circ, coco, iid)
        prs, _, _, _ = sft.image_pairs(iid, sft.far_background(recs))
        if prs:
            pairs_by_img[iid] = [(p["active"], p["inactive"]) for p in prs]
    del circ
    saved = {(r["image_id"], tuple(r["recipient"]), tuple(r["donor"])): r
             for r in json.loads(DISC_ROWS.read_text())["rows"]
             if (r["direction"], r["offset"]) == ("into_active", "dw") and r["image_id"] in set(disc)}
    rows, V, chk = replay(pairs_by_img, saved, "discovery")
    save_vectors(stem, rows, V, chk, {"split": "discovery (46 boundary-pilot images in [2900:3000])",
                                      "limit": args.limit, "condition": "into_active:dw",
                                      "source_rows": rel(DISC_ROWS), "source_rows_sha256": sha256(DISC_ROWS)})
    print(json.dumps(chk, indent=1))
    print(f"saved {rel(stem)}.npz/.json; checks {'PASSED' if chk['passed'] else 'FAILED'}")
    if not chk["passed"]:
        sys.exit(1)


# ------------------------------------------------------------------------------------------------ analysis helpers
def load_vectors(stem):
    meta = json.loads(Path(f"{stem}.json").read_text())
    if not meta.get("checks_passed"):
        raise SystemExit(f"{stem} did not pass extraction checks")
    V = np.load(f"{stem}.npz")["contrib"]
    return meta, meta["rows"], V


def shares(rows, V):
    idx = [i for i, r in enumerate(rows) if r["reversal"]]
    R = np.array([rows[i]["R"] for i in idx])
    A = V[idx][:, OMITTED] / R[:, None]                  # (n_rev, 669)
    return idx, A


def image_means(rows, idx, X):
    by = defaultdict(list)
    for k, i in enumerate(idx):
        by[rows[i]["image_id"]].append(k)
    imgs = sorted(by)
    return imgs, np.stack([X[by[g]].mean(0) for g in imgs]), by


def nominate(rows, V, exclude_images=()):
    idx, A = shares(rows, V)
    keep = [k for k, i in enumerate(idx) if rows[i]["image_id"] not in exclude_images]
    idx_k = [idx[k] for k in keep]
    if idx_k:
        imgs, Mi, _ = image_means(rows, idx_k, A[keep])
        score = Mi.mean(0)
        cons = (Mi > 0).mean(0)
    else:                                   # no reversal image left (tiny smoke folds)
        imgs, score, cons = [], np.zeros(len(OMITTED)), np.zeros(len(OMITTED))
    elig = np.where((cons >= MIN_CONSISTENCY) & (score >= MIN_SCORE))[0]
    order = sorted(elig, key=lambda j: (-score[j], OMITTED[j]))
    L = [OMITTED[j] for j in order[:K_MAX]]
    # magnitude control: all pairs (no reversal labels), excluding L
    allk = [i for i, r in enumerate(rows) if r["image_id"] not in exclude_images]
    by = defaultdict(list)
    for i in allk:
        by[rows[i]["image_id"]].append(i)
    mag = np.stack([np.abs(V[by[g]][:, OMITTED]).mean(0) for g in sorted(by)]).mean(0)
    ctrl = [OMITTED[j] for j in sorted(range(len(OMITTED)), key=lambda j: (-mag[j], OMITTED[j]))
            if OMITTED[j] not in L][:K_MAX]
    table = [{"channel": OMITTED[j], "score": float(score[j]), "consistency": float(cons[j]),
              "image_mean_abs_contrib_all_pairs": float(mag[j])}
             for j in sorted(range(len(OMITTED)), key=lambda j: -score[j])[:30]]
    return L, ctrl, table, len(imgs)


def set_share(A, chans):
    if not chans:
        return np.zeros(len(A))
    cols = [OMITTED.index(j) for j in chans]
    return A[:, cols].sum(1)


def oracle_share(A, k):
    if k == 0:
        return np.zeros(len(A))
    return -np.sort(-A, axis=1)[:, :k].sum(1)


def concentration(A, frac):
    s = -np.sort(-A, axis=1)
    cs = np.cumsum(s, axis=1)
    out = []
    for row in cs:
        hit = np.where(row >= frac)[0]
        out.append(int(hit[0]) + 1 if len(hit) else None)
    return out


def image_weighted(rows, idx, x):
    by = defaultdict(list)
    for k, i in enumerate(idx):
        by[rows[i]["image_id"]].append(x[k])
    return float(np.mean([np.mean(v) for v in by.values()])), by


def boot_ci(per_img_list, reps, seed):
    """per_img_list: list of arrays (one per statistic) of per-image means, aligned by image."""
    rng = np.random.default_rng(seed)
    n = len(per_img_list[0])
    out = [[] for _ in per_img_list]
    for _ in range(reps):
        pick = rng.integers(0, n, n)
        for s, arr in enumerate(per_img_list):
            out[s].append(float(np.mean(arr[pick])))
    return [[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for v in out]


def readouts(rows, V, L, C, reps, seed):
    idx, A = shares(rows, V)
    sL, sC, sO = set_share(A, L), set_share(A, C), oracle_share(A, len(L))
    eL, byL = image_weighted(rows, idx, sL)
    eC, byC = image_weighted(rows, idx, sC)
    eO, byO = image_weighted(rows, idx, sO)
    imgs = sorted(byL)
    aL = np.array([np.mean(byL[g]) for g in imgs])
    aC = np.array([np.mean(byC[g]) for g in imgs])
    aO = np.array([np.mean(byO[g]) for g in imgs])
    ci = boot_ci([aL, aC, aL - aC, aO], reps, seed)
    types = {}
    for t in ("S-M+", "S+M-"):
        sub = [k for k, i in enumerate(idx) if rows[i]["reversal"] == t]
        if sub:
            e, by = image_weighted(rows, [idx[k] for k in sub], sL[sub])
            types[t] = {"pairs": len(sub), "images": len(by), "E_L": e}
    # list contribution aligned to sign(R): reversal vs non-reversal pairs with |R| >= 0.1
    cols = [j for j in L]
    def aligned(sel):
        if not sel or not cols:
            return None
        vals = defaultdict(list)
        for i in sel:
            vals[rows[i]["image_id"]].append(float(V[i, cols].sum()) * np.sign(rows[i]["R"]))
        return float(np.mean([np.mean(v) for v in vals.values()]))
    nonrev = [i for i, r in enumerate(rows) if not r["reversal"] and cat(r["S"]) != 0 and abs(r["R"]) >= 0.1]

    def sign_recovery(chans):
        """Descriptive: does S + sum of the set's contributions land in M's 0.05-rule category?"""
        out = {}
        for t in ("all", "S-M+", "S+M-"):
            sel = [i for i in idx if t == "all" or rows[i]["reversal"] == t]
            hit = [i for i in sel if cat(rows[i]["S"] + float(V[i, chans].sum())) == cat(rows[i]["M"])]
            out[t] = {"pairs": len(sel), "recovered": len(hit),
                      "fraction": len(hit) / len(sel) if sel else None,
                      "images": len({rows[i]["image_id"] for i in sel}),
                      "images_with_a_recovery": len({rows[i]["image_id"] for i in hit})}
        return out
    return {"reversal_pairs": len(idx), "reversal_images": len(imgs),
            "sign_recovery_descriptive": {"list": sign_recovery(L), "control": sign_recovery(C)},
            "E_L": eL, "E_L_ci95": ci[0], "E_C": eC, "E_C_ci95": ci[1], "E_L_minus_E_C": eL - eC,
            "E_L_minus_E_C_ci95": ci[2], "oracle_O": eO, "oracle_O_ci95": ci[3],
            "E_L_over_O": (eL / eO) if eO else None,
            "images_with_positive_list_share": float(np.mean(aL > 0)) if len(aL) else None,
            "by_reversal_type": types,
            "list_contribution_aligned_to_R_sign": {"reversal": aligned(idx), "non_reversal_nonzero_S": aligned(nonrev)}}


def verdicts(r):
    lo, hi = r["E_L_ci95"]
    rec = "substantial" if lo >= SUBSTANTIAL else "minor" if hi < MINOR else "partial"
    spec = "reversal-specific" if r["E_L_minus_E_C_ci95"][0] > 0 else (
        "control larger" if r["E_L_minus_E_C_ci95"][1] < 0 else "no detectable difference from the control")
    return rec, spec


# ------------------------------------------------------------------------------------------------ nominate
def mode_nominate(args):
    out = AUDIT / f"reversal_channels_nomination_{args.tag}.json"
    md = AUDIT / f"reversal_channels_nomination_{args.tag}_summary.md"
    if out.exists() or md.exists():
        raise SystemExit("output exists; choose a fresh --tag")
    stem = str(Path(args.vectors).resolve()).removesuffix(".npz")
    meta, rows, V = load_vectors(stem)
    if meta.get("limit"):
        print(f"WARNING: vectors come from a --limit {meta['limit']} smoke extraction")
    L, C, table, n_img = nominate(rows, V)
    idx, A = shares(rows, V)
    sum_err = float(np.abs(A.sum(1) - 1).max()) if len(A) else None
    k50, k80 = concentration(A, 0.5), concentration(A, 0.8)
    _, Mi, _ = image_means(rows, idx, A)
    tops = [set(np.argsort(-m)[:TOP_IMAGE_SET].tolist()) for m in Mi]
    jac = [len(a & b) / len(a | b) for x, a in enumerate(tops) for b in tops[x + 1:]]
    jac_null = TOP_IMAGE_SET / (2 * len(OMITTED) - TOP_IMAGE_SET)
    insample = readouts(rows, V, L, C, 2000, BOOT_SEED) if L else None
    # leave one reversal image out
    loio_rows, freq = [], Counter()
    for g in sorted({rows[i]["image_id"] for i in idx}):
        Lg, Cg, _, _ = nominate(rows, V, exclude_images={g})
        freq.update(Lg)
        sub = [k for k, i in enumerate(idx) if rows[i]["image_id"] == g]
        loio_rows.append({"image_id": g, "list": Lg, "control": Cg, "pairs": len(sub),
                          "share_L": float(set_share(A[sub], Lg).mean()), "share_C": float(set_share(A[sub], Cg).mean()),
                          "oracle": float(oracle_share(A[sub], len(Lg)).mean())})
    loio = {"E_L": float(np.mean([r["share_L"] for r in loio_rows])),
            "E_C": float(np.mean([r["share_C"] for r in loio_rows])),
            "oracle": float(np.mean([r["oracle"] for r in loio_rows])),
            "folds_with_empty_list": sum(not r["list"] for r in loio_rows),
            "channel_frequency_in_fold_lists": dict(freq.most_common()), "folds": loio_rows}

    def med(v):
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None
    payload = {"frozen_list": L, "frozen_control": C, "rule": {
        "population": "into_active:dw reversal pairs (cat(S) != 0, cat(M) != 0, opposite), discovery",
        "share": "a_pj = c_pj / R_p, R = M - S", "score": "image-weighted mean share",
        "consistency": "fraction of reversal images with positive image-mean share",
        "eligible": f"consistency >= {MIN_CONSISTENCY} and score >= {MIN_SCORE}", "k_max": K_MAX,
        "ties": "lower channel index", "control": f"top {K_MAX} omitted channels by image-weighted mean |c| over all "
                                                  "discovery pairs, excluding the list"},
        "vectors": rel(stem + ".npz"), "vectors_sha256": sha256(stem + ".npz"),
        "vectors_meta_sha256": sha256(stem + ".json"),
        "discovery": {"reversal_pairs": len(idx), "reversal_images": n_img,
                      "reversal_types": dict(Counter(rows[i]["reversal"] for i in idx)),
                      "share_sum_minus_one_max_abs": sum_err,
                      "median_channels_to_50pct_of_R": med(k50), "median_channels_to_80pct_of_R": med(k80),
                      "pairs_never_reaching_80pct": sum(x is None for x in k80),
                      "image_top10_jaccard_mean": float(np.mean(jac)) if jac else None,
                      "image_top10_jaccard_random_expectation": jac_null,
                      "top30_channels": table, "in_sample": insample, "loio": loio},
        "limit": meta.get("limit")}
    out.write_text(json.dumps(payload, indent=1) + "\n")
    d = payload["discovery"]
    Ls = [f"# Reversal channels: discovery nomination ({args.tag})", "",
          f"{d['reversal_pairs']} reversal pairs in {d['reversal_images']} images {d['reversal_types']}. Shares sum to 1 "
          f"within {sum_err:.1e}.", "",
          f"**Frozen list L: {L or 'empty'}**. Frozen magnitude control C: {C}.", "",
          f"Concentration: median {d['median_channels_to_50pct_of_R']} channels reach 50% of R and "
          f"{d['median_channels_to_80pct_of_R']} reach 80% ({d['pairs_never_reaching_80pct']} pairs never reach 80% "
          "using only aligned channels). Image top-10 Jaccard mean "
          f"{rf(d['image_top10_jaccard_mean'])} vs random {rf(jac_null)}.", "",
          "| channel | score (mean share) | consistency | mean abs contrib, all pairs |", "|---:|---:|---:|---:|"]
    for t in table[:15]:
        Ls.append(f"| {t['channel']} | {t['score']:+.4f} | {t['consistency']:.2f} | "
                  f"{t['image_mean_abs_contrib_all_pairs']:.4f} |")
    if insample:
        Ls += ["", f"In-sample (biased): E_L {insample['E_L']:.3f} {fmt_ci(insample['E_L_ci95'])}, E_C "
               f"{insample['E_C']:.3f}, oracle top-{len(L)} {insample['oracle_O']:.3f}, by type "
               f"{insample['by_reversal_type']}, aligned list contribution {insample['list_contribution_aligned_to_R_sign']}."]
    Ls += [f"Leave-one-reversal-image-out: E_L {loio['E_L']:.3f}, E_C {loio['E_C']:.3f}, oracle {loio['oracle']:.3f}; "
           f"empty-list folds {loio['folds_with_empty_list']}; channel frequency in fold lists "
           f"{loio['channel_frequency_in_fold_lists']}.", "",
           "Discovery only. These numbers nominate and do not test."]
    md.write_text("\n".join(Ls) + "\n")
    print("\n".join(Ls))
    print(f"saved {rel(out)}")


def rf(x):
    return "–" if x is None else f"{x:.3f}"


def fmt_ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]" if c else ""


# ------------------------------------------------------------------------------------------------ evaluation
def mode_manifest(args):
    mpath = AUDIT / f"reversal_channels_manifest_{args.tag}.json"
    if mpath.exists():
        raise SystemExit("manifest exists; choose a fresh --tag")
    nom_p = Path(args.nomination).resolve()
    nom = json.loads(nom_p.read_text())
    if nom.get("limit"):
        raise SystemExit("nomination comes from a --limit smoke extraction")
    if not nom["frozen_list"]:
        raise SystemExit("frozen list is empty: discovery found no recurring channels under the rule; nothing to test")
    data = json.loads(EVAL_ROWS.read_text())
    img = sorted({p["image_id"] for p in data["pairs"]})
    _, ids = shuffled_ids()
    sc = {"inside_eval_slice": set(img) <= set(ids[EVAL_SLICE[0]:EVAL_SLICE[1]]),
          **{f"disjoint_from_{n}": not set(img) & set(ids[a:b]) for n, (a, b) in SEALED.items()}}
    if not all(sc.values()):
        raise SystemExit(f"slice check failed {sc}")
    man = {"question": "Do the discovery-nominated channels explain a substantial, reversal-specific share of the "
                       "omitted remainder in into_active:dw reversals on [3000:3200]?",
           "written_before_scoring": True,
           "nomination": {"path": rel(nom_p), "sha256": sha256(nom_p), "frozen_list": nom["frozen_list"],
                          "frozen_control": nom["frozen_control"]},
           "evaluation": {"rows": rel(EVAL_ROWS), "rows_sha256": sha256(EVAL_ROWS), "pairs": len(data["pairs"]),
                          "images": len(img), "slice": list(EVAL_SLICE), "slice_check": sc,
                          "read_for_manifest": "pair list and image IDs only"},
           "prior_exposure": EVAL_EXPOSURE,
           "rule": {"population": "reversal pairs, 0.05 zero rule", "primary": "E_L image-weighted mean share of R",
                    "decision_primary": f"substantial if lower >= {SUBSTANTIAL}; minor if upper < {MINOR}; else partial",
                    "specificity": "E_L - E_C; reversal-specific if lower > 0",
                    "interval": f"paired image bootstrap {BOOT_REPS}, seed {BOOT_SEED}, 95% percentile",
                    "gate": f"replay matches saved rows (S, c229/c173/c43, M) and 672-sum within {TOL}; "
                            "otherwise stop before scoring",
                    "context": "oracle top-|L| share, E_L/O, image consistency, reversal-type split, non-reversal "
                               "aligned contribution"},
           "scripts": {rel(Path(__file__)): sha256(Path(__file__))},
           "sealed": "[4000:5000] untouched; only [3000:3200] images are replayed"}
    with mpath.open("x") as f:
        json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
    print(f"saved {rel(mpath)}")


def mode_run(args):
    jf = AUDIT / f"reversal_channels_eval_{args.tag}.json"
    mf = AUDIT / f"reversal_channels_eval_{args.tag}_summary.md"
    stem = AUDIT / f"reversal_channels_eval_vectors_{args.tag}"
    if jf.exists() or mf.exists() or Path(f"{stem}.npz").exists():
        raise SystemExit("this evaluation was already run under that tag; it is scored once")
    mpath = Path(args.manifest).resolve()
    man = json.loads(mpath.read_text())
    for p, h in man["scripts"].items():
        if sha256(REPO / p) != h:
            raise SystemExit(f"{p} changed since the manifest")
    if sha256(REPO / man["nomination"]["path"]) != man["nomination"]["sha256"]:
        raise SystemExit("nomination changed since the manifest")
    if sha256(EVAL_ROWS) != man["evaluation"]["rows_sha256"]:
        raise SystemExit("evaluation rows changed since the manifest")
    data = json.loads(EVAL_ROWS.read_text())
    pairs_by_img = defaultdict(list)
    for p in data["pairs"]:
        pairs_by_img[p["image_id"]].append((tuple(p["active"]), tuple(p["inactive"])))
    saved = {(r["image_id"], tuple(r["recipient"]), tuple(r["donor"])): r for r in data["rows"]
             if (r["direction"], r["offset"]) == ("into_active", "dw")}
    rows, V, chk = replay(dict(pairs_by_img), saved, "eval")
    save_vectors(str(stem), rows, V, chk, {"split": "[3000:3200]", "manifest": rel(mpath), "limit": 0,
                                           "condition": "into_active:dw"})
    if not chk["passed"]:
        raise SystemExit(f"gate failed before scoring: {chk}")
    L, C = man["nomination"]["frozen_list"], man["nomination"]["frozen_control"]
    r = readouts(rows, V, L, C, BOOT_REPS, BOOT_SEED)
    rec, spec = verdicts(r)
    res = {"manifest": rel(mpath), "manifest_sha256": sha256(mpath), "gate": chk, "frozen_list": L,
           "frozen_control": C, "readouts": r, "verdict_recurrence": rec, "verdict_specificity": spec}
    jf.write_text(json.dumps(res, indent=1) + "\n")
    Ls = [f"# Reversal channels: frozen evaluation on [3000:3200] ({args.tag})", "",
          f"Manifest `{rel(mpath)}`. Prior exposure: {EVAL_EXPOSURE}", "",
          f"Gate: replay vs saved rows {chk}.", "",
          f"Frozen list L {L}; control C {C}. {r['reversal_pairs']} reversal pairs in {r['reversal_images']} images.", "",
          f"## Recurrence: {rec}. Specificity: {spec}.", "",
          f"- E_L (share of R explained by L) {r['E_L']:.3f} {fmt_ci(r['E_L_ci95'])}",
          f"- E_C (magnitude control) {r['E_C']:.3f} {fmt_ci(r['E_C_ci95'])}",
          f"- E_L − E_C {r['E_L_minus_E_C']:+.3f} {fmt_ci(r['E_L_minus_E_C_ci95'])}",
          f"- oracle top-{len(L)} per pair {r['oracle_O']:.3f} {fmt_ci(r['oracle_O_ci95'])}; E_L/O {rf(r['E_L_over_O'])}",
          f"- reversal images with positive list share {rf(r['images_with_positive_list_share'])}",
          f"- by reversal type {r['by_reversal_type']}",
          f"- list contribution aligned to sign(R): {r['list_contribution_aligned_to_R_sign']}"]
    # descriptive sign recovery, with the discovery value (in-sample, the list was nominated there) for reference
    dmeta, drows, dV = load_vectors(str(REPO / json.loads((REPO / man["nomination"]["path"]).read_text())
                                        ["vectors"]).removesuffix(".npz"))
    disc_sr = readouts(drows, dV, L, C, 200, BOOT_SEED)["sign_recovery_descriptive"]
    res["sign_recovery_discovery_in_sample"] = disc_sr
    jf.write_text(json.dumps(res, indent=1) + "\n")
    Ls += ["", "## Sign recovery (descriptive): S + set contributions in M's 0.05-rule category, reversal pairs", "",
           "| set | direction | evaluation recovered / pairs | images with a recovery / images | discovery (in-sample) |",
           "|---|---|---:|---:|---:|"]
    for s in ("list", "control"):
        for t in ("all", "S-M+", "S+M-"):
            e, d = r["sign_recovery_descriptive"][s][t], disc_sr[s][t]
            Ls.append(f"| {s} | {t} | {e['recovered']} / {e['pairs']} ({rf(e['fraction'])}) | "
                      f"{e['images_with_a_recovery']} / {e['images']} | {d['recovered']} / {d['pairs']} "
                      f"({rf(d['fraction'])}) |")
    mf.write_text("\n".join(Ls) + "\n")
    print("\n".join(Ls))
    print(f"wrote {rel(jf)}, {rel(mf)}, {rel(stem)}.npz")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--extract-discovery", action="store_true")
    g.add_argument("--nominate", action="store_true")
    g.add_argument("--write-manifest", action="store_true")
    g.add_argument("--manifest")
    ap.add_argument("--vectors")
    ap.add_argument("--nomination")
    ap.add_argument("--limit", type=int, default=0, help="extract-discovery only: first N discovery images (smoke)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.limit and (not args.extract_discovery or args.tag == "v1"):
        ap.error("--limit is for --extract-discovery smoke runs with a tag other than v1")
    if args.extract_discovery:
        mode_extract_discovery(args)
    elif args.nominate:
        if not args.vectors:
            ap.error("--nominate needs --vectors")
        mode_nominate(args)
    elif args.write_manifest:
        if not args.nomination:
            ap.error("--write-manifest needs --nomination")
        mode_manifest(args)
    else:
        mode_run(args)


if __name__ == "__main__":
    main()
