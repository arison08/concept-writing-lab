"""Does cancellation among the shortlist contributions predict sign errors? Discovery only.

Condition: into_active:dw (swap the joint 53+72 window from an inactive donor into an active recipient; type-5 width
offset). Prediction S = c229 + c173 + c43, the raw shortlist sum of exact contributions
c_j = (post_swap_j - post_base_j) * W_out[5*4 + 2, j]. Target: the measured full-head change M.

Saved records. The discovery rows in research/audit/shortlist_validation_residual_fit_v1.json store S, c229
(pred_229_alone), and M, but not c173 and c43 separately. Neither research/audit/upstream_swap_contributors_pilot.json
nor the discovery-smoke output saved per-channel rows. Per-channel rows exist only for the fresh [3000:3200] test,
which this pass does not read. So the script has two modes:
  --extract   Replay the 46 discovery images (boundary pilot [2900:3000], discovery half) through the verified
              discovery path of research/shortlist_fresh_test.py (cell_records -> far_background -> score_images),
              and save rows with c229, c173, c43 separately. Every row is matched in order to the saved fit rows:
              direction and offset equal, |dS| and |dc229| <= 1e-4, |dM| <= 1e-4. No other image is read.
  --analyze   Records only. Reads the extracted rows.

Sign rule (frozen in shortlist_validation.py): cat(x) = 0 if |x| < 0.05, else sign(x). Sign error: cat(S) != cat(M).
  opposite_sign      cat(S) and cat(M) both nonzero, opposite signs
  zero_pred_moved    cat(S) = 0, cat(M) != 0   (shortlist says no movement; the head moved)
  moved_pred_zero    cat(S) != 0, cat(M) = 0   (shortlist says movement; the head barely moved)
  zero_involved      zero_pred_moved + moved_pred_zero

Uncertainty flags (higher u = flagged first):
  abs_sum            u = -|S|
  cancellation       u = -r,  r = |S| / (|c229| + |c173| + |c43|)        (r = 1: no cancellation; r = 0: full)
  cancellation_2grp  u = -|S| / (|c229| + |c173 + c43|)                  secondary; the most the saved rows support
All-zero contributions (sum |c| <= 1e-12, e.g. no gate changed its post-ReLU6 value). Then S = 0, and r is 0/0.
Primary rule: r := 0, so these pairs rank as most uncertain, as they also do under abs_sum (|S| = 0). Differences
between the two flags then come only from pairs with some contribution. Sensitivity rule: r := 1 (no cancellation
to detect), reported separately. The same rule is used for the 2-group ratio.
Ties. Pairs are ranked by u over all pairs pooled across images, and the top q*n are flagged (q = 0.20; q*n need not
be an integer). Pairs tied at the cutoff share the remaining flag slots equally, so each gets fractional weight =
slots left / tie-group size. This equals the expectation under uniform random tie-breaking and needs no
arbitrary secondary key. Exact float equality defines a tie. The number of tied pairs at each cutoff is reported.

A third readout repeats the q = 0.20 comparison on pairs with a nonzero prediction (|S| >= 0.05) only. Zero-prediction
errors are caught by abs_sum by construction, because |S| < 0.05 is the smallest |S|. On this subset neither flag has
that definitional advantage, so it is the proposed frozen endpoint.
Readouts at q = 0.20: fraction of sign errors caught (flagged weight among errors / errors), split into
opposite-sign and zero-involved (and both zero subtypes), the error rate among flagged pairs, and the
random-flag expectation q. Paired image bootstrap: resample discovery images with replacement (BOOT_REPS, seed BOOT_SEED),
recompute the ranking, cutoff, and fractional ties in every replicate, and give 95% percentile intervals for each
flag and for cancellation - abs_sum. A descriptive curve at other flag rates is also reported.

Usage:
  .venv/bin/python research/cancellation_sign_errors.py --extract --limit 1 --tag smoke
  .venv/bin/python research/cancellation_sign_errors.py --extract --tag v1
  .venv/bin/python research/cancellation_sign_errors.py --analyze --rows research/audit/cancellation_discovery_rows_v1.json --tag v1
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

AUDIT = Path(__file__).resolve().parent / "audit"
REPO = AUDIT.parent.parent
FIT = AUDIT / "shortlist_validation_residual_fit_v1.json"
CONDITION = ("into_active", "dw")
NEAR_ZERO = 0.05
Q = 0.20
CURVE_Q = [0.05, 0.10, 0.20, 0.30, 0.50]
ALL_ZERO_EPS = 1e-12
BOOT_REPS = 5000
BOOT_SEED = 20261204
TOL = 1e-4
DISCOVERY_SLICE = (2900, 3000)
SEALED = {"rome_edit_evaluation_4000_5000": (4000, 5000), "corrected_circuit_fresh_3000_3200": (3000, 3200),
          "rome_confirmation_3200_4000": (3200, 4000)}
FLAGS = ["abs_sum", "cancellation", "cancellation_2grp"]
ERROR_TYPES = ["any", "opposite_sign", "zero_involved", "zero_pred_moved", "moved_pred_zero"]


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ extract
def mode_extract(args):
    out = AUDIT / f"cancellation_discovery_rows_{args.tag}.json"
    if args.limit and args.tag == "v1":
        raise SystemExit("--limit is for smoke runs; use a different --tag than v1.")
    if out.exists():
        raise SystemExit(f"{out.name} exists. Choose a fresh --tag.")
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import shortlist_fresh_test as sft

    # same global state as shortlist_fresh_test.main(), whose helpers assume gradients are off
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)

    fit = json.loads(FIT.read_text())
    coco = sft.load_coco()
    ids = sft.shuffled_val_ids(coco)
    disc = sorted(fit["discovery_images"])
    if args.limit:
        disc = disc[:args.limit]
    assert set(disc) <= set(ids[DISCOVERY_SLICE[0]:DISCOVERY_SLICE[1]]), "discovery images outside [2900:3000]"
    for name, (a, b) in SEALED.items():
        assert not set(disc) & set(ids[a:b]), f"discovery overlaps {name}"
    circ = sft.Circuit()
    by_img = {}
    for iid in disc:
        recs, _ = sft.cell_records(circ, coco, iid)
        by_img[iid] = sft.far_background(recs)
    with torch.no_grad():
        rows, _, checks, counts = sft.score_images(circ, coco, by_img, fit)
    saved = defaultdict(list)
    for r in fit["rows"]:
        saved[r["image_id"]].append(r)
    new = defaultdict(list)
    for r in rows:
        new[r["image_id"]].append(r)
    diff = {"images_row_count_mismatch": 0, "direction_offset_mismatch": 0, "raw_sum_max_abs": 0.0,
            "c229_max_abs": 0.0, "measured_max_abs": 0.0, "three_channel_sum_vs_raw_max_abs": 0.0}
    for iid in disc:
        a_rows, b_rows = new.get(iid, []), saved.get(iid, [])
        if len(a_rows) != len(b_rows):
            diff["images_row_count_mismatch"] += 1
            continue
        for a, b in zip(a_rows, b_rows):
            diff["direction_offset_mismatch"] += int(a["direction"] != b["direction"] or a["offset"] != b["offset"])
            diff["raw_sum_max_abs"] = max(diff["raw_sum_max_abs"], abs(a["pred_raw_shortlist"]
                                                                       - b["pred_shortlist_229_173_43"]))
            diff["c229_max_abs"] = max(diff["c229_max_abs"], abs(a["contrib_229"] - b["pred_229_alone"]))
            diff["measured_max_abs"] = max(diff["measured_max_abs"], abs(a["measured"] - b["measured"]))
            diff["three_channel_sum_vs_raw_max_abs"] = max(
                diff["three_channel_sum_vs_raw_max_abs"],
                abs(a["contrib_229"] + a["contrib_173"] + a["contrib_43"] - a["pred_raw_shortlist"]))
    mx = {k: max(v) if v else 0.0 for k, v in checks.items()}
    ok = (not diff["images_row_count_mismatch"] and not diff["direction_offset_mismatch"]
          and diff["raw_sum_max_abs"] <= TOL and diff["c229_max_abs"] <= TOL and diff["measured_max_abs"] <= TOL
          and diff["three_channel_sum_vs_raw_max_abs"] <= TOL and mx.get("full_672_sum_vs_measured_head", 0) <= TOL)
    keep = ["image_id", "direction", "offset", "recipient", "donor", "measured", "pred_raw_shortlist",
            "contrib_229", "contrib_173", "contrib_43", "gate_base", "gate_swap", "remainder_outside_shortlist"]
    payload = {"purpose": "Discovery rows with separate shortlist contributions for the cancellation analysis",
               "limit": args.limit,
               "source_fit": rel(FIT), "source_fit_sha256": sha256(FIT),
               "code_path": "research/shortlist_fresh_test.py: Circuit, cell_records, far_background, score_images",
               "discovery_images": disc, "counts": counts, "checks_max": mx, "row_match_vs_saved_fit": diff,
               "checks_passed": ok, "rows": [{k: r[k] for k in keep} for r in rows]}
    with out.open("x") as f:
        json.dump(payload, f, indent=1)
    print(json.dumps({"row_match_vs_saved_fit": diff, "checks_max": mx, "pairs": len(rows) // 4}, indent=1))
    print(f"saved {rel(out)}; checks {'PASSED' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)


# ------------------------------------------------------------------------------------------------ analyze
def cat(x):
    return 0 if abs(x) < NEAR_ZERO else (1 if x > 0 else -1)


def error_type(s, m):
    a, b = cat(s), cat(m)
    if a == b:
        return None
    if a and b:
        return "opposite_sign"
    return "zero_pred_moved" if a == 0 else "moved_pred_zero"


def uncertainty(rows, flag, all_zero_r):
    S = np.array([r["S"] for r in rows])
    if flag == "abs_sum":
        return -np.abs(S)
    if flag == "cancellation":
        den = np.array([abs(r["c229"]) + abs(r["c173"]) + abs(r["c43"]) for r in rows])
    else:
        den = np.array([abs(r["c229"]) + abs(r["c173"] + r["c43"]) for r in rows])
    zero = den <= ALL_ZERO_EPS
    ratio = np.where(zero, all_zero_r, np.abs(S) / np.where(zero, 1.0, den))
    return -ratio


def flag_weights(u, q):
    """Fractional flag weight per item: top q*n by u, ties at the cutoff share the remaining slots."""
    n = len(u)
    k = q * n
    w = np.zeros(n)
    if n == 0 or k <= 0:
        return w, 0
    order = np.argsort(-u, kind="stable")
    us = u[order]
    filled, i, tied_at_cut = 0.0, 0, 0
    while i < n and filled < k - 1e-12:
        j = i
        while j + 1 < n and us[j + 1] == us[i]:
            j += 1
        g = j - i + 1
        take = min(g, k - filled)
        w[order[i:j + 1]] = take / g
        if take < g:
            tied_at_cut = g
        filled += take
        i = j + 1
    return w, tied_at_cut


def caught(rows, w, etype):
    idx = [i for i, r in enumerate(rows) if r["etype"] is not None and (
        etype == "any" or r["etype"] == etype or (etype == "zero_involved" and r["etype"] in
                                                  ("zero_pred_moved", "moved_pred_zero")))]
    if not idx:
        return None, 0.0, 0
    c = float(w[idx].sum())
    return c / len(idx), c, len(idx)


def readout(rows, q, all_zero_r):
    out = {}
    for f in FLAGS:
        w, tied = flag_weights(uncertainty(rows, f, all_zero_r), q)
        flagged = float(w.sum())
        err_flagged = float(sum(w[i] for i, r in enumerate(rows) if r["etype"] is not None))
        out[f] = {"flagged": flagged, "tied_at_cutoff": tied,
                  "error_rate_among_flagged": err_flagged / flagged if flagged else None}
        for e in ERROR_TYPES:
            frac, c, n = caught(rows, w, e)
            out[f][e] = {"caught_fraction": frac, "caught": c, "errors": n}
    return out


def mode_analyze(args):
    jf = AUDIT / f"cancellation_sign_errors_{args.tag}.json"
    mf = AUDIT / f"cancellation_sign_errors_{args.tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit(f"Output tag '{args.tag}' exists. Choose a fresh --tag.")
    src = Path(args.rows).resolve()
    data = json.loads(src.read_text())
    if not data.get("checks_passed"):
        raise SystemExit(f"{src} did not pass its extraction checks.")
    if data.get("limit"):
        print(f"WARNING: {src.name} is a --limit {data['limit']} smoke extraction, not the full discovery set.")
    fit = json.loads(FIT.read_text())
    disc = set(fit["discovery_images"])
    raw = [r for r in data["rows"] if (r["direction"], r["offset"]) == CONDITION]
    assert raw and {r["image_id"] for r in raw} <= disc, "rows include a non-discovery image"
    rows = [{"image_id": r["image_id"], "S": r["pred_raw_shortlist"], "M": r["measured"], "c229": r["contrib_229"],
             "c173": r["contrib_173"], "c43": r["contrib_43"],
             "etype": error_type(r["pred_raw_shortlist"], r["measured"])} for r in raw]
    imgs = sorted({r["image_id"] for r in rows})
    by_img = defaultdict(list)
    for r in rows:
        by_img[r["image_id"]].append(r)

    den3 = [abs(r["c229"]) + abs(r["c173"]) + abs(r["c43"]) for r in rows]
    signs = [tuple(np.sign([r["c229"], r["c173"], r["c43"]]).astype(int)) for r in rows]
    counts = {
        "pairs": len(rows), "images": len(imgs),
        "sign_errors": dict(Counter(r["etype"] for r in rows if r["etype"])),
        "sign_errors_total": sum(r["etype"] is not None for r in rows),
        "cat_S": dict(Counter(cat(r["S"]) for r in rows)), "cat_M": dict(Counter(cat(r["M"]) for r in rows)),
        "all_zero_contributions": sum(d <= ALL_ZERO_EPS for d in den3),
        "all_zero_and_sign_error": sum(d <= ALL_ZERO_EPS and r["etype"] is not None for d, r in zip(den3, rows)),
        "pairs_with_mixed_signs": sum(len({s for s in sg if s}) > 1 for sg in signs),
        "S_exact_zero": sum(r["S"] == 0 for r in rows),
        "max_pairs_one_image": max(len(v) for v in by_img.values()),
    }

    def nz(rs):
        return [r for r in rs if cat(r["S"]) != 0]
    RULES = {"primary_all_zero_r0": (0.0, False), "sensitivity_all_zero_r1": (1.0, False),
             "nonzero_predictions_only": (0.0, True)}
    point = {rule: readout(nz(rows) if sub else rows, Q, azr) for rule, (azr, sub) in RULES.items()}
    counts["nonzero_prediction_pairs"] = len(nz(rows))
    counts["nonzero_prediction_sign_errors"] = dict(Counter(r["etype"] for r in nz(rows) if r["etype"]))
    curve = {str(q): readout(rows, q, 0.0) for q in CURVE_Q}

    rng = np.random.default_rng(BOOT_SEED)
    boot = {rule: {f: {e: [] for e in ERROR_TYPES} for f in FLAGS + ["cancellation-abs_sum",
                                                                      "cancellation_2grp-abs_sum"]}
            for rule in point}
    for _ in range(BOOT_REPS):
        pick = rng.integers(0, len(imgs), len(imgs))
        rs = [r for k in pick for r in by_img[imgs[k]]]
        for rule, (azr, sub) in RULES.items():
            ro = readout(nz(rs) if sub else rs, Q, azr)
            for e in ERROR_TYPES:
                vals = {f: ro[f][e]["caught_fraction"] for f in FLAGS}
                for f in FLAGS:
                    if vals[f] is not None:
                        boot[rule][f][e].append(vals[f])
                for f in ("cancellation", "cancellation_2grp"):
                    if vals[f] is not None and vals["abs_sum"] is not None:
                        boot[rule][f"{f}-abs_sum"][e].append(vals[f] - vals["abs_sum"])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None

    intervals = {rule: {f: {e: ci(v) for e, v in d.items()} for f, d in b.items()} for rule, b in boot.items()}
    diffs = {rule: {f"{f}-abs_sum": {e: (None if point[rule][f][e]["caught_fraction"] is None else
                                         point[rule][f][e]["caught_fraction"]
                                         - point[rule]["abs_sum"][e]["caught_fraction"])
                                     for e in ERROR_TYPES} for f in ("cancellation", "cancellation_2grp")}
             for rule in point}
    meta = {"script": "research/cancellation_sign_errors.py", "tag": args.tag, "rows": rel(src),
            "rows_sha256": sha256(src), "condition": ":".join(CONDITION), "near_zero": NEAR_ZERO, "flag_rate": Q,
            "all_zero_eps": ALL_ZERO_EPS, "boot_reps": BOOT_REPS, "boot_seed": BOOT_SEED,
            "split": "discovery only (46 images from the boundary pilot [2900:3000]); no other split read",
            "ties": "fractional sharing of the remaining slots at the cutoff (expected value of random tie-break)",
            "all_zero_rule": "primary r := 0 (most uncertain); sensitivity r := 1"}
    payload = {"meta": meta, "counts": counts, "point_q20": point, "differences_q20": diffs,
               "intervals_q20": intervals, "curve_primary": curve}
    jf.write_text(json.dumps(payload, indent=1) + "\n")
    write_md(mf, payload)
    print(mf.read_text())
    print(f"wrote {rel(jf)} and {rel(mf)}")


def write_md(path, P):
    m, c = P["meta"], P["counts"]
    L = [f"# Cancellation as a sign-error flag, {m['condition']}, discovery only ({m['tag']})", "",
         f"Rows `{m['rows']}`. {c['pairs']} pairs in {c['images']} images. Sign errors: {c['sign_errors_total']} "
         f"{c['sign_errors']}. Shortlist categories {c['cat_S']}, measured categories {c['cat_M']}. All-zero "
         f"contributions: {c['all_zero_contributions']} ({c['all_zero_and_sign_error']} with a sign error). Pairs with "
         f"mixed contribution signs: {c['pairs_with_mixed_signs']}. Flag rate {m['flag_rate']:.0%}. Ties: {m['ties']}.",
         "", "Discovery only. These numbers guide the protocol and do not test it. Errors with a zero prediction "
         "(|S| < 0.05) are caught by abs_sum by construction. The nonzero-prediction subset "
         f"({c['nonzero_prediction_pairs']} pairs, errors {c['nonzero_prediction_sign_errors']}) removes that "
         "advantage.", ""]
    for rule, title in (("primary_all_zero_r0", "All pairs (all-zero r := 0)"),
                        ("sensitivity_all_zero_r1", "All pairs, sensitivity (all-zero r := 1)"),
                        ("nonzero_predictions_only", "Nonzero predictions only (|S| >= 0.05), proposed frozen "
                                                     "endpoint")):
        L += [f"## {title}", "", "| flag | error type | caught / errors | fraction [95% image CI] | vs abs_sum "
              "[95% CI] | tied at cutoff |", "|---|---|---:|---|---|---:|"]
        for f in FLAGS:
            for e in ERROR_TYPES:
                x = P["point_q20"][rule][f][e]
                ci = P["intervals_q20"][rule][f][e]
                fr = "–" if x["caught_fraction"] is None else f"{x['caught_fraction']:.3f}" + (
                    f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
                dv = "–"
                if f != "abs_sum":
                    d = P["differences_q20"][rule][f"{f}-abs_sum"][e]
                    dci = P["intervals_q20"][rule][f"{f}-abs_sum"][e]
                    if d is not None:
                        dv = f"{d:+.3f}" + (f" [{dci[0]:+.3f}, {dci[1]:+.3f}]" if dci else "")
                L.append(f"| {f} | {e} | {x['caught']:.1f} / {x['errors']} | {fr} | {dv} | "
                         f"{P['point_q20'][rule][f]['tied_at_cutoff']} |")
            er = P["point_q20"][rule][f]["error_rate_among_flagged"]
            L.append(f"| {f} | error rate among flagged | | {er:.3f} | | |" if er is not None else "")
        L.append("")
    L += ["## Curve (primary rule): fraction of all sign errors caught", "", "| flag rate | random | abs_sum | "
          "cancellation | cancellation_2grp |", "|---:|---:|---:|---:|---:|"]
    for q, ro in P["curve_primary"].items():
        L.append(f"| {float(q):.0%} | {float(q):.3f} | " + " | ".join(
            f"{ro[f]['any']['caught_fraction']:.3f}" if ro[f]["any"]["caught_fraction"] is not None else "–"
            for f in FLAGS) + " |")
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--extract", action="store_true")
    g.add_argument("--analyze", action="store_true")
    ap.add_argument("--rows")
    ap.add_argument("--limit", type=int, default=0, help="extract only: first N discovery images (smoke)")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.analyze and not args.rows:
        ap.error("--analyze needs --rows")
    if args.limit and not args.extract:
        ap.error("--limit applies to --extract only")
    random.seed(0)
    mode_extract(args) if args.extract else mode_analyze(args)


if __name__ == "__main__":
    main()
