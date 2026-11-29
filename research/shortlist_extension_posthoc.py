"""POST HOC analysis of previously used records: does adding the frozen five channels improve the shortlist on all pairs?

Records only. No model and no images. [4000:5000] and every other slice stay untouched.

Inputs (all saved earlier):
  research/audit/reversal_channels_eval_vectors_v1.npz/.json  all 672 contributions for the 7,669 into_active:dw
                                                             pairs of [3000:3200] (reversal evaluation replay)
  research/audit/reversal_channels_manifest_v1.json           frozen list L and magnitude control C (unchanged)
  research/audit/shortlist_fresh_v1.json                      saved rows (measured M, raw S, corrected prediction)
                                                             and saved scores used as a reproduction check
  research/audit/shortlist_validation_residual_fit_v1.json    frozen into_active:dw residual constant

Predictions for each pair:
  raw           S = c229 + c173 + c43
  plus_list     S + sum_{j in L} c_j          L = [621, 255, 554, 596, 135]
  plus_control  S + sum_{j in C} c_j          C = [653, 484, 65, 331, 402]
  corrected     S + frozen residual constant (reference; the fresh test's corrected shortlist)

Metrics, as in research/shortlist_fresh_test.py. Image-weighted MAE: mean |M - prediction| within each image, then
the mean over images. Image-weighted sign agreement under the 0.05 rule: cat(x) = 0 if |x| < 0.05, else sign(x),
the agreement indicator averaged within each image, then over images.
Differences: plus_list - raw, plus_control - raw, plus_list - plus_control, plus_list - corrected. Paired image
bootstrap (BOOT_REPS, seed BOOT_SEED), 95% percentile.
Transitions from raw to each extension (pair counts and images): unchanged right, unchanged wrong,
wrong -> right (split by the raw error type), right -> wrong (split by the new error type),
wrong -> differently wrong, and every change of predicted category that involves zero.

Why post hoc. The five channels were nominated to explain reversal remainders, and this all-pairs endpoint was
chosen after the reversal evaluation on these same pairs. The results describe the records; they are not a
confirmatory test.

Usage:
  .venv/bin/python research/shortlist_extension_posthoc.py --tag v1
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
VEC = AUDIT / "reversal_channels_eval_vectors_v1"
MANIFEST = AUDIT / "reversal_channels_manifest_v1.json"
FRESH = AUDIT / "shortlist_fresh_v1.json"
FIT = AUDIT / "shortlist_validation_residual_fit_v1.json"
EVAL_SLICE = (3000, 3200)
SEALED = {"rome_edit_evaluation_4000_5000": (4000, 5000)}
SHORTLIST = [229, 173, 43]
NEAR_ZERO = 0.05
BOOT_REPS = 5000
BOOT_SEED = 20261207
TOL = 1e-4
PREDS = ["raw", "plus_list", "plus_control", "corrected"]
CONTRASTS = [("plus_list", "raw"), ("plus_control", "raw"), ("plus_list", "plus_control"), ("plus_list", "corrected")]


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cat(x):
    return 0 if abs(x) < NEAR_ZERO else (1 if x > 0 else -1)


def kind(pred_c, m_c):
    if pred_c == m_c:
        return "right"
    if pred_c and m_c:
        return "opposite_sign"
    return "zero_pred_moved" if pred_c == 0 else "moved_pred_zero"


def slice_check(image_ids):
    from pycocotools.coco import COCO          # annotation metadata only
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(Path.home() / "data/coco/annotations/instances_val2017.json"))
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    s = set(image_ids)
    return {"inside_eval_slice": s <= set(ids[EVAL_SLICE[0]:EVAL_SLICE[1]]),
            **{f"disjoint_from_{n}": not s & set(ids[a:b]) for n, (a, b) in SEALED.items()}}


def transitions(before, after, m):
    """before/after/m: arrays of categories. Returns counts by transition class with pair indices."""
    out = defaultdict(list)
    for i, (b, a, t) in enumerate(zip(before, after, m)):
        kb, ka = kind(b, t), kind(a, t)
        if kb == "right" and ka == "right":
            out["unchanged_right"].append(i)
        elif kb != "right" and ka == "right":
            out[f"wrong_to_right:{kb}"].append(i)
        elif kb == "right":
            out[f"right_to_wrong:{ka}"].append(i)
        elif b == a:
            out["unchanged_wrong"].append(i)
        elif kb == ka:                         # same error type, predicted sign flipped (e.g. +1 -> -1 while M ~ 0)
            out[f"wrong_to_wrong:{kb}_sign_flipped"].append(i)
        else:
            out[f"wrong_to_wrong:{kb}->{ka}"].append(i)
        if b != a and (b == 0 or a == 0):
            out[f"zero_change:{b:+d}->{a:+d}"].append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    jf = AUDIT / f"shortlist_extension_posthoc_{args.tag}.json"
    mf = AUDIT / f"shortlist_extension_posthoc_{args.tag}_summary.md"
    if jf.exists() or mf.exists():
        raise SystemExit(f"Output tag '{args.tag}' exists. Choose a fresh --tag.")

    man = json.loads(MANIFEST.read_text())
    L, C = man["nomination"]["frozen_list"], man["nomination"]["frozen_control"]
    assert L == [621, 255, 554, 596, 135] and C == [653, 484, 65, 331, 402], (L, C)
    meta = json.loads(Path(f"{VEC}.json").read_text())
    if not meta.get("checks_passed"):
        raise SystemExit("evaluation vectors did not pass their replay checks")
    V = np.load(f"{VEC}.npz")["contrib"]
    vrows = meta["rows"]
    fresh = json.loads(FRESH.read_text())
    saved = {(r["image_id"], tuple(r["recipient"]), tuple(r["donor"])): r for r in fresh["rows"]
             if (r["direction"], r["offset"]) == ("into_active", "dw")}
    const = json.loads(FIT.read_text())["prediction_constants"]["into_active:dw"]["shortlist_residual"]

    rows, chk = [], {"unmatched": 0, "S_vs_saved_max_abs": 0.0, "M_vs_saved_max_abs": 0.0,
                     "sum672_vs_M_max_abs": 0.0, "corrected_vs_S_plus_constant_max_abs": 0.0}
    for i, vr in enumerate(vrows):
        sv = saved.get((vr["image_id"], tuple(vr["recipient"]), tuple(vr["donor"])))
        if sv is None:
            chk["unmatched"] += 1
            continue
        c = V[i]
        S = float(c[SHORTLIST].sum())
        M = sv["measured"]
        chk["S_vs_saved_max_abs"] = max(chk["S_vs_saved_max_abs"], abs(S - sv["pred_raw_shortlist"]))
        chk["M_vs_saved_max_abs"] = max(chk["M_vs_saved_max_abs"], abs(vr["M"] - M))
        chk["sum672_vs_M_max_abs"] = max(chk["sum672_vs_M_max_abs"], abs(float(c.sum()) - M))
        chk["corrected_vs_S_plus_constant_max_abs"] = max(chk["corrected_vs_S_plus_constant_max_abs"],
                                                          abs(sv["pred_corrected_shortlist"] - (S + const)))
        rows.append({"image_id": vr["image_id"], "M": M,
                     "raw": sv["pred_raw_shortlist"], "plus_list": sv["pred_raw_shortlist"] + float(c[L].sum()),
                     "plus_control": sv["pred_raw_shortlist"] + float(c[C].sum()),
                     "corrected": sv["pred_corrected_shortlist"]})
    chk["pairs"], chk["saved_pairs"] = len(rows), len(saved)
    imgs = sorted({r["image_id"] for r in rows})
    chk["images"] = len(imgs)
    chk["slice"] = slice_check(imgs)

    by = defaultdict(list)
    for k, r in enumerate(rows):
        by[r["image_id"]].append(k)
    Mv = np.array([r["M"] for r in rows])
    P = {p: np.array([r[p] for r in rows]) for p in PREDS}
    err = {p: np.abs(Mv - P[p]) for p in PREDS}
    catM = np.array([cat(x) for x in Mv])
    catP = {p: np.array([cat(x) for x in P[p]]) for p in PREDS}
    agree = {p: (catP[p] == catM).astype(float) for p in PREDS}
    img_mae = {p: np.array([err[p][by[g]].mean() for g in imgs]) for p in PREDS}
    img_sa = {p: np.array([agree[p][by[g]].mean() for g in imgs]) for p in PREDS}

    # reproduction of the saved fresh-test scores (raw and corrected)
    sc = fresh["scores"]["into_active:dw"]
    chk["raw_mae_vs_saved"] = abs(img_mae["raw"].mean() - sc["mae"]["raw_shortlist"]["mean"])
    chk["corrected_mae_vs_saved"] = abs(img_mae["corrected"].mean() - sc["mae"]["corrected_shortlist"]["mean"])
    chk["raw_sign_vs_saved"] = abs(img_sa["raw"].mean() - sc["sign_agreement"]["raw_shortlist"]["mean"])
    chk["corrected_sign_vs_saved"] = abs(img_sa["corrected"].mean() -
                                         sc["sign_agreement"]["corrected_shortlist"]["mean"])
    ok = (chk["unmatched"] == 0 and chk["pairs"] == chk["saved_pairs"] == 7669 and chk["images"] == 193
          and all(chk[k] <= TOL for k in ("S_vs_saved_max_abs", "M_vs_saved_max_abs", "sum672_vs_M_max_abs",
                                          "corrected_vs_S_plus_constant_max_abs"))
          and all(chk[k] <= 1e-9 for k in ("raw_mae_vs_saved", "corrected_mae_vs_saved", "raw_sign_vs_saved",
                                           "corrected_sign_vs_saved"))
          and all(chk["slice"].values()))
    if not ok:
        raise SystemExit(f"checks failed before reporting: {json.dumps(chk, indent=1)}")

    rng = np.random.default_rng(BOOT_SEED)
    n = len(imgs)
    boot = {p: {"mae": [], "sign": []} for p in PREDS}
    bdiff = {f"{a}-{b}": {"mae": [], "sign": []} for a, b in CONTRASTS}
    for _ in range(BOOT_REPS):
        pick = rng.integers(0, n, n)
        mm = {p: img_mae[p][pick].mean() for p in PREDS}
        ss = {p: img_sa[p][pick].mean() for p in PREDS}
        for p in PREDS:
            boot[p]["mae"].append(mm[p])
            boot[p]["sign"].append(ss[p])
        for a, b in CONTRASTS:
            bdiff[f"{a}-{b}"]["mae"].append(mm[a] - mm[b])
            bdiff[f"{a}-{b}"]["sign"].append(ss[a] - ss[b])

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    metrics = {p: {"mae": float(img_mae[p].mean()), "mae_ci95": ci(boot[p]["mae"]),
                   "sign_agreement": float(img_sa[p].mean()), "sign_agreement_ci95": ci(boot[p]["sign"]),
                   "pooled_mae": float(err[p].mean()), "pooled_sign_agreement": float(agree[p].mean())}
               for p in PREDS}
    diffs = {k: {"mae": float(img_mae[k.split("-")[0]].mean() - img_mae[k.split("-")[1]].mean()),
                 "mae_ci95": ci(v["mae"]),
                 "sign_agreement": float(img_sa[k.split("-")[0]].mean() - img_sa[k.split("-")[1]].mean()),
                 "sign_agreement_ci95": ci(v["sign"])} for k, v in bdiff.items()}
    trans = {}
    for p in ("plus_list", "plus_control", "corrected"):
        t = transitions(catP["raw"], catP[p], catM)
        trans[p] = {k: {"pairs": len(v), "images": len({rows[i]["image_id"] for i in v})}
                    for k, v in sorted(t.items())}
    cross = {p: {f"{b:+d}->{a:+d}": int(((catP["raw"] == b) & (catP[p] == a)).sum())
                 for b in (-1, 0, 1) for a in (-1, 0, 1)} for p in ("plus_list", "plus_control")}

    payload = {"label": "POST HOC analysis of previously used records ([3000:3200]); not confirmatory",
               "script": "research/shortlist_extension_posthoc.py", "tag": args.tag,
               "inputs": {rel(p): sha256(p) for p in (Path(f"{VEC}.npz"), Path(f"{VEC}.json"), MANIFEST, FRESH, FIT)},
               "frozen_list": L, "frozen_control": C, "corrected_constant": const, "near_zero": NEAR_ZERO,
               "boot_reps": BOOT_REPS, "boot_seed": BOOT_SEED, "checks": chk, "metrics": metrics,
               "differences": diffs, "transitions_from_raw": trans, "predicted_category_crosstab_from_raw": cross,
               "sealed": "records only; no model or image loaded; [4000:5000] untouched"}
    jf.write_text(json.dumps(payload, indent=1) + "\n")

    def f(x, c=None, d=3):
        return f"{x:.{d}f}" + (f" [{c[0]:.{d}f}, {c[1]:.{d}f}]" if c else "")

    def fs(x, c, d=3):
        return f"{x:+.{d}f} [{c[0]:+.{d}f}, {c[1]:+.{d}f}]"
    Ls = [f"# Shortlist plus frozen channels on all into_active:dw pairs ({args.tag})", "",
          "**POST HOC analysis of previously used records** ([3000:3200], 7,669 pairs, 193 images). The five channels "
          "were nominated to explain reversal remainders, and this all-pairs endpoint was chosen after the reversal "
          "evaluation on the same pairs. No model or image was used; [4000:5000] is untouched.", "",
          f"Checks: replay vectors match the saved rows (S {chk['S_vs_saved_max_abs']:.1e}, M "
          f"{chk['M_vs_saved_max_abs']:.1e}, 672-sum {chk['sum672_vs_M_max_abs']:.1e}). The saved fresh-test raw and "
          f"corrected MAE and sign agreement are reproduced within 1e-9. Slice {chk['slice']}.", "",
          "| prediction | image-weighted MAE [95% CI] | image-weighted sign agreement [95% CI] | pooled MAE | "
          "pooled sign agreement |", "|---|---|---|---:|---:|"]
    for p in PREDS:
        x = metrics[p]
        lab = {"raw": "raw shortlist", "plus_list": f"shortlist + L {L}", "plus_control": f"shortlist + C {C}",
               "corrected": f"corrected shortlist (S + {const:.4f}; reference)"}[p]
        Ls.append(f"| {lab} | {f(x['mae'], x['mae_ci95'])} | {f(x['sign_agreement'], x['sign_agreement_ci95'])} | "
                  f"{x['pooled_mae']:.3f} | {x['pooled_sign_agreement']:.3f} |")
    Ls += ["", "## Paired differences (image bootstrap)", "", "| contrast | MAE difference | sign-agreement difference |",
           "|---|---|---|"]
    for k, d in diffs.items():
        Ls.append(f"| {k.replace('-', ' − ')} | {fs(d['mae'], d['mae_ci95'])} | "
                  f"{fs(d['sign_agreement'], d['sign_agreement_ci95'])} |")
    for p in ("plus_list", "plus_control"):
        Ls += ["", f"## Transitions from raw to {p} (pairs / images)", "", "| transition | pairs | images |",
               "|---|---:|---:|"]
        for k, v in trans[p].items():
            if not k.startswith("zero_change"):
                Ls.append(f"| {k} | {v['pairs']} | {v['images']} |")
        Ls += ["", "Predicted-category changes involving zero: " + (", ".join(
            f"{k.split(':')[1]} {v['pairs']} ({v['images']} images)" for k, v in trans[p].items()
            if k.startswith("zero_change")) or "none") + ".",
            f"Predicted category raw → {p}: {cross[p]}."]
    mf.write_text("\n".join(Ls) + "\n")
    print("\n".join(Ls))
    print(f"\nwrote {rel(jf)} and {rel(mf)}")


if __name__ == "__main__":
    main()
