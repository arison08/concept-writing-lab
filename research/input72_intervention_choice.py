"""Records-only intervention-choice test for input 72 at the fixed type-5 anchor (development evidence).

Question: given two candidate input-72 edits of equal size for one recipient window, does a sensitivity estimate pick
the one that moves the fixed-anchor width further in the intended direction?

Units. The 333 development cells of input72_pixel_width/development_v1 (46 previously used images). Each cell offers four
recipient windows (shuffle and natural recipients x S and CS arms), each a measured 112 x 3x3 projection-input window.
Edits add a 3x3 pattern to input 72 only, and the response is the exact change in the type-5 width offset (dw) through
box_head_sensitivity.LocalHead (float64). The proposed final cohort is read only as an ID list for disjointness, and
the fitted-edit reserve [4000:5000] is never read.

Candidates (fixed by `freeze` before any exact response is computed).
  * Folds and donor bank are those of the saved crossed test: five image folds (input72_pixel_width.SEED), donor
    patterns from the first cell of each held-out image, never from the recipient's image.
  * A candidate is the donor's measured input-72 swap change for the recipient's arm, rescaled to a common RMS:
    0.25 x the image-weighted median RMS of the measured changes on the fold's training images (both arms pooled).
    Both candidates in a pair therefore have identical RMS, so a method cannot win by choosing a larger edit.
  * For each recipient window, up to PAIRS distinct unordered donor-image pairs are drawn without replacement from all
    eligible pairs with numpy default_rng([PAIR_SEED, fold, cell index, recipient, arm]). The same pairs serve both the
    widening and narrowing tests.

Methods choose the candidate with the larger predicted response in the intended direction:
  random       mean over both candidates;
  average      the training-image average full sensitivity (per recipient and arm);
  gate_only    the eight measured starting ReLU6 gates with training-average Hardswish slopes;
  full_linear  the full measured local sensitivity.
Primary metric: regret = (better candidate's gain) - (chosen candidate's gain), gain = signed width change in the
intended direction. Secondary: how often the chosen edit moves width in the intended direction, and a separate
comparison with a no-edit option (edit only if the chosen candidate is predicted to help; otherwise change nothing).
Intervals: image bootstrap over recipient images, conditional on the fixed donor bank.

Commands
  freeze --tag T                     write frozen__T.json (pairs, scale, seed, hashes); no response is computed
  run --frozen PATH --tag T          replay checks against the saved crossed results, then score the frozen pairs
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

import input72_crossed_sensitivity as crossed_mod
import input72_pixel_width as model
from box_head_sensitivity import COHORT, LocalHead, load_development
from natural_surround_width_channels import WIDTH_ROW
from se_gain_runner.analysis import summarize
from spatial_trace_runner import store

OUT = model.OUT / "intervention_choice"
CROSSED = model.OUT / "crossed_sensitivity__v1" / "score.json"
DEVELOPMENT = model.OUT / "development_v1"
METHODS = ("average", "gate_only", "full_linear")
DIRECTIONS = {"widen": 1.0, "narrow": -1.0}
STRENGTH = 0.25
PAIRS = 6
PAIR_SEED = 20261202
REPS = 5000
LABEL = ("Development evidence for choosing a fixed-anchor width edit (333 previously used cells, records only). "
         "End-to-end detection evaluation is pending.")
RULE = ("Candidates: donor's measured input-72 change for the recipient's arm, from the first cell of each held-out "
        "image in the recipient's fold, excluding the recipient image; rescaled to RMS = 0.25 x image-weighted median "
        "RMS of measured changes (both arms) on the fold's training images. Pairs: up to 6 distinct unordered donor-image "
        "pairs per recipient window, sampled without replacement from all eligible pairs with "
        "default_rng([20261202, fold, cell index, recipient, arm]). Same pairs for widening and narrowing.")


def rms(a, axes):
    return np.sqrt(np.mean(np.square(a), axis=axes))


def setting():
    _, windows, deltas, widths, ids, cells = load_development()
    cohort = json.loads(COHORT.read_text())["image_ids"]
    if set(cohort) & set(ids.tolist()):
        raise SystemExit("development images overlap the proposed final cohort")
    folds = list(model.fold_indices(ids, 5, model.SEED))
    bank = np.unique(ids, return_index=True)[1]
    return windows, deltas, widths, ids, cells, folds, bank


def draw_pairs(ids, cells, deltas, folds, bank):
    """The frozen candidate rule. Uses only image IDs, fold membership and training-image change sizes."""
    pairs, targets = [], {}
    for fold, (train, test) in enumerate(folds, 1):
        sizes = rms(deltas[train], (2, 3)).reshape(-1, 1)                 # (cells * 2 arms, 1)
        target = STRENGTH * float(model.median(sizes, np.repeat(ids[train], 2))[0])
        targets[fold] = target
        donors = bank[test[bank]]
        for idx in np.flatnonzero(test):
            eligible = [int(ids[k]) for k in donors if ids[k] != ids[idx]]
            options = list(itertools.combinations(eligible, 2))
            for r in range(2):
                for a in range(2):
                    rng = np.random.default_rng([PAIR_SEED, fold, int(idx), r, a])
                    chosen = rng.choice(len(options), size=min(PAIRS, len(options)), replace=False)
                    for c in sorted(chosen):
                        pairs.append(dict(fold=fold, index=int(idx), image_id=int(ids[idx]),
                                          cell=[int(v) for v in cells[idx]], recipient=r, arm=a,
                                          donors=list(options[c])))
    return pairs, targets


def hashes():
    return dict(development=store.shard_hashes(DEVELOPMENT), crossed_sha256=store.sha256(CROSSED),
                cohort_ids_sha256=store.sha256(COHORT))


def freeze(args):
    path = OUT / f"frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    _, deltas, _, ids, cells, folds, bank = setting()
    pairs, targets = draw_pairs(ids, cells, deltas, folds, bank)
    OUT.mkdir(parents=True, exist_ok=True)
    store.write_json(path, dict(rule=RULE, pair_seed=PAIR_SEED, pairs_per_window=PAIRS, strength=STRENGTH,
                                fold_seed=model.SEED, target_rms=targets, n_pairs=len(pairs),
                                recipient_windows=len({(p["index"], p["recipient"], p["arm"]) for p in pairs}),
                                images=len(np.unique(ids)), cells=len(ids), methods=["random", *METHODS],
                                primary="regret in the intended direction; widening and narrowing separately",
                                script_sha256=store.sha256(__file__), label=LABEL,
                                sealed="development cells only; final cohort read as IDs; [4000:5000] not read",
                                pairs=pairs, **hashes()))
    print(f"Froze {len(pairs)} pairs over {len(ids)} cells; target RMS by fold {targets}")


# ------------------------------------------------------------------------------------------------ replay checks
def window_response(head, window, patterns):
    """window (112, 3, 3), patterns (n, 3, 3) -> exact type-5 width change of each input-72 edit, (n,)."""
    x = torch.as_tensor(np.broadcast_to(window, (len(patterns), 112, 3, 3)).copy())
    e = torch.as_tensor(patterns, dtype=torch.float64)[:, None]
    return head.exact(x, e, [72], [WIDTH_ROW]).sum(-1)[:, 0].numpy()


def replay(head, windows, deltas, ids, cells, folds, bank, sens):
    """(1) Recompute the saved crossed rows with the crossed script's own functions. (2) Rebuild the 0.25 rows from this
    script's single-window evaluator: shuffle recipient receives +delta, natural -delta, effect = (CS - S) x (+1, -1)."""
    saved = {(r["image_id"], tuple(r["cell"]), r["scale"]): r for r in json.loads(CROSSED.read_text())["rows"]}
    worst = dict(crossed_exact=0.0, **{f"crossed_{m}": 0.0 for m in METHODS}, single_window_exact=0.0)
    count = 0
    for fold, (train, test) in enumerate(folds, 1):
        donors = bank[test[bank]]
        indices = np.flatnonzero(test)
        for scale in crossed_mod.SCALES:
            result = crossed_mod.crossed(head, windows, deltas, indices, donors, sens[fold], scale)
            for idx, (truth, predictions) in result.items():
                mask = ids[donors] != ids[idx]
                row = saved[int(ids[idx]), tuple(cells[idx]), scale]
                assert row["fold"] == fold and row["donor_ids"] == ids[donors][mask].tolist()
                worst["crossed_exact"] = max(worst["crossed_exact"], float(abs(truth[mask] - row["exact"]).max()))
                for m in METHODS:
                    worst[f"crossed_{m}"] = max(worst[f"crossed_{m}"], float(
                        abs(predictions[m][mask] - np.asarray(row["predictions"][m])).max()))
                if scale != STRENGTH:
                    continue
                d = deltas[donors[mask]] * scale                                   # (k, 2 arms, 3, 3)
                y = np.zeros((len(d), 2, 2))
                for r, sign in enumerate((1.0, -1.0)):
                    for a in range(2):
                        y[:, r, a] = window_response(head, windows[idx, r, a], sign * d[:, a])
                rebuilt = (y[:, :, 1] - y[:, :, 0]) * np.array([1.0, -1.0])
                worst["single_window_exact"] = max(worst["single_window_exact"],
                                                   float(abs(rebuilt - np.asarray(row["exact"])).max()))
                count += 1
    assert count == len(ids)
    return worst


# ------------------------------------------------------------------------------------------------ scoring
def choose(pred, gains, sign):
    """Pick the candidate with the larger predicted gain; exact prediction ties are scored as a random pick."""
    p = sign * np.asarray(pred)
    if p[0] == p[1]:
        return float(gains.mean()), float(p[0]), True
    k = int(np.argmax(p))
    return float(gains[k]), float(p[k]), False


def score_rows(records):
    """Per pair and direction, the outcome fields that get image-bootstrapped."""
    units = {d: [] for d in DIRECTIONS}
    for rec in records:
        y = np.asarray(rec["exact"])
        for direction, sign in DIRECTIONS.items():
            g = sign * y
            best = float(g.max())
            u = dict(image_id=rec["image_id"], best=best, neither_helps=float(best <= 0),
                     both_zero=float(np.all(np.abs(y) < 1e-12)), oracle_success=float(best > 0))
            # random choice
            u["random_regret"] = best - float(g.mean())
            u["random_success"] = float(np.mean(g > 0))
            u["random_harm"] = float(np.mean(g < 0))
            u["random_gain"] = float(g.mean())
            # no-edit comparison baselines
            u["never_edit_regret"] = max(best, 0.0)
            u["random_always_edit_regret_noedit"] = max(best, 0.0) - float(g.mean())
            for m in METHODS:
                outcome, predicted, tie = choose(rec["predictions"][m], g, sign)
                u[f"{m}_regret"] = best - outcome
                u[f"{m}_success"] = float(outcome > 0) if not tie else float(np.mean(g > 0))
                u[f"{m}_harm"] = float(outcome < 0) if not tie else float(np.mean(g < 0))
                u[f"{m}_gain"] = outcome
                u[f"{m}_tie"] = float(tie)
                edit = predicted > 0
                after = outcome if edit else 0.0
                u[f"{m}_noedit_regret"] = max(best, 0.0) - after
                u[f"{m}_noedit_success"] = float(after > 0)
                u[f"{m}_noedit_harm"] = float(after < 0)
                u[f"{m}_noedit_abstain"] = float(not edit)
            for a, b in [(m, "random") for m in METHODS] + [("gate_only", "average"), ("full_linear", "gate_only")]:
                for f in ("regret", "success"):
                    u[f"{a}_minus_{b}_{f}"] = u[f"{a}_{f}"] - u[f"{b}_{f}"]
            for a, b in [(m, "never_edit") for m in METHODS] + [("gate_only", "average"), ("full_linear", "gate_only")]:
                left = u[f"{a}_noedit_regret"]
                right = u["never_edit_regret"] if b == "never_edit" else u[f"{b}_noedit_regret"]
                u[f"{a}_minus_{b}_noedit_regret"] = left - right
            units[direction].append(u)
    return units


def summarize_all(units):
    out = {}
    for direction, us in units.items():
        fields = [k for k in us[0] if k != "image_id"]
        out[direction] = {k: summarize(us, k, REPS, model.SEED) for k in fields}
        failed = [u for u in us if u["neither_helps"]]
        out[direction]["neither_helps_subset"] = dict(
            pairs=len(failed), images=len({u["image_id"] for u in failed}),
            both_exactly_zero=int(sum(u["both_zero"] for u in failed)),
            **{f"{m}_noedit_abstain": float(np.mean([u[f"{m}_noedit_abstain"] for u in failed])) if failed else None
               for m in METHODS},
            **{f"{m}_noedit_harm": float(np.mean([u[f"{m}_noedit_harm"] for u in failed])) if failed else None
               for m in METHODS})
    return out


def failure_examples(records, direction, sign, n=8):
    rows = []
    for rec in records:
        g = sign * np.asarray(rec["exact"])
        if g.max() <= 0:
            rows.append((float(g.max()), rec))
    rows.sort(key=lambda t: t[0])
    return [dict(image_id=r["image_id"], cell=r["cell"], recipient=("shuf", "nat")[r["recipient"]],
                 arm=("S", "CS")[r["arm"]], donors=r["donors"], exact=r["exact"],
                 predictions={m: r["predictions"][m] for m in METHODS},
                 shortlist_gates_open=r["gates_open"]) for _, r in rows[:n]]


def run(args):
    root = OUT / f"run__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    frozen_path = Path(args.frozen)
    frozen = json.loads(frozen_path.read_text())
    windows, deltas, widths, ids, cells, folds, bank = setting()
    if hashes() != {k: frozen[k] for k in ("development", "crossed_sha256", "cohort_ids_sha256")}:
        raise SystemExit("development records, crossed bank or cohort list changed since freeze")
    pairs, targets = draw_pairs(ids, cells, deltas, folds, bank)
    if pairs != frozen["pairs"] or {str(k): v for k, v in targets.items()} != frozen["target_rms"]:
        raise SystemExit("the candidate rule no longer reproduces the frozen pairs")
    torch.set_num_threads(2)
    head = LocalHead()
    full, short, gates, slopes = crossed_mod.states(head, windows)
    sens = {}
    for fold, (train, test) in enumerate(folds, 1):
        sens[fold] = crossed_mod.fold_models(head, full, short, gates, slopes, ids, train, test)
    checks = replay(head, windows, deltas, ids, cells, folds, bank, sens)
    assert max(checks.values()) < 1e-5, checks
    print(f"Replay against the saved crossed results passed: {checks}", flush=True)
    position = {}
    for fold, (_, test) in enumerate(folds, 1):
        for n, idx in enumerate(np.flatnonzero(test)):
            position[int(idx)] = (fold, n)
    image_bank = {int(ids[k]): int(k) for k in bank}
    records = []
    for p in frozen["pairs"]:
        idx, r, a = p["index"], p["recipient"], p["arm"]
        fold, n = position[idx]
        assert fold == p["fold"]
        patterns = deltas[[image_bank[i] for i in p["donors"]], a]                     # (2, 3, 3)
        sizes = rms(patterns, (1, 2))
        patterns = patterns * (targets[fold] / sizes)[:, None, None]
        exact = window_response(head, windows[idx, r, a], patterns)
        preds = {m: (sens[fold][m][n, r, a] @ patterns.reshape(2, 9).T).tolist() for m in METHODS}
        records.append(dict(**{k: p[k] for k in ("fold", "image_id", "cell", "recipient", "arm", "donors")},
                            donor_rms=sizes.tolist(), candidate_rms=float(targets[fold]), exact=exact.tolist(),
                            predictions=preds, gates_open=int(gates[idx, r, a].sum())))
    units = score_rows(records)
    scores = summarize_all(units)
    examples = {d: failure_examples(records, d, s) for d, s in DIRECTIONS.items()}
    root.mkdir(parents=True)
    result = dict(label=LABEL, frozen=store.rel(frozen_path), frozen_sha256=store.sha256(frozen_path),
                  script_sha256=store.sha256(__file__), images=len(np.unique(ids)), cells=len(ids),
                  pairs=len(records), replay=checks, scores=scores, failure_examples=examples, **hashes())
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, records=records))
    (root / "report.md").write_text(report(result, frozen))
    for d in DIRECTIONS:
        print(d, {k: round(v["mean"], 5) for k, v in scores[d].items()
                  if isinstance(v, dict) and "mean" in v and "_minus_" not in k})


# ------------------------------------------------------------------------------------------------ report
def fmt(s, pct=False, signed=False):
    if pct:
        f = "{:+.1f}%" if signed else "{:.1f}%"
        val = lambda v: f.format(100 * v)
    else:
        f = "{:+.4f}" if signed else "{:.4f}"
        val = lambda v: f.format(v)
    ci = s.get("ci95")
    return val(s["mean"]) + (f" [{val(ci[0])}, {val(ci[1])}]" if ci else "")


def report(r, frozen):
    lines = ["# Input-72 intervention choice at the fixed type-5 anchor", "", f"**{LABEL}**", "",
             f"{r['pairs']:,} frozen candidate pairs over {r['cells']} cells (four recipient windows each) in "
             f"{r['images']} images. Each pair offers two input-72 patterns from other held-out donor images, rescaled "
             f"to the same RMS (a quarter of the training-fold median change: "
             f"{', '.join(f'{v:.3f}' for v in frozen['target_rms'].values())} by fold). "
             "Responses are exact changes in the type-5 width offset from the local float64 head. Intervals resample "
             "recipient images and are conditional on the fixed donor bank. The pairs, scale and seed were frozen "
             f"before scoring ([frozen manifest](../{Path(r['frozen']).name})). The final cohort "
             "was read only as an ID list, and [4000:5000] was not read.", "",
             "Replay against the saved crossed results (max abs difference): " +
             ", ".join(f"{k} {v:.1e}" for k, v in r["replay"].items()) + ". The run regenerated the frozen pairs "
             "from the rule and confirmed they were identical before computing any choice response.", "",
             "Reading notes:", "",
             "- With two candidates and linear predictors, picking the better edit for widening is the same event as "
             "picking the better edit for narrowing, so regret is identical in both directions by construction. The "
             "directions differ in whether the chosen edit moves width the intended way, and in the no-edit comparison.",
             f"- `gate_only` predicts zero for both candidates when all eight shortlist gates are closed. That happened "
             f"in {100 * r['scores']['widen']['gate_only_tie']['mean']:.1f}% of pairs (image-weighted). Those pairs "
             "are scored as a random pick, and the no-edit variant declines them.",
             "- Regret is in encoded type-5 width units. A pair's regret is the absolute difference between its "
             "candidates when the method picks the worse one, and zero otherwise.", ""]
    for direction in DIRECTIONS:
        s = r["scores"][direction]
        lines += [f"## {direction.capitalize()}", "",
                  "| Choice | Regret (primary) | Moves width as intended | Moves width the wrong way |",
                  "|---|---:|---:|---:|"]
        for m in ("random", *METHODS):
            lines.append(f"| {m} | {fmt(s[m + '_regret'])} | {fmt(s[m + '_success'], pct=True)} | "
                         f"{fmt(s[m + '_harm'], pct=True)} |")
        lines.append(f"| better candidate (oracle) | 0 | {fmt(s['oracle_success'], pct=True)} | — |")
        lines += ["", "| Paired difference | Regret | Moves as intended |", "|---|---:|---:|"]
        for a, b in [(m, "random") for m in METHODS] + [("gate_only", "average"), ("full_linear", "gate_only")]:
            lines.append(f"| {a} − {b} | {fmt(s[f'{a}_minus_{b}_regret'], signed=True)} | "
                         f"{fmt(s[f'{a}_minus_{b}_success'], pct=True, signed=True)} |")
        lines += ["", "With a no-edit option (edit only when the chosen candidate is predicted to help). Regret is "
                  "measured against the best of the two candidates and no edit.", "",
                  "| Policy | Regret | Moves as intended | Moves the wrong way | Declines |", "|---|---:|---:|---:|---:|",
                  f"| never edit | {fmt(s['never_edit_regret'])} | 0% | 0% | 100% |",
                  f"| random, always edit | {fmt(s['random_always_edit_regret_noedit'])} | "
                  f"{fmt(s['random_success'], pct=True)} | {fmt(s['random_harm'], pct=True)} | 0% |"]
        for m in METHODS:
            lines.append(f"| {m} | {fmt(s[m + '_noedit_regret'])} | {fmt(s[m + '_noedit_success'], pct=True)} | "
                         f"{fmt(s[m + '_noedit_harm'], pct=True)} | {fmt(s[m + '_noedit_abstain'], pct=True)} |")
        lines += ["", "| Paired difference (no-edit option) | Regret |", "|---|---:|"]
        for a, b in [(m, "never_edit") for m in METHODS] + [("gate_only", "average"), ("full_linear", "gate_only")]:
            lines.append(f"| {a} − {b} | {fmt(s[f'{a}_minus_{b}_noedit_regret'], signed=True)} |")
        f = s["neither_helps_subset"]
        lines += ["", f"**Neither candidate helps** in {fmt(s['neither_helps'], pct=True)} of pairs "
                  f"(image-weighted): {f['pairs']:,} pairs in {f['images']} images, {f['both_exactly_zero']:,} with "
                  "both responses exactly zero. On these pairs the no-edit variants declined "
                  + ", ".join(f"{m} {100 * f[m + '_noedit_abstain']:.1f}%" for m in METHODS)
                  + " and moved width the wrong way "
                  + ", ".join(f"{m} {100 * f[m + '_noedit_harm']:.1f}%" for m in METHODS) + ".", "",
                  "Most adverse examples (signed responses; open shortlist gates out of eight):", "",
                  "| Image | Cell | Recipient/arm | Donors | Exact | full_linear | gate_only | Open gates |",
                  "|---|---|---|---|---|---|---|---:|"]
        for e in r["failure_examples"][direction]:
            lines.append(f"| {e['image_id']} | {tuple(e['cell'])} | {e['recipient']}/{e['arm']} | {e['donors']} | "
                         f"{', '.join(f'{v:+.4f}' for v in e['exact'])} | "
                         f"{', '.join(f'{v:+.4f}' for v in e['predictions']['full_linear'])} | "
                         f"{', '.join(f'{v:+.4f}' for v in e['predictions']['gate_only'])} | "
                         f"{e['shortlist_gates_open']} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--tag", required=True)
    r = sub.add_parser("run")
    r.add_argument("--frozen", required=True)
    r.add_argument("--tag", required=True)
    args = ap.parse_args()
    freeze(args) if args.cmd == "freeze" else run(args)


if __name__ == "__main__":
    main()
