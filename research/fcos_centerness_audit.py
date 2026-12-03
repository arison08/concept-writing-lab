"""Centerness versus person-logit swaps at aligned FCOS candidate cells (saved records only).

Retrospective analysis of previously scored images. Source: the locked native scale × translation sweep
(`fcos_scale_shift_eval/evaluation__v1`). At each of the nine offsets the 1.00x and 1.20x renders share the identical
canvas, padded grid and anchors, so a cell (level, loc) is the same anchor in both. A candidate is a cell stored in the
recipient arm (its fixed member cells, mapped member cells, neighbourhood-best cell and target winner) whose key is
also stored in the donor arm at the same offset; only such cells have both scales' person logit and centerness, so
the join is exact. Recipient cells without a stored donor counterpart are counted as coverage gaps.

For each candidate the four combinations of (person logit, centerness logit) are scored with the FCOS engine formula
score = sqrt(sigmoid(logit) * sigmoid(ctr)), holding the recipient box (and its IoU with the recipient-frame target)
fixed:

    base        recipient logit, recipient centerness
    ctr_swap    recipient logit, donor centerness
    logit_swap  donor logit,     recipient centerness
    both        donor logit,     donor centerness

Among localized candidates (recipient IoU >= 0.50) the runner records which swaps move the score across 0.50 (score
>= 0.50 counts as above): upward for candidates below 0.50, downward for those at or above it. Directions: recipient
1.00x with donor 1.20x, and the reverse. These are candidate outcomes only: top-k, NMS, the detection cap and
assignment are not replayed, so a crossing is not a detection rescue.

References and checks: stored scores reproduce the formula; duplicated cells within an arm agree; logits at keys in
the route-gap trace (`fcos_fpn_route_gap_eval/trace__v1`) equal the joined values; and for the 22 residual-miss cases
the residual replay (`fcos_residual_replay/v1`, full-support recipient and donor values) matches every shared cell,
and shows how much of its localized support the saved records cover.

Stages:  test   synthetic fixtures (no records)
         run    records-only analysis under a fresh tag
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import fcos_aug_pilot as pilot
import fcos_scale_shift_grid as ssg
from phase_engine.store import digest_of_shards

OUT = pilot.REPO / "research/audit/fcos_centerness_audit"
NATIVE = pilot.REPO / "research/audit/fcos_scale_shift_eval/evaluation__v1"
ROUTE = pilot.REPO / "research/audit/fcos_fpn_route_gap_eval/trace__v1"
RESIDUAL = pilot.REPO / "research/audit/fcos_residual_replay/v1"
LABEL = "Retrospective analysis of previously scored images"
OP, IOU = 0.50, 0.50
COHORTS = ("resize_only", "neither")
DIRECTIONS = ("1.00x", "1.20x")           # recipient scale; the donor is the other scale at the same offset
SWAPS = ("ctr_swap", "logit_swap", "both")
SOURCES = ("fixed", "mapped", "nbhd_best", "winner")
SCORE_TOL = 1e-6
BOOT, SEED = 5000, 17


def sigmoid(z):
    return 0.5 * (1.0 + math.tanh(0.5 * z))


def engine(logit, ctr):
    return math.sqrt(sigmoid(logit) * sigmoid(ctr))


# ------------------------------------------------------------------------------------------------ join
def stored_cells(arm, checks):
    """All cells saved for one arm, keyed by (level, loc); duplicates must agree exactly."""
    out = {}
    entries = [("fixed", e) for e in arm["fixed"]] + [("mapped", e) for e in arm["mapped"]]
    if (arm.get("nbhd") or {}).get("best"):
        entries.append(("nbhd_best", arm["nbhd"]["best"]))
    if arm.get("winner"):
        entries.append(("winner", arm["winner"]))
    for src, e in entries:
        key = (e["level"], e["loc"])
        val = {k: e[k] for k in ("logit", "ctr", "iou", "score")}
        if abs(engine(val["logit"], val["ctr"]) - val["score"]) > SCORE_TOL:
            raise RuntimeError(f"Stored score does not follow the engine formula at {key}")
        checks["stored_scores_checked"] += 1
        if key in out:
            if {k: out[key][k] for k in val} != val:
                raise RuntimeError(f"Duplicated cell disagrees within an arm at {key}")
            out[key]["sources"].add(src)
        else:
            out[key] = {**val, "sources": {src}}
    return out


def combos(r, d):
    return {"base": engine(r["logit"], r["ctr"]), "ctr_swap": engine(r["logit"], d["ctr"]),
            "logit_swap": engine(d["logit"], r["ctr"]), "both": engine(d["logit"], d["ctr"])}


def join(native_dir=NATIVE):
    ids = json.loads((native_dir / "manifest.json").read_text())["image_ids"]
    rows, gaps, checks = [], Counter(), Counter()
    n = len(ssg.SHIFTS)
    for iid in ids:
        for p in pilot.read_gz(native_dir / "shards" / f"image_{iid}.json.gz")["persons"]:
            if not p["eligible"]:
                checks[f"ineligible_{p['outcome']}"] += 1
                continue
            if p["outcome"] not in COHORTS:
                raise RuntimeError(f"Unexpected cohort {p['outcome']}")
            for t, (dx, dy) in enumerate(ssg.SHIFTS):
                small, large = p["arms"][t], p["arms"][n + t]
                if small["arm"] != [1.0, dx, dy] or large["arm"] != [ssg.SCALES[1], dx, dy]:
                    raise RuntimeError("Arm order differs from the scale × translation layout")
                cells = {"1.00x": stored_cells(small, checks), "1.20x": stored_cells(large, checks)}
                for direction in DIRECTIONS:
                    rc, dc = cells[direction], cells["1.20x" if direction == "1.00x" else "1.00x"]
                    for key, r in sorted(rc.items()):
                        g = (p["outcome"], direction, f"P{key[0] + 3}")
                        gaps[g + ("stored",)] += 1
                        d = dc.get(key)
                        if d is None:
                            gaps[g + ("unjoined",)] += 1
                            gaps[g + ("unjoined_localized",)] += r["iou"] >= IOU
                            continue
                        gaps[g + ("joined",)] += 1
                        rows.append({"image_id": iid, "ann_id": p["ann_id"], "cohort": p["outcome"], "dx": dx,
                                     "dy": dy, "direction": direction, "level": key[0], "loc": key[1],
                                     "sources": "+".join(s for s in SOURCES if s in r["sources"]),
                                     "donor_sources": "+".join(s for s in SOURCES if s in d["sources"]),
                                     "iou": r["iou"], "r_logit": r["logit"], "r_ctr": r["ctr"],
                                     "d_logit": d["logit"], "d_ctr": d["ctr"], **combos(r, d)})
    return ids, rows, gaps, checks


# ------------------------------------------------------------------------------------------------ crossings
def crossing(row):
    """None if not localized; otherwise the sense and which swaps cross 0.50."""
    if row["iou"] < IOU:
        return None
    up = row["base"] < OP
    flags = {s: (row[s] >= OP) if up else (row[s] < OP) for s in SWAPS}
    return {"sense": "up" if up else "down", **flags,
            "pattern": "+".join(s for s in SWAPS if flags[s]) or "none"}


def tally(rows):
    c = Counter()
    for r in rows:
        x = crossing(r)
        if x is None:
            continue
        s = x["sense"]
        c[f"{s}_n"] += 1
        for k in SWAPS:
            c[f"{s}_{k}"] += x[k]
        c[f"{s}_only_both"] += x["both"] and not x["ctr_swap"] and not x["logit_swap"]
        c[f"{s}_ctr_not_logit"] += x["ctr_swap"] and not x["logit_swap"]
        c[f"{s}_logit_not_ctr"] += x["logit_swap"] and not x["ctr_swap"]
        c[f"{s}_single_without_both"] += (x["ctr_swap"] or x["logit_swap"]) and not x["both"]
        c[f"{s}_pattern|{x['pattern']}"] += 1
    return c


FRACTIONS = ("ctr_swap", "logit_swap", "both", "ctr_not_logit", "logit_not_ctr", "only_both")


def bootstrap(rows, ids):
    """Fractions of localized candidates crossing, per sense, with 95% percentile image-bootstrap intervals."""
    index = {i: j for j, i in enumerate(ids)}
    by_image = np.zeros((len(ids), 2, 1 + len(FRACTIONS)))
    for r in rows:
        x = crossing(r)
        if x is None:
            continue
        s = 0 if x["sense"] == "up" else 1
        t = tally([r])
        sense = x["sense"]
        by_image[index[r["image_id"]], s] += [1] + [t[f"{sense}_{k}"] for k in FRACTIONS]
    idx = np.random.default_rng(SEED).integers(0, len(ids), (BOOT, len(ids)))
    out = {}
    for s, sense in enumerate(("up", "down")):
        tot = by_image[:, s].sum(0)
        boot = by_image[idx, s].sum(1)
        res = {"n": int(tot[0]), "images": int((by_image[:, s, 0] > 0).sum())}
        for j, k in enumerate(FRACTIONS, 1):
            if not tot[0]:
                res[k] = None
                continue
            frac = boot[:, j] / np.where(boot[:, 0] > 0, boot[:, 0], np.nan)
            lo, hi = np.nanpercentile(frac, [2.5, 97.5])
            res[k] = {"count": int(tot[j]), "fraction": float(tot[j] / tot[0]), "ci95": [float(lo), float(hi)]}
        out[sense] = res
    return out


# ------------------------------------------------------------------------------------------------ references
def route_check(rows, checks, route_dir=ROUTE):
    """Route-gap trace logits (native, both directions, three offsets) against the joined values."""
    joined = {(r["image_id"], r["ann_id"], r["dx"], r["dy"], r["direction"], r["level"], r["loc"]): r for r in rows}
    for iid in json.loads((route_dir / "manifest.json").read_text())["image_ids"]:
        for row in pilot.read_gz(route_dir / "shards" / f"image_{iid}.json.gz")["rows"]:
            direction = "1.00x" if row["side"] == "small" else "1.20x"
            for (l, loc), rl, dl in zip(row["keys"], row["recipient"], row["donor"], strict=True):
                j = joined.get((iid, row["ann_id"], row["dx"], row["dy"], direction, l, loc))
                checks["route_keys"] += 1
                if j is None:
                    continue
                checks["route_keys_joined"] += 1
                if (j["r_logit"], j["d_logit"]) != (rl, dl):
                    raise RuntimeError(f"Route-gap logits differ from the joined records at {iid}/{row['ann_id']}")


def residual_reference(rows, checks, residual_dir=RESIDUAL):
    """Cross-check and coverage against the 22-case residual replay (1.00x recipient, expanded support)."""
    joined = defaultdict(dict)
    for r in rows:
        if r["direction"] == "1.00x":
            joined[f"{r['image_id']}/{r['ann_id']}/{r['dx']:+d},{r['dy']:+d}"][(r["level"], r["loc"])] = r
    cand = defaultdict(lambda: defaultdict(dict))
    with open(residual_dir / "candidates.csv", newline="") as fh:
        for c in csv.DictReader(fh):
            if c["set"] == "candidates" and c["arm"] in ("recipient", "exp_logit_ctr"):
                cand[c["case"]][(int(c["level"]), int(c["loc"]))][c["arm"]] = c
    verdicts = defaultdict(dict)
    with open(residual_dir / "cases.csv", newline="") as fh:
        for c in csv.DictReader(fh):
            verdicts[c["case"]][c["arm"]] = c["verdict"]
    groups = {c: g for c, g in json.loads((residual_dir / "manifest.json").read_text())["cases"]}
    table = []
    for case in sorted(cand, key=lambda c: (groups[c], c)):
        full = [dict(r=v["recipient"], d=v["exp_logit_ctr"], key=k) for k, v in cand[case].items()]
        sub = joined.get(case, {})
        res_rows = []
        for f in full:
            r = {"logit": float(f["r"]["person_logit"]), "ctr": float(f["r"]["ctr_logit"])}
            d = {"logit": float(f["d"]["person_logit"]), "ctr": float(f["d"]["ctr_logit"])}
            iou = float(f["r"]["iou_target"])
            if abs(iou - float(f["d"]["iou_target"])) > 0:
                raise RuntimeError("Residual donor arm changed recipient box IoU")
            row = {"iou": iou, **combos(r, d)}
            res_rows.append(row)
            j = sub.get(f["key"])
            if j is not None:
                checks["residual_shared_cells"] += 1
                same = (j["r_logit"], j["r_ctr"], j["d_logit"], j["d_ctr"]) == (r["logit"], r["ctr"], d["logit"], d["ctr"])
                if not same or abs(j["iou"] - iou) > 1e-9:
                    raise RuntimeError(f"Residual replay values differ from the joined records in {case}")
        t_full, t_join = tally(res_rows), tally(sub.values())
        table.append({"case": case, "group": groups[case],
                      "localized_full": sum(r["iou"] >= IOU for r in res_rows),
                      "localized_joined": sum(r["iou"] >= IOU for r in sub.values()),
                      "localized_full_in_join": sum(r["iou"] >= IOU for k, r in zip(cand[case], res_rows) if k in sub),
                      **{f"full_up_{s}": t_full[f"up_{s}"] for s in SWAPS},
                      **{f"joined_up_{s}": t_join[f"up_{s}"] for s in SWAPS},
                      "detection_exp_logit": verdicts[case]["exp_logit"],
                      "detection_exp_logit_ctr": verdicts[case]["exp_logit_ctr"]})
    checks["residual_cases"] = len(table)
    return table


# ------------------------------------------------------------------------------------------------ report
def summarize(ids, rows, gaps, checks):
    res = {"label": LABEL, "unit": "candidate cells (person × offset × direction × cell)",
           "images": len(ids), "groups": {}, "by_offset": {}, "coverage": {}, "sources": {}, "checks": dict(checks)}
    for cohort in COHORTS:
        for direction in DIRECTIONS:
            sub = [r for r in rows if r["cohort"] == cohort and r["direction"] == direction]
            t = tally(sub)
            res["groups"][f"{cohort}|{direction}"] = {
                "people": len({(r["image_id"], r["ann_id"]) for r in sub}),
                "candidates": len(sub), "localized": t["up_n"] + t["down_n"],
                "tally": dict(sorted(t.items())), "intervals": bootstrap(sub, ids)}
            for dx, dy in ssg.SHIFTS:
                o = tally([r for r in sub if (r["dx"], r["dy"]) == (dx, dy)])
                res["by_offset"][f"{cohort}|{direction}|{dx:+d},{dy:+d}"] = {
                    k: o[k] for k in ("up_n", "up_ctr_swap", "up_logit_swap", "up_both",
                                      "down_n", "down_ctr_swap", "down_logit_swap", "down_both")}
            res["sources"][f"{cohort}|{direction}"] = dict(Counter(r["sources"] for r in sub))
    cov = defaultdict(Counter)
    for (cohort, direction, level, kind), v in gaps.items():
        cov[f"{cohort}|{direction}|{level}"][kind] += v
    res["coverage"] = {k: dict(v) for k, v in sorted(cov.items())}
    return res


def fmt_ci(x):
    if x is None:
        return "—"
    return f"{x['count']} ({x['fraction']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}])"


def write_report(out, res, table):
    L = [f"# FCOS centerness versus person-logit swaps at aligned candidate cells", "",
         f"**{LABEL}.** Records only (native scale × translation sweep, 300 registered images; cohorts selected using "
         "the related resize outcome). Each candidate is a cell stored in both the recipient and donor arm at the same "
         "offset and grid; the recipient box and its IoU with the recipient-frame target are fixed. Score = "
         "sqrt(sigmoid(logit) · sigmoid(ctr)); ≥ 0.50 counts as above. **Crossings are candidate outcomes**: top-k, NMS, "
         "the cap and assignment are not replayed, so a crossing is not a detection rescue. Intervals: 95% percentile "
         f"bootstrap over the {res['images']} images ({BOOT} draws, seed {SEED}); fractions are of localized candidates "
         "(recipient IoU ≥ 0.50) in that sense.", "",
         "## Crossings among localized candidates", "",
         "Up = recipient score < 0.50, counted if the swap reaches ≥ 0.50. Down = recipient ≥ 0.50, counted if the swap "
         "falls below. `ctr not logit` = centerness swap alone crosses and logit swap alone does not; `only both` = "
         "neither single swap crosses but the joint swap does.", "",
         "| Cohort | Recipient | Sense | Localized | Ctr swap | Logit swap | Both | Ctr not logit | Logit not ctr | Only both |",
         "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, g in res["groups"].items():
        cohort, direction = key.split("|")
        for sense in ("up", "down"):
            b = g["intervals"][sense]
            L.append(f"| {cohort} | {direction} | {sense} | {b['n']} ({b['images']} images) | "
                     + " | ".join(fmt_ci(b[k]) for k in FRACTIONS) + " |")
    L += ["", "Full crossing patterns (which of ctr_swap, logit_swap, both cross):", ""]
    for key, g in res["groups"].items():
        pats = {k.split("|", 1)[1] + f" ({k.split('_')[0]})": v for k, v in g["tally"].items() if "_pattern|" in k}
        L.append(f"- {key}: `{json.dumps(pats)}`")
    L += ["", "## By offset (counts, up and down)", "",
          "| Cohort | Recipient | dx,dy | Up n | Up ctr | Up logit | Up both | Down n | Down ctr | Down logit | Down both |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, o in res["by_offset"].items():
        L.append(f"| {' | '.join(key.split('|'))} | " + " | ".join(str(v) for v in o.values()) + " |")
    L += ["", "## Coverage of the exact join", "",
          "Recipient-arm stored cells (fixed members, mapped members, neighbourhood best, winner) and how many have a "
          "stored donor counterpart at the same key. Unjoined cells cannot be scored from saved records.", "",
          "| Cohort | Recipient | Level | Stored | Joined | Unjoined | Unjoined localized |",
          "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for key, c in res["coverage"].items():
        L.append(f"| {' | '.join(key.split('|'))} | {c.get('stored', 0)} | {c.get('joined', 0)} | "
                 f"{c.get('unjoined', 0)} | {c.get('unjoined_localized', 0)} |")
    L += ["", "Joined candidates by recipient-cell source: " + "; ".join(
        f"{k} `{json.dumps(v)}`" for k, v in res["sources"].items()) + ".", "",
          "## Reference: the 22 residual-miss person-offset cases (1.00x recipient)", "",
          "The residual replay stores recipient and donor values on its full expanded support (original P3/P4 cells "
          "plus the donor winner, 3×3 dilation). `Full` counts use that support; `joined` counts use only cells the "
          "saved sweep records. Detection verdicts are the replay's full postprocessing outcomes for donor logits "
          "(`exp_logit`) and donor logits plus centerness (`exp_logit_ctr`), with recipient boxes.", "",
          "| Case | Group | Localized full / joined / full∩joined | Up: ctr, logit, both (full) | "
          "Up: ctr, logit, both (joined) | Detection, logit | Detection, logit+ctr |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for t in table:
        L.append(f"| {t['case']} | {t['group']} | {t['localized_full']} / {t['localized_joined']} / "
                 f"{t['localized_full_in_join']} | {t['full_up_ctr_swap']}, {t['full_up_logit_swap']}, "
                 f"{t['full_up_both']} | {t['joined_up_ctr_swap']}, {t['joined_up_logit_swap']}, "
                 f"{t['joined_up_both']} | {t['detection_exp_logit']} | {t['detection_exp_logit_ctr']} |")
    L += ["", "## Checks", "", f"`{json.dumps(res['checks'])}`", "",
          f"Stored scores reproduce the engine formula within {SCORE_TOL:g}; duplicated cells within an arm agree "
          "exactly; route-gap trace logits equal the joined logits at every shared key; residual-replay recipient and "
          "donor logits and centerness equal the joined values at every shared cell (IoU within 1e-9). The donor "
          "centerness is the donor render's value at the same anchor; the 1.20x donor describes the zoomed person, "
          "so its centerness is computed for a different box than the recipient's."]
    (out / "report.md").write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ tests
def fixtures():
    assert abs(engine(0.0, 0.0) - 0.5) < 1e-15
    # Hand case: recipient (logit 0, ctr -1) -> base 0.5*sqrt(sigmoid(-1)) < 0.5; donor ctr +3 lifts it.
    r, d = {"logit": 0.0, "ctr": -1.0}, {"logit": -0.5, "ctr": 3.0}
    c = combos(r, d)
    assert c["base"] < OP and c["ctr_swap"] >= OP and c["logit_swap"] < OP
    row = {"iou": 0.6, **c}
    x = crossing(row)
    assert x["sense"] == "up" and x["ctr_swap"] and not x["logit_swap"] and x["pattern"].startswith("ctr_swap")
    assert crossing({**row, "iou": 0.49}) is None
    # Only the joint swap crosses.
    c2 = combos({"logit": -0.3, "ctr": -0.3}, {"logit": 0.3, "ctr": 0.3})
    x2 = crossing({"iou": 0.7, **c2})
    assert x2["pattern"] == "both" and tally([{"iou": 0.7, **c2}])["up_only_both"] == 1
    # Down sense: a recipient above 0.50 that falls with the donor logit.
    c3 = combos({"logit": 2.0, "ctr": 0.5}, {"logit": -2.0, "ctr": 0.5})
    x3 = crossing({"iou": 0.8, **c3})
    assert x3["sense"] == "down" and x3["logit_swap"] and not x3["ctr_swap"]
    # Duplicate disagreement and formula violation are refused.
    ok = {"level": 0, "loc": 1, "logit": 0.0, "ctr": 0.0, "iou": 0.5, "score": 0.5}
    arm = {"fixed": [ok], "mapped": [dict(ok, iou=0.6)], "nbhd": {"best": None}, "winner": None}
    for bad in (arm, {"fixed": [dict(ok, score=0.6)], "mapped": [], "nbhd": {}, "winner": None}):
        try:
            stored_cells(bad, Counter())
            raise AssertionError("bad arm accepted")
        except RuntimeError:
            pass
    cells = stored_cells({"fixed": [ok], "mapped": [ok], "nbhd": {"best": ok}, "winner": None}, Counter())
    assert cells[(0, 1)]["sources"] == {"fixed", "mapped", "nbhd_best"}
    # Bootstrap: two images, one crossing each; degenerate interval when every image agrees.
    rows = [{"image_id": i, "iou": 0.7, **c} for i in (1, 2)]
    b = bootstrap(rows, [1, 2])
    assert b["up"]["n"] == 2 and b["up"]["ctr_swap"]["fraction"] == 1.0 and b["up"]["ctr_swap"]["ci95"] == [1.0, 1.0]
    return "pass"


# ------------------------------------------------------------------------------------------------ main
def pins(d):
    out = {"path": pilot.rel(d), "manifest_sha256": pilot.sha(d / "manifest.json")}
    if (d / "score.json").exists():
        out["score_sha256"] = pilot.sha(d / "score.json")
    if (d / "shards").exists():
        out["shards_sha256"] = digest_of_shards(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("test", "run"))
    ap.add_argument("--tag")
    args = ap.parse_args()
    if args.stage == "test":
        print(json.dumps({"fixtures": fixtures()}))
        return
    if not args.tag:
        raise SystemExit("--tag is required")
    out = OUT / args.tag
    if out.exists():
        raise SystemExit(f"{pilot.rel(out)} exists; use a fresh --tag")
    if not (RESIDUAL / "score.json").exists():
        raise SystemExit("The residual replay reference is incomplete")
    ids, rows, gaps, checks = join()
    route_check(rows, checks)
    table = residual_reference(rows, checks)
    res = summarize(ids, rows, gaps, checks)
    out.mkdir(parents=True)
    man = {"label": LABEL, "threshold": OP, "localized_iou": IOU, "swaps": list(SWAPS), "directions": list(DIRECTIONS),
           "offsets": [list(s) for s in ssg.SHIFTS], "bootstrap": {"samples": BOOT, "seed": SEED, "unit": "image"},
           "sources": {"native_sweep": pins(NATIVE), "route_gap_trace": pins(ROUTE), "residual_replay": pins(RESIDUAL)},
           "code_sha256": {pilot.rel(Path(__file__)): pilot.sha(Path(__file__)),
                           pilot.rel(Path(ssg.__file__)): pilot.sha(Path(ssg.__file__))},
           "images_opened": 0}
    pilot.write_new(out / "manifest.json", man)
    write_report(out, res, table)
    with gzip.GzipFile(out / "candidates.csv.gz", "wb", mtime=0) as fh:
        text = io.StringIO()
        w = csv.DictWriter(text, list(rows[0]) + ["sense", "pattern"])
        w.writeheader()
        for r in rows:
            x = crossing(r) or {"sense": "not_localized", "pattern": ""}
            w.writerow({**r, "sense": x["sense"], "pattern": x["pattern"]})
        fh.write(text.getvalue().encode())
    pilot.write_new(out / "score.json", {**res, "residual_reference": table, "manifest_sha256": pilot.sha(out / "manifest.json"),
                                         "candidates_sha256": hashlib.sha256((out / "candidates.csv.gz").read_bytes()).hexdigest()})
    print(f"Saved {pilot.rel(out / 'report.md')}", flush=True)


if __name__ == "__main__":
    main()
