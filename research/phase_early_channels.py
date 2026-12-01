"""Restore the stem Hardswish or block 1 depthwise ReLU at a few channels and predict channel 229's gate.

Two intervention sites. Each starts from the superposition of isolated responses, S = A + B - C, and runs the real
detector downstream to channel 229's pre-ReLU6 gate at the fixed cell:

  stem    The post-Hardswish stem state is the sum of isolated post-Hardswish maps. Selected channels instead take
          Hardswish(sum of isolated pre-activations). Block 1 onward runs unchanged.
  block1  The stem stays additive. Block 1's depthwise output is the sum of isolated depthwise outputs; selected
          channels instead take the depthwise ReLU of the summed stem state. Then the pointwise projection, the
          residual (the summed stem state) and block 2 onward run unchanged.

The empty set is additivity at the site. All 16 channels reproduce phase_early_replay.py exactly: the stem site then
equals superposition before the stem Hardswish, and the block 1 site equals the exact block 1 on the additive stem.
Predictions use the control and isolated arms only. Joint gates are targets: saved ones for the discovery and prior
validation records, and for the new stripe pair they are measured after each cell's predictions are sealed to disk.

Commands (fish, from the repository root):
  smoke     engineering checks on two discovery images at one cell with the full 50-condition grid
  nominate  discovery images: singles, random sets and full restoration, then a frozen ranking, then ranked sets
  freeze    pin code, protocol, ranking, set draws, decision rule and image ids; verify exposure and clip bounds
  measure   --stimulus prior: replay the scored 32/16 px validation records; --stimulus new: measure 24/48 px
  score     image-weighted phase MSE, R², gain fractions and paired image-bootstrap intervals
"""
import argparse
import copy
import datetime
import json
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

from phase_block2 import superpose
from phase_engine import score, store
from phase_engine.device import backend, make_detector
from phase_engine.stimuli import TwoGrating, conditions
from phase_engine.taps import Capture, downstream, hooks_left

PROTOCOL = store.RESEARCH / "phase_protocols" / "phase_early_channels.toml"
SCRIPT = Path(__file__).resolve()
SITES = ("stem", "block1")
PREFIX = "phase_early_channels"
GATE = "g229_pre"


# ------------------------------------------------------------------------------------------------ identity
def load():
    proto = store.load_protocol(PROTOCOL)
    proto["_sha256"] = store.sha256(PROTOCOL)
    return proto


def identity(proto):
    return {"protocol": store.rel(PROTOCOL), "protocol_sha256": proto["_sha256"],
            "script_sha256": store.sha256(SCRIPT),
            "superpose_sha256": store.sha256(SCRIPT.with_name("phase_block2.py")),
            "code_sha256": store.code_hashes()}


def execution():
    info = backend("cuda")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise SystemExit("TF32 must be disabled")
    return info


def open_run(path, manifest):
    run = store.Run.__new__(store.Run)
    run.dir, run.shards, run.preds = path, path / "shards", path / "predictions"
    run.open(manifest)
    return run


def write_json(path, obj, overwrite=False):
    path = Path(path)
    text = json.dumps(obj, indent=1) + "\n"
    if path.exists() and not overwrite:
        if path.read_text() != text:
            raise SystemExit(f"{store.rel(path)} exists with different content")
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------ channel sets
def setkey(site, chans):
    return f"{site}:" + ",".join(str(c) for c in sorted(chans))


def random_draws(proto):
    """Fixed before any evaluation: distinct uniform draws per site and size, from the protocol seed only."""
    n, out = proto["sites"]["channels"], {}
    for si, site in enumerate(SITES):
        out[site] = {}
        for k in proto["sets"]["sizes"]:
            if k == 1:
                out[site]["1"] = [[c] for c in range(n)]
                continue
            rng = np.random.default_rng([proto["sets"]["random_seed"], si, k])
            seen = []
            while len(seen) < proto["sets"]["random_per_size"]:
                s = sorted(int(c) for c in rng.choice(n, size=k, replace=False))
                if s not in seen:
                    seen.append(s)
            out[site][str(k)] = seen
    return out


def base_labels(proto):
    """Variants evaluated before ranking: empty, full, every single channel and the random draws."""
    n, draws, labels = proto["sites"]["channels"], random_draws(proto), {}
    for site in SITES:
        lab = {"empty": [], "full": list(range(n))}
        for c in range(n):
            lab[f"single_{c:02d}"] = [c]
        for k, sets in draws[site].items():
            if k != "1":
                for j, s in enumerate(sets):
                    lab[f"random_{k}_{j:02d}"] = s
        labels[site] = lab
    return labels


def all_labels(proto, nomination):
    labels = base_labels(proto)
    for site in SITES:
        for k in proto["sets"]["sizes"]:
            labels[site][f"ranked_{k}"] = sorted(nomination["ranking"][site][:k])
            labels[site][f"magnitude_{k}"] = sorted(nomination["magnitude_ranking"][site][:k])
    return labels


def variants_of(labels):
    """Unique (key -> (site, channels)) over all labelled sets."""
    out = {}
    for site, lab in labels.items():
        for chans in lab.values():
            out[setkey(site, chans)] = (site, sorted(chans))
    return dict(sorted(out.items()))


# ------------------------------------------------------------------------------------------------ the two sites
class Sites:
    def __init__(self, det, chunk):
        b = det.circ.block
        self.det, self.b, self.chunk = det, b, chunk
        self.hs, self.dw, self.proj = b[0][2], b[1].block[0], b[1].block[1]
        if (not isinstance(self.hs, torch.nn.Hardswish) or not b[1].use_res_connect or len(b[1].block) != 2
                or not isinstance(self.dw[-1], torch.nn.ReLU) or self.dw[0].groups != 16
                or b[0][1].num_features != 16):
            raise SystemExit("Unexpected stem or block 1 architecture")

    def _gate(self, x, cell):
        b, circ = self.b, self.det.circ
        f = b[-1][2](b[-1][1](b[-1][0](x)))
        r, c = cell
        return circ.gate_bn(circ.gate_dw(f))[:, self.det.trace, r, c]

    def from_b0(self, s, cell):
        return torch.cat([self._gate(self.b[1:-1](p), cell) for p in s.split(self.chunk)])

    def from_b1(self, s, cell):
        return torch.cat([self._gate(self.b[2:-1](p), cell) for p in s.split(self.chunk)])

    def prepare(self, maps, ia, ib):
        dw_iso = torch.cat([self.dw(p) for p in maps["b0"].split(self.chunk)])
        pre = superpose(maps["stem_bn"], ia, ib)
        base_stem = superpose(maps["b0"], ia, ib)
        return {"base_stem": base_stem,
                "exact_stem": torch.cat([self.hs(p.clone()) for p in pre.split(self.chunk)]),
                "base_dw": superpose(dw_iso, ia, ib),
                "exact_dw": torch.cat([self.dw(p) for p in base_stem.split(self.chunk)])}

    def state(self, T, site, chans):
        base, exact = (T["base_stem"], T["exact_stem"]) if site == "stem" else (T["base_dw"], T["exact_dw"])
        s = base.clone()
        if chans:
            s[:, chans] = exact[:, chans]
        return s

    def evaluate(self, T, site, chans, cell):
        s = self.state(T, site, chans)
        if site == "stem":
            return self.from_b0(s, cell)
        out = []
        for p, h in zip(s.split(self.chunk), T["base_stem"].split(self.chunk)):
            r = self.proj(p)
            r += h                                   # InvertedResidual: result = block(input); result += input
            out.append(self._gate(self.b[2:-1](r), cell))
        return torch.cat(out)

    @staticmethod
    def magnitudes(T):
        return {"stem": (T["exact_stem"] - T["base_stem"]).square().sum((-2, -1)),
                "block1": (T["exact_dw"] - T["base_dw"]).square().sum((-2, -1))}


# ------------------------------------------------------------------------------------------------ stimuli
def grid_for(stim, phases, pair):
    sub = {**stim, "pairs": [pair]}
    grid = conditions(sub, phases)
    specs = {c[f"{arm}_key"]: c[arm] for c in grid for arm in ("a", "b")}
    keys = sorted(specs)
    index = {k: i + 1 for i, k in enumerate(keys)}
    ia = [index[c["a_key"]] for c in grid]
    ib = [index[c["b_key"]] for c in grid]
    fam = TwoGrating(stim)
    fields = {k: fam.field(specs[k]) for k in keys}
    return {"grid": grid, "keys": keys, "ia": ia, "ib": ib, "fam": fam, "fields": fields, "specs": specs}


def clip_bound(G):
    """max |w_A + w_B| over the aperture support; |.| <= 0.5 guarantees no clipping for any photo."""
    fill = G["fam"].cfg["fill"]
    from visual_runner.families import cosine_aperture
    ap = fill * cosine_aperture(G["fam"].cfg["radius"])
    m = ap > 0
    return max(float(((G["fields"][c["a_key"]] + G["fields"][c["b_key"]])[m] / ap[m]).abs().max())
               for c in G["grid"])


def unclipped(img):
    if float(img.min()) < 0 or float(img.max()) > 1:
        raise SystemExit("A rendered arm would clip; the grid assumes clip-free stimuli")
    return img


# ------------------------------------------------------------------------------------------------ prediction
def predict_cell(det, sites, G, ctx, cell, variants, batch):
    """Predictions for one cell from the control and isolated arms only. No joint arm or target is read."""
    fam, r_c = G["fam"], tuple(cell)
    ctrl = fam.control_image(ctx, r_c, None)
    singles = [unclipped(ctrl)] + [unclipped(fam.compose(ctrl, r_c, [G["fields"][k]])) for k in G["keys"]]
    with Capture(det.circ.block, ("stem_bn", "b0")) as cap:
        out = det.forward(singles, batch)
    maps = cap.stacked()
    del cap
    if hooks_left(det.model):
        raise SystemExit("Hooks left after the isolated forward")
    T = sites.prepare(maps, G["ia"], G["ib"])
    values = {key: sites.evaluate(T, site, chans, r_c).cpu().numpy() for key, (site, chans) in variants.items()}
    mags = {k: v.cpu().numpy() for k, v in sites.magnitudes(T).items()}
    iso = dict(zip(["control"] + G["keys"], out["gate"][:, r_c[0], r_c[1]].tolist()))
    arms = [{"id": c["id"], "params": c["params"],
             "pred": {key: store.f32(v[j]) for key, v in values.items()},
             "mag": {s: [store.f32(x) for x in mags[s][j]] for s in SITES}} for j, c in enumerate(G["grid"])]
    return {"cell": list(r_c), "iso": {k: store.f32(v) for k, v in iso.items()}, "arms": arms}, (ctrl, maps, T)


# ------------------------------------------------------------------------------------------------ saved sources
class Source:
    """A completed phase run: per-image shards with sealed predictions, read lazily and hash-verified."""

    def __init__(self, path, pair_name):
        self.dir = store.REPO / path
        self.man = json.loads((self.dir / "manifest.json").read_text())
        self.proto = store.load_protocol(store.REPO / self.man["protocol_path"])
        if store.sha256(self.proto["_path"]) != self.man["protocol_sha256"]:
            raise SystemExit(f"{path}: protocol changed since measurement")
        if self.man["image_ids"] != store.vstore.split_ids(self.proto, self.man["split"])[0]:
            raise SystemExit(f"{path}: image ids differ from the declared split")
        self.pair = next(p for p in self.man["stimulus"]["pairs"] if p["name"] == pair_name)
        self.col = self.man["readout_keys"].index(GATE)
        self.digest = store.digest_of_shards(self.dir)
        missing = [i for i in self.man["image_ids"] if not (self.dir / "shards" / f"image_{i}.json.gz").exists()]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} image shards missing")

    def grid(self):
        return grid_for(self.man["stimulus"], self.man["phases"], self.pair)

    def image(self, iid):
        sh = store.read_json_gz(self.dir / "shards" / f"image_{iid}.json.gz")
        from phase_engine.engine import check_failures
        bad = check_failures(sh, self.proto["checks"]["tolerance"])
        if bad:
            raise SystemExit(f"{store.rel(self.dir)} image {iid}: saved checks failed: {bad[:3]}")
        for c in sh["cells"]:
            fp = self.dir / "predictions" / c["predictions_file"]
            if store.sha256(fp) != c["predictions_sha256"]:
                raise SystemExit(f"{store.rel(fp)} changed after measurement")
            c["predictions"] = store.read_json_gz(fp)
        return sh


def source_checks(iid, cell_rec, pc, src, replay=None):
    """Replay checks against saved records. Targets are attached here, after prediction."""
    col = src.col
    saved_iso = {r["key"]: r["r"][col] for r in cell_rec["isolated"]}
    saved_pred = {p["id"]: p["pred"] for p in cell_rec["predictions"]["joints"]}
    joints = {j["id"]: j for j in cell_rec["joint"]}
    full = {s: setkey(s, range(16)) for s in SITES}
    empty = {s: setkey(s, []) for s in SITES}
    chk = {"isolated_gate": max(abs(v - saved_iso[k]) for k, v in pc["iso"].items()),
           "stem_full_vs_saved_tap_stem_bn": 0.0, "stem_full_vs_target": 0.0}
    if "tap:b1" in next(iter(saved_pred.values())):
        chk["block1_empty_vs_saved_tap_b1"] = 0.0
    if replay is not None:
        chk.update({"replay_additive_b1": 0.0, "replay_exact_block1_stem": 0.0, "replay_exact_block1_b1": 0.0,
                    "replay_exact_stem": 0.0})
    for arm in pc["arms"]:
        j = joints[arm["id"]]
        if j["clipped"]:
            raise SystemExit("Unexpected clipping in a saved joint arm")
        p, sp = arm["pred"], saved_pred[arm["id"]]
        arm["target"] = j["r"][col]
        chk["stem_full_vs_saved_tap_stem_bn"] = max(chk["stem_full_vs_saved_tap_stem_bn"],
                                                    abs(p[full["stem"]] - sp["tap:stem_bn"][col]))
        chk["stem_full_vs_target"] = max(chk["stem_full_vs_target"], abs(p[full["stem"]] - arm["target"]))
        if "block1_empty_vs_saved_tap_b1" in chk:
            chk["block1_empty_vs_saved_tap_b1"] = max(chk["block1_empty_vs_saved_tap_b1"],
                                                      abs(p[empty["block1"]] - sp["tap:b1"][col]))
        if replay is not None:
            q = arm["params"]
            row = replay[(iid, tuple(pc["cell"]), q["contrast"], q["phase_a8"], q["rel8"])]
            for name, key, col_name in (("replay_additive_b1", empty["block1"], "additive_b1"),
                                        ("replay_exact_block1_stem", empty["stem"], "exact_block1"),
                                        ("replay_exact_block1_b1", full["block1"], "exact_block1"),
                                        ("replay_exact_stem", full["stem"], "exact_stem_and_block1")):
                chk[name] = max(chk[name], abs(p[key] - row[col_name]))
            if abs(row["target"] - arm["target"]) > 0:
                raise SystemExit("Early replay target differs from the saved joint gate")
    return chk


def load_replay(path):
    rows = store.read_json_gz(store.REPO / path / "rows.json.gz")
    return {(r["image"], tuple(r["cell"]), r["params"]["contrast"], r["params"]["phase_a8"], r["params"]["rel8"]): r
            for r in rows}


def source_image(det, sites, src, G, iid, cells, variants, batch, tol, replay=None, hide_targets=False):
    """One image from a saved run: predict from isolated arms, then attach saved targets and run replay checks."""
    sh = src.image(iid)
    by_cell = {tuple(c["cell"]): c for c in sh["cells"]}
    raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
    ctx = {"image_id": iid, "raw": raw, "cache": {}}
    out = []
    for cell in cells:
        pc, _ = predict_cell(det, sites, G, ctx, cell, variants, batch)
        if hide_targets:
            out.append(pc)
            continue
        pc["checks"] = source_checks(iid, by_cell[tuple(cell)], pc, src, replay)
        worst = max(pc["checks"].values())
        if worst > tol:
            raise SystemExit(f"Replay check failed for image {iid} cell {cell}: {pc['checks']}")
        out.append(pc)
    return {"image_id": iid, "cells": out}


# ------------------------------------------------------------------------------------------------ scoring
class Scorer:
    def __init__(self, rows, reps, seed, level=0.95):
        self.rows = rows
        t = np.array([r["target"] for r in rows], dtype=np.float64)
        self.ref, keep = score.center(t, rows, score.group)
        if not keep.all():
            raise SystemExit("Incomplete relative-phase profiles")
        self.ids, self.ss_ref = score.per_image(self.ref ** 2, rows)
        self.n_arm = np.bincount(np.searchsorted(self.ids, [r["image"] for r in rows]))
        self.ss_ref = self.ss_ref * self.n_arm
        rng = np.random.default_rng(seed)
        self.B = rng.integers(0, len(self.ids), size=(reps, len(self.ids)))
        self.q = [(1 - level) / 2 * 100, (1 + level) / 2 * 100]
        self.cache = {}

    def mse(self, key):
        if key not in self.cache:
            p = np.array([r["pred"][key] for r in self.rows], dtype=np.float64)
            e, _ = score.center(p, self.rows, score.group)
            e -= self.ref
            _, m = score.per_image(e ** 2, self.rows)
            self.cache[key] = m
        return self.cache[key]

    def ci(self, boot):
        return [float(np.percentile(boot, self.q[0])), float(np.percentile(boot, self.q[1]))]

    def mean_ci(self, v):
        return float(v.mean()), self.ci(v[self.B].mean(1))

    def r2(self, m):
        sse = m * self.n_arm
        point = 1 - sse.sum() / self.ss_ref.sum()
        boot = 1 - sse[self.B].sum(1) / self.ss_ref[self.B].sum(1)
        return float(point), self.ci(boot)

    def stats(self, m, empty, full):
        gain, gain_ci = self.mean_ci(empty - m)
        g_full = empty - full
        den = g_full.mean()
        frac_boot = (empty - m)[self.B].mean(1) / g_full[self.B].mean(1)
        r2, r2_ci = self.r2(m)
        return {"mse": float(m.mean()), "rmse": float(np.sqrt(m.mean())), "r2": r2, "r2_ci": r2_ci,
                "gain": gain, "gain_ci": gain_ci,
                "fraction": float((empty - m).mean() / den) if den != 0 else None,
                "fraction_ci": self.ci(frac_boot) if np.all(np.isfinite(frac_boot)) else None}

    def site(self, site, labels, sizes, little):
        lab = labels[site]
        key = {name: setkey(site, ch) for name, ch in lab.items()}
        empty, full = self.mse(key["empty"]), self.mse(key["full"])
        res = {"empty": self.stats(empty, empty, full), "full": self.stats(full, empty, full)}
        res["full"]["little_gain"] = bool(res["full"]["gain_ci"][0] <= 0
                                          or res["full"]["gain"] < little * res["empty"]["mse"])
        res["singles"] = {name[7:]: self.stats(self.mse(k), empty, full) for name, k in key.items()
                          if name.startswith("single_")}
        res["sizes"] = {}
        for k in sizes:
            rand_names = ([n for n in key if n.startswith("single_")] if k == 1
                          else [n for n in key if n.startswith(f"random_{k}_")])
            rand = np.array([self.mse(key[n]) for n in rand_names])
            rand_mean = rand.mean(0)
            ranked = self.mse(key[f"ranked_{k}"]) if f"ranked_{k}" in key else None
            entry = {"random_mean": self.stats(rand_mean, empty, full),
                     "random_draws": {n: {"channels": lab[n], "mse": float(m.mean()),
                                          "fraction": float((empty - m).mean() / (empty - full).mean())}
                                      for n, m in zip(rand_names, rand)}}
            if ranked is not None:
                mag = self.mse(key[f"magnitude_{k}"])
                entry["ranked"] = {"channels": lab[f"ranked_{k}"], **self.stats(ranked, empty, full)}
                entry["magnitude"] = {"channels": lab[f"magnitude_{k}"], **self.stats(mag, empty, full)}
                d, dci = self.mean_ci(rand_mean - ranked)
                entry["ranked_minus_random"] = {"mse_reduction": d, "ci": dci}
                d, dci = self.mean_ci(mag - ranked)
                entry["ranked_minus_magnitude"] = {"mse_reduction": d, "ci": dci}
                entry["random_draws_beaten"] = int(sum(float(m.mean()) > float(ranked.mean()) for m in rand))
                entry["random_draws_total"] = len(rand)
            res["sizes"][str(k)] = entry
        return res


def score_rows(rows, labels, proto, level=0.95):
    sc = proto["score"]
    out = {"arms": len(rows), "images": len({r["image"] for r in rows}), "interval": level, "sites": {},
           "by_contrast": {}}
    S = Scorer(rows, sc["bootstrap_reps"], sc["bootstrap_seed"], level)
    for site in SITES:
        out["sites"][site] = S.site(site, labels, proto["sets"]["sizes"], sc["little_gain_fraction"])
    for c in sorted({r["params"]["contrast"] for r in rows}):
        sub = [r for r in rows if r["params"]["contrast"] == c]
        Sc = Scorer(sub, sc["bootstrap_reps"], sc["bootstrap_seed"], level)
        out["by_contrast"][str(c)] = {site: Sc.site(site, labels, proto["sets"]["sizes"], sc["little_gain_fraction"])
                                      for site in SITES}
    return out


def rows_of(shards):
    rows = []
    for sh in shards:
        for c in sh["cells"]:
            for a in c["arms"]:
                rows.append({"image": sh["image_id"], "cell": tuple(c["cell"]), "params": a["params"],
                             "target": a["target"], "pred": a["pred"]})
    return rows


def rank_channels(rows, labels, proto):
    """Rank by image-weighted reduction in phase MSE when one channel's correction is restored alone."""
    S = Scorer(rows, 2, 0)
    rank, scores = {}, {}
    for site in SITES:
        empty = S.mse(setkey(site, []))
        red = {c: float((empty - S.mse(setkey(site, [c]))).mean()) for c in range(proto["sites"]["channels"])}
        rank[site] = sorted(red, key=lambda c: (-red[c], c))
        scores[site] = {str(c): red[c] for c in rank[site]}
    return rank, scores


def rank_magnitude(shards, proto):
    """Rank by image-weighted mean squared correction (summed over the map); targets are not used."""
    rank, scores = {}, {}
    for site in SITES:
        per_image = [np.mean([a["mag"][site] for c in sh["cells"] for a in c["arms"]], 0) for sh in shards]
        m = np.mean(per_image, 0)
        rank[site] = sorted(range(len(m)), key=lambda c: (-m[c], c))
        scores[site] = {str(c): float(m[c]) for c in rank[site]}
    return rank, scores


# ------------------------------------------------------------------------------------------------ verdict
def verdict(result, rule):
    k = str(rule["primary_size"])
    out = {"primary_size": int(k), "sites": {}}
    for site in rule["sites"]:
        r = result["sites"][site]
        full, ranked = r["full"], r["sizes"][k]["ranked"]
        v = {
            "full_gain_informative": (full["gain_ci"][0] > 0
                                      and full["gain"] >= rule["min_full_gain_fraction"] * r["empty"]["mse"]),
            "ranked_gain_positive": ranked["gain_ci"][0] > 0,
            "ranked_fraction_lower_bound_met": (ranked["fraction_ci"] is not None
                                                and ranked["fraction_ci"][0] >= rule["min_fraction_lower"]),
            "ranked_beats_random": r["sizes"][k]["ranked_minus_random"]["ci"][0] > 0,
        }
        if not v["full_gain_informative"]:
            v["outcome"] = "uninformative"
        else:
            v["outcome"] = "pass" if all(v.values()) else "fail"
        out["sites"][site] = v
    return out


# ------------------------------------------------------------------------------------------------ reports
def fmt(x, n=5):
    return "—" if x is None else f"{x:.{n}f}"


def fci(ci, n=5):
    return "—" if ci is None else f"[{ci[0]:.{n}f}, {ci[1]:.{n}f}]"


def report(title, result, notes, verdict_block=None):
    L = [f"# {title}", "", *notes, ""]
    L.append(f"{result['arms']} arms on {result['images']} images. Endpoint: image-weighted phase-centered MSE of "
             f"channel 229's pre-ReLU6 gate. Intervals are {int(result['interval'] * 100)}% paired image "
             f"bootstraps. Fraction = (MSE_empty − MSE_set) / (MSE_empty − MSE_full).")
    if verdict_block:
        L += ["", "## Frozen decision", "", "```json", json.dumps(verdict_block, indent=1), "```"]
    for site, r in result["sites"].items():
        L += ["", f"## Site: {site}", ""]
        flag = " **Full restoration gives little gain here; ratios are unstable.**" if r["full"]["little_gain"] else ""
        L.append(f"Additive (empty) MSE {fmt(r['empty']['mse'], 6)}, R² {fmt(r['empty']['r2'], 3)}. Full restoration "
                 f"MSE {fmt(r['full']['mse'], 6)}, R² {fmt(r['full']['r2'], 3)}, gain {fmt(r['full']['gain'], 6)} "
                 f"{fci(r['full']['gain_ci'], 6)}.{flag}")
        L += ["", "| Size | Set | Channels | MSE | R² [CI] | Gain [CI] | Fraction [CI] |", "|---|---|---|---:|---:|---:|---:|"]
        for k, e in r["sizes"].items():
            for name in ("ranked", "magnitude"):
                if name in e:
                    s = e[name]
                    L.append(f"| {k} | {name} | {s['channels']} | {fmt(s['mse'], 6)} | {fmt(s['r2'], 3)} "
                             f"{fci(s['r2_ci'], 3)} | {fmt(s['gain'], 6)} {fci(s['gain_ci'], 6)} | "
                             f"{fmt(s['fraction'], 3)} {fci(s['fraction_ci'], 3)} |")
            s = e["random_mean"]
            L.append(f"| {k} | random mean ({len(e['random_draws'])}) | — | {fmt(s['mse'], 6)} | {fmt(s['r2'], 3)} "
                     f"{fci(s['r2_ci'], 3)} | {fmt(s['gain'], 6)} {fci(s['gain_ci'], 6)} | "
                     f"{fmt(s['fraction'], 3)} {fci(s['fraction_ci'], 3)} |")
        L += ["", "| Size | Ranked − random mean [CI] | Ranked − magnitude [CI] | Random draws beaten |",
              "|---|---:|---:|---:|"]
        for k, e in r["sizes"].items():
            if "ranked" in e:
                a, b = e["ranked_minus_random"], e["ranked_minus_magnitude"]
                L.append(f"| {k} | {fmt(a['mse_reduction'], 6)} {fci(a['ci'], 6)} | {fmt(b['mse_reduction'], 6)} "
                         f"{fci(b['ci'], 6)} | {e['random_draws_beaten']}/{e['random_draws_total']} |")
        L += ["", "Single channels (descriptive): " + ", ".join(
            f"{c}: {fmt(s['fraction'], 3)}" for c, s in sorted(r["singles"].items(), key=lambda kv: -kv[1]["gain"]))]
    L += ["", "## By contrast (descriptive)", ""]
    for c, sites in result["by_contrast"].items():
        for site, r in sites.items():
            parts = [f"empty {fmt(r['empty']['mse'], 6)}", f"full {fmt(r['full']['mse'], 6)}"]
            for k, e in r["sizes"].items():
                if "ranked" in e:
                    parts.append(f"top-{k} {fmt(e['ranked']['mse'], 6)} ({fmt(e['ranked']['fraction'], 2)})")
            flag = " — little full gain" if r["full"]["little_gain"] else ""
            L.append(f"- contrast {c}, {site}: " + ", ".join(parts) + flag)
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ nominate
def nominate_dir(tag):
    return store.RUNS / f"{PREFIX}__nominate__{tag}"


def run_source_pass(det, sites, src, G, run_dir, sub, ids, cells, variants, proto, replay=None, label=""):
    (run_dir / sub).mkdir(exist_ok=True)
    tol, batch = proto["measure"]["tolerance"], proto["measure"]["batch"]
    for i, iid in enumerate(ids, 1):
        path = run_dir / sub / f"image_{iid}.json.gz"
        if path.exists():
            continue
        t0 = time.monotonic()
        sh = source_image(det, sites, src, G, iid, cells, variants, batch, tol, replay)
        store.write_json_gz(path, sh)
        worst = max(max(c["checks"].values()) for c in sh["cells"])
        print(f"[{label}{sub} {i}/{len(ids)}] image {iid}: {len(variants)} sets, max check {worst:.2e}, "
              f"{time.monotonic() - t0:.1f}s", flush=True)
    return [store.read_json_gz(run_dir / sub / f"image_{iid}.json.gz") for iid in ids]


def merge(*passes):
    """Combine per-arm predictions of several passes over the same images, cells and arms."""
    out = copy.deepcopy(passes[0])
    for other in passes[1:]:
        for sh, o in zip(out, other, strict=True):
            for c, oc in zip(sh["cells"], o["cells"], strict=True):
                for a, oa in zip(c["arms"], oc["arms"], strict=True):
                    if a["id"] != oa["id"] or a["target"] != oa["target"]:
                        raise SystemExit("Passes disagree on arms or targets")
                    for k, v in oa["pred"].items():
                        if k in a["pred"] and a["pred"][k] != v:
                            raise SystemExit(f"Passes disagree on {k}")
                        a["pred"][k] = v
    return out


def nominate(args, smoke_cfg=None):
    proto = load()
    src = Source(proto["sources"]["discovery"], proto["sources"]["pair"])
    if src.man["split"] != "discovery":
        raise SystemExit("Nomination must read the discovery source")
    G = src.grid()
    ids, cells = src.man["image_ids"], src.man["cells"]
    run_dir = nominate_dir(args.tag)
    if smoke_cfg:
        ids, cells, run_dir = smoke_cfg["images"], smoke_cfg["cells"], smoke_cfg["dir"] / "nominate"
    labels0 = base_labels(proto)
    det = make_detector(proto["measure"]["threads"], "cuda")
    manifest = {**identity(proto), "stage": "nominate", "smoke": bool(smoke_cfg),
                "source": proto["sources"]["discovery"], "source_digest": src.digest,
                "source_manifest_sha256": store.sha256(src.dir / "manifest.json"),
                "source_exposure": src.man["split_provenance"]["exposure"],
                "pair": src.pair, "image_ids": ids, "cells": cells, "phases": src.man["phases"],
                "random_draws": random_draws(proto), "execution": execution()}
    run_dir.mkdir(parents=True, exist_ok=True)
    run = open_run(run_dir, manifest)
    sites = Sites(det, proto["measure"]["state_batch"])
    v1 = variants_of(labels0)
    p1 = run_source_pass(det, sites, src, G, run_dir, "pass1", ids, cells, v1, proto, label="nominate ")
    rows1 = rows_of(p1)
    rank, rank_scores = rank_channels(rows1, labels0, proto)
    mag, mag_scores = rank_magnitude(p1, proto)
    nomination = {"stage": "nomination", "source": proto["sources"]["discovery"], "image_ids": ids,
                  "pass1_shards_sha256": {str(i): store.sha256(run_dir / "pass1" / f"image_{i}.json.gz") for i in ids},
                  "ranking": rank, "ranking_mse_reduction": rank_scores,
                  "magnitude_ranking": mag, "magnitude_mean_sq_correction": mag_scores,
                  "random_draws": random_draws(proto), "protocol_sha256": proto["_sha256"],
                  "script_sha256": manifest["script_sha256"]}
    write_json(run_dir / "nomination.json", nomination)
    labels = all_labels(proto, nomination)
    anchors = {setkey(s, ch) for s in SITES for ch in ([], range(proto["sites"]["channels"]))}
    v2 = {k: v for k, v in variants_of(labels).items() if k not in v1 or k in anchors}  # anchors: replay checks
    p2 = run_source_pass(det, sites, src, G, run_dir, "pass2", ids, cells, v2, proto, label="nominate ")
    shards = merge(p1, p2)
    rows = rows_of(shards)
    result = score_rows(rows, labels, proto)
    result["ranking"] = nomination["ranking"]
    result["magnitude_ranking"] = nomination["magnitude_ranking"]
    write_json(run_dir / "discovery_score.json", result, overwrite=True)
    store.write_json_gz(run_dir / "rows.json.gz", rows)
    (run_dir / "report.md").write_text(report(
        "Early channel restoration: discovery nomination", result,
        [f"Discovery images {'(smoke subset) ' if smoke_cfg else ''}from `{proto['sources']['discovery']}`, 32/16 px "
         "pair. Rankings use these same images, so the ranked-set rows are in-sample.",
         f"Ranking (MSE reduction): stem {rank['stem']}, block1 {rank['block1']}.",
         f"Magnitude ranking: stem {mag['stem']}, block1 {mag['block1']}."]))
    del run
    return run_dir, nomination, result, (det, sites)


# ------------------------------------------------------------------------------------------------ freeze
def exposure_scan(val_ids, periods):
    hits = []
    for m in sorted(store.RUNS.glob("*/manifest.json")):
        try:
            d = json.loads(m.read_text())
        except (OSError, ValueError):
            continue
        if not set(d.get("image_ids") or []) & set(val_ids):
            continue
        pairs = list((d.get("stimulus") or {}).get("pairs", [])) + ([d["pair"]] if isinstance(d.get("pair"), dict)
                                                                     else [])
        for p in pairs:
            if {p["a"]["period"], p["b"]["period"]} == set(periods):
                hits.append(store.rel(m.parent))
    return hits


def freeze(args):
    proto = load()
    nom_dir = Path(args.nomination).resolve()
    man = json.loads((nom_dir / "manifest.json").read_text())
    nomination = json.loads((nom_dir / "nomination.json").read_text())
    if man["smoke"]:
        raise SystemExit("Refusing to freeze a smoke nomination")
    ident = identity(proto)
    stale = sorted(k for k in ident if ident[k] != man[k])
    if stale:
        raise SystemExit(f"Code or protocol changed since nomination: {stale}")
    for sub in ("pass1", "pass2"):
        have = {int(p.name[6:-8]) for p in (nom_dir / sub).glob("image_*.json.gz")}
        if have != set(man["image_ids"]):
            raise SystemExit(f"Nomination {sub} incomplete")
    for i, h in nomination["pass1_shards_sha256"].items():
        if store.sha256(nom_dir / "pass1" / f"image_{i}.json.gz") != h:
            raise SystemExit("Pass 1 shards changed after nomination")
    rule_path = Path(args.rule).resolve()
    with rule_path.open("rb") as fh:
        rule = tomllib.load(fh)["rule"]
    if rule["primary_size"] not in proto["sets"]["sizes"] or not set(rule["sites"]) <= set(SITES):
        raise SystemExit("Rule names an unknown size or site")
    val = Source(proto["sources"]["validation"], proto["sources"]["pair"])
    if val.man["split"] != "validation":
        raise SystemExit("Validation source has the wrong split")
    early = json.loads((store.REPO / proto["sources"]["early_replay"] / "manifest.json").read_text())
    if early["source_digest"] != val.digest or early["image_ids"] != val.man["image_ids"]:
        raise SystemExit("Validation records differ from those used by the early replay")
    new_pair = {k: proto["new_pair"][k] for k in ("name", "a", "b")}
    hits = exposure_scan(val.man["image_ids"], (new_pair["a"]["period"], new_pair["b"]["period"]))
    if hits:
        raise SystemExit(f"The new pair was already measured on validation images: {hits}")
    G = grid_for(val.man["stimulus"], val.man["phases"], new_pair)
    bound = clip_bound(G)
    if bound > 0.5:
        raise SystemExit(f"New pair can clip: max |w_A + w_B| = {bound:.3f}")
    out = store.RUNS / f"{PREFIX}__frozen__{args.tag}.json"
    if out.exists():
        raise SystemExit(f"{store.rel(out)} exists; use a new tag")
    frozen = {
        **ident, "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "nomination_dir": store.rel(nom_dir), "nomination_manifest_sha256": store.sha256(nom_dir / "manifest.json"),
        "nomination_sha256": store.sha256(nom_dir / "nomination.json"), "nomination": nomination,
        "labels": all_labels(proto, nomination),
        "rule_path": store.rel(rule_path), "rule_sha256": store.sha256(rule_path), "rule": rule,
        "validation_source": proto["sources"]["validation"], "validation_source_digest": val.digest,
        "image_ids": val.man["image_ids"], "cells": val.man["cells"], "phases": val.man["phases"],
        "stimulus": val.man["stimulus"], "prior_pair": val.pair, "new_pair": new_pair,
        "new_condition_ids": [c["id"] for c in G["grid"]], "new_pair_clip_bound": bound,
        "exposure": {"statement": proto["new_pair"]["exposure"], "scan_hits": hits,
                     "validation_split_provenance": val.man["split_provenance"]},
        "discovery_score_sha256": store.sha256(nom_dir / "discovery_score.json"),
    }
    write_json(out, frozen)
    print(f"Frozen: {store.rel(out)}  (new-pair clip bound {bound:.3f}; ranking stem {nomination['ranking']['stem']},"
          f" block1 {nomination['ranking']['block1']})")


def load_frozen(path, proto):
    frozen = json.loads(Path(path).read_text())
    ident = identity(proto)
    stale = sorted(k for k in ident if ident[k] != frozen[k])
    if stale:
        raise SystemExit(f"Code or protocol changed since the freeze: {stale}")
    if store.sha256(store.REPO / frozen["rule_path"]) != frozen["rule_sha256"]:
        raise SystemExit("Decision rule changed since the freeze")
    return frozen


# ------------------------------------------------------------------------------------------------ measure
def measure_new_image(det, sites, G, iid, cells, variants, run, frozen_sha, batch, tol):
    raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
    ctx = {"image_id": iid, "raw": raw, "cache": {}}
    full_stem = setkey("stem", range(16))
    out = []
    for cell in cells:
        pc, (ctrl, maps, T) = predict_cell(det, sites, G, ctx, cell, variants, batch)
        del maps, T
        payload = {"image_id": iid, "cell": list(cell), "frozen_sha256": frozen_sha, "iso": pc["iso"],
                   "arms": [{"id": a["id"], "pred": a["pred"]} for a in pc["arms"]],
                   "inputs": "control and isolated arms only; sealed before any joint arm is rendered"}
        pfile, psha = run.seal_predictions(iid, cell, payload)
        t_sealed = time.monotonic()
        joints = [unclipped(G["fam"].compose(ctrl, tuple(cell), [G["fields"][c["a_key"]], G["fields"][c["b_key"]]]))
                  for c in G["grid"]]
        t_joint = time.monotonic()
        gates = det.forward(joints, batch)["gate"][:, cell[0], cell[1]].tolist()
        for a, g in zip(pc["arms"], gates, strict=True):
            a["target"] = store.f32(g)
        pc["checks"] = {"stem_full_vs_joint": max(abs(a["pred"][full_stem] - a["target"]) for a in pc["arms"])}
        if pc["checks"]["stem_full_vs_joint"] > tol or not t_sealed <= t_joint or hooks_left(det.model):
            raise SystemExit(f"Measurement check failed for image {iid} cell {cell}: {pc['checks']}")
        pc.update(predictions_file=pfile, predictions_sha256=psha)
        out.append(pc)
    return {"image_id": iid, "cells": out}


def measure(args, smoke_cfg=None):
    proto = load()
    frozen_path = Path(args.frozen).resolve()
    frozen = load_frozen(frozen_path, proto) if not smoke_cfg else json.loads(frozen_path.read_text())
    frozen_sha = store.sha256(frozen_path)
    labels = frozen["labels"]
    variants = variants_of(labels)
    batch, tol = proto["measure"]["batch"], proto["measure"]["tolerance"]
    if smoke_cfg:
        ids, cells, run_dir = [smoke_cfg["new_image"]], smoke_cfg["cells"], smoke_cfg["dir"] / "new"
    else:
        ids, cells = frozen["image_ids"], frozen["cells"]
        run_dir = store.RUNS / f"{PREFIX}__validation__{args.stimulus}_{args.tag}"
    pair = frozen["new_pair"] if args.stimulus == "new" else frozen["prior_pair"]
    det = make_detector(proto["measure"]["threads"], "cuda")
    manifest = {**identity(proto), "stage": f"measure_{args.stimulus}", "smoke": bool(smoke_cfg),
                "frozen": store.rel(frozen_path), "frozen_sha256": frozen_sha, "image_ids": ids, "cells": cells,
                "phases": frozen["phases"], "stimulus": {**frozen["stimulus"], "pairs": [pair]},
                "exposure": frozen["exposure"]["statement"], "execution": execution()}
    run_dir.mkdir(parents=True, exist_ok=True)
    run = open_run(run_dir, manifest)
    sites = Sites(det, proto["measure"]["state_batch"])
    if args.stimulus == "prior":
        src = Source(frozen["validation_source"], proto["sources"]["pair"])
        if src.digest != frozen["validation_source_digest"]:
            raise SystemExit("Validation records changed since the freeze")
        replay = load_replay(proto["sources"]["early_replay"])
        shards = run_source_pass(det, sites, src, src.grid(), run_dir, "shards", ids, cells, variants, proto,
                                 replay=replay, label="prior ")
    else:
        G = grid_for(frozen["stimulus"], frozen["phases"], pair)
        if [c["id"] for c in G["grid"]] != frozen["new_condition_ids"] and not smoke_cfg:
            raise SystemExit("New-pair conditions differ from the freeze")
        for i, iid in enumerate(ids, 1):
            if run.done(iid):
                continue
            t0 = time.monotonic()
            sh = measure_new_image(det, sites, G, iid, cells, variants, run, frozen_sha, batch, tol)
            run.write_shard(iid, sh)
            print(f"[new {i}/{len(ids)}] image {iid}: {len(variants)} sets, max stem-full error "
                  f"{max(c['checks']['stem_full_vs_joint'] for c in sh['cells']):.2e}, "
                  f"{time.monotonic() - t0:.1f}s", flush=True)
        shards = [store.read_json_gz(run.shards / f"image_{iid}.json.gz") for iid in ids]
    print(f"Measured {store.rel(run_dir)}: {sum(len(c['arms']) for s in shards for c in s['cells'])} arms")
    del run
    return run_dir, shards, labels


# ------------------------------------------------------------------------------------------------ score
def load_measured(run_dir):
    man = json.loads((run_dir / "manifest.json").read_text())
    shards = [store.read_json_gz(run_dir / "shards" / f"image_{iid}.json.gz") for iid in man["image_ids"]]
    for sh in shards:
        for c in sh["cells"]:
            if "predictions_file" in c:
                fp = run_dir / "predictions" / c["predictions_file"]
                if store.sha256(fp) != c["predictions_sha256"]:
                    raise SystemExit(f"{store.rel(fp)} changed after its joint arms were measured")
                sealed = {a["id"]: a["pred"] for a in store.read_json_gz(fp)["arms"]}
                if any(sealed[a["id"]] != a["pred"] for a in c["arms"]):
                    raise SystemExit("Shard predictions differ from the sealed predictions")
    return man, shards


def score_cmd(args, smoke_cfg=None):
    proto = load()
    run_dir = Path(args.run).resolve()
    man, shards = load_measured(run_dir)
    frozen_path = store.REPO / man["frozen"]
    if store.sha256(frozen_path) != man["frozen_sha256"]:
        raise SystemExit("Frozen file changed after measurement")
    frozen = json.loads(frozen_path.read_text()) if smoke_cfg else load_frozen(frozen_path, proto)
    missing = [i for i in man["image_ids"] if not (run_dir / "shards" / f"image_{i}.json.gz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images not measured yet")
    rule = frozen["rule"]
    level = rule.get("interval", 0.95)
    rows = rows_of(shards)
    expected = len(man["image_ids"]) * len(man["cells"]) * len(conditions(man["stimulus"], man["phases"]))
    if len(rows) != expected:
        raise SystemExit(f"Expected {expected} arms, found {len(rows)}")
    result = score_rows(rows, frozen["labels"], proto, level)
    new = man["stage"] == "measure_new"
    result["verdict"] = verdict(result, rule) if new else None
    result["role"] = ("prospective: new stripe spacing on reused validation images" if new
                      else "descriptive: previously scored 32/16 px records on the same validation images")
    result["checks"] = {k: max(c["checks"][k] for s in shards for c in s["cells"])
                        for k in shards[0]["cells"][0]["checks"]}
    store.write_json_gz(run_dir / f"rows__{args.label}.json.gz", rows)
    write_json(run_dir / f"score__{args.label}.json", result, overwrite=bool(smoke_cfg))
    pair = man["stimulus"]["pairs"][0]
    notes = [f"Stimulus {pair['a']['period']}/{pair['b']['period']} px, {result['role']}. "
             "These 46 boundary-validation images were reused in earlier studies (see the frozen exposure statement)."
             " The channel sets were frozen from discovery images before this measurement.",
             f"Checks (max abs): {json.dumps(result['checks'])}."]
    (run_dir / f"report__{args.label}.md").write_text(report(
        f"Early channel restoration: {result['role']}", result, notes, result["verdict"]))
    if result["verdict"]:
        print(json.dumps(result["verdict"], indent=1))
    print(f"Wrote {store.rel(run_dir / f'report__{args.label}.md')}")
    return result


# ------------------------------------------------------------------------------------------------ smoke
def smoke(args):
    proto = load()
    sm = proto["smoke"]
    base = store.RUNS / f"{PREFIX}__smoke__{args.tag}"
    if base.exists():
        raise SystemExit(f"{store.rel(base)} exists; use a new tag")
    base.mkdir(parents=True)
    cfg = {"images": sm["images"], "cells": sm["cells"], "dir": base, "new_image": sm["new_pair_image"]}
    disc_ids = set(Source(proto["sources"]["discovery"], proto["sources"]["pair"]).man["image_ids"])
    if not (set(cfg["images"]) | {cfg["new_image"]}) <= disc_ids:
        raise SystemExit("Smoke images must be discovery images")
    checks, t0 = {}, time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    # 1. Nominate on the smoke subset (full 50-condition grid per cell, every pass-1 and pass-2 set).
    run_dir, nomination, disc, (det, sites) = nominate(args, cfg)
    n_sets = len(variants_of(all_labels(proto, nomination)))
    t_nom = time.monotonic() - t0
    shards = merge(*[[store.read_json_gz(run_dir / sub / f"image_{i}.json.gz") for i in cfg["images"]]
                     for sub in ("pass1", "pass2")])
    checks["replay_on_discovery_records"] = {k: max(c["checks"][k] for s in shards for c in s["cells"])
                                             for k in shards[0]["cells"][0]["checks"]}

    # 2. Resume: a second nomination over the same directory must skip every image and reproduce the nomination.
    t1 = time.monotonic()
    _, nomination2, _, _ = nominate(args, cfg)
    checks["resume_identical_nomination"] = nomination2 == nomination
    checks["resume_seconds"] = time.monotonic() - t1

    # 3. Independent checks on one image and cell, from fresh isolated forwards with extra taps.
    src = Source(proto["sources"]["discovery"], proto["sources"]["pair"])
    G = src.grid()
    iid, cell = cfg["images"][0], tuple(cfg["cells"][0])
    raw = det.hinge.fb.image_tensor(det.model, det.coco, iid)
    ctx = {"image_id": iid, "raw": raw, "cache": {}}
    ctrl = G["fam"].control_image(ctx, cell, None)
    singles = [ctrl] + [G["fam"].compose(ctrl, cell, [G["fields"][k]]).clamp(0, 1) for k in G["keys"]]
    with Capture(det.circ.block, ("stem_bn", "b0", "b1")) as cap:
        det.forward(singles, proto["measure"]["batch"])
    maps = cap.stacked()
    del cap
    ia, ib = G["ia"], G["ib"]
    T = sites.prepare(maps, ia, ib)
    r, c = cell
    ref = {
        "additive_b0": downstream(det, "b0", superpose(maps["b0"], ia, ib), batch=16)["gate"][:, r, c],
        "additive_b1": downstream(det, "b1", superpose(maps["b1"], ia, ib), batch=16)["gate"][:, r, c],
        "exact_block1": downstream(det, "b0", superpose(maps["b0"], ia, ib), batch=16)["gate"][:, r, c],
        "exact_stem": downstream(det, "stem_bn", superpose(maps["stem_bn"], ia, ib), batch=16)["gate"][:, r, c],
    }
    ev = {(s, n): sites.evaluate(T, s, list(range(16)) if n == "full" else [], cell)
          for s in SITES for n in ("empty", "full")}
    checks["empty_reproduces_additivity"] = {
        "stem_vs_additive_after_stem": float((ev["stem", "empty"] - ref["additive_b0"]).abs().max()),
        "block1_vs_additive_after_block1": float((ev["block1", "empty"] - ref["additive_b1"]).abs().max())}
    checks["all_channels_reproduce_exact_replay"] = {
        "stem_vs_superposition_before_hardswish": float((ev["stem", "full"] - ref["exact_stem"]).abs().max()),
        "block1_vs_exact_block1": float((ev["block1", "full"] - ref["exact_block1"]).abs().max())}
    sel = {}
    for s in SITES:
        base_t, exact_t = (T["base_stem"], T["exact_stem"]) if s == "stem" else (T["base_dw"], T["exact_dw"])
        worst = {"unselected_changed": 0.0, "selected_not_exact": 0.0, "unselected_would_differ": True}
        for chans in ([3], [0, 5], [1, 2, 9, 14], nomination["ranking"][s][:8]):
            st = sites.state(T, s, chans)
            rest = [k for k in range(16) if k not in chans]
            worst["unselected_changed"] = max(worst["unselected_changed"],
                                              float((st[:, rest] - base_t[:, rest]).abs().max()))
            worst["selected_not_exact"] = max(worst["selected_not_exact"],
                                              float((st[:, chans] - exact_t[:, chans]).abs().max()))
            worst["unselected_would_differ"] &= bool((exact_t[:, rest] != base_t[:, rest]).any())
        sel[s] = worst
    checks["only_selected_channels_change"] = sel
    probe = torch.randn(8, 16, 160, 160, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    checks["gate_only_vs_full_detector"] = float((sites.from_b0(probe, cell)
                                                  - downstream(det, "b0", probe, batch=8)["gate"][:, r, c]).abs().max())
    del maps, T

    # 4. Hidden targets: predictions with saved joint targets withheld must be byte-identical.
    v_all = variants_of(all_labels(proto, nomination))
    seen = source_image(det, sites, src, G, iid, [list(cell)], v_all, proto["measure"]["batch"],
                        proto["measure"]["tolerance"])
    hidden = source_image(det, sites, src, G, iid, [list(cell)], v_all, proto["measure"]["batch"],
                          proto["measure"]["tolerance"], hide_targets=True)
    strip = [{"cell": c["cell"], "iso": c["iso"], "arms": [{k: v for k, v in a.items() if k != "target"}
                                                          for a in c["arms"]]} for c in seen["cells"]]
    checks["predictions_unchanged_when_targets_hidden"] = store.canonical(strip) == store.canonical(hidden["cells"])
    checks["hidden_mode_has_no_targets"] = all("target" not in a for c in hidden["cells"] for a in c["arms"])

    # 5. A mock freeze on the smoke nomination, then the new-pair measurement path on a discovery image.
    val = Source(proto["sources"]["validation"], proto["sources"]["pair"])
    new_pair = {k: proto["new_pair"][k] for k in ("name", "a", "b")}
    Gn = grid_for(val.man["stimulus"], val.man["phases"], new_pair)
    rule = {"primary_size": 4, "sites": list(SITES), "interval": 0.95, "min_full_gain_fraction": 0.1,
            "min_fraction_lower": 0.5}
    smoke_frozen = {**identity(proto), "labels": all_labels(proto, nomination), "nomination": nomination,
                    "rule": rule, "image_ids": [cfg["new_image"]], "cells": cfg["cells"],
                    "phases": val.man["phases"], "stimulus": val.man["stimulus"], "prior_pair": val.pair,
                    "new_pair": new_pair, "new_condition_ids": [c["id"] for c in Gn["grid"]],
                    "exposure": {"statement": "smoke on a discovery image"}}
    fpath = base / "frozen_smoke.json"
    write_json(fpath, smoke_frozen)
    checks["new_pair_clip_bound"] = clip_bound(Gn)
    checks["new_pair_validation_exposure_hits"] = exposure_scan(val.man["image_ids"], (48, 24))
    t2 = time.monotonic()
    margs = argparse.Namespace(frozen=str(fpath), stimulus="new", tag=args.tag)
    new_dir, new_shards, _ = measure(margs, cfg)
    checks["new_pair_seconds_per_cell"] = (time.monotonic() - t2) / len(cfg["cells"])
    checks["new_pair_stem_full_vs_joint"] = max(c["checks"]["stem_full_vs_joint"] for s in new_shards
                                                for c in s["cells"])
    checks["new_pair_sets_per_arm"] = len(v_all)
    sres = score_cmd(argparse.Namespace(run=str(new_dir), label="smoke"), cfg)
    checks["score_ran"] = sres["verdict"] is not None
    checks["peak_gpu_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    per_cell = t_nom / (len(cfg["images"]) * len(cfg["cells"]))
    arms_cell = len(G["grid"])
    checks["throughput"] = {"nominate_seconds_per_cell_both_passes": per_cell, "conditions_per_cell": arms_cell,
                            "sets_per_arm_after_nomination": n_sets}
    tol = proto["measure"]["tolerance"]
    numeric = [*checks["replay_on_discovery_records"].values(), *checks["empty_reproduces_additivity"].values(),
               *checks["all_channels_reproduce_exact_replay"].values(), checks["gate_only_vs_full_detector"],
               checks["new_pair_stem_full_vs_joint"]]
    passed = (all(v <= tol for v in numeric) and checks["resume_identical_nomination"]
              and checks["predictions_unchanged_when_targets_hidden"] and checks["hidden_mode_has_no_targets"]
              and all(s["unselected_changed"] == 0 and s["selected_not_exact"] == 0 and s["unselected_would_differ"]
                      for s in sel.values())
              and checks["new_pair_clip_bound"] <= 0.5 and not checks["new_pair_validation_exposure_hits"]
              and checks["score_ran"])
    checks["passed"] = bool(passed)
    write_json(base / "smoke.json", checks, overwrite=True)
    print(json.dumps(checks, indent=1))
    if not passed:
        raise SystemExit("Smoke failed")


# ------------------------------------------------------------------------------------------------ cli
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--tag", required=True)
    s = sub.add_parser("nominate")
    s.add_argument("--tag", required=True)
    s = sub.add_parser("freeze")
    s.add_argument("--nomination", required=True)
    s.add_argument("--rule", required=True)
    s.add_argument("--tag", required=True)
    s = sub.add_parser("measure")
    s.add_argument("--frozen", required=True)
    s.add_argument("--stimulus", choices=("prior", "new"), required=True)
    s.add_argument("--tag", required=True)
    s = sub.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--label", required=True)
    args = p.parse_args()
    if args.cmd == "smoke":
        smoke(args)
    elif args.cmd == "nominate":
        _, nom, result, _ = nominate(args)
        print(json.dumps({"ranking": nom["ranking"], "magnitude_ranking": nom["magnitude_ranking"]}, indent=1))
    elif args.cmd == "freeze":
        freeze(args)
    elif args.cmd == "measure":
        measure(args)
    else:
        score_cmd(args)


if __name__ == "__main__":
    main()
