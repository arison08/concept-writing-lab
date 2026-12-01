"""How early in SSDLite can the eight shortlist starting gates be estimated well enough to predict small input-72 changes?

Development records only: the 333 cells on the 46 boundary validation images already used by
input72_pixel_width/development_v1. The proposed final cohort (pixel_width_group/manifest__v1.json) is read only as an
ID list to assert disjointness, and [4000:5000] stays sealed.

capture   Replays the saved renders (same pixels(), same all-five SE clamp from the matched control) and captures the
          geometry-matched core window of each unperturbed recipient arm (recipient shuf/nat x arm S/CS) at TAPS: the
          transformed input, early blocks b1 and b3, middle blocks b6 and b10, and b12 (= the projection input x, the
          reference at which the gates are an exact function). Checks per cell: b12 equals the saved development
          window, the pixel features equal the saved ones, and the LocalHead gates from the captured window equal the
          saved sensitivity targets. After the last image it times truncated forwards and counts MACs (cost.json).
          --smoke restricts to the first two development images and requires a fresh tag.

score     Fits the same ridge gate predictor as input72_pixel_gates (image-weighted ridge, Brier-tuned penalty over four
          inner image folds, clipped to [0, 1]) inside the same five outer image folds. Activation depths are fitted per
          recipient-arm row: that render's core window -> its eight gates. Comparisons: training gate frequencies, the
          two saved pixel-feature models (recomputed and checked against pixel_gates__v1), and the measured gates.
          Every estimate becomes a width sensitivity with training-average Hardswish slopes and is scored on the saved
          crossed donor bank. Primary readout: quarter-strength width MAE. Gate accuracy and cost are reported
          separately. With a smoke capture it runs the checks, the pixel_gates__v1 parity, and the full fitting path on
          the saved development windows (x, labelled as a code check) only.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import block89_transfer as transfer
import input72_pixel_gates as pg
import input72_pixel_width as model
from block4_relu_interaction import replay
from box_head_sensitivity import COHORT, LocalHead
from natural_surround_width_channels import SHORTLIST, WIDTH_ROW, pixels
from se_gain_runner.analysis import ratio, summarize
from se_gain_runner.gains import hooks_left
from spatial_trace_runner import measure, store
from spatial_trace_runner.geometry import module_path, tap_module

TAPS = ("input", "b1", "b3", "b6", "b10", "b12")
OUT = model.OUT / "depth_gates"
DEVELOPMENT = model.OUT / "development_v1"
TARGETS = model.OUT / "sensitivity__v2" / "targets.npz"
CROSSED = model.OUT / "crossed_sensitivity__v1" / "score.json"
PIXEL_GATES = model.OUT / "pixel_gates__v1" / "gate_predictions.npz"
WIDE = pg.ALPHAS + (1e5, 1e6)
SCALES = (0.25, 1.0, 2.0)
TOL = 1e-5


# ------------------------------------------------------------------------------------------------ shared inputs
def development():
    man, payloads, _ = store.read_run(DEVELOPMENT)
    rows = [r for p in payloads for r in p["units"]]
    ids = np.array([r["image_id"] for r in rows])
    if not (len(man["image_ids"]) == len(payloads) == 46 and len(rows) == 333):
        raise SystemExit("expected 333 development cells in 46 images")
    cohort = json.loads(COHORT.read_text())["image_ids"]
    if set(cohort) & set(ids.tolist()):
        raise SystemExit("development images overlap the proposed final cohort")
    return man, payloads, rows


def targets(ids, coords):
    with np.load(TARGETS) as t:
        assert np.array_equal(t["image_id"], ids) and np.array_equal(t["cell"], coords)
        return {k: t[k] for k in ("g0_shortlist", "slope_shortlist", "delta72")}


def shortlist_gates(head, windows):
    """windows (n, 2, 2, 112, 3, 3) -> g0 of the eight shortlist channels (n, 2, 2, 8)."""
    st = head.state(torch.as_tensor(windows, dtype=torch.float64).reshape(-1, 112, 3, 3))
    return st["g0"][:, SHORTLIST].reshape(len(windows), 2, 2, 8).numpy()


def key(cell, tap, recipient):
    return f"r{cell[0]}c{cell[1]}|{tap}|{recipient}"


# ------------------------------------------------------------------------------------------------ cost
def tap_index(tap):
    return -1 if tap == "input" else int(tap[1:])


def count_macs(run, modules):
    """Per-sample multiply-accumulates of every Conv2d and Linear in `modules` (SE layers included) during run()."""
    total = [0]

    def hook(m, inp, out):
        per_output = (m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
                      if isinstance(m, nn.Conv2d) else m.in_features)
        total[0] += out[0].numel() * per_output
    handles = [m.register_forward_hook(hook) for m in modules if isinstance(m, (nn.Conv2d, nn.Linear))]
    try:
        run()
    finally:
        for h in handles:
            h.remove()
    return total[0]


def full_macs(module, x):
    return count_macs(lambda: module(x[:1]), list(module.modules()))


def window_macs(geom, f0, tap, win):
    """MACs needed for the core window at `tap` alone, propagating the required region backwards through every spatial
    and pointwise conv up to the tap. SE pooling is excluded: this is the cost under fixed SE gains, as in the replay."""
    if tap == "input":
        return 0
    mod, _ = tap_module(f0, tap)
    last = geom.last_desc[module_path(f0, mod)]
    iy, ix = (win[0], win[1]), (win[2], win[3])
    total = 0
    for n, m in reversed([(n, m) for n, m in geom.convs if geom.order[n] <= last]):
        k, s, p = m.kernel_size[0], m.stride[0], m.padding[0]
        total += (iy[1] - iy[0] + 1) * (ix[1] - ix[0] + 1) * m.out_channels * (m.in_channels // m.groups) * k * k
        h, w = geom.conv_in[n]
        iy = (max(iy[0] * s - p, 0), min(iy[1] * s - p + k - 1, h - 1))
        ix = (max(ix[0] * s - p, 0), min(ix[1] * s - p + k - 1, w - 1))
    return total


def timed(fn, reps=15):
    for _ in range(3):
        fn()
    values = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        values.append(time.perf_counter() - t0)
    return float(np.median(values))


@torch.no_grad()
def cost_table(ctx, batch, cell, pixel_seconds):
    """batch: the transformed (4, 3, 320, 320) input of one real render batch, plain forwards without hooks."""
    f0, geom, det = ctx.f0, ctx.geom, ctx.det
    backbone, head = det.model.backbone, det.model.head
    feats = {}

    def run_detector():
        feats["f"] = head(list(backbone(batch).values()))
    detector = count_macs(lambda: head(list(backbone(batch[:1]).values())),
                          list(backbone.modules()) + list(head.modules()))
    x_macs = full_macs(f0[:13], batch)
    head_window = 9 * 112 * 672 + 9 * len(SHORTLIST)        # 1x1 expansion on the 3x3 window, centre depthwise
    rows = {}
    for tap in TAPS:
        i = tap_index(tap)
        g = geom.window(tap, cell)
        C, H, W = g["shape"]
        y0, y1, x0, x1 = g["core"]
        macs = 0 if i < 0 else full_macs(f0[:i + 1], batch)
        rows[tap] = {"shape": [C, H, W], "stride": 320 // H, "core": g["core"],
                     "features": C * (y1 - y0 + 1) * (x1 - x0 + 1),
                     "full_map_macs": macs, "fraction_of_x": macs / x_macs, "fraction_of_detector": macs / detector,
                     "window_macs_fixed_se": window_macs(geom, f0, tap, g["core"]),
                     "seconds_per_batch_of_4": 0.0 if i < 0 else timed(lambda: f0[:i + 1](batch))}
    x_window = window_macs(geom, f0, "b12", geom.window("b12", cell)["core"])
    rows["measured_gates"] = {"full_map_macs": x_macs + head_window, "fraction_of_x": (x_macs + head_window) / x_macs,
                              "fraction_of_detector": (x_macs + head_window) / detector,
                              "window_macs_fixed_se": x_window + head_window,
                              "seconds_per_batch_of_4": timed(lambda: f0[:13](batch))}
    rows["pixel_features"] = {"full_map_macs": 0, "window_macs_fixed_se": 0, "fraction_of_x": 0.0,
                              "fraction_of_detector": 0.0, "seconds_per_cell_render_set": pixel_seconds,
                              "note": "no detector compute; FFT and pooling over six 128x128 render crops"}
    if hooks_left(det.model):
        raise RuntimeError("hooks left after the cost benchmark")
    return {"cell": list(cell), "threads": torch.get_num_threads(), "detector_backbone_head_macs": detector,
            "x_macs": x_macs, "detector_seconds_per_batch_of_4": timed(run_detector, 5),
            "note": ("full_map_macs is the cost of reaching the tap in an ordinary forward. window_macs_fixed_se is the "
                     "cost of the core window alone when the SE gains are fixed, as in this replay; with natural SE "
                     "gains, taps at or after b4 also need the full-map pooled input of every earlier SE block."),
            "taps": rows}


# ------------------------------------------------------------------------------------------------ capture
@torch.no_grad()
def capture(args):
    dev_man, payloads, _ = development()
    ids = dev_man["image_ids"]
    proto, trace, ctx, grid, _ = transfer.setup(2)
    expected, _ = store.split_ids(trace, "evaluation")
    if ids != expected:
        raise SystemExit("development IDs differ from the saved boundary validation group")
    pixel_rows = json.loads(model.PIXELS.read_text())["rows"]
    selected = {(r["image_id"], tuple(r["cell"])): r for r in pixel_rows if r["accepted"] is not None}
    all_ids = np.array([r["image_id"] for p in payloads for r in p["units"]])
    all_cells = np.array([r["cell"] for p in payloads for r in p["units"]])
    saved_g0 = targets(all_ids, all_cells)["g0_shortlist"]
    position = {(int(i), tuple(c)): n for n, (i, c) in enumerate(zip(all_ids, all_cells))}
    if args.smoke:
        ids, payloads = ids[:2], payloads[:2]
    head = LocalHead()
    root = OUT / f"capture__{args.tag}"
    run = store.RunStore(root)
    run.open(dict(image_ids=ids, taps=list(TAPS), smoke=args.smoke, development=store.rel(DEVELOPMENT),
                  development_hashes=store.shard_hashes(DEVELOPMENT), targets_sha256=store.sha256(TARGETS),
                  pixel_sha256=store.sha256(model.PIXELS), script_sha256=store.sha256(__file__),
                  cohort_ids_sha256=store.sha256(COHORT), threads=2,
                  windows="geometry core of the level-0 3x3 window at each tap; arms S and CS of both recipients",
                  sealed="development images only; final cohort read as IDs for disjointness; [4000:5000] sealed"),
             fresh_only=args.smoke)
    last = None
    try:
        for n, (iid, payload) in enumerate(zip(ids, payloads, strict=True), 1):
            if run.done(iid):
                continue
            image = dict(image_id=iid, raw=ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid), cache={})
            units, arrays = [], {}
            for ref in payload["units"]:
                cell = tuple(ref["cell"])
                batches = pixels(grid, image, cell, selected[iid, cell], proto["protocol"]["seed"])
                t0 = time.perf_counter()
                features = model.pixel_features(batches, cell)
                pixel_seconds = time.perf_counter() - t0
                _, gains, _ = measure.forward(ctx, batches["nat"], [{} for _ in range(4)])
                clamp = [{k: gains.computed[k][0].clone() for k in ctx.names}] * 4
                ys, xs = ctx.det.window(cell)
                x_window, b12 = [], []
                for recipient in ("shuf", "nat"):
                    out, maps = replay(ctx, batches[recipient], clamp, capture=TAPS)
                    for tap in TAPS:
                        y0, y1, x0, x1 = ctx.geom.window(tap, cell)["core"]
                        arrays[key(cell, tap, recipient)] = maps[tap][2:, :, y0:y1 + 1, x0:x1 + 1].numpy()
                    x_window.append(out["x"][2:, :, ys, xs])
                    b12.append(torch.as_tensor(arrays[key(cell, "b12", recipient)]))
                    if recipient == "nat":
                        last = (maps["input"].clone(), cell)
                x_window, b12 = torch.stack(x_window), torch.stack(b12)
                saved = np.array(ref["windows"], dtype=np.float32)
                g0 = shortlist_gates(head, b12.numpy()[None])[0]
                reference = saved_g0[position[iid, cell]]
                regime = lambda g: np.where(g <= 0, -1, np.where(g >= 6, 1, 0))
                checks = dict(b12_vs_out_x=float((b12 - x_window).abs().max()),
                              b12_vs_saved_window=float(abs(b12.numpy() - saved).max()),
                              pixels_vs_saved=float(abs(features - np.array(ref["pixels"])).max()),
                              g0_vs_targets=float(abs(g0 - reference).max()),
                              regime_mismatches=int((regime(g0) != regime(reference)).sum()),
                              pixel_feature_seconds=pixel_seconds)
                bad = [k for k in ("b12_vs_out_x", "b12_vs_saved_window", "pixels_vs_saved", "g0_vs_targets")
                       if checks[k] > TOL]
                if bad or checks["regime_mismatches"]:
                    raise SystemExit(f"image {iid} cell {cell}: replay check failed {checks}")
                units.append(dict(image_id=iid, cell=list(cell), checks=checks))
            run.write(iid, dict(image_id=iid, units=units), arrays)
            print(f"[{n}/{len(ids)}] image {iid}, {len(units)} cells replayed and captured", flush=True)
        _, saved_payloads, _ = store.read_run(root)
        units = [u for p in saved_payloads for u in p["units"]]
        if len(saved_payloads) != len(ids):
            raise SystemExit("capture incomplete; rerun the same command to resume")
        worst = {k: max(u["checks"][k] for u in units) for k in units[0]["checks"] if k != "pixel_feature_seconds"}
        cost_path = root / "cost.json"
        if not cost_path.exists():
            if last is None:          # resumed after every image was done: re-render one cell for the benchmark
                iid, ref = ids[-1], payloads[-1]["units"][-1]
                image = dict(image_id=iid, raw=ctx.det.hinge.fb.image_tensor(ctx.det.model, ctx.det.coco, iid),
                             cache={})
                batches = pixels(grid, image, tuple(ref["cell"]), selected[iid, tuple(ref["cell"])],
                                 proto["protocol"]["seed"])
                _, _, taps = measure.forward(ctx, batches["nat"], [{} for _ in range(4)], capture=["input"])
                last = (taps.maps["input"].clone(), tuple(ref["cell"]))
            seconds = float(np.median([u["checks"]["pixel_feature_seconds"] for u in units]))
            store.write_json(cost_path, cost_table(ctx, last[0], last[1], seconds))
        print(json.dumps(dict(images=len(saved_payloads), cells=len(units), worst=worst), indent=1))
    finally:
        run.close()


# ------------------------------------------------------------------------------------------------ fitting
def gate_fit(x, gates, groups, check_x, alphas):
    """input72_pixel_gates.gate_fit with the penalty grid as an argument (identical for pg.ALPHAS)."""
    losses = []
    for alpha in alphas:
        predictions = np.empty_like(gates)
        for train, check in model.fold_indices(groups, 4, model.SEED + 1):
            fit = model.fit(x[train], gates[train], groups[train], alpha)
            predictions[check] = model.predict(fit, x[check]).clip(0, 1)
        losses.append(np.mean([u["error"] for u in model.by_image((predictions - gates) ** 2, groups)]))
    alpha = alphas[int(np.argmin(losses))]
    return model.predict(model.fit(x, gates, groups, alpha), check_x).clip(0, 1), alpha, losses


def depth_features(rows, arrays, tap):
    """(cells, 2 recipients, 2 arms, features) from the capture, in development row order."""
    out = []
    for r in rows:
        a = arrays[r["image_id"]]
        out.append(np.stack([a[key(r["cell"], tap, k)].reshape(2, -1) for k in ("shuf", "nat")]))
    return np.asarray(out, dtype=np.float64)


def summaries(errors, ids, pairs):
    out = {k: summarize(model.by_image(v, ids), "error", 5000, model.SEED) for k, v in errors.items()}
    for a, b in pairs:
        out[f"{a}_minus_{b}"] = summarize(model.by_image(errors[a] - errors[b], ids), "error", 5000, model.SEED)
    return out


def recovered(errors, ids, name):
    """Share of the measured-gate width advantage over training frequencies recovered by `name`."""
    units = [dict(image_id=int(i), num=float((errors["prior"] - errors[name])[ids == i].mean()),
                  den=float((errors["prior"] - errors["measured"])[ids == i].mean())) for i in np.unique(ids)]
    return ratio(units, "num", "den", 5000, model.SEED)


def score(args):
    root = OUT / f"score__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    capture_dir = Path(args.capture)
    cap_man, cap_payloads, arrays = store.read_run(capture_dir, arrays=True)
    _, _, rows = development()
    x, ids, coords = (np.array([r[k] for r in rows]) for k in ("pixels", "image_id", "cell"))
    t = targets(ids, coords)
    gates = ((t["g0_shortlist"] > 0) & (t["g0_shortlist"] < 6)).astype(float)
    slopes, d = t["slope_shortlist"], t["delta72"]
    smoke = cap_man["smoke"]
    if cap_man["script_sha256"] != store.sha256(__file__):
        print("note: capture was written by a different revision of this script", flush=True)
    captured = {p["image_id"]: [tuple(u["cell"]) for u in p["units"]] for p in cap_payloads}
    for iid, cells in captured.items():
        assert cells == [tuple(c) for i, c in zip(ids, coords) if i == iid]
    if not smoke and len(captured) != 46:
        raise SystemExit("full scoring needs the complete 46-image capture")
    windows = np.array([r["windows"] for r in rows], dtype=np.float64).reshape(len(rows), 2, 2, -1)
    features = {}
    if smoke:
        features["x_saved"] = windows          # code-path check on records already used by pixel_gates__v1
    else:
        for tap in TAPS:
            features[tap] = depth_features(rows, arrays, tap)
        b12_gap = float(abs(features["b12"] - windows).max())
        assert b12_gap < TOL, b12_gap
    torch.set_num_threads(2)
    h = LocalHead()
    weights = (h.dw.reshape(672, 9) * (h.s_h * h.W_out[WIDTH_ROW] * h.Wf[:, 72])[:, None])[SHORTLIST].numpy()
    bank = dict(zip(*np.unique(ids, return_index=True)))
    index = {(int(i), tuple(c)): n for n, (i, c) in enumerate(zip(ids, coords))}
    fold_ids = np.zeros(len(ids), dtype=int)
    depth_names = [k for tap in features for k in (tap, f"{tap}_wide")]
    names = ("prior", "pixel_full", "pixel_spectral", *depth_names, "measured")
    estimates = {k: np.empty_like(gates) for k in names}
    sens = {k: np.empty((*gates.shape[:3], 9)) for k in names}
    alphas, inner = {}, {}
    row_ids = np.repeat(ids, 4)
    for fold, (train, test) in enumerate(model.fold_indices(ids, 5, model.SEED), 1):
        fold_ids[test] = fold
        h_mean = pg.weighted_average(slopes[train], ids[train])
        estimates["prior"][test] = pg.weighted_average(gates[train], ids[train])
        estimates["measured"][test] = gates[test]
        alphas[fold], inner[fold] = {}, {}
        for name, f in (("pixel_full", x), ("pixel_spectral", x[:, 1152:])):
            p, alpha, _ = gate_fit(f[train], gates[train].reshape(-1, 32), ids[train], f[test], pg.ALPHAS)
            estimates[name][test] = p.reshape(-1, 2, 2, 8)
            alphas[fold][name] = alpha
        rtrain, rtest = np.repeat(train, 4), np.repeat(test, 4)
        for tap, f in features.items():
            f = f.reshape(-1, f.shape[-1])
            g = gates.reshape(-1, 8)
            for name, grid in ((tap, pg.ALPHAS), (f"{tap}_wide", WIDE)):
                t0 = time.perf_counter()
                p, alpha, losses = gate_fit(f[rtrain], g[rtrain], row_ids[rtrain], f[rtest], grid)
                estimates[name][test] = p.reshape(-1, 2, 2, 8)
                alphas[fold][name] = alpha
                inner[fold][name] = dict(losses=losses, seconds=time.perf_counter() - t0)
        for name in names:
            sens[name][test] = pg.sensitivity(estimates[name][test], h_mean, weights)
        print(f"Fold {fold}: {alphas[fold]}", flush=True)
    # Parity with the saved pixel-gate estimates (same folds, features, grid and code path).
    with np.load(PIXEL_GATES) as saved:
        parity = {k: float(abs(saved[k] - estimates[k]).max()) for k in ("prior", "pixel_full", "pixel_spectral",
                                                                            "measured")}
    assert max(parity.values()) < 1e-9, parity
    gate_names = [k for k in names if k != "measured"]
    best_pixel = "pixel_spectral"
    gate_scores = {
        "brier": summaries({k: (estimates[k] - gates) ** 2 for k in gate_names}, ids,
                           [(k, "prior") for k in gate_names if k != "prior"]),
        "misclassified": summaries({k: ((estimates[k] > 0.5) != gates).astype(float) for k in gate_names}, ids,
                                   [(k, "prior") for k in gate_names if k != "prior"]),
    }
    crossed_rows = json.loads(CROSSED.read_text())["rows"]
    width_scores, recovery, replay_error, width_rows = {}, {}, 0.0, []
    for scale in SCALES:
        errors, image_ids = {k: [] for k in (*names, "zero")}, []
        for row in crossed_rows:
            if row["scale"] != scale:
                continue
            i = index[row["image_id"], tuple(row["cell"])]
            donor = np.array([bank[k] for k in row["donor_ids"]])
            assert fold_ids[i] == row["fold"] and np.all(fold_ids[donor] == fold_ids[i])
            assert np.all(ids[donor] != ids[i])
            truth = np.asarray(row["exact"])
            pred = {k: pg.response(sens[k][i], d[donor] * scale) for k in names}
            replay_error = max(replay_error, float(abs(pred["measured"] -
                                                       np.asarray(row["predictions"]["gate_only"])).max()))
            for k, v in pred.items():
                errors[k].append(float(abs(v - truth).mean()))
            errors["zero"].append(float(abs(truth).mean()))
            image_ids.append(ids[i])
            if scale == 0.25:
                width_rows.append({"image_id": int(ids[i]), "cell": coords[i].tolist(), "donor_ids": row["donor_ids"],
                                   "truth": truth.tolist(),
                                   "predictions": {k: v.tolist() for k, v in pred.items()}})
        assert len(image_ids) == 333
        errors = {k: np.asarray(v) for k, v in errors.items()}
        image_ids = np.asarray(image_ids)
        pairs = [(k, "prior") for k in names if k != "prior"] + \
                [(k, "measured") for k in depth_names] + [(k, best_pixel) for k in depth_names]
        width_scores[str(scale)] = summaries(errors, image_ids, pairs)
        recovery[str(scale)] = {k: recovered(errors, image_ids, k) for k in (*depth_names, "pixel_full",
                                                                              "pixel_spectral")}
    assert replay_error < 1e-5, replay_error
    cost = json.loads((capture_dir / "cost.json").read_text())
    root.mkdir(parents=True)
    result = dict(images=46, cells=333, smoke=smoke, capture=store.rel(capture_dir),
                  capture_hashes=store.shard_hashes(capture_dir), unit="depth models: one row per recipient-arm "
                  "window (1,332 rows), predicting that render's eight gates; pixel models: one row per cell",
                  primary="quarter-strength width MAE on the saved crossed donor bank",
                  feature_dims={"pixel_full": x.shape[1], "pixel_spectral": x.shape[1] - 1152,
                                **{k: v.shape[-1] for k, v in features.items()}},
                  alphas=alphas, inner=inner, pixel_gates_parity=parity, measured_gate_replay_error=replay_error,
                  gate=gate_scores, width=width_scores, recovered_share=recovery, cost=cost,
                  script_sha256=store.sha256(__file__), pixel_gates_sha256=store.sha256(pg.__file__),
                  target_sha256=store.sha256(TARGETS), crossed_sha256=store.sha256(CROSSED),
                  saved_pixel_gates_sha256=store.sha256(PIXEL_GATES), quarter_rows=width_rows)
    store.write_json(root / "score.json", result)
    np.savez_compressed(root / "gate_predictions.npz", image_id=ids, cell=coords, gates=gates, **estimates)
    (root / "report.md").write_text(report(result, names, depth_names))
    print(json.dumps({"brier": {k: round(v["mean"], 5) for k, v in gate_scores["brier"].items() if "_minus_" not in k},
                      "quarter_width": {k: round(v["mean"], 5) for k, v in width_scores["0.25"].items()
                                        if "_minus_" not in k},
                      "parity": parity, "replay_error": replay_error}, indent=1))


# ------------------------------------------------------------------------------------------------ report
def fmt(s, signed=False):
    if s is None:
        return "—"
    f = "{:+.5f}" if signed else "{:.5f}"
    ci = s.get("ci95")
    return f.format(s["mean"]) + (f" [{f.format(ci[0])}, {f.format(ci[1])}]" if ci else "")


def report(r, names, depth_names):
    cost = r["cost"]["taps"]
    q = r["width"]["0.25"]
    lines = ["# How early can the eight width gates be estimated?", ""]
    if r["smoke"]:
        lines += ["**Smoke.** The capture covered two development images and passed its replay checks. Depth scoring "
                  "below uses the saved development x windows as a code-path check only; it is not a depth result.", ""]
    lines += [
        "Development records only: 333 saved cells in 46 previously used boundary validation images. Five outer image "
        "folds match `pixel_gates__v1` and the crossed donor bank. Depth models use one row per unperturbed "
        "recipient-arm window (shuffle and natural recipients, S and CS arms), with the geometry-matched core window "
        "of that render at each tap predicting its own eight starting gates. Pixel models keep their saved per-cell "
        "form. Each predictor uses the same image-weighted ridge with a Brier-tuned penalty over four inner image "
        "folds. `_wide` extends the penalty grid to 1e6. All estimates use training-average Hardswish slopes. The "
        "final cohort was read only as an ID list, and [4000:5000] stayed sealed.", "",
        f"Saved pixel-gate estimates reproduced within {max(r['pixel_gates_parity'].values()):.1e}; measured-gate "
        f"widths matched the crossed replay within {r['measured_gate_replay_error']:.1e}.", "",
        "## Quarter-strength width (primary)", "",
        "| Gate source | Width MAE | minus training frequencies | minus measured gates | share of measured advantage |",
        "|---|---:|---:|---:|---:|"]
    for k in ("prior", "pixel_full", "pixel_spectral", *depth_names, "measured", "zero"):
        lines.append(f"| {k} | {fmt(q[k])} | {fmt(q.get(k + '_minus_prior'), True)} | "
                     f"{fmt(q.get(k + '_minus_measured'), True)} | "
                     f"{fmt(r['recovered_share']['0.25'].get(k), True)} |")
    lines += ["", "## Gate accuracy", "", "| Gate source | Brier | minus frequencies | Misclassified | minus frequencies |",
              "|---|---:|---:|---:|---:|"]
    for k in names:
        if k == "measured":
            continue
        b, m = r["gate"]["brier"], r["gate"]["misclassified"]
        lines.append(f"| {k} | {fmt(b[k])} | {fmt(b.get(k + '_minus_prior'), True)} | {fmt(m[k])} | "
                     f"{fmt(m.get(k + '_minus_prior'), True)} |")
    lines += ["", "## Larger changes (secondary)", "", "| Gate source | 1× MAE | 2× MAE |", "|---|---:|---:|"]
    for k in ("prior", "pixel_spectral", *depth_names, "measured"):
        lines.append(f"| {k} | {fmt(r['width']['1.0'][k])} | {fmt(r['width']['2.0'][k])} |")
    lines += ["", "## Cost of each activation set", "",
              f"Per render at 320×320, {r['cost']['threads']} CPU threads. The detector's backbone and heads total "
              f"{r['cost']['detector_backbone_head_macs'] / 1e6:.1f}M MACs. " + r["cost"]["note"], "",
              "| Source | Map | Features | Full-map MACs | of x | Window MACs (fixed SE) | ms per 4 renders |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for k in TAPS:
        c = cost[k]
        lines.append(f"| {k} | {c['shape'][0]}×{c['shape'][1]}×{c['shape'][2]} (stride {c['stride']}) | "
                     f"{c['features']} | {c['full_map_macs'] / 1e6:.1f}M | {c['fraction_of_x']:.1%} | "
                     f"{c['window_macs_fixed_se'] / 1e6:.2f}M | {1e3 * c['seconds_per_batch_of_4']:.1f} |")
    m = cost["measured_gates"]
    lines.append(f"| measured gates | x + head window | 8 | {m['full_map_macs'] / 1e6:.1f}M | "
                 f"{m['fraction_of_x']:.1%} | {m['window_macs_fixed_se'] / 1e6:.2f}M | "
                 f"{1e3 * m['seconds_per_batch_of_4']:.1f} |")
    p = cost["pixel_features"]
    lines.append(f"| pixel features | render crops | {r['feature_dims']['pixel_full']} per cell | 0 | 0% | 0 | "
                 f"{1e3 * p['seconds_per_cell_render_set']:.1f} per cell |")
    lines += ["", "Selected penalties by fold:", "", "```", json.dumps(r["alphas"]), "```", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--tag", required=True)
    c.add_argument("--smoke", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--capture", required=True)
    s.add_argument("--tag", required=True)
    args = ap.parse_args()
    capture(args) if args.cmd == "capture" else score(args)


if __name__ == "__main__":
    main()
