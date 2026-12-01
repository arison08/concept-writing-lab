"""Can inputs 72 and 53 produce the box and score corrections the dose grid required? (ground-truth-guided diagnostics)

Protocol: research/small_object_reach_protocol.md.

  freeze [--smoke] --tag T     subset (dose-recovered, level-0 interior anchors), smallest recovering setting, required
                               correction definition; nothing measured
  score --frozen PATH --tag T  local Jacobians for input 72, input 53 and both; budget-matched designed edits; exact and
                               patched-forward verification; promising arm through normal postprocessing

Held-out scoring is pending. [4000:5000] and the proposed final cohort stay sealed.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou
from torchvision.ops import boxes as box_ops

import input72_box_choice as bc
import input72_box_edit as pilot
import input72_box_nms as nms
import small_object_dose as dose
import small_object_oracle as soo
from box_head_sensitivity import COHORT
from spatial_trace_runner import store

OUT = soo.OUT
PROTOCOL = store.REPO / "research/small_object_reach_protocol.md"
DOSE_FROZEN = soo.OUT / "dose_frozen__tune_v1.json"
DOSE_RUN = soo.OUT / "dose__tune_v1"
ARMS = {"input72": [72], "input53": [53], "both": [72, 53]}
FD_SAMPLE, FD_EPS = 25, 1e-6
REPS, SEED = 5000, 20261211
LABEL = ("Ground-truth-guided diagnostics on the 500 already-used tuning images: the dose grid's smallest recovering "
         "box-and-score correction versus what budget-matched edits of inputs 72 and 53 produce. Held-out scoring is "
         "pending.")


def cost(s):
    return s[0] + s[1] / 1.5


# ------------------------------------------------------------------------------------------------ freeze
def freeze(args):
    path = OUT / f"reach_frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    df = json.loads(DOSE_FROZEN.read_text())
    records = json.loads((DOSE_RUN / "records.json").read_text())["targets"]
    census = {o["ann_id"]: o for o in json.loads(soo.CENSUS.read_text())["objects"]}
    _, _, _, coco, tune, tune_checks = pilot.load()
    order = {iid: k for k, iid in enumerate(tune)}
    subset = []
    for t in records:
        a = census[t["ann_id"]]["anchor"]
        y, x = a["cell_yx"]
        settings = [s for s in dose.SETTINGS if t["recovered"][f"{dose.key(s)}|0.5"]]
        if not settings or a["level"] != 0 or not (1 <= y <= 18 and 1 <= x <= 18):
            continue
        s = min(settings, key=lambda s: (cost(s), s[0]))
        subset.append(dict(image_id=t["image_id"], ann_id=t["ann_id"], group=t["group"], anchor=t["anchor"],
                           category_id=t["category_id"], cell=[y, x], anchor_type=a["type"], alpha=s[0], delta=s[1],
                           dose_recovered_at_setting=True))
    subset.sort(key=lambda t: (order[t["image_id"]], t["anchor"]))
    images = sorted({t["image_id"] for t in subset}, key=order.get)
    if args.smoke:
        images = images[:2]
        subset = [t for t in subset if t["image_id"] in images]
    patterns, quarter_rms = pilot.bank()
    budget = 3 * 4 * quarter_rms
    store.write_json(path, dict(
        label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        dose_frozen_sha256=store.sha256(DOSE_FROZEN), dose_records_sha256=store.sha256(DOSE_RUN / "records.json"),
        tuning_checks=tune_checks, cohort_ids_sha256=store.sha256(COHORT), budget_l2=budget,
        budget_rule="3 x 4 x quarter-strength RMS of the frozen bank: full-strength natural input-72 change over 9 positions",
        smallest_rule="min alpha + delta/1.5 over settings recovering at IoU 0.50; ties to smaller alpha",
        arms=ARMS, images=images, targets=subset, n_targets=len(subset),
        setting_counts={dose.key(s): sum((t["alpha"], t["delta"]) == s for t in subset) for s in dose.SETTINGS},
        sealed="tuning images only; final cohort read as IDs; [4000:5000] never read"))
    print(f"Froze {len(subset)} targets in {len(images)} images; budget L2 {budget:.4f}")


# ------------------------------------------------------------------------------------------------ local engine
class Engine:
    """float64 copies of features[0][-1] and the level-0 regression and classification heads."""

    def __init__(self, model):
        self.block = copy.deepcopy(model.backbone.features[0][-1]).double().eval()
        self.reg = copy.deepcopy(model.head.regression_head.module_list[0]).double().eval()
        self.cls = copy.deepcopy(model.head.classification_head.module_list[0]).double().eval()
        for m in (self.block, self.reg, self.cls):
            for p in m.parameters():
                p.requires_grad_(False)

    def outputs(self, window, edit, channels, a, c):
        """window (112, 3, 3) float64, edit (len(channels) * 9) -> [dx, dy, dw, dh, target logit] at the centre."""
        x = window.clone()[None]
        delta = torch.zeros_like(x)
        for k, ch in enumerate(channels):
            delta[0, ch] = edit[9 * k:9 * (k + 1)].reshape(3, 3)
        f = self.block(x + delta)
        reg = self.reg(f)[0, 4 * a:4 * a + 4, 1, 1]
        logit = self.cls(f)[0, a * 91 + c, 1, 1]
        return torch.cat([reg, logit[None]])


def design(J, t, budget):
    """argmin ||J E - t|| subject to ||E|| <= budget (trust-region least squares via the SVD)."""
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    if not S.size or S.max() == 0:
        return np.zeros(J.shape[1]), float("inf"), float("nan")
    keep = S > S.max() * 1e-12
    U, S, Vt = U[:, keep], S[keep], Vt[keep]
    b = U.T @ t
    exact = Vt.T @ (b / S)
    needed = float(np.linalg.norm(exact))
    if needed <= budget:
        return exact, needed, 0.0
    norm = lambda lam: np.linalg.norm(Vt.T @ (S * b / (S ** 2 + lam)))
    lo, hi = 0.0, max(1.0, float(S.max() ** 2))
    while norm(hi) > budget:
        hi *= 10
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if norm(mid) > budget else (lo, mid)
    lam = hi
    return Vt.T @ (S * b / (S ** 2 + lam)), needed, lam


class AddDelta:
    """Pre-hook on features[0][-1] adding a fixed delta; audits that only allowed entries change."""

    def __init__(self, block, delta, allowed):
        self.delta, self.allowed, self.audit = delta, allowed, {}
        self.handle = block[-1].register_forward_pre_hook(self)

    def __call__(self, module, args):
        x = args[0]
        new = x + self.delta.to(x.dtype)
        diff = new - x
        self.audit = dict(outside_max_abs=float(diff[~self.allowed.expand_as(diff)].abs().max()))
        return (new,) + tuple(args[1:])

    def remove(self):
        self.handle.remove()


def window_delta(shape, cell, channels, edit):
    d = torch.zeros(shape)
    y, x = cell
    for k, ch in enumerate(channels):
        d[ch, y - 1:y + 2, x - 1:x + 2] += torch.as_tensor(edit[9 * k:9 * (k + 1)]).reshape(3, 3).float()
    return d


def allowed_mask(shape, cells):
    m = torch.zeros(shape, dtype=torch.bool)
    for y, x in cells:
        m[[72, 53], y - 1:y + 2, x - 1:x + 2] = True
    return m


# ------------------------------------------------------------------------------------------------ score
def score(args):
    root = OUT / f"reach__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    if store.sha256(PROTOCOL) != frozen["protocol_sha256"] or \
            store.sha256(DOSE_RUN / "records.json") != frozen["dose_records_sha256"]:
        raise SystemExit("protocol or dose records changed since freeze")
    torch.set_num_threads(args.threads)
    _, model, preprocess, coco, tune, _ = pilot.load()
    engine, coder, budget = Engine(model), model.box_coder, frozen["budget_l2"]
    by_image = {}
    for t in frozen["targets"]:
        by_image.setdefault(t["image_id"], []).append(t)
    checks = dict(engine_vs_detector_max_abs=0.0, zero_edit_identical=True, patched_vs_engine_max_abs=0.0,
                  preservation_outside_max_abs=0.0, jacobian_fd_max_abs=0.0, jacobian_fd_max_rel=0.0,
                  layout_matches_freeze=True)
    fd_pick = set(np.random.default_rng(SEED).choice(len(frozen["targets"]), size=min(FD_SAMPLE, len(frozen["targets"])),
                                                     replace=False).tolist())
    rows, n, t0 = [], 0, time.time()
    for count, iid in enumerate(frozen["images"], 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        reg, logits, lay = head_out["bbox_regression"][0], head_out["cls_logits"][0], u["layout"]
        ih, iw = u["size"]
        h0, w0 = x_img.shape[-2:]
        scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
        anns, gtb, labels = nms.gt_of(coco, iid)
        index_of = {a["id"]: k for k, a in enumerate(anns)}
        plan = by_image[iid]
        zero = AddDelta(model.backbone.features[0], torch.zeros_like(u["x"]),
                        allowed_mask(u["x"].shape, [t["cell"] for t in plan]))
        try:
            _, zout = pilot.forward(model, u["images"].tensors)
        finally:
            zero.remove()
        checks["zero_edit_identical"] &= bool(torch.equal(zout["bbox_regression"], head_out["bbox_regression"])
                                              and torch.equal(zout["cls_logits"], head_out["cls_logits"]))
        for t in plan:
            i, c, (y, x) = t["anchor"], t["category_id"], t["cell"]
            a = int(lay["type"][i])
            checks["layout_matches_freeze"] &= (int(lay["level"][i]) == 0 and [int(lay["y"][i]), int(lay["x"][i])]
                                                == [y, x] and a == t["anchor_type"])
            window = u["x"][:, y - 1:y + 2, x - 1:x + 2].double()
            base = engine.outputs(window, torch.zeros(18, dtype=torch.float64), [72, 53], a, c)
            checks["engine_vs_detector_max_abs"] = max(checks["engine_vs_detector_max_abs"],
                                                       float((base - torch.cat([reg[i].double(),
                                                                                logits[i, c][None].double()])).abs().max()))
            gt320 = (gtb[index_of[t["ann_id"]]] * scale).to(reg.dtype)
            anchor = u["anchors"][i]
            o0 = reg[i].double()
            ogt = coder.encode_single(gt320[None], anchor[None])[0].double()
            target = torch.cat([t["alpha"] * (ogt - o0), torch.tensor([t["delta"]], dtype=torch.float64)]).numpy()
            required_box = box_ops.clip_boxes_to_image(
                coder.decode_single((o0 + torch.as_tensor(target[:4]))[None].float(), anchor[None]), (ih, iw))[0]
            p0 = torch.softmax(logits[i].double(), -1)
            p_req = torch.softmax(logits[i].double() + t["delta"] * torch.nn.functional.one_hot(torch.tensor(c), 91), -1)
            arm_rows = {}
            for arm, channels in ARMS.items():
                dim = 9 * len(channels)
                f = lambda e, ch=channels: engine.outputs(window, e, ch, a, c)
                J = torch.autograd.functional.jacobian(f, torch.zeros(dim, dtype=torch.float64)).numpy()
                if n in fd_pick:
                    for k in range(dim):
                        e = torch.zeros(dim, dtype=torch.float64)
                        e[k] = FD_EPS
                        fd = ((f(e) - f(-e)) / (2 * FD_EPS)).numpy()
                        err = abs(fd - J[:, k])
                        checks["jacobian_fd_max_abs"] = max(checks["jacobian_fd_max_abs"], float(err.max()))
                        rel = err / np.maximum(abs(J[:, k]), 1e-6)
                        checks["jacobian_fd_max_rel"] = max(checks["jacobian_fd_max_rel"],
                                                            float(rel[abs(J[:, k]) > 1e-3].max(initial=0.0)))
                edit, needed, lam = design(J, target, budget)
                y_lin = J @ edit
                y_exact = (f(torch.as_tensor(edit)) - base).numpy()
                arm_rows[arm] = dict(edit=edit.tolist(), norm=float(np.linalg.norm(edit)), needed_norm=needed,
                                     needed_ratio=needed / budget, lam=lam, jacobian=J.tolist(),
                                     singular_values=np.linalg.svd(J, compute_uv=False).tolist(),
                                     linear=y_lin.tolist(), exact=y_exact.tolist(),
                                     achieved=float(1 - np.linalg.norm(y_exact - target) / np.linalg.norm(target)),
                                     achieved_linear=float(1 - np.linalg.norm(y_lin - target) / np.linalg.norm(target)))
            # patched full forward: zero, then the three arms
            deltas = torch.stack([torch.zeros_like(u["x"])] + [window_delta(u["x"].shape, (y, x), ARMS[arm],
                                                                            arm_rows[arm]["edit"]) for arm in ARMS])
            hook = AddDelta(model.backbone.features[0], deltas, allowed_mask(u["x"].shape, [(y, x)]))
            try:
                _, out = pilot.forward(model, u["images"].tensors.expand(len(deltas), -1, -1, -1).contiguous())
            finally:
                hook.remove()
            checks["preservation_outside_max_abs"] = max(checks["preservation_outside_max_abs"],
                                                         hook.audit["outside_max_abs"])
            for k, arm in enumerate(ARMS, 1):
                real = torch.cat([out["bbox_regression"][k, i], out["cls_logits"][k, i, c][None]]).double()
                want = base + torch.as_tensor(arm_rows[arm]["exact"])
                checks["patched_vs_engine_max_abs"] = max(checks["patched_vs_engine_max_abs"],
                                                          float((real - want).abs().max()))
                box = box_ops.clip_boxes_to_image(coder.decode_single(
                    (o0 + torch.as_tensor(arm_rows[arm]["exact"][:4]))[None].float(), anchor[None]), (ih, iw))[0]
                p_real = torch.softmax(out["cls_logits"][k, i].double(), -1)[c]
                arm_rows[arm].update(iou=float(box_iou(box[None].double(), gt320[None].double())[0, 0]),
                                     p_target=float(p_real), box=box.tolist())
            rows.append(dict(image_id=iid, ann_id=t["ann_id"], group=t["group"], anchor=i, anchor_type=a,
                             category_id=c, cell=[y, x], alpha=t["alpha"], delta=t["delta"], target=target.tolist(),
                             gt_320=gt320.tolist(),
                             iou_before=float(box_iou(u["decoded"][i][None].double(), gt320[None].double())[0, 0]),
                             iou_required=float(box_iou(required_box[None].double(), gt320[None].double())[0, 0]),
                             p_before=float(p0[c]), p_required=float(p_req[c]), arms=arm_rows))
            n += 1
        if count % 25 == 0 or count == len(frozen["images"]):
            print(f"[{count}/{len(frozen['images'])}] images, {n} targets, {time.time() - t0:.0f}s", flush=True)
    tol = dict(engine_vs_detector_max_abs=1e-4, patched_vs_engine_max_abs=1e-4, preservation_outside_max_abs=0.0,
               jacobian_fd_max_abs=1e-5)
    bad = [k for k, v in tol.items() if checks[k] > v] + [k for k in ("zero_edit_identical", "layout_matches_freeze")
                                                          if not checks[k]]
    if bad:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in bad} }")
    medians = {arm: float(np.median([r["arms"][arm]["achieved"] for r in rows])) for arm in ARMS}
    dims = {arm: len(ch) for arm, ch in ARMS.items()}
    promising = sorted(ARMS, key=lambda a: (-medians[a], dims[a]))[0]
    print(f"Promising arm: {promising} (median fraction achieved {medians})", flush=True)
    runs, checks["required_box_and_logit_exact"], agreement = postprocess_runs(
        model, preprocess, coco, tune, frozen, rows, promising, coder)
    checks["dose_flag_agreement"] = agreement
    result = dict(label=LABEL, smoke=frozen["smoke"], frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL), budget_l2=budget,
                  targets=len(rows), images=len(frozen["images"]), verification=checks, tolerances=tol,
                  median_achieved=medians, promising_arm=promising, arm_summary=arm_summary(rows), runs=runs)
    root.mkdir(parents=True)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, targets=rows))
    (root / "report.md").write_text(report(result, frozen))
    print(json.dumps({k: v for k, v in result.items() if k in ("verification", "median_achieved", "promising_arm",
                                                                 "runs")}, indent=1, default=str)[:6000])


# ------------------------------------------------------------------------------------------------ runs
def postprocess_runs(model, preprocess, coco, tune, frozen, rows, arm, coder):
    by_image = {}
    for r in rows:
        by_image.setdefault(r["image_id"], []).append(r)
    images = frozen["images"] if frozen["smoke"] else tune
    common, dets = [], {k: [] for k in ("baseline", "required", "arm")}
    per_image, target_rec, exact_ok = [], [], True
    for iid in images:
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        logits, decoded = head_out["cls_logits"][0], u["decoded"]
        plan = by_image.get(iid, [])
        if not plan:
            common.append(dose.det_array(final, iid))
            continue
        ih, iw = u["size"]
        base = soo.run(model, u, logits, decoded, x_img)
        dec_r, log_r = decoded.clone(), logits.clone()
        for r in plan:
            i = r["anchor"]
            box = coder.decode_single((u["reg"][i].double() + torch.tensor(r["target"][:4]))[None].float(),
                                      u["anchors"][i][None])
            dec_r[i] = box_ops.clip_boxes_to_image(box, (ih, iw))[0]
            log_r[i, r["category_id"]] += r["delta"]
        changed = set(torch.nonzero((dec_r != decoded).any(1))[:, 0].tolist())
        exact_ok &= changed <= {r["anchor"] for r in plan}
        required = soo.run(model, u, log_r, dec_r, x_img)
        delta = sum(window_delta(u["x"].shape, r["cell"], ARMS[arm], r["arms"][arm]["edit"]) for r in plan)
        hook = AddDelta(model.backbone.features[0], delta, allowed_mask(u["x"].shape, [r["cell"] for r in plan]))
        try:
            _, out = pilot.forward(model, u["images"].tensors)
        finally:
            hook.remove()
        dec_a = box_ops.clip_boxes_to_image(coder.decode_single(out["bbox_regression"][0], u["anchors"]), (ih, iw))
        real = soo.run(model, u, out["cls_logits"][0], dec_a, x_img)
        anns, gtb, labels = nms.gt_of(coco, iid)
        index_of = {a["id"]: k for k, a in enumerate(anns)}
        small = [a["area"] <= soo.SMALL for a in anns]
        runs = dict(baseline=base, required=required, arm=real)
        row = dict(image_id=iid)
        for thr in soo.THRESHOLDS:
            m = {k: set(nms.greedy(v["final"]["boxes"], v["final"]["scores"], v["final"]["labels"], gtb, labels,
                                   thr)[1]) for k, v in runs.items()}
            row[str(thr)] = {k: dict(gain=len(m[k] - m["baseline"]), loss=len(m["baseline"] - m[k]),
                                     small_net=sum(small[g] for g in m[k]) - sum(small[g] for g in m["baseline"]))
                             for k in ("required", "arm")}
            for r in plan:
                g = index_of[r["ann_id"]]
                target_rec.append(dict(ann_id=r["ann_id"], threshold=thr, required=g in m["required"],
                                       arm=g in m["arm"], baseline=g in m["baseline"]))
        for k, v in runs.items():
            dets[k].append(dose.det_array(v["final"], iid))
        per_image.append(row)
    out = {}
    for thr in soo.THRESHOLDS:
        tr = [x for x in target_rec if x["threshold"] == thr]
        res = dict(targets=len(tr), recovered_required=sum(x["required"] for x in tr),
                   recovered_arm=sum(x["arm"] for x in tr), recovered_baseline=sum(x["baseline"] for x in tr))
        for k in ("required", "arm"):
            vals = [r[str(thr)][k] for r in per_image]
            d = np.array([v["small_net"] for v in vals] + [0] * (len(images) - len(vals)), float)
            rng = np.random.default_rng(SEED)
            boot = d[rng.integers(0, len(d), (REPS, len(d)))].sum(1)
            res[k] = dict(gain=sum(v["gain"] for v in vals), loss=sum(v["loss"] for v in vals),
                          small_net=float(d.sum()), small_net_ci95=[float(np.percentile(boot, 2.5)),
                                                                     float(np.percentile(boot, 97.5))]
                          if len(d) >= 5 else None)
        out[str(thr)] = res
    eval_images = frozen["images"] if frozen["smoke"] else tune
    out["ap"] = {k: dose.coco_ap(coco, np.concatenate(common + v), eval_images) for k, v in dets.items()}
    out["arm"] = arm
    flags = [x["required"] for x in target_rec if x["threshold"] == 0.5]
    agreement = dict(required_recovered_at_0_5=sum(flags), of=len(flags))
    return out, exact_ok, agreement


# ------------------------------------------------------------------------------------------------ summaries
def quart(x, digits=3):
    x = np.asarray(x, float)
    return f"{np.median(x):.{digits}f} [{np.percentile(x, 25):.{digits}f}, {np.percentile(x, 75):.{digits}f}]"


def arm_summary(rows):
    out = {}
    for arm in ARMS:
        a = [r["arms"][arm] for r in rows]
        tgt = np.array([r["target"] for r in rows])
        ex = np.array([x["exact"] for x in a])
        comp = {}
        for k, name in enumerate(("dx", "dy", "dw", "dh", "logit")):
            m = abs(tgt[:, k]) > 1e-9
            ratio = ex[m, k] / tgt[m, k]
            comp[name] = dict(n=int(m.sum()), median_ratio=float(np.median(ratio)) if m.any() else None,
                              q1=float(np.percentile(ratio, 25)) if m.any() else None,
                              q3=float(np.percentile(ratio, 75)) if m.any() else None)
        lin_err = np.array([np.linalg.norm(np.array(x["linear"]) - np.array(x["exact"])) for x in a])
        out[arm] = dict(achieved=[x["achieved"] for x in a], needed_ratio=[x["needed_ratio"] for x in a],
                        within_budget=float(np.mean([x["needed_ratio"] <= 1 for x in a])),
                        achieved_ge_0_5=float(np.mean([x["achieved"] >= 0.5 for x in a])),
                        achieved_ge_0_9=float(np.mean([x["achieved"] >= 0.9 for x in a])),
                        no_progress=float(np.mean([x["achieved"] <= 0 for x in a])),
                        components=comp, linear_vs_exact_median=float(np.median(lin_err)),
                        iou_gain=[x["iou"] - r["iou_before"] for x, r in zip(a, rows)],
                        p_gain=[x["p_target"] - r["p_before"] for x, r in zip(a, rows)])
    out["required"] = dict(iou_gain=[r["iou_required"] - r["iou_before"] for r in rows],
                           p_gain=[r["p_required"] - r["p_before"] for r in rows])
    return out


def report(r, frozen):
    s, v = r["arm_summary"], r["verification"]
    lines = ["# Can inputs 72 and 53 produce the required box and score corrections?", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two subset images; it verifies the pipeline.", ""]
    sc = {k: n for k, n in frozen["setting_counts"].items() if n}
    lines += [
        f"{r['targets']} dose-recovered missed small objects with interior level-0 anchors, in {r['images']} images. "
        "Each target's required correction is its smallest recovering dose setting (by α + δ/1.5): the encoded box "
        f"change α(o_gt − o₀) plus a target-class logit change δ. Setting counts: {sc}. Each arm's edit is the "
        "budget-limited least-squares solution toward that 5-component correction from the exact local Jacobian. "
        f"The common L2 budget is {r['budget_l2']:.3f}, the full-strength natural input-72 change over the 3×3 window. "
        "[Protocol](../../../small_object_reach_protocol.md) · [Frozen subset](../" + Path(r["frozen"]).name + ")", "",
        "Verification: " + ", ".join(f"{k} {val}" if isinstance(val, (bool, dict)) else f"{k} {val:.1e}"
                                     for k, val in v.items()) + ".", "",
        "## Correction achieved by each arm (exact local responses)", "",
        "| Arm | Fraction of required correction achieved | ≥ 0.5 | ≥ 0.9 | No progress | Linear edit needed / budget "
        "| Full correction within budget | IoU gain | Target-class probability gain |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        x = s[arm]
        lines.append(f"| {arm} | {quart(x['achieved'])} | {x['achieved_ge_0_5']:.1%} | {x['achieved_ge_0_9']:.1%} | "
                     f"{x['no_progress']:.1%} | {quart(x['needed_ratio'], 2)} | {x['within_budget']:.1%} | "
                     f"{quart(x['iou_gain'])} | {quart(x['p_gain'], 4)} |")
    req = s["required"]
    lines += [f"| required (dose setting) | 1 | — | — | — | — | — | {quart(req['iou_gain'])} | "
              f"{quart(req['p_gain'], 4)} |", "",
              "Median [quartiles]. Fraction achieved is 1 − ‖exact − required‖/‖required‖ over the four encoded "
              "offsets and the logit. Linear edit needed / budget is ‖J⁺t‖/B.", "",
              "| Arm | dx achieved/required | dy | dw | dh | logit | Median ‖linear − exact‖ |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ARMS:
        c = s[arm]["components"]
        f = lambda k: "—" if c[k]["median_ratio"] is None else f"{c[k]['median_ratio']:.2f} (n={c[k]['n']})"
        lines.append(f"| {arm} | {f('dx')} | {f('dy')} | {f('dw')} | {f('dh')} | {f('logit')} | "
                     f"{s[arm]['linear_vs_exact_median']:.2e} |")
    ru = r["runs"]
    lines += ["", f"## Normal postprocessing for the promising arm ({r['promising_arm']})", "",
              f"The arm was chosen by the prespecified rule (highest median fraction achieved: "
              + ", ".join(f"{k} {m:.3f}" for k, m in r["median_achieved"].items()) + "). Its edits are added jointly "
              "per image to the projection input, and every box and class score comes from that patched forward. The "
              "required run writes each target's required box and logit change directly.", "",
              "| IoU | Run | Subset targets recovered | Gross gains / losses (all objects) | Net small-object matches "
              "[95% CI] |", "|---|---|---:|---:|---:|"]
    for thr in soo.THRESHOLDS:
        x = ru[str(thr)]
        for k, name in (("required", "required correction"), ("arm", f"{r['promising_arm']} edit (real)")):
            ci = x[k]["small_net_ci95"]
            lines.append(f"| {thr:.2f} | {name} | {x[f'recovered_{k}']} of {x['targets']} | +{x[k]['gain']} / "
                         f"−{x[k]['loss']} | {x[k]['small_net']:+.0f}" + (f" [{ci[0]:+.0f}, {ci[1]:+.0f}]" if ci else "")
                         + " |")
    lines += ["", "| Run | AP small | AP50 small | AP75 small | AP all |", "|---|---:|---:|---:|---:|"]
    for k in ("baseline", "required", "arm"):
        a = ru["ap"][k]
        lines.append(f"| {k} | {100 * a['ap_small']:.2f} | {100 * a['ap50_small']:.2f} | {100 * a['ap75_small']:.2f} | "
                     f"{100 * a['ap_all']:.2f} |")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--tag", required=True)
    f.add_argument("--smoke", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--frozen", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    {"freeze": freeze, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
