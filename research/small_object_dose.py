"""How much correction is enough? Partial box corrections x smaller score boosts on the frozen missed small objects.

Protocol: research/small_object_dose_protocol.md. Ground-truth-guided diagnostics on already-used tuning images.

  freeze [--smoke] --tag T     grid and targets (from small_object_factorial factorial_frozen__tune_v1); no edit applied
  score --frozen PATH --tag T  all 25 (alpha, delta) settings per image through normal postprocessing; recovery, matches,
                               COCO small-object AP, size of the change needed; replay of the factorial corners

Held-out images stay sealed; held-out scoring is pending.
"""

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from pycocotools.cocoeval import COCOeval
from torchvision.ops import box_iou
from torchvision.ops import boxes as box_ops

import input72_box_choice as bc
import input72_box_edit as pilot
import input72_box_nms as nms
import small_object_factorial as fac
import small_object_oracle as soo
from box_head_sensitivity import COHORT
from spatial_trace_runner import store

OUT = soo.OUT
PROTOCOL = store.REPO / "research/small_object_dose_protocol.md"
SOURCE = soo.OUT / "factorial_frozen__tune_v1.json"
SOURCE_RUN = soo.OUT / "factorial__tune_v1"
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
DELTAS = (0.0, 0.25, 0.5, 1.0, 1.5)
SETTINGS = [(a, d) for a in ALPHAS for d in DELTAS]
REPLAY = {(1.0, 0.0): "box", (0.0, 1.5): "score", (1.0, 1.5): "both"}
REPS, SEED = 5000, 20261210
LABEL = ("Ground-truth-guided diagnostics on the 500 already-used tuning images: partial box corrections (fraction "
         "alpha of the encoded offset gap to ground truth) crossed with smaller target-class logit boosts. Held-out "
         "scoring is pending.")


def key(s):
    return f"a{s[0]:g}_d{s[1]:g}"


# ------------------------------------------------------------------------------------------------ freeze
def freeze(args):
    path = OUT / f"dose_frozen__{args.tag}.json"
    if path.exists():
        raise SystemExit(f"{path} exists")
    src = json.loads(SOURCE.read_text())
    if src["smoke"]:
        raise SystemExit("the source must be the full factorial freeze")
    targets, images = src["targets"], src["images"]
    if args.smoke:
        with_target = [i for i in images if any(t["image_id"] == i for t in targets)][:2]
        images = with_target
        targets = [t for t in targets if t["image_id"] in images]
    store.write_json(path, dict(
        label=LABEL, smoke=args.smoke, protocol_sha256=store.sha256(PROTOCOL), script_sha256=store.sha256(__file__),
        source=store.rel(SOURCE), source_sha256=store.sha256(SOURCE), census_sha256=src["census_sha256"],
        cohort_ids_sha256=store.sha256(COHORT), alphas=list(ALPHAS), deltas=list(DELTAS),
        interpolation=("offsets o0 + alpha (o_gt - o0) in the detector's encoded units (box coder weights 10,10,5,5), "
                       "decoded and clipped; alpha 0 = unedited box, alpha 1 = ground-truth box as in the factorial"),
        sealed="tuning images only; final cohort read as IDs; [4000:5000] and held-out slices never read",
        images=images, targets=targets, n_targets=len(targets),
        n_target_images=len({t["image_id"] for t in targets})))
    print(f"Froze {len(targets)} targets in {len({t['image_id'] for t in targets})} images; {len(SETTINGS)} settings")


# ------------------------------------------------------------------------------------------------ score
def coco_ap(coco, rows, images):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(coco, coco.loadRes(rows), "bbox")
        ev.params.imgIds = list(images)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    p = ev.eval["precision"]

    def ap(t, area):
        x = p[t, :, :, area, 2]
        x = x[x > -1]
        return float(x.mean()) if x.size else None
    return dict(ap_small=float(ev.stats[3]), ap50_small=ap(0, 1), ap75_small=ap(5, 1), ap_all=float(ev.stats[0]),
                ap50_all=float(ev.stats[1]), ap75_all=float(ev.stats[2]))


def det_array(final, iid):
    b = final["boxes"].double().numpy()
    if not len(b):
        return np.zeros((0, 7))
    return np.column_stack([np.full(len(b), iid), b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1],
                            final["scores"].double().numpy(), final["labels"].double().numpy()])


def score(args):
    root = OUT / f"dose__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    fpath = Path(args.frozen)
    frozen = json.loads(fpath.read_text())
    if store.sha256(PROTOCOL) != frozen["protocol_sha256"] or store.sha256(SOURCE) != frozen["source_sha256"]:
        raise SystemExit("protocol or source targets changed since freeze")
    by_image = {}
    for t in frozen["targets"]:
        by_image.setdefault(t["image_id"], []).append(t)
    torch.set_num_threads(args.threads)
    _, model, preprocess, coco, tune, _ = pilot.load()
    assert set(frozen["images"]) <= set(tune)
    coder = model.box_coder
    checks = dict(unedited_checks_ok=True, baseline_postprocess_reproduced=True, identity_reproduced=True,
                  only_planned_rows=True, only_planned_entries=True, boost_max_abs_error=0.0,
                  alpha0_decode_max_abs_px=0.0, gt_roundtrip_max_abs_px=0.0)
    common, edited = [], {key(s): [] for s in SETTINGS}
    image_rows, target_rows, t0 = [], [], time.time()
    for count, iid in enumerate(frozen["images"], 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        logits, decoded, reg = head_out["cls_logits"][0], u["decoded"], u["reg"]
        base = soo.run(model, u, logits, decoded, x_img)
        checks["unedited_checks_ok"] &= all(v if isinstance(v, bool) else v < (1e-3 if "px" in k else 1e-4)
                                            for k, v in u["checks"].items())
        checks["baseline_postprocess_reproduced"] &= soo.same_final(base, dict(final=final))
        plan = by_image.get(iid, [])
        if not plan:
            common.append(det_array(final, iid))
            continue
        anns, gtb, labels = nms.gt_of(coco, iid)
        ih, iw = u["size"]
        h0, w0 = x_img.shape[-2:]
        scale = torch.tensor([iw / w0, ih / h0, iw / w0, ih / h0])
        index_of = {a["id"]: k for k, a in enumerate(anns)}
        small = [a["area"] <= soo.SMALL for a in anns]
        anchors = u["anchors"]
        info = []
        for t in plan:
            i, c, g = t["anchor"], t["category_id"], index_of[t["ann_id"]]
            gt320 = (gtb[g] * scale).to(decoded.dtype)
            o0 = reg[i]
            ogt = coder.encode_single(gt320[None], anchors[i][None])[0]
            boxes = {}
            for a in ALPHAS:
                if a == 0.0:
                    boxes[a] = decoded[i].clone()
                elif a == 1.0:
                    boxes[a] = gt320.clone()
                else:
                    o = o0 + a * (ogt - o0)
                    boxes[a] = box_ops.clip_boxes_to_image(coder.decode_single(o[None], anchors[i][None]), (ih, iw))[0]
            back0 = box_ops.clip_boxes_to_image(coder.decode_single(o0[None], anchors[i][None]), (ih, iw))[0]
            back1 = box_ops.clip_boxes_to_image(coder.decode_single(ogt[None], anchors[i][None]), (ih, iw))[0]
            checks["alpha0_decode_max_abs_px"] = max(checks["alpha0_decode_max_abs_px"],
                                                     float((back0 - decoded[i]).abs().max()))
            checks["gt_roundtrip_max_abs_px"] = max(checks["gt_roundtrip_max_abs_px"], float((back1 - gt320).abs().max()))
            p = {d: float(torch.softmax(logits[i] + d * torch.nn.functional.one_hot(torch.tensor(c), logits.shape[1]),
                                        -1)[c]) for d in DELTAS}
            info.append(dict(t=t, i=i, c=c, g=g, gt320=gt320, boxes=boxes, p=p))
        matched_base = {thr: set(nms.greedy(final["boxes"], final["scores"], final["labels"], gtb, labels, thr)[1])
                        for thr in soo.THRESHOLDS}
        row = dict(image_id=iid, targets=len(plan), settings={})
        recovered = {x["t"]["ann_id"]: {} for x in info}
        for s in SETTINGS:
            a, d = s
            dec_e, log_e = decoded.clone(), logits.clone()
            for x in info:
                dec_e[x["i"]] = x["boxes"][a]
                log_e[x["i"], x["c"]] += d
            rows_changed = set(torch.nonzero((dec_e != decoded).any(1))[:, 0].tolist())
            ent_changed = {tuple(e) for e in torch.nonzero(log_e != logits).tolist()}
            checks["only_planned_rows"] &= rows_changed <= {x["i"] for x in info}
            checks["only_planned_entries"] &= ent_changed <= {(x["i"], x["c"]) for x in info}
            if d:
                checks["boost_max_abs_error"] = max(checks["boost_max_abs_error"], max(
                    float(abs(log_e[x["i"], x["c"]] - logits[x["i"], x["c"]] - d)) for x in info))
            res = soo.run(model, u, log_e, dec_e, x_img)
            if s == (0.0, 0.0):
                checks["identity_reproduced"] &= soo.same_final(res, base)
            edited[key(s)].append(det_array(res["final"], iid))
            out = {}
            for thr in soo.THRESHOLDS:
                f = res["final"]
                m = set(nms.greedy(f["boxes"], f["scores"], f["labels"], gtb, labels, thr)[1])
                mb = matched_base[thr]
                out[str(thr)] = dict(gain=len(m - mb), loss=len(mb - m),
                                     small_net=sum(small[g] for g in m) - sum(small[g] for g in mb),
                                     all_net=len(m) - len(mb))
                for x in info:
                    recovered[x["t"]["ann_id"]][f"{key(s)}|{thr}"] = x["g"] in m
            row["settings"][key(s)] = out
        image_rows.append(row)
        for x in info:
            b0 = x["boxes"][0.0]
            geom = {}
            for a in ALPHAS:
                b = x["boxes"][a]
                cx0, cy0, w0_, h0_ = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2, b0[2] - b0[0], b0[3] - b0[1]
                cx, cy, w_, h_ = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]
                geom[f"{a:g}"] = dict(iou=float(box_iou(b[None].double(), x["gt320"][None].double())[0, 0]),
                                      shift_px=float(torch.hypot(cx - cx0, cy - cy0)),
                                      dlogw=float(abs(torch.log(w_ / w0_))), dlogh=float(abs(torch.log(h_ / h0_))))
            target_rows.append(dict(image_id=iid, ann_id=x["t"]["ann_id"], group=x["t"]["group"], anchor=x["i"],
                                    category_id=x["c"], recovered=recovered[x["t"]["ann_id"]], geometry=geom,
                                    p_target={f"{d:g}": v for d, v in x["p"].items()}))
        if count % 50 == 0 or count == len(frozen["images"]):
            print(f"[{count}/{len(frozen['images'])}] images, {time.time() - t0:.0f}s", flush=True)
    bad = [k for k, v in checks.items() if v is False]
    bad += [k for k in ("boost_max_abs_error", "alpha0_decode_max_abs_px") if checks[k] > 1e-4]
    if bad:
        raise SystemExit(f"verification failed: { {k: checks[k] for k in bad} }")
    print("Postprocessing done; running COCO evaluation per setting", flush=True)
    ap = {}
    for s in SETTINGS:
        arr = np.concatenate(common + edited[key(s)]) if (common or edited[key(s)]) else np.zeros((0, 7))
        ap[key(s)] = coco_ap(coco, arr, frozen["images"])
    checks["replay"] = replay(target_rows, ap, frozen["smoke"])
    if checks["replay"] and not checks["replay"]["pass"]:
        raise SystemExit(f"replay failed: {checks['replay']}")
    result = dict(label=LABEL, smoke=frozen["smoke"], frozen=store.rel(fpath), frozen_sha256=store.sha256(fpath),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL),
                  images=len(frozen["images"]), targets=len(target_rows), verification=checks, ap=ap,
                  run_level=run_level(image_rows, len(frozen["images"])), recovery=recovery(target_rows),
                  needed=needed(target_rows))
    root.mkdir(parents=True)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, images=image_rows, targets=target_rows))
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(verification=checks, ap={k: round(v["ap_small"], 4) for k, v in ap.items()}), indent=1))


def replay(target_rows, ap, smoke):
    run = soo.OUT / "factorial__smoke_v1" if smoke else SOURCE_RUN
    if not (run / "score.json").exists():
        return None
    ref = json.loads((run / "score.json").read_text())
    rec = json.loads((run / "records.json").read_text())["targets"]
    ref_rec = {(t["ann_id"], t["threshold"]): t for t in rec}
    ok, mism, ap_diff = True, 0, 0.0
    for s, cond in REPLAY.items():
        for t in target_rows:
            for thr in soo.THRESHOLDS:
                if t["recovered"][f"{key(s)}|{thr}"] != ref_rec[(t["ann_id"], thr)][cond]:
                    mism += 1
        for k, v in ref["ap"][cond].items():
            ap_diff = max(ap_diff, abs(v - ap[key(s)][k]))
    base_diff = max(abs(v - ap[key((0.0, 0.0))][k]) for k, v in ref["ap"]["baseline"].items())
    ok = mism == 0 and ap_diff < 1e-12 and base_diff < 1e-12
    return {"pass": ok, "against": store.rel(run), "recovery_mismatches": mism, "ap_max_abs_diff": ap_diff, "baseline_ap_max_abs_diff": base_diff}


# ------------------------------------------------------------------------------------------------ summaries
def run_level(rows, n_images):
    out = {}
    for s in SETTINGS:
        for thr in soo.THRESHOLDS:
            vals = [r["settings"][key(s)][str(thr)] for r in rows]
            d = np.array([v["small_net"] for v in vals] + [0] * (n_images - len(vals)), float)
            rng = np.random.default_rng(SEED)
            boot = d[rng.integers(0, len(d), (REPS, len(d)))].sum(1)
            out[f"{key(s)}|{thr}"] = dict(gain=sum(v["gain"] for v in vals), loss=sum(v["loss"] for v in vals),
                                          all_net=sum(v["all_net"] for v in vals), small_net=float(d.sum()),
                                          small_net_ci95=[float(np.percentile(boot, 2.5)),
                                                          float(np.percentile(boot, 97.5))] if len(d) >= 5 else None)
    return out


def recovery(targets):
    return {f"{key(s)}|{thr}": sum(t["recovered"][f"{key(s)}|{thr}"] for t in targets)
            for s in SETTINGS for thr in soo.THRESHOLDS}


def quartiles(x):
    x = np.asarray(x, float)
    if not len(x):
        return None
    return dict(n=len(x), median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)))


def needed(targets):
    out = {}
    for thr in soo.THRESHOLDS:
        # box-only arm
        first_a, iou_at, diou, shift, dlogw, dlogh, nonmono_a = [], [], [], [], [], [], 0
        for t in targets:
            flags = [t["recovered"][f"{key((a, 0.0))}|{thr}"] for a in ALPHAS]
            if any(flags):
                k = flags.index(True)
                a = ALPHAS[k]
                g = t["geometry"][f"{a:g}"]
                first_a.append(a)
                iou_at.append(g["iou"])
                diou.append(g["iou"] - t["geometry"]["0"]["iou"])
                shift.append(g["shift_px"])
                dlogw.append(g["dlogw"])
                dlogh.append(g["dlogh"])
                nonmono_a += not all(flags[k:])
        # score-only arm
        first_d, dp, nonmono_d = [], [], 0
        for t in targets:
            flags = [t["recovered"][f"{key((0.0, d))}|{thr}"] for d in DELTAS]
            if any(flags):
                k = flags.index(True)
                first_d.append(DELTAS[k])
                dp.append(t["p_target"][f"{DELTAS[k]:g}"] - t["p_target"]["0"])
                nonmono_d += not all(flags[k:])
        per_delta = {}
        for d in DELTAS:
            fa = []
            for t in targets:
                flags = [t["recovered"][f"{key((a, d))}|{thr}"] for a in ALPHAS]
                if any(flags):
                    fa.append(ALPHAS[flags.index(True)])
            per_delta[f"{d:g}"] = dict(recovered=len(fa), first_alpha=quartiles(fa),
                                       first_alpha_counts={f"{a:g}": fa.count(a) for a in ALPHAS})
        out[str(thr)] = dict(
            box=dict(recovered=len(first_a), first_alpha=quartiles(first_a),
                     first_alpha_counts={f"{a:g}": first_a.count(a) for a in ALPHAS}, iou_at_first=quartiles(iou_at),
                     iou_gain=quartiles(diou), shift_px=quartiles(shift), abs_dlogw=quartiles(dlogw),
                     abs_dlogh=quartiles(dlogh), non_monotone=nonmono_a),
            score=dict(recovered=len(first_d), first_delta=quartiles(first_d),
                       first_delta_counts={f"{d:g}": first_d.count(d) for d in DELTAS}, p_gain=quartiles(dp),
                       non_monotone=nonmono_d),
            first_alpha_by_delta=per_delta)
    return out


# ------------------------------------------------------------------------------------------------ report
def grid(title, value, fmt="{}"):
    lines = [title, "", "| Box correction α \\ boost δ | " + " | ".join(f"{d:g}" for d in DELTAS) + " |",
             "|---|" + "---:|" * len(DELTAS)]
    for a in ALPHAS:
        lines.append(f"| {a:g} | " + " | ".join(fmt.format(value((a, d))) for d in DELTAS) + " |")
    return lines + [""]


def q(x, digits=3):
    return "—" if x is None else f"{x['median']:.{digits}f} [{x['q1']:.{digits}f}, {x['q3']:.{digits}f}] (n={x['n']})"


def report(r):
    ap, rec, rl, nd = r["ap"], r["recovery"], r["run_level"], r["needed"]
    lines = ["# How much correction is enough?", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the first two tuning images with a target; it verifies the pipeline.", ""]
    lines += [
        f"{r['targets']} frozen missed small objects with their census anchors (from `factorial_frozen__tune_v1`), "
        f"{r['images']} images. Each setting moves every target anchor's encoded offsets a fraction α of the way to "
        "ground truth and adds δ to its target-class logit, jointly per image, and then runs normal postprocessing. "
        "Row α = 0 is the score-only arm and column δ = 0 the box-only arm. "
        "[Protocol](../../../small_object_dose_protocol.md) · [Frozen grid](../" + Path(r["frozen"]).name + ")", "",
        "Verification: " + ", ".join(f"{k} {v}" if isinstance(v, (bool, dict)) or v is None else f"{k} {v:.1e}"
                                     for k, v in r["verification"].items()) + ".", ""]
    lines += grid("## Small-object AP (0.50:0.95), COCO maxDets 100", lambda s: ap[key(s)]["ap_small"] * 100, "{:.2f}")
    lines += grid("## AP50 small", lambda s: ap[key(s)]["ap50_small"] * 100, "{:.2f}")
    lines += grid("## AP75 small", lambda s: ap[key(s)]["ap75_small"] * 100, "{:.2f}")
    for thr in soo.THRESHOLDS:
        lines += grid(f"## Recovered targets at IoU {thr:.2f} (of {r['targets']})",
                      lambda s, thr=thr: rec[f"{key(s)}|{thr}"])
        lines += grid(f"## Matches gained / lost (all objects) at IoU {thr:.2f}",
                      lambda s, thr=thr: f"+{rl[f'{key(s)}|{thr}']['gain']} / −{rl[f'{key(s)}|{thr}']['loss']}")
    lines += ["## Arms: net small-object matches versus baseline [95% CI]", "",
              "| Arm | Setting | IoU 0.50 | IoU 0.75 | AP small |", "|---|---|---:|---:|---:|"]
    f = lambda x: f"{x['small_net']:+.0f}" + (f" [{x['small_net_ci95'][0]:+.0f}, {x['small_net_ci95'][1]:+.0f}]"
                                               if x["small_net_ci95"] else "")
    for arm, settings in (("box only", [(a, 0.0) for a in ALPHAS[1:]]), ("score only", [(0.0, d) for d in DELTAS[1:]]),
                          ("both", [(a, d) for a, d in zip(ALPHAS[1:], DELTAS[1:])])):
        for s in settings:
            lines.append(f"| {arm} | α={s[0]:g}, δ={s[1]:g} | {f(rl[f'{key(s)}|0.5'])} | {f(rl[f'{key(s)}|0.75'])} | "
                         f"{ap[key(s)]['ap_small'] * 100:.2f} |")
    lines += ["", "## Size of the change needed to recover a target", ""]
    for thr in soo.THRESHOLDS:
        b, sc = nd[str(thr)]["box"], nd[str(thr)]["score"]
        lines += [f"IoU {thr:.2f}, median [quartiles]:", "",
                  f"- Box only: {b['recovered']} recovered; smallest α {q(b['first_alpha'], 2)} "
                  f"(counts {b['first_alpha_counts']}); IoU with ground truth there {q(b['iou_at_first'])}; IoU gain "
                  f"{q(b['iou_gain'])}; centre shift {q(b['shift_px'], 2)} px; |Δ log w| {q(b['abs_dlogw'])}; "
                  f"|Δ log h| {q(b['abs_dlogh'])}; non-monotone {b['non_monotone']}.",
                  f"- Score only: {sc['recovered']} recovered; smallest δ {q(sc['first_delta'], 2)} "
                  f"(counts {sc['first_delta_counts']}); target-class probability gain {q(sc['p_gain'], 4)}; "
                  f"non-monotone {sc['non_monotone']}.",
                  "- Smallest α by boost: " + "; ".join(
                      f"δ={d}: {x['recovered']} recovered, counts {x['first_alpha_counts']}"
                      for d, x in nd[str(thr)]["first_alpha_by_delta"].items()) + ".", ""]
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
