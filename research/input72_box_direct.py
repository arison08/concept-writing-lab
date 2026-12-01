"""Direct box-edit control for the oracle input-72 NMS run (tuning only).

Protocol: research/input72_box_direct_protocol.md. The planned oracle boxes replace the decoded boxes at their target
anchors; every other box stays at baseline, class logits stay fixed, and normal NMS and matching are re-run. The result
is compared with the activation-patch run, which also moved other boxes and let nearby edits interact.

  score --plan PATH --patch-run DIR --tag T

Held-out scoring is pending. [4000:5000] and the proposed final cohort stay sealed.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou

import input72_box_choice as bc
import input72_box_edit as pilot
import input72_box_nms as nms
import rome_feasibility as rome
from spatial_trace_runner import store

OUT = nms.OUT
PROTOCOL = store.REPO / "research/input72_box_direct_protocol.md"
REPS, SEED = 5000, 20261207
LABEL = ("Tuning-only oracle control: ground truth chooses each edit, the chosen box replaces only its target box, "
         "class scores stay fixed, and normal NMS and matching are re-run. Held-out scoring is pending.")


def postprocess_boxes(model, u, logits, decoded, x_img):
    """input72_box_nms.postprocess, starting from decoded clipped boxes instead of regression outputs."""
    with torch.no_grad():
        pp = rome.traced_postprocess(model, logits, decoded)
        keep = pp["keep"]
        h0, w0 = x_img.shape[-2:]
        final = model.transform.postprocess([{"boxes": pp["boxes"][keep].clone(), "scores": pp["scores"][keep],
                                              "labels": pp["labels"][keep]}], u["images"].image_sizes, [(h0, w0)])[0]
    return dict(decoded=decoded, final=final, ids=list(zip(pp["anchor"][keep].tolist(), pp["labels"][keep].tolist())))


def score(args):
    root = OUT / f"direct__{args.tag}"
    if root.exists():
        raise SystemExit(f"{root} exists")
    ppath, patch_dir = Path(args.plan), Path(args.patch_run)
    p = json.loads(ppath.read_text())
    patch = json.loads((patch_dir / "score.json").read_text())
    patch_rows = {r["image_id"]: r for r in json.loads((patch_dir / "records.json").read_text())["images"]}
    if patch["plan_sha256"] != store.sha256(ppath):
        raise SystemExit("plan differs from the one the activation-patch run used")
    torch.set_num_threads(args.threads)
    _, model, preprocess, coco, tune, _ = pilot.load()
    by_image = {}
    for e in p["edits"]:
        by_image.setdefault(e["image_id"], []).append(e)
    images = tune if not p["smoke"] else p["edit_images"]
    assert [r for r in images] == list(patch_rows)
    checks = dict(baseline_postprocess_reproduced=True, only_planned_anchors_changed=True,
                  planned_boxes_exact=True, baseline_tp_equals_patch_run=True)
    rows, t0 = [], time.time()
    for count, iid in enumerate(images, 1):
        x_img = pilot.image_tensor(preprocess, coco, iid)
        u, pp, final = bc.detections(model, x_img)
        _, head_out = pilot.forward(model, u["images"].tensors)
        logits = head_out["cls_logits"][0]
        base = postprocess_boxes(model, u, logits, u["decoded"], x_img)
        checks["baseline_postprocess_reproduced"] &= bool(torch.equal(base["final"]["boxes"], final["boxes"])
                                                          and torch.equal(base["final"]["labels"], final["labels"]))
        edits = by_image.get(iid, [])
        if edits:
            decoded = u["decoded"].clone()
            for e in edits:
                decoded[e["anchor"]] = torch.tensor(e["isolated_box"], dtype=decoded.dtype)
            changed = set(torch.nonzero((decoded != u["decoded"]).any(1))[:, 0].tolist())
            checks["only_planned_anchors_changed"] &= changed <= {e["anchor"] for e in edits}
            checks["planned_boxes_exact"] &= all(torch.equal(decoded[e["anchor"]],
                                                             torch.tensor(e["isolated_box"], dtype=decoded.dtype))
                                                 for e in edits)
            after = postprocess_boxes(model, u, logits, decoded, x_img)
        else:
            after = base
        anns, gtb, labels = nms.gt_of(coco, iid)
        row = dict(image_id=iid, edits=len(edits))
        kept_b, kept_a = set(base["ids"]), set(after["ids"])
        row["nms_entered"] = sorted(map(list, kept_a - kept_b))
        row["nms_left"] = sorted(map(list, kept_b - kept_a))
        row["moved_boxes"] = int(sum(1 for k, i in enumerate(after["ids"]) if i in kept_b and float(
            (after["final"]["boxes"][k] - base["final"]["boxes"][base["ids"].index(i)]).abs().max()) > 0))
        for thr in nms.THRESHOLDS:
            row[str(thr)] = nms.changes(base, after, anns, gtb, labels, thr)
            pr = patch_rows[iid][str(thr)]
            checks["baseline_tp_equals_patch_run"] &= (row[str(thr)]["tp_before"] == pr["tp_before"]
                                                       and row[str(thr)]["tp_before_all"] == pr["tp_before_all"])
        rows.append(row)
        if count % 100 == 0 or count == len(images):
            print(f"[{count}/{len(images)}] images, {time.time() - t0:.0f}s", flush=True)
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise SystemExit(f"verification failed: {failed}")
    direct = nms.summarize(rows, [])
    comparison = compare(rows, patch_rows)
    root.mkdir(parents=True)
    result = dict(label=LABEL, smoke=p["smoke"], plan=store.rel(ppath), plan_sha256=store.sha256(ppath),
                  patch_run=store.rel(patch_dir), patch_score_sha256=store.sha256(patch_dir / "score.json"),
                  script_sha256=store.sha256(__file__), protocol_sha256=store.sha256(PROTOCOL), images=len(rows),
                  verification=checks, direct=direct, patch=patch["summary"], comparison=comparison)
    store.write_json(root / "score.json", result)
    store.write_json(root / "records.json", dict(label=LABEL, images=rows))
    (root / "report.md").write_text(report(result))
    print(json.dumps(dict(verification=checks, comparison=comparison), indent=1, default=str))


def compare(rows, patch_rows):
    out = {}
    for thr in nms.THRESHOLDS:
        t = str(thr)
        res = {}
        for scope, before, after in (("person", "tp_before", "tp_after"), ("all", "tp_before_all", "tp_after_all")):
            d = np.array([(r[t][after] - r[t][before]) - (patch_rows[r["image_id"]][t][after] -
                                                          patch_rows[r["image_id"]][t][before]) for r in rows], float)
            rng = np.random.default_rng(SEED)
            boot = d[rng.integers(0, len(d), (REPS, len(d)))].sum(1)
            res[f"{scope}_direct_minus_patch"] = dict(
                total=float(d.sum()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                if len(d) >= 5 else None, images_differing=int((d != 0).sum()))
        for kind in ("gained", "lost"):
            key = lambda r, src: {(src["image_id"] if "image_id" in src else r["image_id"], e["ann_id"])
                                  for e in src[t]["events"] if e["gained"] == (kind == "gained")
                                  and e["category_id"] == bc.PERSON}
            dset = set().union(*[key(r, r) for r in rows])
            pset = set().union(*[key(r, patch_rows[r["image_id"]]) for r in rows])
            res[f"person_{kind}_overlap"] = dict(both=len(dset & pset), direct_only=len(dset - pset),
                                                 patch_only=len(pset - dset))
        out[t] = res
    return out


def report(r):
    d, pt, c = r["direct"], r["patch"], r["comparison"]
    lines = ["# Direct box edits versus activation patches through NMS and matching", "", f"**{LABEL}**", ""]
    if r["smoke"]:
        lines += ["**Smoke run** on the activation-patch smoke images; it verifies the pipeline.", ""]
    lines += [
        f"Same plan as the activation-patch run: {d['edits'] or pt['edits']} oracle-chosen edits in "
        f"{pt['edited_images']} of {r['images']} tuning images. In the direct control, only the target anchors' "
        "decoded boxes change, to exactly the planned boxes. Every other box and all class logits stay at baseline. "
        "[Protocol](../../../input72_box_direct_protocol.md) · [Plan](../" + Path(r["plan"]).name + ") · "
        f"[Activation-patch report](../{Path(r['patch_run']).name}/report.md)", "",
        "Verification: " + ", ".join(f"{k} {v}" for k, v in r["verification"].items()) + ".", "",
        "## Match changes", "",
        "| IoU | Run | Person TP before → after | Person gains (box / NMS / assignment) | Person losses (box / NMS / "
        "assignment) | Person net [95% CI] | All-class net [95% CI] |", "|---|---|---|---|---|---:|---:|"]
    for thr in nms.THRESHOLDS:
        for name, s in (("direct boxes", d), ("activation patch", pt)):
            x = s[str(thr)]

            def causes(k):
                b = x[k + "_by_cause"]
                return f"{x[k]} ({b['box']} / {b['nms']} / {b['assignment']})"

            def net(n):
                ci = n["ci95"]
                return f"{n['total']:+.0f}" + (f" [{ci[0]:+.0f}, {ci[1]:+.0f}]" if ci else "")
            lines.append(f"| {thr:.2f} | {name} | {x['person_tp_before']} → {x['person_tp_after']} | "
                         f"{causes('person_gained')} | {causes('person_lost')} | {net(x['person_net'])} | "
                         f"{net(x['all_net'])} |")
    lines += ["", "| IoU | Direct − patch, person net [95% CI] | Direct − patch, all-class net [95% CI] | "
              "Person gains: both / direct only / patch only | Person losses: both / direct only / patch only |",
              "|---|---:|---:|---|---|"]
    for thr in nms.THRESHOLDS:
        x = c[str(thr)]

        def diff(n):
            ci = n["ci95"]
            return f"{n['total']:+.0f}" + (f" [{ci[0]:+.0f}, {ci[1]:+.0f}]" if ci else "")
        g, l = x["person_gained_overlap"], x["person_lost_overlap"]
        lines.append(f"| {thr:.2f} | {diff(x['person_direct_minus_patch'])} | {diff(x['all_direct_minus_patch'])} | "
                     f"{g['both']} / {g['direct_only']} / {g['patch_only']} | "
                     f"{l['both']} / {l['direct_only']} / {l['patch_only']} |")
    lines += ["", "## NMS and side effects", "",
              "| Run | Entered kept set (persons) | Left kept set (persons) | Kept boxes moved (targets included) |",
              "|---|---:|---:|---:|"]
    for name, s in (("direct boxes", d), ("activation patch", pt)):
        lines.append(f"| {name} | {s['nms_entered']} ({s['nms_entered_person']}) | {s['nms_left']} "
                     f"({s['nms_left_person']}) | {s['kept_boxes_moved']} |")
    lines += ["", "Moved boxes count kept detections whose final box changed. In the direct control, only planned "
              "target boxes can move.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--plan", required=True)
    s.add_argument("--patch-run", required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    score(args)


if __name__ == "__main__":
    main()
