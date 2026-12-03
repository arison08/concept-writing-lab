"""Trace the postprocessing stage reached by baseline SSDLite person misses."""
import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.ops import batched_nms, box_iou, clip_boxes_to_image

import fcos_aug_pilot as pilot
import ssdlite_aug_comparison as ssd


def stages(model, head, anchors, shapes, native):
    boxes = clip_boxes_to_image(model.box_coder.decode_single(head["bbox_regression"][0], anchors[0]), shapes[0])
    scores = head["cls_logits"][0].softmax(-1)
    stage = torch.zeros(len(boxes), dtype=torch.int64, device=boxes.device)
    stage[scores[:, pilot.PERSON] > model.score_thresh] = 1
    locs, labels, values = [], [], []
    for label in range(1, scores.size(1)):
        score = scores[:, label]
        eligible = torch.where(score > model.score_thresh)[0]
        top, order = score[eligible].topk(min(len(eligible), model.topk_candidates))
        locs.append(eligible[order])
        values.append(top)
        labels.append(torch.full_like(order, label))
    locs, values, labels = map(torch.cat, (locs, values, labels))
    person = labels == pilot.PERSON
    stage[locs[person]] = 2
    keep = batched_nms(boxes[locs], values, labels, model.nms_thresh)
    stage[locs[keep[person[keep]]]] = 3
    final = keep[:model.detections_per_img]
    stage[locs[final[person[final]]]] = 4
    for key, value in (("boxes", boxes[locs[final]]), ("scores", values[final]), ("labels", labels[final])):
        if not torch.equal(value, native[0][key]):
            raise RuntimeError(f"SSD postprocessing replay differs for {key}")
    return stage


@torch.inference_mode()
def trace_image(model, image, record):
    baseline = record["arms"]["baseline"]
    resized = record["arms"][ssd.ARM]
    missed = [a for a in record["annotations"] if not a["crowd"] and baseline["match"][str(a["ann"])]["score"] is None]
    if not missed:
        return []
    native = model.postprocess_detections
    stage = None

    def trace(head, anchors, shapes):
        nonlocal stage
        detections = native(head, anchors, shapes)
        stage = stages(model, head, anchors, shapes, detections)
        return detections

    with patch.object(model, "postprocess_detections", trace):
        dets, pre, meta = ssd.forward(model, image, 320)
    current = pilot.arm_record(dets, pre, meta, record["annotations"])
    if any(current["match"][k] != m for k, m in baseline["match"].items()):
        raise RuntimeError(f"Baseline replay assignment differs on image {record['image_id']}")
    truth = torch.tensor([a["bbox"] for a in missed], device=image.device, dtype=torch.float64)
    overlaps = box_iou(pre["boxes"].double(), truth) >= pilot.IOU
    names = ("score_floor", "top_k", "nms", "detection_cap", "assignment")
    rows = []
    for j, a in enumerate(missed):
        aid = str(a["ann"])
        eligible = stage[overlaps[:, j]]
        kind = names[int(eligible.max())] if eligible.numel() else "no_localized_box"
        score = resized["match"][aid]["score"]
        rows.append({"image_id": record["image_id"], "ann_id": a["ann"], "baseline_stage": kind,
                     "resize_score": score, "resize_matched": score is not None,
                     "resize_confident": score is not None and score >= ssd.THRESHOLD})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    source = json.loads((args.run / "manifest.json").read_text())
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(3)
    model = ssd.load_model(device)
    coco, _, _, _ = pilot.coco_and_order()
    out = ssd.RUNS / f"miss_trace__{args.tag}"
    if (out / "summary.json").exists():
        raise SystemExit("Use a fresh tag")
    rows = []
    for iid in source["image_ids"][:args.limit]:
        record = pilot.read_gz(args.run / "shards" / f"image_{iid}.json.gz")
        if not any(m["score"] is None for m in record["arms"]["baseline"]["match"].values()):
            continue
        image, digest = pilot.load_image(coco, iid, device)
        if digest != record["file_sha256"]:
            raise RuntimeError(f"Image content changed for {iid}")
        rows.extend(trace_image(model, image, record))
    groups = {}
    for row in rows:
        count = groups.setdefault(row["baseline_stage"], Counter())
        count.update({"misses": 1, "matched_after_resize": int(row["resize_matched"]),
                      "confident_after_resize": int(row["resize_confident"])})
    out.mkdir(parents=True, exist_ok=True)
    pilot.write_rows(out / "rows.csv", rows)
    result = {"source": pilot.rel(args.run), "source_manifest_sha256": pilot.sha(args.run / "manifest.json"),
              "script_sha256": pilot.sha(Path(__file__)), "device": str(device),
              "images_considered": len(source["image_ids"][:args.limit]), "by_stage": groups}
    pilot.write_new(out / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
