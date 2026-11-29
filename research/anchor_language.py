"""Trace a fixed SSDLite anchor through its classification and box readouts."""
import contextlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.ops import box_iou

COCO_ROOT = Path.home() / "data/coco"
GROUP = [255, 229, 43, 173]
OUTPUT = Path(__file__).parent / "audit" / "anchor_language.json"


def main():
    torch.set_num_threads(4)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(COCO_ROOT / "annotations/instances_val2017.json"))
    ids = sorted(coco.getImgIds())
    random.Random(0).shuffle(ids)
    ids = ids[2500:2600]
    rng = np.random.default_rng(71)
    pool = [channel for channel in range(672) if channel not in GROUP]
    groups = {"ranked_group": GROUP}
    groups.update({f"random_{i}": rng.choice(pool, 4, replace=False).tolist() for i in range(6)})
    records = []
    block = model.backbone.features[0]

    preprocess = weights.transforms()
    with torch.inference_mode():
        for image_id in ids:
            info = coco.imgs[image_id]
            annotations = coco.imgToAnns[image_id]
            annotations = [ann for ann in annotations if not ann["iscrowd"] and min(ann["bbox"][2:]) > 0]
            if not annotations:
                continue
            image = read_image(str(COCO_ROOT / "val2017" / info["file_name"]), mode=ImageReadMode.RGB)
            inputs, _ = model.transform([preprocess(image)])
            features = list(model.backbone(inputs.tensors).values())
            anchors = model.anchor_generator(inputs, features)[0]
            height, width = inputs.image_sizes[0]
            x, y, w, h = torch.tensor([ann["bbox"] for ann in annotations]).T
            boxes = torch.stack((x, y, x + w, y + h), dim=1)
            boxes *= torch.tensor([width / info["width"], height / info["height"]] * 2)
            prior_ious, chosen = box_iou(boxes, anchors).max(dim=1)
            base = model.head(features)
            base_logits = base["cls_logits"][0]
            base_coords = base["bbox_regression"][0]
            first_count = features[0].shape[-2] * features[0].shape[-1] * model.anchor_generator.num_anchors_per_location()[0]
            chosen = chosen[prior_ious >= 0.3]
            if not len(chosen):
                continue
            keep = prior_ious >= 0.3
            boxes = boxes[keep]
            categories = torch.tensor([ann["category_id"] for ann in annotations])[keep]
            fixed_anchors = anchors[chosen]
            orig_boxes = model.box_coder.decode_single(base_coords[chosen], fixed_anchors)
            orig_ious = box_iou(orig_boxes, boxes).diag()
            selected_logits = base_logits[chosen, categories]
            for name, channels in groups.items():
                def mask(_module, _args, output):
                    edited = output.clone()
                    edited[:, channels] = 0
                    return edited

                hook = block.register_forward_hook(mask)
                try:
                    edited = list(model.backbone(inputs.tensors).values())
                finally:
                    hook.remove()
                changed = model.head(edited)
                logits = changed["cls_logits"][0, chosen, categories] - selected_logits
                coords = changed["bbox_regression"][0, chosen]
                decoded = model.box_coder.decode_single(coords, fixed_anchors)
                decoded_ious = box_iou(decoded, boxes).diag()
                deltas = coords - base_coords[chosen]
                for i in range(len(chosen)):
                    records.append({
                        "group": name,
                        "image_id": image_id,
                        "category_id": int(categories[i]),
                        "source": "features.0" if chosen[i] < first_count else "later",
                        "anchor_index": int(chosen[i]),
                        "logit_delta": float(logits[i]),
                        "bbox_delta": deltas[i].tolist(),
                        "iou_delta": float(decoded_ious[i] - orig_ious[i]),
                        "baseline_iou": float(orig_ious[i]),
                    })
    summary = {}
    for name in groups:
        for source in ("features.0", "later"):
            rows = [r for r in records if r["group"] == name and r["source"] == source]
            if not rows:
                continue
            box_deltas = np.asarray([row["bbox_delta"] for row in rows])
            summary[f"{name}/{source}"] = {
                "objects": len(rows),
                "images": len({r["image_id"] for r in rows}),
                "categories": len({r["category_id"] for r in rows}),
                "mean_abs_logit_delta": float(np.mean([abs(r["logit_delta"]) for r in rows])),
                "mean_abs_bbox_delta": np.abs(box_deltas).mean(axis=0).tolist(),
                "mean_signed_bbox_delta": box_deltas.mean(axis=0).tolist(),
                "fraction_negative_bbox_delta": (box_deltas < 0).mean(axis=0).tolist(),
                "mean_baseline_iou": float(np.mean([r["baseline_iou"] for r in rows])),
                "mean_iou_delta": float(np.mean([r["iou_delta"] for r in rows])),
            }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps({
        "weights": str(weights), "split": "COCO val2017, seed-0 shuffle positions 2500:2600",
        "encoded_box_order": ["dx", "dy", "dw", "dh"], "minimum_anchor_iou": 0.3,
        "groups": groups, "summary": summary, "records": records,
    }, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
