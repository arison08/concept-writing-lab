"""Compare 320 px and 384 px SSDLite inference on the FCOS tuning cohort."""
import argparse
import json
from pathlib import Path

import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import clip_boxes_to_image

import fcos_aug_pilot as pilot


WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
ARM = "scale:1.2"
SOURCE = pilot.OUT / "discovery__v1" / "manifest.json"


@torch.inference_mode()
def forward(model, image, size):
    transform = model.transform
    transform.fixed_size = (size, size)
    try:
        original = [tuple(image.shape[-2:])]
        batch, _ = transform([image])
        assert batch.image_sizes == [(size, size)]
        features = list(model.backbone(batch.tensors).values())
        head = model.head(features)
        anchors = model.anchor_generator(batch, features)
        detections = model.postprocess_detections(head, anchors, batch.image_sizes)
        detections = transform.postprocess(detections, batch.image_sizes, original)[0]
        boxes = model.box_coder.decode_single(head["bbox_regression"][0], anchors[0])
        boxes = resize_boxes(clip_boxes_to_image(boxes, batch.image_sizes[0]), batch.image_sizes[0], original[0])
        scores = head["cls_logits"][0].softmax(dim=-1)[:, pilot.PERSON]
        counts = [f.shape[-2] * f.shape[-1] * n for f, n in
                  zip(features, model.anchor_generator.num_anchors_per_location(), strict=True)]
        levels = torch.repeat_interleave(torch.arange(len(counts), device=image.device),
                                         torch.tensor(counts, device=image.device))
        meta = {"input_hw": [size, size], "clip_fraction": 0.0,
                "cap_hit": len(detections["scores"]) >= model.detections_per_img}
        return detections, {"boxes": boxes, "scores": scores, "level": levels}, meta
    finally:
        transform.fixed_size = (320, 320)


@torch.inference_mode()
def check_forward(model, image):
    for size in (320, 384):
        observed, raw, _ = forward(model, image, size)
        model.transform.fixed_size = (size, size)
        try:
            expected = model([image])[0]
        finally:
            model.transform.fixed_size = (320, 320)
        assert all(torch.equal(observed[key], expected[key]) for key in expected)
        assert len(raw["boxes"]) == len(raw["scores"]) == len(raw["level"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="Use a separate tag for a smoke run")
    args = parser.parse_args()
    source = json.loads(SOURCE.read_text())
    coco, _, positions, _ = pilot.coco_and_order()
    ids = source["image_ids"][:args.limit]
    if not ids or any(not 0 <= positions[i] < 500 for i in ids):
        raise SystemExit("Expected a nonempty COCO tuning cohort")
    device = torch.device(args.device)
    model = ssdlite320_mobilenet_v3_large(weights=WEIGHTS, score_thresh=0.05).to(device).eval()
    check_forward(model, pilot.load_image(coco, ids[0], device)[0])
    run = pilot.REPO / "research/audit/ssdlite_aug" / args.tag
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS.url).name
    manifest = {"image_ids": ids, "source_sha256": pilot.sha(SOURCE),
                "script_sha256": pilot.sha(Path(__file__)), "matcher_sha256": pilot.sha(Path(pilot.__file__)),
                "weights_sha256": pilot.sha(checkpoint), "device": str(device), "torch": torch.__version__,
                "torchvision": pilot.torchvision.__version__, "sizes": [320, 384],
                "floor": 0.05, "band": [0.30, 0.50], "bootstrap": {"n": 5000, "level": 0.95, "seed": 0}}
    path = run / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest or (run / "summary.json").exists():
            raise SystemExit("Run exists with different inputs or is complete. Use a fresh tag.")
    else:
        pilot.write_new(path, manifest)
    shards = run / "shards"
    shards.mkdir(exist_ok=True)
    records = []
    for index, iid in enumerate(ids, 1):
        path = shards / f"image_{iid}.json.gz"
        if path.exists():
            records.append(pilot.read_gz(path))
            continue
        image, sha = pilot.load_image(coco, iid, device)
        anns = pilot.person_anns(coco, iid)
        arms = {key: pilot.arm_record(*forward(model, image, size), anns)
                for key, size in (("baseline", 320), (ARM, 384))}
        record = {"image_id": iid, "file_sha256": sha, "annotations": anns, "arms": arms}
        pilot.write_gz(path, record)
        records.append(record)
        print(f"[{index}/{len(ids)}] image {iid}", flush=True)
    summary, rows = pilot.score_arm(records, ARM, 0.30, 0.50, 5000, 0.95, 0)
    census, misses = pilot.miss_census(records, 0.05)
    pilot.write_rows(run / "cohort_rows.csv", rows)
    pilot.write_rows(run / "miss_rows.csv", misses)
    pilot.write_new(run / "summary.json", {"result": summary, "baseline_miss_census": census})
    print("\n".join(pilot.table([summary])))
    print(f"Baseline misses: {census}")


if __name__ == "__main__":
    main()
