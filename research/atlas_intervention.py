"""Stage 3 of the atlas: intervention atlas for every features.0 channel (tuning split, 500 images).

For EACH of the 672 channels, zero that channel alone and record:
  overall_AP     : COCO AP on the tuning images
  cat_AP[80]     : AP for each of the 80 COCO categories
  head_cls_rel[6], head_reg_rel[6]
                 : relative change of the classification / box-regression outputs produced from
                   each of the six backbone sources (features.0 .. extra.3)

Resumable: one JSON line per channel is appended to research/results/atlas_intervention.jsonl.
Rerunning continues from the last finished channel.

Heavy: about 672 full evaluations (roughly 5 to 6 hours on the laptop GPU). Run it overnight.

Usage:
  nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --why="atlas stage 3" \
    .venv/bin/python research/atlas_intervention.py > research/results/atlas_intervention_log.txt 2>&1 &
"""
import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
JSONL = OUT / "atlas_intervention.jsonl"
C0 = 672
BATCH = 8
NAMES = ["features.0", "features.1", "extra.0", "extra.1", "extra.2", "extra.3"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"]
    cats = coco.loadCats(coco.getCatIds())
    cat_ids = [c["id"] for c in cats]
    K = len(cat_ids)

    # inputs and cached base head outputs (on CPU, half precision)
    batches = []
    for start in range(0, len(ids), BATCH):
        imgs = []
        for iid in ids[start:start + BATCH]:
            info = coco.loadImgs(iid)[0]
            imgs.append(read_image(str(ROOT / "val2017" / info["file_name"]),
                                   mode=ImageReadMode.RGB).to(device).float() / 255.0)
        batches.append(imgs)  # raw images; normalised inside the head pass only

    cls_heads = model.head.classification_head.module_list
    reg_heads = model.head.regression_head.module_list
    state = {"mask": None}

    def apply_mask(m, i, o):
        if state["mask"] is None:
            return None
        return o * state["mask"].view(1, -1, 1, 1)

    model.backbone.features[0].register_forward_hook(apply_mask)

    def set_channel(c):
        m = torch.ones(C0, device=device)
        if c is not None:
            m[c] = 0.0
        state["mask"] = m

    def head_outputs(imgs):
        il, _ = model.transform(imgs)
        feats = list(model.backbone(il.tensors).values())
        cls = [cls_heads[i](feats[i]).half().cpu() for i in range(len(feats))]
        reg = [reg_heads[i](feats[i]).half().cpu() for i in range(len(feats))]
        return cls, reg

    base_heads = []
    with torch.no_grad():
        set_channel(None)
        for x in batches:
            base_heads.append(head_outputs(x))

    def evaluate(c):
        """Return overall AP, per-category AP, and per-source head relative changes for channel c."""
        set_channel(c)
        dets = []
        with torch.no_grad():
            for bi, x in enumerate(batches):
                batch_ids = ids[bi * BATCH:(bi + 1) * BATCH]
                outs = model(x)                  # x are raw images; model applies its transform once
                for iid, o in zip(batch_ids, outs):
                    for b, s, l in zip(o["boxes"].tolist(), o["scores"].tolist(), o["labels"].tolist()):
                        x1, y1, x2, y2 = b
                        dets.append({"image_id": iid, "category_id": int(l),
                                     "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(s)})
        if dets:
            coco_dt = coco.loadRes(dets)
            ev = COCOeval(coco, coco_dt, "bbox")
            ev.params.imgIds = ids
            with contextlib.redirect_stdout(io.StringIO()):
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            prec = ev.eval["precision"][:, :, :, 0, 2]
            cat_ap = []
            for k in range(K):
                v = prec[:, :, k]
                v = v[v > -1]
                cat_ap.append(float(v.mean()) if v.size else None)
            overall = float(ev.stats[0])
        else:
            cat_ap, overall = [None] * K, 0.0

        cls_rel = np.zeros(len(NAMES))
        reg_rel = np.zeros(len(NAMES))
        with torch.no_grad():
            for bi, x in enumerate(batches):
                cls1, reg1 = head_outputs(x)
                cls0, reg0 = base_heads[bi]
                for s_i in range(len(NAMES)):
                    a0 = cls0[s_i].float().flatten(1)
                    a1 = cls1[s_i].float().flatten(1)
                    cls_rel[s_i] += float((a1 - a0).norm(dim=1).sum()) / (float(a0.norm(dim=1).sum()) + 1e-9)
                    a0 = reg0[s_i].float().flatten(1)
                    a1 = reg1[s_i].float().flatten(1)
                    reg_rel[s_i] += float((a1 - a0).norm(dim=1).sum()) / (float(a0.norm(dim=1).sum()) + 1e-9)
        cls_rel /= len(batches)
        reg_rel /= len(batches)
        set_channel(None)
        return overall, cat_ap, cls_rel.tolist(), reg_rel.tolist()

    done = set()
    if JSONL.exists():
        for line in JSONL.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["channel"])
        print(f"resuming: {len(done)} channels done", flush=True)

    t0 = time.time()
    for c in range(C0):
        if c in done:
            continue
        overall, cat_ap, cls_rel, reg_rel = evaluate(c)
        row = {"channel": c, "overall_AP": overall, "cat_AP": cat_ap, "head_cls_rel": cls_rel,
               "head_reg_rel": reg_rel, "sources": NAMES, "categories": cat_ids}
        with open(JSONL, "a") as f:
            f.write(json.dumps(row) + "\n")
        elapsed = (time.time() - t0) / 60
        print(f"channel {c:>3}/{C0}  AP {overall:.4f}  cls0 {cls_rel[0]:.3f}  elapsed {elapsed:.1f} min",
              flush=True)
    print(f"done: {JSONL}")


if __name__ == "__main__":
    main()
