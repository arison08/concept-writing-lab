"""Stage 2 of the atlas: what each features.0 channel fires on, as image patches.

For each of the 672 channels, find the 8 strongest activation locations across the 500 tuning images
(each location is one cell of the 20x20 grid). For each location, crop the 320x320 input image
around the cell's receptive area (centre = cell centre in input pixels, 64x64 crop) and save the
8 crops as a picture: research/results/atlas_patches/ch_XXX.png (2 rows x 4 columns).

Also writes atlas_patches_index.json with, for each channel, the image id, grid cell and activation
of each of its top patches, so stage 3 and the weight predictions can be checked against them.

Tuning split only. Light GPU use (a few minutes).

Usage:
  .venv/bin/python research/atlas_patches.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.utils import save_image
from pycocotools.coco import COCO

DET = Path(__file__).parent.parent / "detector"
sys.path.insert(0, str(DET))
from baseline_eval import make_split  # noqa: E402

ROOT = Path.home() / "data/coco"
OUT = Path(__file__).parent / "results"
PATCH_DIR = OUT / "atlas_patches"
C0 = 672
TOP = 8
CROP = 64
STRIDE = 16          # features.0 stride in the 320 input
INPUT = 320
BATCH = 8


def main():
    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(ROOT / "annotations/instances_val2017.json"))
    ids = make_split(coco, 500, 1000, 0)["tune"]
    block = model.backbone.features[0]

    # top-K per channel, updated batch by batch
    best_vals = torch.full((C0, TOP), -1e9, device=device)
    best_img = torch.full((C0, TOP), -1, dtype=torch.long, device=device)
    best_cell = torch.full((C0, TOP), -1, dtype=torch.long, device=device)   # flat index 0..399
    raw_store = {}

    with torch.no_grad():
        for start in range(0, len(ids), BATCH):
            batch_ids = ids[start:start + BATCH]
            raws = []
            for iid in batch_ids:
                info = coco.loadImgs(iid)[0]
                raws.append(read_image(str(ROOT / "val2017" / info["file_name"]),
                                       mode=ImageReadMode.RGB).to(device).float() / 255.0)
            il, _ = model.transform(raws)
            feats = block(il.tensors)                          # (B, 672, 20, 20)
            B, _, h, w = feats.shape
            for bi, iid in enumerate(batch_ids):
                raw_store[iid] = F.interpolate(raws[bi][None], size=(INPUT, INPUT), mode="bilinear",
                                               align_corners=False)[0].cpu()
            vals = feats.permute(1, 0, 2, 3).reshape(C0, B * h * w)           # (672, B*400)
            img_idx = torch.arange(B, device=device).repeat_interleave(h * w) + start
            cell_idx = torch.arange(h * w, device=device).repeat(B)
            cand_vals = torch.cat([best_vals, vals], dim=1)
            cand_img = torch.cat([best_img, img_idx[None].expand(C0, -1)], dim=1)
            cand_cell = torch.cat([best_cell, cell_idx[None].expand(C0, -1)], dim=1)
            top = torch.topk(cand_vals, TOP, dim=1)
            best_vals = top.values
            best_img = torch.gather(cand_img, 1, top.indices)
            best_cell = torch.gather(cand_cell, 1, top.indices)

    index = {}
    for c in range(C0):
        crops = []
        entries = []
        for k in range(TOP):
            iid = ids[int(best_img[c, k])]
            cell = int(best_cell[c, k])
            gy, gx = divmod(cell, 20)
            cy, cx = gy * STRIDE + STRIDE // 2, gx * STRIDE + STRIDE // 2
            img = raw_store[iid]
            y0 = max(0, min(INPUT - CROP, cy - CROP // 2))
            x0 = max(0, min(INPUT - CROP, cx - CROP // 2))
            crops.append(img[:, y0:y0 + CROP, x0:x0 + CROP])
            entries.append({"image_id": iid, "cell": [gy, gx], "activation": float(best_vals[c, k])})
        grid = torch.stack(crops)
        save_image(grid, PATCH_DIR / f"ch_{c:03d}.png", nrow=4, padding=2)
        index[c] = entries
        if (c + 1) % 100 == 0:
            print(f"{c + 1}/{C0} channels", flush=True)

    out_file = OUT / "atlas_patches_index.json"
    out_file.write_text(json.dumps({"weights": str(weights), "top": TOP, "crop": CROP,
                                    "channels": index}, indent=2))
    print(f"saved {C0} pictures to {PATCH_DIR} and index to {out_file}")


if __name__ == "__main__":
    main()
