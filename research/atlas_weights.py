"""Stage 1 of the atlas: read every features.0 channel's weights. No images, no GPU.

For each of the 672 output channels of features.0 (the last conv of the block, folded with its BatchNorm):
  norm              : L2 norm of its folded filter
  top_inputs        : the 8 input channels it reads most strongly (from features.0[:-1] output)
  concentration     : fraction of its squared norm carried by those 8 inputs (1 = reads few inputs)
  bn_gamma, bn_beta : the original BatchNorm affine values
  head_cls_read, head_reg_read
                    : summed |weight| that the first conv of the classification / regression head for
                      source 0 (features.0) uses to read this channel.

This is a PREDICTION of each channel's role from weights alone. Stages 2 and 3 test it.

Usage:
  .venv/bin/python research/atlas_weights.py
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)

OUT = Path(__file__).parent / "results"


def first_conv(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            return m
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()

    block = model.backbone.features[0][-1]
    conv, bn = block[0], block[1]
    with torch.no_grad():
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        Wf = conv.weight * s[:, None, None, None]        # (672, Cin, kh, kw), BN folded
        bf = bn.bias - bn.running_mean * s
    C = Wf.shape[0]
    per_in = Wf.abs().sum(dim=(2, 3))                    # (672, Cin): strength of each input read
    norms = Wf.flatten(1).norm(dim=1)

    cls_conv = first_conv(model.head.classification_head.module_list[0])
    reg_conv = first_conv(model.head.regression_head.module_list[0])
    def per_channel_read(conv):
        # depthwise head conv: weight is (C, 1, kh, kw), so channel c is read by weight[c]
        if conv is None:
            return None
        w = conv.weight.detach().abs()
        if conv.groups == conv.in_channels:
            return w.sum(dim=(1, 2, 3))
        return w.sum(dim=(0, 2, 3))

    cls_read = per_channel_read(cls_conv)
    reg_read = per_channel_read(reg_conv)

    rows = []
    for c in range(C):
        sq = per_in[c] ** 2
        top = torch.topk(per_in[c], 8)
        conc = float(sq[top.indices].sum() / (sq.sum() + 1e-12))
        rows.append({
            "channel": c,
            "norm": float(norms[c]),
            "top_inputs": [int(i) for i in top.indices.tolist()],
            "top_input_strength": [float(v) for v in top.values.tolist()],
            "concentration": conc,
            "bn_gamma": float(bn.weight[c]),
            "bn_beta": float(bn.bias[c]),
            "folded_bias": float(bf[c]),
            "head_cls_read": None if cls_read is None else float(cls_read[c]),
            "head_reg_read": None if reg_read is None else float(reg_read[c]),
        })

    norms_sorted = sorted(rows, key=lambda r: -r["norm"])
    summary = {
        "channels": C,
        "median_norm": float(torch.tensor([r["norm"] for r in rows]).median()),
        "median_concentration": float(torch.tensor([r["concentration"] for r in rows]).median()),
        "highest_norm": [r["channel"] for r in norms_sorted[:10]],
    }
    out = {"weights": str(weights), "layer": "features.0", "summary": summary, "channels": rows}
    out_file = OUT / "atlas_weights.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
