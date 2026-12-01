"""Shared measurement path: batched full-image forwards and activation-patch forwards on the trained SSDLite.

Modules and transforms are those of channel229_hinge_fresh.Circuit (model.transform, backbone features[0][:-1] for the
112 projection inputs, features[0][-1] for feat0, the regression head channel 229 gate). A forward returns, per image:
  x      projection inputs (112 x 20 x 20): the site of inputs 53 and 72
  gate   level-0 regression-head channel 229 before ReLU6 (20 x 20)
  cls    all anchors' class logits (3234 x 91), reg: all anchors' raw box offsets (3234 x 4)
Anchors are addressed as (level, row, col, type) with the actual per-level grid shapes; flat index
  offset_level + (row * W_level + col) * 6 + type.
A level-0 cell (r, c) maps to the level-l cell containing its pixel centre (16 r + 8, 16 c + 8).
"""
import sys
from pathlib import Path

import numpy as np
import torch

RESEARCH = Path(__file__).resolve().parent.parent
if str(RESEARCH) not in sys.path:
    sys.path.insert(0, str(RESEARCH))

OFFSETS = ("dx", "dy", "dw", "dh")
PERSON, BACKGROUND = 1, 0
ROUTE_TYPE = 5


class Detector:
    def __init__(self, threads=2):
        import channel229_hinge_fresh as hinge
        torch.set_num_threads(threads)
        torch.set_grad_enabled(False)
        self.hinge = hinge
        self.circ = hinge.Circuit()
        self.model = self.circ.model
        self.coco = hinge.load_coco()
        self.fg = torch.tensor(sorted(self.coco.getCatIds()))
        self.trace = hinge.CHANNEL
        self.route_w = self.circ.W_out[[ROUTE_TYPE * 4 + j for j in range(4)], self.trace].clone()
        self.shapes = None

    # ---- forwards
    def projection_inputs(self, images):
        il, _ = self.model.transform([im for im in images])
        return self.circ.block[:-1](il.tensors)

    def from_x(self, x):
        """Everything downstream of the projection inputs (used for full forwards and for patches)."""
        feat0 = self.circ.block[-1](x)
        feats = [feat0]
        h = self.model.backbone.features[1](feat0)
        feats.append(h)
        for blk in self.model.backbone.extra:
            h = blk(h)
            feats.append(h)
        head = self.model.head(feats)
        gate = self.circ.gate_bn(self.circ.gate_dw(feat0))[:, self.trace]
        if self.shapes is None:
            self.shapes = [tuple(f.shape[-2:]) for f in feats]
            self.offsets = np.cumsum([0] + [h * w * 6 for h, w in self.shapes])[:-1].tolist()
        return {"x": x, "feat0": feat0, "gate": gate, "cls": head["cls_logits"], "reg": head["bbox_regression"]}

    def forward(self, images, batch=16):
        outs = []
        for i in range(0, len(images), batch):
            outs.append(self.from_x(self.projection_inputs(images[i:i + batch])))
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    def forward_x(self, xs, batch=32):
        outs = [self.from_x(torch.stack(xs[i:i + batch])) for i in range(0, len(xs), batch)]
        return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}

    # ---- addressing
    def anchor_index(self, level, cell0, a):
        h, w = self.shapes[level]
        y, x = 16 * cell0[0] + 8, 16 * cell0[1] + 8
        r, c = min(int(y * h / 320), h - 1), min(int(x * w / 320), w - 1)
        return self.offsets[level] + (r * w + c) * 6 + a, (r, c)

    @staticmethod
    def window(cell, size=3):
        r, c = cell
        k = size // 2
        return slice(max(r - k, 0), r + k + 1), slice(max(c - k, 0), c + k + 1)

    # ---- patches
    @staticmethod
    def patch(recipient_x, donor_x, cell, channels):
        """Copy the donor's 3x3 window of the listed projection inputs into the recipient (same cell)."""
        x = recipient_x.clone()
        if channels:
            ys, xs = Detector.window(cell)
            x[channels, ys, xs] = donor_x[channels, ys, xs]
        return x

    # ---- readouts
    def fixed_classes(self, out, b, cell, anchors):
        """Baseline top foreground class per requested anchor (fixed for every arm measured against it)."""
        res = {}
        for level, a in anchors:
            idx, _ = self.anchor_index(level, cell, a)
            lg = out["cls"][b, idx]
            res[f"L{level}t{a}"] = int(self.fg[lg[self.fg].argmax()])
        return res

    def readouts(self, out, b, cell, anchors, classes, upstream):
        r, c = cell
        ys, xs = self.window(cell)
        v = {}
        for ch in upstream:
            v[f"x{ch}"] = float(out["x"][b, ch, ys, xs].mean())
            v[f"x{ch}_center"] = float(out["x"][b, ch, r, c])
        g = out["gate"][b, r, c]
        v["g229_pre"], v["g229_post"] = float(g), float(g.clamp(0, 6))
        for j, name in enumerate(OFFSETS):
            v[f"route229_{name}"] = float(g.clamp(0, 6) * self.route_w[j])
        for level, a in anchors:
            idx, _ = self.anchor_index(level, cell, a)
            key = f"L{level}t{a}"
            reg, lg = out["reg"][b, idx], out["cls"][b, idx]
            for j, name in enumerate(OFFSETS):
                v[f"{key}:{name}"] = float(reg[j])
            v[f"{key}:person_margin"] = float(lg[PERSON] - lg[BACKGROUND])
            v[f"{key}:top_fg_margin"] = float(lg[classes[key]] - lg[BACKGROUND])
        return v

    def capture(self, out, b, cell, what):
        """Opt-in vectors at the cell: full level-0 logits (6 x 91), projection inputs (112), feat0 (672)."""
        r, c = cell
        cap = {}
        if "full_logits" in what:
            idx0, _ = self.anchor_index(0, cell, 0)
            cap["level0_logits"] = out["cls"][b, idx0:idx0 + 6].numpy().astype(np.float32)
        if "channel_vectors" in what:
            cap["projection_inputs"] = out["x"][b, :, r, c].numpy().astype(np.float32)
            cap["feat0"] = out["feat0"][b, :, r, c].numpy().astype(np.float32)
        return cap
