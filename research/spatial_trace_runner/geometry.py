"""Tap catalogue and the actual spatial geometry of the 3x3 target window at every tap.

The target is input 53's 3x3 window at level-0 cell (r, c) of the 20x20 projection-input map x = features[0][:-1](img).
Every spatial convolution in features[0] has kernel k, stride s and symmetric padding (k-1)/2, so output position o reads
input positions o*s - p ... o*s - p + k - 1, centred on o*s. Chaining them, cell r of x is centred on position r*f at a
tap of resolution 20*f (pixel 16r in the 320x320 input), not on the pixel centre 16r+8 that the surround stimulus uses.

For each tap we record
  centre  (r*f, c*f): the geometric centre of the target cell
  core    positions whose geometric centre (pixel q*i, q = 320/H) lies in the three target cells' tiles
          [16(r-1)-8, 16(r+1)+8): the tight footprint of the 3x3 window (3x3 at x, 6x6 at 40x40, 12x12 at 80x80, ...)
  rf      the receptive field of the 3x3 window: every position that any downstream convolution chain can read,
          by propagating the window's row/column interval backwards through each downstream conv's (k, s, p), clipped
          to the map. Residual identity paths are contained in the conv path's interval (stride 1, centred kernels).
With all five SE gains replaced by constants, the target depends on nothing outside rf; the smoke verifies that by
perturbing everything outside rf (no change) and the outer ring of rf (change).
Windows are inclusive (y0, y1, x0, x1).
"""
import math

import torch
from torch import nn
from torchvision.ops.misc import SqueezeExcitation

GRID = 20
INPUT = 320
BLOCKS = 13            # features[0][0..12]; features[0][13] is the 112->672 expansion downstream of x


def block_taps():
    """The default trace: the transformed image and every block boundary upstream of (and including) x."""
    return ["input"] + [f"b{i}" for i in range(BLOCKS)]


def _roles(block):
    """Sub-module roles inside an InvertedResidual: expand, dw, se, proj (index into block.block)."""
    roles = {}
    for j, m in enumerate(block.block):
        if isinstance(m, SqueezeExcitation):
            roles["se"] = j
        else:
            conv = m[0]
            if conv.groups > 1 and conv.groups == conv.in_channels:
                roles["dw"] = j
            elif "dw" not in roles:
                roles["expand"] = j
            else:
                roles["proj"] = j
    return roles


def fine_taps(features0, i):
    """Finer taps inside block i: expansion pre/post activation, depthwise conv, its BN (pre-activation) and
    activation, SE output (gain-multiplied), projection (pre-residual) and the block output (post-residual)."""
    blk = features0[i]
    if not hasattr(blk, "block"):
        raise SystemExit(f"features[0][{i}] is not an inverted-residual block")
    r = _roles(blk)
    out = []
    if "expand" in r:
        out += [f"b{i}.expand_pre", f"b{i}.expand"]
    out += [f"b{i}.dw_conv", f"b{i}.dw_pre", f"b{i}.dw_post"]
    if "se" in r:
        out.append(f"b{i}.se")
    out += [f"b{i}.proj", f"b{i}"]
    return out


def tap_module(features0, name):
    """(module, kind) for a tap. kind 'pre' = forward pre-hook on the module's input, 'post' = forward hook."""
    if name == "input":
        return features0[0], "pre"
    if "." not in name:
        return features0[int(name[1:])], "post"
    b, role = name.split(".")
    blk = features0[int(b[1:])]
    r = _roles(blk)
    if role in ("expand", "dw_post", "se", "proj"):
        key = {"expand": "expand", "dw_post": "dw", "se": "se", "proj": "proj"}[role]
        return blk.block[r[key]], "post"
    if role == "expand_pre":
        return blk.block[r["expand"]][1], "post"         # BatchNorm output, before the (in-place) activation
    if role == "dw_conv":
        return blk.block[r["dw"]][0], "post"
    if role == "dw_pre":
        return blk.block[r["dw"]][1], "post"
    raise SystemExit(f"unknown tap {name}")


def module_path(features0, mod):
    for n, m in features0.named_modules():
        if m is mod:
            return n
    raise RuntimeError("module not in features[0]")


class Geometry:
    """Spatial ops of features[0][0..12] in forward order and per-tap shapes, from one probe forward."""

    def __init__(self, features0):
        self.f0 = features0
        mods = list(features0[:BLOCKS].named_modules())
        self.order = {n: k for k, (n, _) in enumerate(mods)}
        self.last_desc = {}
        for n, _ in mods:
            last = self.order[n]
            for m, k in self.order.items():
                if n == "" or m.startswith(n + "."):
                    last = max(last, k)
            self.last_desc[n] = last
        se_paths = [n for n, m in mods if isinstance(m, SqueezeExcitation)]
        self.convs = [(n, m) for n, m in mods if isinstance(m, nn.Conv2d)
                      and not any(n.startswith(p + ".") for p in se_paths)]
        self.conv_in = {}
        handles = [m.register_forward_hook(self._shape(n)) for n, m in self.convs]
        try:
            with torch.no_grad():
                features0[:BLOCKS](torch.zeros(1, 3, INPUT, INPUT))
        finally:
            for h in handles:
                h.remove()
        self.shapes = {}

    def _shape(self, n):
        def fn(mod, inp, out):
            self.conv_in[n] = tuple(inp[0].shape[-2:])
        return fn

    def tap_shape(self, name, model_input=(INPUT, INPUT)):
        if name not in self.shapes:
            mod, kind = tap_module(self.f0, name)
            got = {}

            def hook(m, inp, out=None):
                t = inp[0] if kind == "pre" else out
                got["s"] = tuple(t.shape[1:])
            h = mod.register_forward_pre_hook(hook) if kind == "pre" else mod.register_forward_hook(hook)
            try:
                with torch.no_grad():
                    self.f0[:BLOCKS](torch.zeros(1, 3, *model_input))
            finally:
                h.remove()
            self.shapes[name] = got["s"]
        return self.shapes[name]

    def downstream_convs(self, name):
        if name == "input":
            return list(self.convs)
        mod, _ = tap_module(self.f0, name)
        k = self.last_desc[module_path(self.f0, mod)]
        return [(n, m) for n, m in self.convs if self.order[n] > k]

    def window(self, name, cell):
        """centre, core and rf windows of the target 3x3 at this tap (inclusive coordinates)."""
        C, H, W = self.tap_shape(name)
        if H % GRID or W % GRID or H != W:
            raise RuntimeError(f"{name}: unexpected map {H}x{W}")
        f = H // GRID
        q = INPUT // H
        r, c = cell
        centre = (r * f, c * f)

        def core_iv(v):
            lo = math.ceil((16 * v - 24) / q)
            hi = math.ceil((16 * v + 24) / q) - 1
            return max(lo, 0), min(hi, H - 1)

        ry, rx = core_iv(r), core_iv(c)
        # receptive field: backwards through downstream convs from the 3x3 window at x
        iy, ix = (max(r - 1, 0), min(r + 1, GRID - 1)), (max(c - 1, 0), min(c + 1, GRID - 1))
        for n, m in reversed(self.downstream_convs(name)):
            k, s, p = m.kernel_size[0], m.stride[0], m.padding[0]
            h_in, w_in = self.conv_in[n]
            iy = (max(iy[0] * s - p, 0), min(iy[1] * s - p + k - 1, h_in - 1))
            ix = (max(ix[0] * s - p, 0), min(ix[1] * s - p + k - 1, w_in - 1))
        return {"tap": name, "shape": [C, H, W], "scale": f, "px_per_pos": q, "centre": list(centre),
                "core": [ry[0], ry[1], rx[0], rx[1]], "rf": [iy[0], iy[1], ix[0], ix[1]],
                "stimulus_centre_px": [16 * r + 8, 16 * c + 8], "cell_centre_px": [16 * r, 16 * c]}


def expand(win, k, H, W):
    y0, y1, x0, x1 = win
    return [max(y0 - k, 0), min(y1 + k, H - 1), max(x0 - k, 0), min(x1 + k, W - 1)]


def size(win):
    return (win[1] - win[0] + 1) * (win[3] - win[2] + 1)


def overlap(a, b):
    h = min(a[1], b[1]) - max(a[0], b[0]) + 1
    w = min(a[3], b[3]) - max(a[2], b[2]) + 1
    return max(h, 0) * max(w, 0)


def contains(outer, inner):
    return outer[0] <= inner[0] and inner[1] <= outer[1] and outer[2] <= inner[2] and inner[3] <= outer[3]


def realize(geom, spec, cell):
    """Realized candidate window for one unit. spec: {"tap", "channels", "window": {"kind": "core", "rings": k}}."""
    g = geom.window(spec["tap"], cell)
    C, H, W = g["shape"]
    w = spec["window"]
    if w["kind"] != "core":
        raise SystemExit(f"window kind {w['kind']!r}: only 'core' (+ rings) is implemented")
    win = expand(g["core"], int(w.get("rings", 0)), H, W)
    return g, win


def off_centre(g, win):
    """Equal-size window shifted by its own height/width (right, left, down, up), adjacent to and disjoint from the
    candidate. The first direction with the largest fraction inside the receptive field wins; it must lie fully in the
    map and at least half inside rf, otherwise the geometry does not allow an informative off-centre control."""
    C, H, W = g["shape"]
    h, w = win[1] - win[0] + 1, win[3] - win[2] + 1
    best = None
    for name, dy, dx in (("right", 0, w), ("left", 0, -w), ("down", h, 0), ("up", -h, 0)):
        cand = [win[0] + dy, win[1] + dy, win[2] + dx, win[3] + dx]
        if cand[0] < 0 or cand[2] < 0 or cand[1] >= H or cand[3] >= W:
            continue
        frac = overlap(cand, g["rf"]) / size(cand)
        if best is None or frac > best["rf_fraction"]:
            best = {"window": cand, "direction": name, "rf_fraction": frac,
                    "overlap_with_candidate": overlap(cand, win), "overlaps_candidate": overlap(cand, win) > 0}
    if best is None or best["rf_fraction"] < 0.5:
        return {"available": False, "reason": "no adjacent equal-size window lies in the map with >= half inside rf",
                **({"best": best} if best else {})}
    return {"available": True, **best}
