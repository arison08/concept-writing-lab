"""Pixels: the cell's conv receptive field, causal occlusion and low-pass maps, and a secondary gradient view.

Everything is in the 320 x 320 model input (the fixed resize of ``model.transform``), which the report draws on.

Receptive field
    Every position any conv chain from the input to the cell can read: the cell's row and column intervals are
    propagated backwards through each spatial conv's (kernel, stride, padding), clipped to each conv's input map.
    SE convolutions act on globally pooled maps and are left out, so this is the receptive field with the SE gains
    held fixed. Because of SE, every cell depends on every pixel; occlusion runs over the whole image to show that.
Occlusion (causal, real forward)
    A patch of the transformed input is replaced and the real backbone + head are rerun. ``mean`` fills the patch
    with the image's per-channel mean; ``lowpass`` replaces it with a Gaussian-blurred copy of the same pixels.
Gradient x input (secondary, not causal)
    d output / d input times (input - mid gray), summed over RGB. A local linearization only.
"""
import math

import numpy as np
import torch
from torch import nn
from torchvision.ops.misc import SqueezeExcitation
from torchvision.transforms.functional import gaussian_blur

import head_channel_map as hcm
from microscope.forward import PERSON

INPUT = 320


def conv_chain(model, level: int) -> list:
    """Return the spatial-path convolutions from the input to ``level``'s head depthwise conv, in forward order."""
    bb = model.backbone
    parts = [bb.features[0]] + ([bb.features[1]] if level >= 1 else []) + list(bb.extra[:max(level - 1, 0)])
    chain = []
    for part in parts:
        se = [n for n, m in part.named_modules() if isinstance(m, SqueezeExcitation)]
        chain += [m for n, m in part.named_modules()
                  if isinstance(m, nn.Conv2d) and not any(n.startswith(p + ".") for p in se)]
    chain.append(hcm.head_blocks(model)["reg"][level][0][0])     # cls depthwise has the same geometry
    return chain


def conv_input_shapes(model, chain: list, device: torch.device) -> dict:
    """Return ``{id(conv): (H, W)}`` of each conv's input on a 320 x 320 probe; hooks are always removed."""
    shapes, handles = {}, []
    try:
        for m in chain:
            handles.append(m.register_forward_hook(
                lambda mod, inp, out: shapes.__setitem__(id(mod), tuple(inp[0].shape[-2:]))))
        with torch.no_grad():
            feats = list(model.backbone(torch.zeros(1, 3, INPUT, INPUT, device=device)).values())
            model.head(feats)
    finally:
        for h in handles:
            h.remove()
    return shapes


def propagate(chain: list, shapes: dict, row: int, col: int) -> list[int]:
    """Return the inclusive window [y0, y1, x0, x1] at the input that ``chain`` can read for one output cell."""
    iy, ix = (row, row), (col, col)
    for m in reversed(chain):
        if m.dilation != (1, 1):
            raise RuntimeError("dilated convolution: receptive field rule does not apply")
        k, s, p = m.kernel_size[0], m.stride[0], m.padding[0]
        h, w = shapes[id(m)]
        iy = (max(iy[0] * s - p, 0), min(iy[1] * s - p + k - 1, h - 1))
        ix = (max(ix[0] * s - p, 0), min(ix[1] * s - p + k - 1, w - 1))
    return [iy[0], iy[1], ix[0], ix[1]]


def receptive_field(model, level: int, row: int, col: int, device: torch.device) -> list[int]:
    """Return the conv receptive field of one head cell in input pixels, inclusive [y0, y1, x0, x1]."""
    chain = conv_chain(model, level)
    return propagate(chain, conv_input_shapes(model, chain, device), row, col)


def target_outputs(model, x: torch.Tensor, idx: int) -> torch.Tensor:
    """Return (B, 5) real outputs (dx, dy, dw, dh, person logit) at anchor ``idx`` for a batch of inputs."""
    feats = list(model.backbone(x).values())
    head = model.head(feats)
    return torch.cat([head["bbox_regression"][:, idx], head["cls_logits"][:, idx, PERSON:PERSON + 1]], 1)


def occlusion(model, x: torch.Tensor, idx: int, fill: str, patch: int, stride: int, sigma: float,
              batch: int = 64) -> dict:
    """Return the change of the five outputs when each patch of the input is replaced, from real forwards.

    Parameters
    ----------
    model : torchvision SSD
        The pretrained model.
    x : torch.Tensor
        Transformed input, (1, 3, 320, 320).
    idx : int
        Flat anchor index.
    fill : {"mean", "lowpass"}
        Replacement for the patch.
    patch, stride : int
        Patch side and step in input pixels.
    sigma : float
        Gaussian sigma for ``lowpass``.
    batch : int
        Forwards per batch.

    Returns
    -------
    dict
        ``grid`` (5, ny, nx) of occluded minus intact outputs at patch positions ``ys`` x ``xs``; ``pixel`` (5, 320,
        320) the mean change over the patches covering each pixel; ``base_error``: max difference between the
        intact input forwarded inside a batch and alone.
    """
    if fill == "mean":
        filler = x.mean((2, 3), keepdim=True).expand_as(x)
    elif fill == "lowpass":
        filler = gaussian_blur(x, kernel_size=2 * math.ceil(3 * sigma) + 1, sigma=sigma)
    else:
        raise ValueError(fill)
    ys = list(range(0, INPUT - patch + 1, stride))
    xs = list(range(0, INPUT - patch + 1, stride))
    pos = [(y, x0) for y in ys for x0 in xs]
    base = target_outputs(model, x, idx)[0]
    out, base_error = [], None
    for i in range(0, len(pos), batch):
        chunk = pos[i:i + batch]
        xb = x.repeat(len(chunk) + (1 if i == 0 else 0), 1, 1, 1)
        for j, (y, x0) in enumerate(chunk):
            xb[j, :, y:y + patch, x0:x0 + patch] = filler[0, :, y:y + patch, x0:x0 + patch]
        res = target_outputs(model, xb, idx)
        if i == 0:
            base_error = float((res[-1] - base).abs().max())
            res = res[:-1]
        out.append(res - base)
    delta = torch.cat(out).double().cpu().numpy()
    grid = delta.T.reshape(5, len(ys), len(xs))
    acc = np.zeros((5, INPUT, INPUT))
    cnt = np.zeros((INPUT, INPUT))
    for (y, x0), d in zip(pos, delta):
        acc[:, y:y + patch, x0:x0 + patch] += d[:, None, None]
        cnt[y:y + patch, x0:x0 + patch] += 1
    pixel = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    return {"fill": fill, "patch": patch, "stride": stride, "sigma": sigma if fill == "lowpass" else None,
            "ys": ys, "xs": xs, "grid": grid, "pixel": pixel, "base_error": base_error}


def gradient_x_input(model, x: torch.Tensor, idx: int) -> np.ndarray:
    """Return (5, 320, 320) gradient x input maps for the five outputs (secondary view, not causal)."""
    xg = x.detach().clone().requires_grad_(True)
    maps = []
    with torch.enable_grad():
        outs = target_outputs(model, xg, idx)[0]
        for k in range(5):
            g = torch.autograd.grad(outs[k], xg, retain_graph=k < 4)[0]
            maps.append((g * xg).sum(1)[0].detach().double().cpu().numpy())
    return np.stack(maps)
