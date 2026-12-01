"""Capture and replace squeeze-and-excitation (SE) gains.

torchvision's SqueezeExcitation computes  gain = Hardsigmoid(fc2(ReLU(fc1(avgpool(u)))))  and returns  gain * u.
The hook sits on `scale_activation`, so the replaced tensor is exactly the per-channel gain vector (B, C, 1, 1) that
multiplies every spatial position. Blocks without a replacement recompute their gain from whatever input reaches
them, so a block downstream of a clamped block sees the clamped block's consequences.

Hooks live only inside `GainHooks`; `hooks_left` counts every forward hook and pre-hook in a model plus the global
ones, and callers assert it is zero after each arm.
"""
import hashlib

import torch
from torch.nn.modules import module as _module
from torchvision.ops.misc import SqueezeExcitation


def se_modules(root):
    return [(n, m) for n, m in root.named_modules() if isinstance(m, SqueezeExcitation)]


def fingerprint(v):
    return hashlib.sha1(v.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()[:12]


def hooks_left(model):
    n = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
    return n + len(_module._global_forward_hooks) + len(_module._global_forward_pre_hooks)


class GainHooks:
    """specs: one dict per batch element, {block name: gain vector (C,)}. Blocks absent from a dict recompute.
    After the forward, `applied[name]` is the (B, C) gain that was actually multiplied in and `computed[name]` the
    gain the block itself computed from its input (before any replacement)."""

    def __init__(self, modules, specs):
        self.modules, self.specs = modules, specs
        self.applied, self.computed, self.handles = {}, {}, []

    def _hook(self, name):
        def fn(mod, inp, out):
            if out.shape[0] != len(self.specs) or out.shape[2:] != (1, 1):
                raise RuntimeError(f"{name}: unexpected gain shape {tuple(out.shape)} for {len(self.specs)} specs")
            self.computed[name] = out.detach()[:, :, 0, 0].clone()
            if not any(s.get(name) is not None for s in self.specs):
                self.applied[name] = self.computed[name]
                return None
            new = out.clone()
            for b, s in enumerate(self.specs):
                v = s.get(name)
                if v is not None:
                    if v.shape != (out.shape[1],):
                        raise RuntimeError(f"{name}: replacement has shape {tuple(v.shape)}, block has {out.shape[1]}")
                    new[b, :, 0, 0] = v.to(out.dtype)
            self.applied[name] = new.detach()[:, :, 0, 0].clone()
            return new
        return fn

    def __enter__(self):
        for name, m in self.modules:
            self.handles.append(m.scale_activation.register_forward_hook(self._hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False
