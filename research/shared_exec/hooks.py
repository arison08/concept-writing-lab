"""Hooks: SE gain capture/replacement and stage taps, both removed on exit (also on exceptions).

Gain replacement sits on each SqueezeExcitation's `scale_activation`, so the replaced tensor is exactly the per-channel
gain that multiplies every spatial position. Blocks without a replacement recompute their gain.
Stage taps are forward hooks on backbone modules that keep only the requested channels in a window around the cell.
"""
import torch
from torch.nn.modules import module as _module


def hooks_left(model):
    n = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())
    return n + len(_module._global_forward_hooks) + len(_module._global_forward_pre_hooks)


def window_at(cell, shape, size):
    """Window of `size` around the pixel centre of level-0 cell (r, c) on a map of `shape` (H, W) over 320 px."""
    h, w = shape
    y, x = 16 * cell[0] + 8, 16 * cell[1] + 8
    r, c = min(int(y * h / 320), h - 1), min(int(x * w / 320), w - 1)
    k = size // 2
    return slice(max(r - k, 0), r + k + 1), slice(max(c - k, 0), c + k + 1)


def reduce_tap(fmap, channels, cell, size, how):
    ys, xs = window_at(cell, fmap.shape[-2:], size)
    sel = fmap[:, channels][:, :, ys, xs] if channels is not None else fmap[:, :, ys, xs]
    if how == "mean":
        return sel.mean((-2, -1))
    if how == "values":
        return sel.flatten(1)
    raise ValueError(how)


class Hooks:
    """gain_specs: per batch element {se path: gain vector}. taps: [(name, module, channels, size, how)] with
    per-batch cells. After the forward: computed[path] / applied[path] are (B, C) gains; tapped[name] is (B, n)."""

    def __init__(self, se_mods, gain_specs, tap_specs=(), cells=None):
        self.se_mods, self.specs, self.taps, self.cells = se_mods, gain_specs, list(tap_specs), cells
        self.computed, self.applied, self.tapped, self.handles = {}, {}, {}, []

    def _gain(self, name):
        def fn(mod, inp, out):
            if out.shape[0] != len(self.specs) or out.shape[2:] != (1, 1):
                raise RuntimeError(f"{name}: unexpected gain shape {tuple(out.shape)}")
            self.computed[name] = out.detach()[:, :, 0, 0].clone()
            if not any(s.get(name) is not None for s in self.specs):
                self.applied[name] = self.computed[name]
                return None
            new = out.clone()
            for b, s in enumerate(self.specs):
                v = s.get(name)
                if v is not None:
                    new[b, :, 0, 0] = v.to(out.dtype)
            self.applied[name] = new.detach()[:, :, 0, 0].clone()
            return new
        return fn

    def _tap(self, name, channels, size, how):
        def fn(mod, inp, out):
            rows = [reduce_tap(out[b:b + 1], channels, self.cells[b], size, how)[0] for b in range(out.shape[0])]
            self.tapped[name] = torch.stack(rows).detach().clone()
        return fn

    def __enter__(self):
        try:
            for name, m in self.se_mods:
                self.handles.append(m.scale_activation.register_forward_hook(self._gain(name)))
            for name, m, ch, size, how in self.taps:
                self.handles.append(m.register_forward_hook(self._tap(name, ch, size, how)))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False
