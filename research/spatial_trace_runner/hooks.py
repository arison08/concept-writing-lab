"""Activation taps and window patches on features[0], used together with the frozen SE runner's GainHooks.

Taps     clone the full map at a tap for every batch element (before any patch at the same tap).
Patches  per batch element, either None (unchanged) or a window patch
           {"channels": list | None (all), "win": [y0, y1, x0, x1] inclusive, "values": (n_ch, h, w) donor tensor}
         or a mask perturbation (smoke geometry check only)
           {"mask": (H, W) bool, "values": (C, H, W)}
         The hook returns a new tensor, so in-place activations that follow (ReLU(inplace=True)) act on the copy.
         Every applied patch is audited: realized coordinates, max |patched - donor| inside, max |patched - original|
         outside (both must be exactly 0), and how much the window actually changed.
All handles are removed on exit, also on exceptions. Callers assert se_gain_runner.gains.hooks_left(model) == 0.
"""
import torch

from spatial_trace_runner.geometry import tap_module


def _apply(t, specs, audit, name):
    if not any(s is not None for s in specs):
        return None
    if t.shape[0] != len(specs):
        raise RuntimeError(f"{name}: batch {t.shape[0]} != {len(specs)} patch specs")
    new = t.clone()
    for b, s in enumerate(specs):
        if s is None:
            continue
        if "mask" in s:
            m = s["mask"]
            new[b][:, m] = s["values"].to(t.dtype)[:, m]
            audit.append({"b": b, "kind": "mask", "positions": int(m.sum())})
            continue
        y0, y1, x0, x1 = s["win"]
        ch = s["channels"]
        idx = torch.arange(t.shape[1]) if ch is None else torch.as_tensor(ch)
        v = s["values"].to(t.dtype)
        if tuple(v.shape) != (len(idx), y1 - y0 + 1, x1 - x0 + 1):
            raise RuntimeError(f"{name}: donor window {tuple(v.shape)} does not match the realized window")
        sub = new[b, idx]
        sub[:, y0:y1 + 1, x0:x1 + 1] = v
        new[b, idx] = sub
        inside = torch.zeros(t.shape[1:], dtype=torch.bool)
        inside[idx[:, None, None], torch.arange(y0, y1 + 1)[None, :, None], torch.arange(x0, x1 + 1)[None, None, :]] = True
        audit.append({"b": b, "kind": "window", "tap": name, "win": [y0, y1, x0, x1],
                      "channels": "all" if ch is None else list(map(int, ch)),
                      "shape": list(t.shape[1:]),
                      "inside_vs_donor_max_abs": float((new[b, idx, y0:y1 + 1, x0:x1 + 1] - v).abs().max()),
                      "outside_vs_original_max_abs": float((new[b][~inside] - t[b][~inside]).abs().max())
                      if (~inside).any() else 0.0,
                      "window_change_max_abs": float((new[b][inside] - t[b][inside]).abs().max()),
                      "donor_sum": float(v.double().sum())})
    return new


class Taps:
    def __init__(self, features0, capture=(), patches=None):
        self.f0 = features0
        self.capture = list(capture)
        self.patches = dict(patches or {})
        self.maps, self.audit, self.handles = {}, [], []

    def _post(self, name, cap, pat):
        def fn(mod, inp, out):
            if cap:
                self.maps[name] = out.detach().clone()
            if pat is not None:
                return _apply(out, pat, self.audit, name)
            return None
        return fn

    def _pre(self, name, cap, pat):
        def fn(mod, inp):
            if cap:
                self.maps[name] = inp[0].detach().clone()
            if pat is not None:
                new = _apply(inp[0], pat, self.audit, name)
                if new is not None:
                    return (new,) + tuple(inp[1:])
            return None
        return fn

    def __enter__(self):
        try:
            for name in dict.fromkeys(self.capture + list(self.patches)):
                mod, kind = tap_module(self.f0, name)
                cap, pat = name in self.capture, self.patches.get(name)
                if kind == "pre":
                    self.handles.append(mod.register_forward_pre_hook(self._pre(name, cap, pat)))
                else:
                    self.handles.append(mod.register_forward_hook(self._post(name, cap, pat)))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False
