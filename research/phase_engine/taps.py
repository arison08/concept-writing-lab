"""Full-map taps (forward hooks, always removed) and saved-weight propagation from a tap to every readout.

Tap names, in network order (`block` is backbone.features[0], whose last child is the 112 -> 672 projection):
  input     the transformed (normalized) image: forward pre-hook on the stem conv; affine in pixels
  stem_bn   stem conv + BN before its in-place Hardswish; affine in pixels
  b0..b12   outputs of block[0]..block[12]; b12 is the 112 projection inputs (inputs 53 and 72)
  proj_bn   projection conv + BN before its in-place Hardswish (z); affine in b12

A superposition at tap t is S_t = A_t + B_t - C_t over the full map. `downstream(t, S)` runs the remaining saved
modules of the detector from S, so the only approximation is additivity at t itself. Hooks are registered only
inside a `Capture` context and removed on exit, including on exceptions; `hooks_left` counts any that survive.
"""
import torch

from shared_exec.hooks import hooks_left  # noqa: F401  (re-exported for the engine's cleanup checks)

TAPS = ["input", "stem_bn"] + [f"b{i}" for i in range(13)] + ["proj_bn"]
AFFINE_IN_PIXELS = ("input", "stem_bn")


def sites(block):
    s = {"input": (block[0][0], "pre"), "stem_bn": (block[0][1], "post"), "proj_bn": (block[13][1], "post")}
    for i in range(13):
        s[f"b{i}"] = (block[i], "post")
    return s


class Capture:
    """Clone the full output (or input, for pre-hooks) of each named tap on every forward inside the context.
    Clones are taken inside the hook, before any in-place activation that follows the module."""

    def __init__(self, block, names):
        self.block, self.names = block, list(names)
        self.handles, self.maps = [], {n: [] for n in self.names}

    def _pre(self, name):
        def fn(mod, args):
            self.maps[name].append(args[0].detach().clone())
        return fn

    def _post(self, name):
        def fn(mod, args, out):
            self.maps[name].append(out.detach().clone())
        return fn

    def __enter__(self):
        try:
            st = sites(self.block)
            for n in self.names:
                m, kind = st[n]
                self.handles.append(m.register_forward_pre_hook(self._pre(n)) if kind == "pre"
                                    else m.register_forward_hook(self._post(n)))
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []
        return False

    def stacked(self):
        return {n: torch.cat(v) for n, v in self.maps.items() if v}


def finish(det, x, z, feat0):
    """Everything after feat0, in the operation order of visual_runner.measure.Detector.from_x."""
    feats = [feat0]
    h = det.model.backbone.features[1](feat0)
    feats.append(h)
    for blk in det.model.backbone.extra:
        h = blk(h)
        feats.append(h)
    head = det.model.head(feats)
    gate = det.circ.gate_bn(det.circ.gate_dw(feat0))[:, det.trace]
    return {"x": x, "z": z, "feat0": feat0, "gate": gate, "cls": head["cls_logits"], "reg": head["bbox_regression"]}


def downstream(det, name, S, x_for_proj=None, batch=16):
    """Run the saved detector from activation S at tap `name`. For proj_bn, `x_for_proj` supplies the x used by
    the upstream readouts (inputs 53/72), normally the b12 superposition of the same arms."""
    block = det.circ.block
    outs = []
    for i in range(0, len(S), batch):
        s = S[i:i + batch].clone()                     # the in-place Hardswish after a BN tap must not touch S
        if name == "proj_bn":
            x, z = x_for_proj[i:i + batch], s
        else:
            if name == "input":
                x = block[:-1](s)
            elif name == "stem_bn":
                x = block[1:-1](block[0][2](s))
            elif name.startswith("b"):
                x = block[int(name[1:]) + 1:-1](s)
            else:
                raise ValueError(name)
            z = block[-1][1](block[-1][0](x))
        feat0 = block[-1][2](z.clone())
        outs.append(finish(det, x, z, feat0))
    return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}


def max_abs(a, b, keys=("cls", "reg", "gate", "feat0", "x")):
    return max(float((a[k] - b[k]).abs().max()) for k in keys if k in a and k in b and a[k] is not None)
