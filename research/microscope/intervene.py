"""Channel interventions at the head, rerun through the real head, with the decomposition's prediction.

Two sites, both exact for outputs at the same level:
  head_post  Replace head channel c's post-ReLU6 map (one head). The 1 x 1 readout is the only thing downstream,
             so the output changes by exactly W[o, c] * (new - post_c).
  feature    Replace backbone feature channel c at the head's level (both heads see it). The head depthwise conv
             mixes space only, so only head channel c changes, through its own 3 x 3 conv + BN + ReLU6. The new
             post value is computed explicitly from the folded kernel, and the predicted change is W * (post' - post).
             Deeper levels are not recomputed; they do not feed this level's head.
Upstream interventions, where the prediction is not exact, come in v1/v2.
"""
from contextlib import contextmanager

import numpy as np
import torch
import torch.nn.functional as F

import head_channel_map as hcm
from microscope.forward import OUTPUTS, PERSON, Capture
from shared_exec.hooks import hooks_left


@contextmanager
def head_post_patch(model, head: str, level: int, channel: int, value: float):
    """Replace one head channel's post-ReLU6 map with ``value`` through a forward hook on the real module."""
    mod = hcm.head_blocks(model)[head][level][0]

    def fn(m, inp, out):
        new = out.clone()
        new[:, channel] = value
        return new

    handle = mod.register_forward_hook(fn)
    try:
        yield
    finally:
        handle.remove()


def outputs_at(head_out: dict, idx: int) -> np.ndarray:
    """Return (dx, dy, dw, dh, person logit) at anchor ``idx`` as float64."""
    reg = head_out["bbox_regression"][0, idx].double().cpu().numpy()
    return np.append(reg, float(head_out["cls_logits"][0, idx, PERSON]))


def folded_post(model, head: str, level: int, channel: int, fmap: torch.Tensor, row: int, col: int) -> float:
    """Return head channel ``channel``'s post-ReLU6 at (row, col) from feature map ``fmap`` (H, W), explicitly."""
    conv, bn = hcm.head_blocks(model)[head][level][0][0], hcm.head_blocks(model)[head][level][0][1]
    k = conv.weight[channel, 0].double()
    scale = bn.weight[channel].double() / torch.sqrt(bn.running_var[channel].double() + bn.eps)
    shift = bn.bias[channel].double() - scale * bn.running_mean[channel].double()
    pre = scale * F.conv2d(fmap.double()[None, None], k[None, None], padding=conv.padding)[0, 0, row, col] + shift
    return float(pre.clamp(0, 6))


def ablate(model, cap: Capture, dec: dict, level: int, row: int, col: int, channel: int, site: str,
           head: str | None = None, value: float = 0.0) -> dict:
    """Set one channel to ``value`` at a head site, rerun the real head and compare with the prediction.

    Parameters
    ----------
    model : torchvision SSD
        The pretrained model.
    cap : Capture
        Intact forward.
    dec : dict
        ``head.decompose`` output at the target anchor.
    level, row, col : int
        Target cell.
    channel : int
        Channel index at the level.
    site : {"head_post", "feature"}
        Where to intervene.
    head : {"reg", "cls"}, optional
        Required for ``head_post``.
    value : float
        Replacement value (0 for zero-ablation).

    Returns
    -------
    dict
        ``predicted`` and ``real`` changes of the five outputs, ``error`` (max abs difference), ``hooks_left``.
    """
    base = outputs_at(cap.head, dec["idx"])
    predicted = np.zeros(5)
    with torch.no_grad():
        if site == "head_post":
            with head_post_patch(model, head, level, channel, value):
                new = model.head(cap.feats)
            for k, name in enumerate(OUTPUTS):
                if dec[name]["head"] == head:
                    predicted[k] = dec[name]["w"][channel] * (value - dec[name]["post"][channel])
        elif site == "feature":
            feats = [f.clone() for f in cap.feats]
            feats[level][:, channel] = value
            new = model.head(feats)
            for k, name in enumerate(OUTPUTS):
                h = dec[name]["head"]
                post_new = folded_post(model, h, level, channel, feats[level][0, channel], row, col)
                predicted[k] = dec[name]["w"][channel] * (post_new - dec[name]["post"][channel])
        else:
            raise ValueError(site)
    real = outputs_at(new, dec["idx"]) - base
    return {"site": site, "head": head, "channel": channel, "value": value, "predicted": predicted, "real": real,
            "error": float(np.abs(predicted - real).max()), "hooks_left": hooks_left(model)}


def verify_top(model, cap: Capture, dec: dict, level: int, row: int, col: int, top: int = 3) -> list[dict]:
    """Zero-ablate the ``top`` largest |term| channels of each output at both sites; return every comparison."""
    rows = []
    for name in OUTPUTS:
        d = dec[name]
        for c in np.argsort(-np.abs(d["terms"]))[:top]:
            for site in ("head_post", "feature"):
                r = ablate(model, cap, dec, level, row, col, int(c), site, head=d["head"])
                rows.append({"output": name, **r})
    return rows
