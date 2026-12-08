"""Exact head decomposition at one anchor.

Each head level is depthwise 3 x 3 conv + BN + ReLU6, then a 1 x 1 readout, so every output is exactly
    Y_o = sum_c W[o, c] * post_c + b_o,
with post_c the real post-ReLU6 activation at the cell. Terms are computed in float64 from the real activations
and the sum is compared with the real ``model.head`` output at the fixed anchor.
"""
import numpy as np

from microscope.forward import OUTPUTS, Capture


def relu6_state(pre: np.ndarray) -> np.ndarray:
    """Return ``closed`` (pre <= 0), ``open`` or ``saturated`` (pre >= 6) per channel."""
    return np.where(pre <= 0, "closed", np.where(pre >= 6, "saturated", "open"))


def real_outputs(cap: Capture, idx: int) -> np.ndarray:
    """Return the real (dx, dy, dw, dh, person logit) at flat anchor ``idx`` from ``model.head``."""
    reg = cap.head["bbox_regression"][0, idx].double().cpu().numpy()
    logit = float(cap.head["cls_logits"][0, idx, 1])
    return np.append(reg, logit)


def decompose(cap: Capture, weights: dict, level: int, row: int, col: int, anchor: int) -> dict:
    """Return the exact per-channel decomposition of the five outputs at one anchor.

    Parameters
    ----------
    cap : Capture
        Forward of the image.
    weights : dict
        ``forward.readouts`` output.
    level, row, col, anchor : int
        The fixed anchor.

    Returns
    -------
    dict
        Per output name: ``head``, ``terms`` (C,), ``w`` (C,), ``post`` (C,), ``pre`` (C,), ``state`` (C,),
        ``bias``, ``recon``, ``real``, ``error``. Also ``idx`` and ``max_error``.
    """
    idx = cap.index(level, row, col, anchor)
    real = real_outputs(cap, idx)
    out = {"idx": idx}
    for k, name in enumerate(OUTPUTS):
        head, kk = ("reg", k) if k < 4 else ("cls", 0)
        w, b = weights[(head, level)]
        lv = cap.levels[level][head]
        post = lv["post"][:, row, col].double().cpu().numpy()
        pre = lv["pre"][:, row, col].double().cpu().numpy()
        terms = w[anchor, kk] * post
        recon = float(terms.sum() + b[anchor, kk])
        out[name] = {"head": head, "terms": terms, "w": w[anchor, kk], "post": post, "pre": pre,
                     "state": relu6_state(pre), "bias": float(b[anchor, kk]), "recon": recon,
                     "real": float(real[k]), "error": abs(recon - float(real[k]))}
    out["max_error"] = max(out[n]["error"] for n in OUTPUTS)
    return out


def image_errors(cap: Capture, weights: dict) -> dict:
    """Return the worst reconstruction and ordering errors over every cell, anchor and level of one image.

    ``recon`` compares sum_c W * post + b with the flattened ``model.head`` output (which also checks the anchor
    order); ``post`` compares the real post-ReLU6 map with clamp(pre, 0, 6).
    """
    worst = {"recon": 0.0, "post": 0.0}
    for lvl, lv in enumerate(cap.levels):
        h, w_ = cap.shapes[lvl]
        a = cap.n_anchor[lvl]
        lo, hi = cap.offsets[lvl], cap.offsets[lvl] + h * w_ * a
        for head in ("reg", "cls"):
            w, b = weights[(head, lvl)]
            post = lv[head]["post"].double().cpu().numpy()
            pre = lv[head]["pre"].double().cpu().numpy()
            worst["post"] = max(worst["post"], float(np.abs(post - np.clip(pre, 0, 6)).max()))
            y = np.einsum("akc,chw->akhw", w, post) + b[:, :, None, None]
            if head == "reg":
                flat = cap.head["bbox_regression"][0, lo:hi]
            else:
                flat = cap.head["cls_logits"][0, lo:hi, 1:2]
            real = flat.double().cpu().numpy().reshape(h, w_, a, -1).transpose(2, 3, 0, 1)
            worst["recon"] = max(worst["recon"], float(np.abs(y - real).max()))
    return worst
