"""Assemble one cell explanation (v0: output, exact head decomposition, pixels) with its checks."""
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from microscope import head as head_mod
from microscope import intervene, pixels
from microscope.forward import (CATEGORIES, OUTPUTS, PERSON, WEIGHTS, model_input, postprocess, readouts, run,
                                survival)
from microscope.images import Source

TOL = {"recon": 1e-4, "post": 1e-6, "ablation": 1e-4, "occlusion_base": 1e-4}
REPO = Path(__file__).resolve().parents[2]


def git_state() -> dict:
    """Return the repository commit and whether the working tree has uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def input_rgb(model, x: torch.Tensor) -> np.ndarray:
    """Return the transformed input as a (320, 320, 3) uint8 image (normalization undone)."""
    mean = torch.tensor(model.transform.image_mean, device=x.device)[:, None, None]
    std = torch.tensor(model.transform.image_std, device=x.device)[:, None, None]
    img = (x[0] * std + mean).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (img * 255 + 0.5).astype(np.uint8)


def explain(model, preprocess, device: torch.device, source: Source, level: int, row: int, col: int,
            anchor: int, patch: int = 16, stride: int = 8, sigma: float = 4.0, occlude: bool = True,
            verify: bool = True) -> dict:
    """Return everything the v0 report shows for one (image, cell), with check results.

    Parameters
    ----------
    model, preprocess
        ``forward.load_model`` output.
    device : torch.device
        Device of the model.
    source : Source
        The image.
    level, row, col, anchor : int
        The fixed anchor.
    patch, stride : int
        Occlusion patch side and step in input pixels.
    sigma : float
        Gaussian sigma of the low-pass fill.
    occlude : bool
        Whether to run the occlusion maps (about 1,500 forwards each at the defaults).
    verify : bool
        Whether to run the ablation comparison for the top channels.

    Returns
    -------
    dict
        ``meta``, ``output``, ``decomposition``, ``pixels``, ``ablations`` and ``checks``.
    """
    t0 = time.time()
    n_levels = len(model.head.regression_head.module_list)
    weights = readouts(model, n_levels)
    images = model_input(model, preprocess, source.image, device)
    with torch.no_grad():
        cap = run(model, images)
        dec = head_mod.decompose(cap, weights, level, row, col, anchor)
        whole = head_mod.image_errors(cap, weights)
        pp = postprocess(model, cap)
        ref = model.postprocess_detections(cap.head, [cap.anchors], cap.images.image_sizes)[0]
        pp_equal = all(torch.equal(pp[k], ref[k]) for k in ("boxes", "scores", "labels"))
        idx = dec["idx"]
        surv = survival(model, pp, idx)
        ablations = intervene.verify_top(model, cap, dec, level, row, col) if verify else []
        rf = pixels.receptive_field(model, level, row, col, device)
        occ = ([pixels.occlusion(model, images.tensors, idx, fill, patch, stride, sigma)
                for fill in ("mean", "lowpass")] if occlude else [])
    grad = pixels.gradient_x_input(model, images.tensors, idx)

    h0, w0 = source.image.shape[-2:]
    scale = np.array([w0, h0, w0, h0]) / 320.0
    scores = pp["scores_all"][idx]
    top = int(scores[1:].argmax()) + 1
    anchor_box = cap.anchors[idx].double().cpu().numpy()
    box = pp["all_boxes"][idx].double().cpu().numpy()
    output = {"idx": idx, "raw": {n: dec[n]["real"] for n in OUTPUTS},
              "person_score": float(scores[PERSON]), "top_class": [CATEGORIES[top], float(scores[top])],
              "anchor_box": anchor_box.tolist(), "box": box.tolist(), "box_original": (box * scale).tolist(),
              "anchor_wh": [float(anchor_box[2] - anchor_box[0]), float(anchor_box[3] - anchor_box[1])],
              "survival": surv, "grid": list(cap.shapes[level])}

    abl_err = max((a["error"] for a in ablations), default=0.0)
    hooks = max((a["hooks_left"] for a in ablations), default=0)
    occ_err = max((o["base_error"] for o in occ), default=0.0)
    checks = [
        {"name": "head reconstruction at this anchor", "value": dec["max_error"], "tol": TOL["recon"],
         "exact": True},
        {"name": "head reconstruction, every cell, anchor and level of the image", "value": whole["recon"],
         "tol": TOL["recon"], "exact": True},
        {"name": "real post-ReLU6 equals clamp(pre, 0, 6)", "value": whole["post"], "tol": TOL["post"],
         "exact": True},
        {"name": "post-processing with anchor indices equals torchvision's", "value": 0.0 if pp_equal else 1.0,
         "tol": 0.0, "exact": True},
        {"name": "zero-ablation: real change minus predicted head term (top 3 channels x 5 outputs x 2 sites)",
         "value": abl_err, "tol": TOL["ablation"], "exact": True},
        {"name": "hooks left after interventions", "value": float(hooks), "tol": 0.0, "exact": True},
        {"name": "occlusion: intact input in a batch equals the single forward", "value": occ_err,
         "tol": TOL["occlusion_base"], "exact": True},
    ]
    for c in checks:
        c["pass"] = bool(c["value"] <= c["tol"])
    meta = {"source": source.label, "slug": source.slug, "coco_id": source.coco_id,
            "tuning_index": source.tuning_index, "original_size": [int(h0), int(w0)], "level": level,
            "cell": [row, col], "anchor": anchor, "device": str(device), "weights": str(WEIGHTS),
            "torch": torch.__version__, "torchvision": torchvision.__version__, "git": git_state(),
            "settings": {"patch": patch, "stride": stride, "sigma": sigma, "occlude": occlude, "verify": verify},
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": None}
    data = {"meta": meta, "output": output, "decomposition": dec, "ablations": ablations,
            "pixels": {"image": input_rgb(model, images.tensors), "rf": rf, "occlusion": occ, "gradient": grad},
            "checks": checks, "pass": all(c["pass"] for c in checks)}
    meta["seconds"] = round(time.time() - t0, 1)
    return data
