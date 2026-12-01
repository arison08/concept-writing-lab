"""Stable identities.

A forward is identified by the canonical JSON of four parts:
  checkpoint   weights name and the SHA-256 of the checkpoint file
  preprocess   photo loader and model.transform parameters (resize, normalization, fixed size)
  stimulus     reproducible stimulus identity: renderer class and code hash, its configuration hash, image id,
               cell and condition (the rendered tensor's SHA-256 is checked at execution, not part of the id)
  ops          the complete intervention, in order. Each op names its hook site and, for transplants and patches,
               the donor forward's id, so a different gain or activation source is a different forward.
Ids are the first 20 hex digits of SHA-256 over that JSON. They do not depend on which experiment asked for the
forward or in which order, so identical requests from different experiments share one forward.
"""
import hashlib
import json
import os
from pathlib import Path


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def digest(obj, n=20):
    return hashlib.sha256(canon(obj).encode()).hexdigest()[:n]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()


def checkpoint_identity():
    import torch
    from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights as W
    w = W.COCO_V1
    path = Path(torch.hub.get_dir()) / "checkpoints" / os.path.basename(w.url)
    return {"weights": "SSDLite320_MobileNet_V3_Large_Weights.COCO_V1", "file": path.name, "sha256": sha256_file(path)}


def preprocess_identity(model):
    t = model.transform
    return {"photo_loader": "far_background_cues.image_tensor: read RGB /255, model.transform, de-normalize, clamp [0,1]",
            "stimulus_clamp": [0.0, 1.0],
            "transform": {"class": type(t).__name__, "min_size": list(t.min_size), "max_size": t.max_size,
                          "fixed_size": list(t.fixed_size) if t.fixed_size else None,
                          "mean": list(t.image_mean), "std": list(t.image_std), "size_divisible": t.size_divisible}}


def forward_id(checkpoint, preprocess, stimulus, ops):
    return "f" + digest({"checkpoint": checkpoint, "preprocess": preprocess, "stimulus": stimulus, "ops": ops})


def kind_of(ops, fid=None, intact_twin=None):
    """intact, identity (all gains replaced by the same stimulus' own intact gains), gain_transplant, x_patch."""
    if not ops:
        return "intact"
    if all(o["op"] == "gain_replace" for o in ops):
        return "gain_identity" if intact_twin is not None and all(o["donor"] == intact_twin for o in ops) else "gain_replace"
    if len(ops) == 1 and ops[0]["op"] == "x_patch":
        return "x_patch"
    return "mixed"
