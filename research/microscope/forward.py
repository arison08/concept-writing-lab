"""Model loading, one captured forward, fixed-anchor addressing and post-processing that keeps anchor indices.

The pretrained SSDLite320-MobileNetV3 (torchvision ``COCO_V1``) is used unchanged. Head activations are read from the
real head modules: for each level and head, ``pre`` is the depthwise conv + BN output before the in-place ReLU6 and
``post`` is the real ``Conv2dNormActivation`` output. Anchors are addressed as (level, row, col, type) with
``offset_level + (row * W + col) * A + type``, the order ``head_channel_map`` validates against ``model.head``.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
from torchvision.models.detection.image_list import ImageList
from torchvision.ops import box_iou
from torchvision.ops import boxes as box_ops

import head_channel_map as hcm

PERSON = 1
OUTPUTS = ("dx", "dy", "dw", "dh", "person_logit")
WEIGHTS = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
CATEGORIES = WEIGHTS.meta["categories"]


def pick_device(name: str) -> torch.device:
    """Return the requested device; ``auto`` picks CUDA when available."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def load_model(device: torch.device):
    """Return the pretrained model in eval mode and its preprocessing transform, with TF32 disabled."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ssdlite320_mobilenet_v3_large(weights=WEIGHTS).eval().to(device)
    return model, WEIGHTS.transforms()


def model_input(model, preprocess, image: torch.Tensor, device: torch.device) -> ImageList:
    """Return the transformed 320 x 320 input exactly as ``model.forward`` builds it."""
    images, _ = model.transform([preprocess(image).to(device)])
    return images


def readouts(model, n_levels: int) -> dict:
    """Return ``{(head, level): (W, b)}`` from ``head_channel_map.readout``: W (A, K, C), b (A, K), float64."""
    n_anchor = model.anchor_generator.num_anchors_per_location()
    return {(h, l): hcm.readout(h, blocks[l], n_anchor[l])
            for h, blocks in hcm.head_blocks(model).items() for l in range(n_levels)}


@dataclass
class Capture:
    """One forward of one image.

    Attributes
    ----------
    images : ImageList
        Transformed input (1, 3, 320, 320) and its size.
    feats : list of torch.Tensor
        Backbone maps fed to the heads, (1, C, H, W) per level.
    levels : list of dict
        Per level, ``{"reg"|"cls": {"pre": (C, H, W), "post": (C, H, W)}}``.
    head : dict
        ``model.head`` output: ``bbox_regression`` (1, N, 4), ``cls_logits`` (1, N, 91).
    anchors : torch.Tensor
        (N, 4) anchors in input pixels.
    shapes : list of tuple
        (H, W) per level.
    offsets : list of int
        First flat anchor index of each level.
    n_anchor : list of int
        Anchor types per location, per level.
    """

    images: ImageList
    feats: list
    levels: list
    head: dict
    anchors: torch.Tensor
    shapes: list
    offsets: list
    n_anchor: list

    def index(self, level: int, row: int, col: int, anchor: int) -> int:
        """Return the flat anchor index of (level, row, col, type), checking the bounds."""
        h, w = self.shapes[level]
        if not (0 <= row < h and 0 <= col < w and 0 <= anchor < self.n_anchor[level]):
            raise ValueError(f"cell ({row}, {col}) type {anchor} is outside level {level}'s {h} x {w} x "
                             f"{self.n_anchor[level]} grid")
        return self.offsets[level] + (row * w + col) * self.n_anchor[level] + anchor


def run(model, images: ImageList) -> Capture:
    """Run the real backbone and head once and capture every head level's pre- and post-ReLU6 maps."""
    feats = list(model.backbone(images.tensors).values())
    head = model.head(feats)
    anchors = model.anchor_generator(images, feats)[0]
    n_anchor = model.anchor_generator.num_anchors_per_location()
    shapes = [tuple(f.shape[-2:]) for f in feats]
    offsets = np.cumsum([0] + [h * w * a for (h, w), a in zip(shapes, n_anchor)])[:-1].tolist()
    levels = []
    for lvl, f in enumerate(feats):
        lv = {}
        for name, blocks in hcm.head_blocks(model).items():
            dw = blocks[lvl][0]
            pre = dw[1](dw[0](f))            # BN output; the module's ReLU6 is in place, so it is recomputed below
            post = dw(f)
            lv[name] = {"pre": pre[0], "post": post[0]}
        levels.append(lv)
    return Capture(images, feats, levels, head, anchors, shapes, offsets, n_anchor)


def postprocess(model, cap: Capture) -> dict:
    """Repeat ``SSD.postprocess_detections`` for one image, keeping each detection's anchor index.

    Same operations in the same order as torchvision 0.20; ``checks`` asserts the boxes, scores and labels equal
    the model's own method. Boxes are in input (320 x 320) pixels.

    Returns
    -------
    dict
        ``boxes``, ``scores``, ``labels``, ``anchor_idx`` of the kept detections; ``all_boxes`` (N, 4) decoded and
        clipped; ``scores_all`` (N, 91) softmax; ``person_candidates`` anchor indices entering NMS for person;
        ``nms_kept_person`` anchor indices of person boxes NMS kept before the per-image cap.
    """
    reg, logits = cap.head["bbox_regression"][0], cap.head["cls_logits"][0]
    scores = F.softmax(logits, dim=-1)
    boxes = model.box_coder.decode_single(reg, cap.anchors)
    boxes = box_ops.clip_boxes_to_image(boxes, cap.images.image_sizes[0])
    all_b, all_s, all_l, all_i = [], [], [], []
    person_candidates = None
    for label in range(1, scores.size(-1)):
        score = scores[:, label]
        keep = torch.nonzero(score > model.score_thresh).squeeze(1)
        score = score[keep]
        score, idx = score.topk(min(model.topk_candidates, score.numel()))
        keep = keep[idx]
        if label == PERSON:
            person_candidates = keep
        all_b.append(boxes[keep])
        all_s.append(score)
        all_l.append(torch.full_like(score, label, dtype=torch.int64))
        all_i.append(keep)
    b, s, l, i = (torch.cat(v) for v in (all_b, all_s, all_l, all_i))
    kept = box_ops.batched_nms(b, s, l, model.nms_thresh)
    person_nms = i[kept][l[kept] == PERSON]
    kept = kept[: model.detections_per_img]
    return {"boxes": b[kept], "scores": s[kept], "labels": l[kept], "anchor_idx": i[kept], "all_boxes": boxes,
            "scores_all": scores, "person_candidates": person_candidates, "nms_kept_person": person_nms}


def survival(model, pp: dict, idx: int) -> dict:
    """Return whether anchor ``idx`` survives as a person detection, and if not, the step that removed it."""
    score = float(pp["scores_all"][idx, PERSON])
    hit = torch.nonzero((pp["anchor_idx"] == idx) & (pp["labels"] == PERSON)).flatten()
    if len(hit):
        return {"kept": True, "rank": int(hit[0]) + 1, "reason": f"kept as person detection #{int(hit[0]) + 1}"}
    if score <= model.score_thresh:
        return {"kept": False, "reason": f"person score {score:.4g} is not above the threshold {model.score_thresh}"}
    if idx not in set(pp["person_candidates"].tolist()):
        return {"kept": False, "reason": f"not among the top {model.topk_candidates} person candidates"}
    if idx in set(pp["nms_kept_person"].tolist()):
        return {"kept": False, "reason": f"kept by NMS but cut by the {model.detections_per_img}-detection cap"}
    others = pp["nms_kept_person"]
    iou = box_iou(pp["all_boxes"][idx][None], pp["all_boxes"][others])[0]
    higher = pp["scores_all"][others, PERSON] >= score
    cand = torch.nonzero(higher & (iou > model.nms_thresh)).flatten()
    if len(cand):
        j = int(cand[iou[cand].argmax()])
        return {"kept": False, "reason": (f"suppressed by NMS: kept person box at anchor {int(others[j])} "
                                          f"(score {float(pp['scores_all'][others[j], PERSON]):.4f}, "
                                          f"IoU {float(iou[j]):.3f} > {model.nms_thresh})")}
    return {"kept": False, "reason": "suppressed by NMS (suppressor not identified)"}
