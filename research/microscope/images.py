"""Image sources: COCO val2017 tuning images [0:500], or an uploaded file.

Every val2017 image outside the tuning slice is refused, which covers the sealed slices [500:1500], [1500:2500] and
[4000:5000]. The tool never computes which slice a refused image belongs to, so no sealed ID list is built.
Uploads are refused when they sit under the COCO data folder or when their file name is a val2017 image ID outside
the tuning slice.
"""
import contextlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from pycocotools.coco import COCO
from torchvision.io import ImageReadMode, read_image

import head_channel_map as hcm

COCO_ROOT = hcm.COCO_ROOT
ANNOTATIONS = COCO_ROOT / "annotations/instances_val2017.json"
SEALED_NOTE = ("the tool reads only tuning [0:500] or uploads; sealed slices [500:1500], [1500:2500], [4000:5000] "
               "and every other val2017 slice are refused")
DIGITS = re.compile(r"^(?:COCO_val2017_)?(\d+)$")


class RefusedImage(Exception):
    """Raised when an image is outside what the tool may read."""


@dataclass
class Source:
    """One image the tool may read.

    Attributes
    ----------
    label : str
        Human-readable description used in reports.
    slug : str
        File-system-safe name for output folders.
    image : torch.Tensor
        uint8 RGB image, shape (3, H, W).
    coco_id : int or None
        COCO val2017 ID for tuning images.
    tuning_index : int or None
        Position in the tuning slice.
    path : pathlib.Path
        File the image was read from.
    """

    label: str
    slug: str
    image: torch.Tensor
    coco_id: int | None
    tuning_index: int | None
    path: Path


def load_coco() -> COCO | None:
    """Return the val2017 annotations, or None if the annotation file is absent."""
    if not ANNOTATIONS.exists():
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(ANNOTATIONS))


def from_coco(coco: COCO, image_id: int | None = None, tuning_index: int | None = None) -> Source:
    """Return a tuning image by COCO ID or by tuning position.

    Parameters
    ----------
    coco : COCO
        val2017 annotations.
    image_id : int, optional
        COCO image ID; must be in the tuning slice.
    tuning_index : int, optional
        Position 0..499 in the tuning slice.

    Returns
    -------
    Source

    Raises
    ------
    RefusedImage
        If the image is outside the tuning slice.
    """
    ids = hcm.tuning_ids(coco)
    if tuning_index is not None:
        if not 0 <= tuning_index < len(ids):
            raise RefusedImage(f"tuning index {tuning_index} is outside 0..{len(ids) - 1}")
        image_id = ids[tuning_index]
    if image_id not in ids:
        raise RefusedImage(f"COCO val2017 image {image_id} is not in the tuning slice; {SEALED_NOTE}")
    position = ids.index(image_id)
    path = COCO_ROOT / "val2017" / coco.imgs[image_id]["file_name"]
    image = read_image(str(path), mode=ImageReadMode.RGB)
    return Source(f"COCO {image_id} (tuning #{position})", f"coco{image_id}", image, image_id, position, path)


def from_upload(path: str | Path, coco: COCO | None) -> Source:
    """Return an uploaded image, refusing anything that could be a non-tuning COCO image.

    Parameters
    ----------
    path : str or pathlib.Path
        Image file.
    coco : COCO or None
        val2017 annotations; when None, any all-digit 12-character file name is refused.

    Returns
    -------
    Source

    Raises
    ------
    RefusedImage
        If the file is under the COCO data folder or is named like a non-tuning val2017 image.
    """
    path = Path(path).expanduser().resolve()
    match = DIGITS.match(path.stem)
    image_id = int(match.group(1)) if match else None
    if coco is not None and image_id is not None and image_id in set(hcm.tuning_ids(coco)):
        return from_coco(coco, image_id=image_id)
    if COCO_ROOT.resolve() in path.parents:
        raise RefusedImage(f"{path} is inside the COCO data folder; {SEALED_NOTE}")
    if image_id is not None:
        if coco is None and len(match.group(1)) == 12:
            raise RefusedImage(f"{path.name} looks like a COCO file name and no annotations are available to check "
                               "it; rename the file if it is your own image")
        if coco is not None and image_id in coco.imgs:
            raise RefusedImage(f"{path.name} is named like val2017 image {image_id}; {SEALED_NOTE}")
    image = read_image(str(path), mode=ImageReadMode.RGB)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem)[:60] or "upload"
    return Source(f"upload {path.name}", f"upload_{slug}", image, None, None, path)
