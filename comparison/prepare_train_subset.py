"""Pick a fixed random subset of COCO train2017 for fine-tuning and download its images.

Training images must not overlap our tuning or held-out splits, which are drawn
from val2017. train2017 and val2017 are disjoint in COCO, so this is safe.

Speed and reliability:
  - 8 downloads run in parallel.
  - Every request has a 30 s timeout, so a stalled connection is retried instead of hanging.
  - Files are written under a temporary name and renamed only when complete.
  - Existing files are checked for a valid JPEG end marker. A file cut off by an interrupted
    download is deleted and fetched again.

Writes:
  ~/data/coco/train_subset/                    downloaded images
  ~/data/coco/annotations/train_subset.json    COCO-format subset annotations

Usage:
  .venv/bin/python comparison/prepare_train_subset.py --n 5000
"""
import argparse
import json
import random
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path.home() / "data/coco"
IMG_URL = "http://images.cocodataset.org/train2017/{}"
TIMEOUT = 30
WORKERS = 8


def is_complete_jpeg(path):
    try:
        with open(path, "rb") as f:
            f.seek(-2, 2)
            return f.read(2) == b"\xff\xd9"
    except OSError:
        return False


def fetch(name, dest, retries=5):
    if dest.exists():
        if is_complete_jpeg(dest):
            return True
        dest.unlink()  # cut off by an earlier interrupted run
    tmp = dest.with_suffix(".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(IMG_URL.format(name), timeout=TIMEOUT) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if is_complete_jpeg(tmp):
                tmp.rename(dest)
                return True
            raise IOError("incomplete JPEG")
        except Exception as e:  # timeout, reset, rate limit, or truncated file: back off and retry
            time.sleep(2 * (attempt + 1))
            if attempt == retries - 1:
                print(f"giving up on {name}: {e}", flush=True)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ann_file = ROOT / "annotations/instances_train2017.json"
    data = json.loads(ann_file.read_text())

    usable = {}
    for a in data["annotations"]:
        if a["iscrowd"] == 0 and a["bbox"][2] > 1 and a["bbox"][3] > 1:
            usable.setdefault(a["image_id"], []).append(a)
    image_by_id = {im["id"]: im for im in data["images"]}
    ids = sorted(usable)
    random.Random(args.seed).shuffle(ids)
    chosen = ids[:args.n]

    img_dir = ROOT / "train_subset"
    img_dir.mkdir(parents=True, exist_ok=True)
    names = [image_by_id[iid]["file_name"] for iid in chosen]

    done = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futures = [ex.submit(fetch, nm, img_dir / nm) for nm in names]
        ok = set()
        for k, fut in enumerate(futures, start=1):
            if fut.result():
                ok.add(k - 1)
            if k % 250 == 0:
                print(f"{k}/{len(names)} processed", flush=True)
    keep_images, keep_anns = [], []
    for k, iid in enumerate(chosen):
        if k in ok:
            keep_images.append(image_by_id[iid])
            keep_anns.extend(usable[iid])
            done += 1

    subset = {"images": keep_images, "annotations": keep_anns, "categories": data["categories"]}
    out = ROOT / "annotations/train_subset.json"
    out.write_text(json.dumps(subset))
    print(f"saved {done} images, {len(keep_anns)} boxes -> {out}")


if __name__ == "__main__":
    main()
