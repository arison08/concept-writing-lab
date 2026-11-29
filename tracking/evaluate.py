"""Run the SORT-style and ByteTrack-style trackers on cached detections and score
them against MOT17 ground truth.

Ground-truth filter (standard for pedestrian evaluation):
  conf == 1 (annotated), class == 1 (pedestrian), visibility >= 0.25.

Metrics (py-motmetrics):
  IDF1          identity F1: the main score for keeping the same ID on the same person
  IDP / IDR     identity precision and recall
  MOTA          overall accuracy (misses + false positives + ID switches)
  num_switches  how often a person's ID changes
  num_fragmentations  how often a track is interrupted and restarted

Usage:
  .venv/bin/python tracking/evaluate.py --seq ~/data/mot17/train/MOT17-02-FRCNN
"""
import argparse
import json
from pathlib import Path

import motmetrics as mm
import numpy as np

from trackers import SortTracker, ByteTracker, Track

OUT = Path(__file__).parent / "results"
MIN_VIS = 0.25


def load_gt(seq):
    rows = np.loadtxt(seq / "gt" / "gt.txt", delimiter=",")
    keep = (rows[:, 6] == 1) & (rows[:, 7] == 1) & (rows[:, 8] >= MIN_VIS)
    gt = {}
    for r in rows[keep]:
        gt.setdefault(int(r[0]), []).append((int(r[1]), r[2:6]))  # id, [x, y, w, h]
    return gt


def run_tracker(tracker_cls, kwargs, dets):
    Track._next_id = 1  # fresh ids for every run
    tracker = tracker_cls(**kwargs)
    out = {}
    for frame in sorted(dets):
        arr = np.asarray(dets[frame], dtype=float).reshape(-1, 5)
        out[frame] = tracker.update(arr)  # list of (id, [x1,y1,x2,y2])
    return out


def score(gt, hyp):
    acc = mm.MOTAccumulator(auto_id=True)
    frames = sorted(set(gt) | set(hyp))
    for f in frames:
        g = gt.get(f, [])
        h = hyp.get(f, [])
        g_ids = [gid for gid, _ in g]
        h_ids = [hid for hid, _ in h]
        g_boxes = np.array([b for _, b in g]).reshape(-1, 4)
        h_boxes = np.array([[x1, y1, x2 - x1, y2 - y1] for _, (x1, y1, x2, y2) in h]).reshape(-1, 4)
        dist = mm.distances.iou_matrix(g_boxes, h_boxes, max_iou=0.5)
        acc.update(g_ids, h_ids, dist)
    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["idf1", "idp", "idr", "mota",
                                       "num_switches", "num_fragmentations",
                                       "mostly_tracked", "mostly_lost", "num_unique_objects"],
                         name="run")
    return {k: float(summary.loc["run", k]) for k in summary.columns}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq", required=True)
    args = p.parse_args()
    seq = Path(args.seq).expanduser()
    OUT.mkdir(parents=True, exist_ok=True)

    cache = json.loads((OUT / f"dets_{seq.name}.json").read_text())
    dets = {int(k): v for k, v in cache["dets"].items()}
    gt = load_gt(seq)

    configs = {
        "sort": (SortTracker, {"det_thr": 0.3, "iou_thr": 0.3, "max_age": 30}),
        "bytetrack": (ByteTracker, {"high": 0.5, "low": 0.1, "new_thr": 0.6,
                                    "iou_high": 0.2, "iou_low": 0.5, "max_age": 30}),
    }
    results = {}
    for name, (cls, kwargs) in configs.items():
        hyp = run_tracker(cls, kwargs, dets)
        m = score(gt, hyp)
        results[name] = {"config": kwargs, "metrics": m}
        print(f"{name:<10} IDF1 {m['idf1']:.3f}  MOTA {m['mota']:.3f}  "
              f"ID switches {int(m['num_switches'])}  fragmentations {int(m['num_fragmentations'])}",
              flush=True)

    out_file = OUT / f"tracking_eval_{seq.name}.json"
    out_file.write_text(json.dumps({"sequence": seq.name, "min_visibility": MIN_VIS,
                                    "results": results}, indent=2))
    print(f"saved: {out_file}")


if __name__ == "__main__":
    main()
