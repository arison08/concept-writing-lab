"""Two classic multi-object trackers, written from scratch so every step is visible.

  SORT-style   : Kalman prediction + one IoU matching of tracks to strong detections.
  ByteTrack-style: same Kalman core, but two matching rounds. Round 1 matches
                 strong detections to all tracks (tracked and lost). Round 2
                 matches the leftover WEAK detections to the tracks that are
                 still unmatched. Weak detections are often partly hidden people,
                 so this keeps those tracks alive.

Box state for the Kalman filter: [cx, cy, w, h] plus their velocities.
Boxes go in and out as [x1, y1, x2, y2] in pixels.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

SP = 1.0 / 20   # position noise, relative to box height (DeepSORT values)
SV = 1.0 / 160  # velocity noise, relative to box height


def xyxy_to_cxcywh(b):
    x1, y1, x2, y2 = b
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dtype=float)


def cxcywh_to_xyxy(z):
    cx, cy, w, h = z[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def iou_matrix(a, b):
    """IoU between every box in a (N,4) and every box in b (M,4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


class KalmanBox:
    """Constant-velocity Kalman filter over [cx, cy, w, h, vcx, vcy, vw, vh]."""

    F = np.eye(8)
    F[:4, 4:] = np.eye(4)  # position += velocity each frame
    H = np.zeros((4, 8))
    H[:, :4] = np.eye(4)

    def __init__(self, z):
        h = z[3]
        self.mean = np.r_[z, np.zeros(4)]
        std = np.r_[[2 * SP * h] * 4, [10 * SV * h] * 4]
        self.cov = np.diag(std ** 2)

    def predict(self):
        h = self.mean[3]
        std = np.r_[[SP * h] * 4, [SV * h] * 4]
        Q = np.diag(std ** 2)
        self.mean = self.F @ self.mean
        self.cov = self.F @ self.cov @ self.F.T + Q

    def update(self, z):
        h = self.mean[3]
        R = np.diag(np.r_[[SP * h] * 4] ** 2)
        S = self.H @ self.cov @ self.H.T + R
        K = self.cov @ self.H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ (z - self.H @ self.mean)
        self.cov = (np.eye(8) - K @ self.H) @ self.cov

    def box(self):
        return cxcywh_to_xyxy(self.mean)


class Track:
    _next_id = 1

    def __init__(self, z):
        self.id = Track._next_id
        Track._next_id += 1
        self.kf = KalmanBox(z)
        self.state = "tracked"  # or "lost"
        self.time_since_update = 0
        self.hits = 1

    def predict(self):
        self.kf.predict()
        self.time_since_update += 1

    def update(self, z):
        self.kf.update(z)
        self.time_since_update = 0
        self.hits += 1
        self.state = "tracked"

    def box(self):
        return self.kf.box()


def match(tracks, boxes, iou_thr):
    """Hungarian matching on IoU. Returns (matches, unmatched_track_idx, unmatched_det_idx)."""
    if len(tracks) == 0 or len(boxes) == 0:
        return [], list(range(len(tracks))), list(range(len(boxes)))
    ious = iou_matrix([t.box() for t in tracks], boxes)
    rows, cols = linear_sum_assignment(-ious)
    matches, used_t, used_d = [], set(), set()
    for r, c in zip(rows, cols):
        if ious[r, c] >= iou_thr:
            matches.append((r, c))
            used_t.add(r)
            used_d.add(c)
    unmatched_t = [i for i in range(len(tracks)) if i not in used_t]
    unmatched_d = [j for j in range(len(boxes)) if j not in used_d]
    return matches, unmatched_t, unmatched_d


class SortTracker:
    """One matching round, strong detections only, no second chance for weak ones."""

    def __init__(self, det_thr=0.3, iou_thr=0.3, max_age=30):
        self.det_thr = det_thr
        self.iou_thr = iou_thr
        self.max_age = max_age
        self.tracks = []

    def update(self, dets):
        """dets: array (N, 5) of [x1, y1, x2, y2, score]. Returns list of (track_id, box)."""
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        strong = dets[dets[:, 4] >= self.det_thr]
        for t in self.tracks:
            t.predict()
        matches, unm_t, unm_d = match(self.tracks, strong[:, :4], self.iou_thr)
        for ti, di in matches:
            self.tracks[ti].update(xyxy_to_cxcywh(strong[di, :4]))
        for di in unm_d:
            self.tracks.append(Track(xyxy_to_cxcywh(strong[di, :4])))
        for ti in unm_t:
            self.tracks[ti].state = "lost"
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [(t.id, t.box()) for t in self.tracks if t.time_since_update == 0]


class ByteTracker:
    """Two association rounds: strong detections, then weak detections."""

    def __init__(self, high=0.5, low=0.1, new_thr=0.6, iou_high=0.2, iou_low=0.5, max_age=30):
        self.high = high
        self.low = low
        self.new_thr = new_thr
        self.iou_high = iou_high
        self.iou_low = iou_low
        self.max_age = max_age
        self.tracks = []

    def update(self, dets):
        dets = np.asarray(dets, dtype=float).reshape(-1, 5)
        strong = dets[dets[:, 4] >= self.high]
        weak = dets[(dets[:, 4] >= self.low) & (dets[:, 4] < self.high)]
        for t in self.tracks:
            t.predict()

        # round 1: strong detections vs every track (tracked and lost)
        matches, unm_t, unm_d = match(self.tracks, strong[:, :4], self.iou_high)
        for ti, di in matches:
            self.tracks[ti].update(xyxy_to_cxcywh(strong[di, :4]))
        # round 2: weak detections vs tracks that are still unmatched and were tracked
        candidates = [i for i in unm_t if self.tracks[i].state == "tracked"]
        cand_tracks = [self.tracks[i] for i in candidates]
        matches2, unm_t2, _ = match(cand_tracks, weak[:, :4], self.iou_low)
        for ti, di in matches2:
            cand_tracks[ti].update(xyxy_to_cxcywh(weak[di, :4]))
        for ti in unm_t2:
            cand_tracks[ti].state = "lost"  # no match even with weak detections

        # new tracks from strong detections that found no track
        unmatched_strong = strong[unm_d]
        for row in unmatched_strong:
            if row[4] >= self.new_thr:
                self.tracks.append(Track(xyxy_to_cxcywh(row[:4])))

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        return [(t.id, t.box()) for t in self.tracks if t.time_since_update == 0]
