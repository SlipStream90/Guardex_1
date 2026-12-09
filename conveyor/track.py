"""Multi-object tracking with a belt-velocity motion prior.

A conveyor is an unusually well-constrained tracking problem: everything moves
in one direction, at very nearly one speed, and never reverses. We exploit
that twice.

* New tracks are **born with the belt's velocity** instead of zero, so their
  speed estimate is usable immediately rather than after a few frames of
  acceleration lag.
* When a track goes unmatched - which on a real line usually means it merged
  into a neighbouring blob rather than vanished - it **coasts at belt speed**
  instead of drifting on its own last noisy estimate. That is what lets an
  object survive being touched, and it is why the count does not jump when
  two cartons close up.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .calibration import Calibration
from .config import TrackCfg
from .detect import Detection


@dataclass
class Track:
    id: int
    cx: float
    cy: float
    w: float
    h: float
    hits: int = 1
    misses: int = 0
    age: int = 0
    counted: bool = False
    born_t: float = 0.0
    last_t: float = 0.0
    speed_hist: deque = field(default_factory=lambda: deque(maxlen=12))
    trace: deque = field(default_factory=lambda: deque(maxlen=48))
    prev_signed: float | None = None
    arm: int = 0            # which side of the counting line we were last clearly on
    was_split: bool = False

    kf: cv2.KalmanFilter | None = None

    @property
    def confirmed_speed_px_s(self) -> float:
        return float(np.median(self.speed_hist)) if self.speed_hist else 0.0


class Tracker:
    def __init__(self, cfg: TrackCfg, calib: Calibration):
        self.cfg = cfg
        self.calib = calib
        self.tracks: list[Track] = []
        self._ids = itertools.count(1)

    # ------------------------------------------------------------ kalman init
    def _new_kf(self, cx: float, cy: float, belt: tuple[float, float]) -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                        [0, 1, 0, 1],
                                        [0, 0, 1, 0],
                                        [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                         [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.diag(
            [self.cfg.kalman_q * 0.1, self.cfg.kalman_q * 0.1,
             self.cfg.kalman_q, self.cfg.kalman_q]).astype(np.float32)
        kf.measurementNoiseCov = (np.eye(2, dtype=np.float32) * self.cfg.kalman_r)
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 100.0
        # Born at belt velocity - an object on a belt is already moving.
        kf.statePost = np.array([[cx], [cy], [belt[0]], [belt[1]]], np.float32)
        return kf

    # ----------------------------------------------------------------- update
    def update(self, dets: list[Detection], belt_vel: tuple[float, float],
               t: float) -> list[Track]:
        cfg = self.cfg

        for tr in self.tracks:
            pred = tr.kf.predict()
            tr.cx, tr.cy = float(pred[0, 0]), float(pred[1, 0])
            tr.age += 1

        matches, un_d, un_t = self._associate(dets)

        for di, ti in matches:
            d, tr = dets[di], self.tracks[ti]
            tr.kf.correct(np.array([[d.cx], [d.cy]], np.float32))
            st = tr.kf.statePost
            tr.cx, tr.cy = float(st[0, 0]), float(st[1, 0])
            tr.w = 0.6 * tr.w + 0.4 * d.bbox[2]
            tr.h = 0.6 * tr.h + 0.4 * d.bbox[3]
            tr.hits += 1
            tr.misses = 0
            tr.last_t = t
            tr.was_split = d.split
            v_along = self.calib.project(float(st[2, 0]), float(st[3, 0])) * self.calib.fps
            tr.speed_hist.append(v_along)
            tr.trace.append((tr.cx, tr.cy))

        for ti in un_t:
            tr = self.tracks[ti]
            tr.misses += 1
            if cfg.use_belt_prior:
                # Occluded or merged into a neighbour: trust the belt, not a
                # stale per-object estimate.
                st = tr.kf.statePost
                st[2, 0] = np.float32(0.4 * float(st[2, 0]) + 0.6 * belt_vel[0])
                st[3, 0] = np.float32(0.4 * float(st[3, 0]) + 0.6 * belt_vel[1])
            tr.trace.append((tr.cx, tr.cy))

        for di in un_d:
            d = dets[di]
            tr = Track(id=next(self._ids), cx=d.cx, cy=d.cy,
                       w=float(d.bbox[2]), h=float(d.bbox[3]),
                       born_t=t, last_t=t, was_split=d.split)
            tr.kf = self._new_kf(d.cx, d.cy, belt_vel)
            tr.trace.append((d.cx, d.cy))
            self.tracks.append(tr)

        self.tracks = [t_ for t_ in self.tracks if t_.misses <= cfg.max_age]
        return self.tracks

    def _associate(self, dets: list[Detection]):
        if not self.tracks or not dets:
            return [], list(range(len(dets))), list(range(len(self.tracks)))

        T, D = len(self.tracks), len(dets)
        cost = np.full((T, D), 1e6, dtype=np.float64)
        for i, tr in enumerate(self.tracks):
            for j, d in enumerate(dets):
                dist = float(np.hypot(tr.cx - d.cx, tr.cy - d.cy))
                if dist > self.cfg.max_dist_px:
                    continue
                # A size jump is weak evidence of a mis-association.
                sz = (abs(tr.w - d.bbox[2]) + abs(tr.h - d.bbox[3])) / \
                     max(tr.w + tr.h, 1.0)
                cost[i, j] = dist + self.cfg.size_penalty * sz * self.cfg.max_dist_px

        rows, cols = linear_sum_assignment(cost)
        matches, used_t, used_d = [], set(), set()
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e6:
                continue
            matches.append((int(c), int(r)))
            used_t.add(int(r))
            used_d.add(int(c))
        return (matches,
                [j for j in range(D) if j not in used_d],
                [i for i in range(T) if i not in used_t])

    def confirmed(self) -> list[Track]:
        return [t for t in self.tracks
                if t.hits >= self.cfg.min_hits and t.misses == 0]
