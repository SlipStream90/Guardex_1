"""Virtual counting line.

A tally is only as good as its debounce. The line is placed *across* the belt
(perpendicular to travel) and a track must clear a hysteresis band on both
sides, travelling in the configured direction, before it is counted - and
each track can only ever be counted once. That combination is what keeps a
jittering centroid, a brief detection dropout, or a stopped belt from
inflating the number.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Calibration
from .config import CountCfg
from .track import Track


@dataclass
class CountEvent:
    track_id: int
    t: float
    frame: int
    speed_px_s: float
    speed_mm_s: float | None
    bbox: tuple[int, int, int, int]


class LineCounter:
    def __init__(self, cfg: CountCfg, calib: Calibration, roi_mask: np.ndarray):
        self.cfg = cfg
        self.calib = calib
        ys, xs = np.nonzero(roi_mask)
        if len(xs):
            self._corners = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()],
                                      [xs.max(), ys.max()], [xs.min(), ys.max()]],
                                     dtype=np.float64)
        else:
            h, w = roi_mask.shape
            self._corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
        self.total = 0
        self.events: list[CountEvent] = []

    # ------------------------------------------------------------------ line
    @property
    def t_line(self) -> float:
        proj = self._corners @ np.array(self.calib.axis)
        lo, hi = float(proj.min()), float(proj.max())
        return lo + self.cfg.line_pos * (hi - lo)

    def signed(self, x: float, y: float) -> float:
        """Distance from the line along travel; negative = not yet arrived."""
        return self.calib.project(x, y) - self.t_line

    def line_segment(self, shape: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        """Endpoints for drawing, clipped generously to the frame."""
        h, w = shape[:2]
        ux, uy = self.calib.axis
        cxx, cyy = self._corners.mean(axis=0)
        # a point on the line, then walk along the cross direction
        d = self.t_line - (cxx * ux + cyy * uy)
        px, py = cxx + d * ux, cyy + d * uy
        vx, vy = -uy, ux
        L = float(np.hypot(w, h))
        return ((int(px - vx * L), int(py - vy * L)),
                (int(px + vx * L), int(py + vy * L)))

    # --------------------------------------------------------------- counting
    def update(self, tracks: list[Track], t: float, frame: int,
               min_hits: int) -> list[CountEvent]:
        fired: list[CountEvent] = []
        hy = self.cfg.hysteresis_px
        want = self.cfg.direction

        for tr in tracks:
            s = self.signed(tr.cx, tr.cy)
            tr.prev_signed = s
            if tr.counted:
                continue
            ready = tr.hits >= max(min_hits, self.cfg.min_track_len)

            # Latch which side we were last *clearly* on, then fire when the
            # track is clearly on the other side. Comparing consecutive frames
            # instead would miss every crossing where the per-frame step is
            # smaller than the hysteresis band - i.e. every slow belt.
            if s < -hy:
                if tr.arm == 1 and ready and want <= 0:
                    fired.append(self._fire(tr, t, frame))
                tr.arm = -1
            elif s > hy:
                if tr.arm == -1 and ready and want >= 0:
                    fired.append(self._fire(tr, t, frame))
                tr.arm = 1
        return fired

    def _fire(self, tr: Track, t: float, frame: int) -> CountEvent:
        tr.counted = True
        self.total += 1
        v = abs(tr.confirmed_speed_px_s)
        ev = CountEvent(
            track_id=tr.id, t=t, frame=frame, speed_px_s=v,
            speed_mm_s=self.calib.px_to_mm(v),
            bbox=(int(tr.cx - tr.w / 2), int(tr.cy - tr.h / 2),
                  int(tr.w), int(tr.h)))
        self.events.append(ev)
        return ev

    def reset(self) -> None:
        self.total = 0
        self.events.clear()
