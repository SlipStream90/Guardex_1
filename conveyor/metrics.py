"""Aggregation of the three headline numbers, plus the health signals a plant
operator actually needs to trust them.

A number with no confidence attached is a liability on a factory floor, so
every reading carries its provenance: which estimator produced it, how sure
it was, and whether the line was even moving at the time.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Snapshot:
    t: float = 0.0
    frame: int = 0
    proc_fps: float = 0.0
    latency_ms: float = 0.0

    count_total: int = 0
    throughput_per_min: float = 0.0
    objects_on_belt: int = 0

    belt_px_s: float = 0.0
    belt_mm_s: float | None = None
    belt_conf: float = 0.0
    belt_method: str = ""
    belt_stopped: bool = False

    object_speed_px_s: float | None = None
    object_speed_mm_s: float | None = None
    slip_pct: float | None = None

    flags: list = field(default_factory=list)
    live: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


class Metrics:
    def __init__(self, window_s: float = 60.0, has_scale: bool = False):
        self.window_s = window_s
        self.has_scale = has_scale
        self._counts: deque[float] = deque()
        # (t, px/s) of counted items. Timestamped, because an object-speed
        # figure must age out: when the line empties or the belt stops, a
        # median over the last N crossings whenever they happened keeps
        # displaying a live-looking number for something no longer there.
        self._speeds: deque[tuple[float, float]] = deque(maxlen=40)
        self._belt_hist: deque[float] = deque(maxlen=240)
        self._proc_fps = 0.0
        self._lat = 0.0
        self.start = time.perf_counter()

    # ------------------------------------------------------------------ feed
    def on_counts(self, events, t: float) -> None:
        for ev in events:
            self._counts.append(t)
            if ev.speed_px_s > 0:
                self._speeds.append((ev.t, ev.speed_px_s))

    def on_timing(self, dt_s: float) -> None:
        inst = 1.0 / max(dt_s, 1e-6)
        self._proc_fps = inst if self._proc_fps == 0 else 0.9 * self._proc_fps + 0.1 * inst
        self._lat = dt_s * 1000.0 if self._lat == 0 else 0.9 * self._lat + 0.1 * dt_s * 1000.0

    # ---------------------------------------------------------------- derive
    def throughput(self, t: float) -> float:
        while self._counts and t - self._counts[0] > self.window_s:
            self._counts.popleft()
        if not self._counts:
            return 0.0
        span = max(t - self._counts[0], 1e-6)
        # Before a full window has elapsed, extrapolate from what we have
        # rather than under-reporting a line that just started.
        span = max(span, 2.0)
        return 60.0 * len(self._counts) / span

    def build(self, *, t, frame, belt, counter, tracks, calib, flags) -> Snapshot:
        self._belt_hist.append(belt.px_s)

        while self._speeds and t - self._speeds[0][0] > self.window_s:
            self._speeds.popleft()
        recent = [v for _, v in self._speeds]
        # No live cargo means there is nothing to report, whatever was measured
        # a moment ago.
        obj_px = float(np.median(recent)) if (recent and tracks) else None
        slip = None
        if obj_px is not None and abs(belt.px_s) > 1e-6 and not belt.stopped:
            slip = 100.0 * (abs(obj_px) - abs(belt.px_s)) / abs(belt.px_s)

        live = []
        for tr in tracks:
            v = abs(tr.confirmed_speed_px_s)
            live.append({
                "id": tr.id,
                "speed_px_s": round(v, 1),
                "speed_mm_s": (round(calib.px_to_mm(v), 1) if calib.has_scale else None),
                "counted": tr.counted,
            })

        return Snapshot(
            t=round(t, 3), frame=frame,
            proc_fps=round(self._proc_fps, 1), latency_ms=round(self._lat, 2),
            count_total=counter.total,
            throughput_per_min=round(self.throughput(t), 1),
            objects_on_belt=len(tracks),
            belt_px_s=round(belt.px_s, 1),
            belt_mm_s=(round(belt.mm_s, 1) if belt.mm_s is not None else None),
            belt_conf=round(belt.confidence, 2),
            belt_method=belt.method,
            belt_stopped=belt.stopped,
            object_speed_px_s=(round(obj_px, 1) if obj_px is not None else None),
            object_speed_mm_s=(round(calib.px_to_mm(obj_px), 1)
                               if obj_px is not None and calib.has_scale else None),
            slip_pct=(round(slip, 1) if slip is not None else None),
            flags=list(flags), live=live,
        )

    @property
    def belt_history(self) -> list[float]:
        return list(self._belt_hist)
