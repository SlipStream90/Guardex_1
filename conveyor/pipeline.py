"""The real-time loop that ties everything together."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .belt_speed import BeltSpeedEstimator
from .calibration import Calibration
from .capture import FrameSource
from .config import Config
from .counter import LineCounter
from .detect import build_detector
from .metrics import Metrics
from .telemetry import JsonlWriter, MetricsServer
from .track import Tracker
from . import viz


def build_roi(polygon, size, exclude=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Normalised polygon -> binary mask, minus any excluded polygons."""
    w, h = size
    mask = np.zeros((h, w), np.uint8)
    if not polygon:
        mask[:] = 255
        pts = None
    else:
        pts = np.array([[p[0] * w, p[1] * h] for p in polygon], dtype=np.float32)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    for poly in (exclude or []):
        ex = np.array([[p[0] * w, p[1] * h] for p in poly], dtype=np.float32)
        cv2.fillPoly(mask, [ex.astype(np.int32)], 0)
    return mask, pts


class Pipeline:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.source = FrameSource(cfg.source)
        self.roi_mask, self.roi_poly = build_roi(
            cfg.roi.polygon, self.source.size, cfg.roi.exclude)
        self.calib = Calibration(cfg.calib, self.source.fps)
        self.detector = build_detector(cfg.detect, self.roi_mask)
        self.belt = BeltSpeedEstimator(cfg.belt, self.calib, self.roi_mask)
        self.tracker = Tracker(cfg.track, self.calib)
        self.counter = LineCounter(cfg.count, self.calib, self.roi_mask)
        self.metrics = Metrics(has_scale=self.calib.has_scale)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self._tracks_prev: list = []
        self._prev_mean: float | None = None
        self._freeze = 0
        self._boost = 0
        self._flash = 0
        self._snap = None
        self._writer: cv2.VideoWriter | None = None
        self._jsonl = JsonlWriter(cfg.out.save_jsonl) if cfg.out.save_jsonl else None
        self._server = (MetricsServer(cfg.out.http_port, lambda: (self._snap.to_dict() if self._snap else {}))
                        if cfg.out.http_port else None)
        self.show_mask = cfg.out.show_mask

    # ------------------------------------------------------------------ step
    def step(self, frame: np.ndarray, t: float, idx: int):
        cfg = self.cfg
        flags: list[str] = []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean = float(gray.mean())

        # --- illumination policy -------------------------------------------
        # A light flicker is not cargo. Freeze the background model through
        # the transient so it is not poisoned, then re-learn fast so a
        # *permanent* change (shift lighting switched on) is absorbed quickly
        # instead of ghosting for the next two minutes.
        if self._prev_mean is not None and abs(mean - self._prev_mean) > cfg.health.lighting_jump:
            self._freeze = cfg.health.freeze_frames
            self._boost = cfg.health.freeze_frames * 3
        self._prev_mean = mean

        if self._freeze > 0:
            lr = 0.0
            self._freeze -= 1
            flags.append("LIGHT CHANGE")
        elif self._boost > 0:
            lr = min(cfg.detect.learning_rate * 6.0, 0.25)
            self._boost -= 1
            flags.append("RE-ADAPTING")
        elif idx < 50:
            lr = max(cfg.detect.learning_rate, 1.0 / (idx + 2))   # fast warm-up
        else:
            lr = cfg.detect.learning_rate

        # --- detect ---------------------------------------------------------
        self.detector.axis = self.calib.axis
        fg, dets = self.detector.apply(frame, lr)

        # --- belt speed (on illumination-normalised gray) --------------------
        gray_n = self.clahe.apply(gray)
        reading = self.belt.update(gray_n, fg, cargo=self._cargo_consensus())

        # --- track + count ---------------------------------------------------
        belt_vel = self.belt.velocity_px_per_frame
        tracks = self.tracker.update(dets, belt_vel, t)
        self._tracks_prev = tracks
        events = self.counter.update(tracks, t, idx, cfg.track.min_hits)
        self.metrics.on_counts(events, t)
        if events:
            self._flash = 4

        if reading.stopped:
            flags.append("BELT STOPPED")
        if reading.confidence < 0.25 and idx > 10:
            flags.append("LOW BELT CONF")
        if not self.calib.has_scale:
            flags.append("UNCALIBRATED (px/s)")

        snap = self.metrics.build(t=t, frame=idx, belt=reading, counter=self.counter,
                                  tracks=tracks, calib=self.calib, flags=flags)
        self._snap = snap
        return snap, fg, tracks, reading

    def _cargo_consensus(self) -> float | None:
        """Robust median object speed (px/frame along the axis).

        Used only when the belt *surface* cannot be measured - a smooth dark
        belt simply has no texture to track. Objects ride the belt, so their
        consensus is a sound proxy; it is reported under its own method name
        so nobody mistakes it for a surface measurement, and slip is
        suppressed because against this estimate slip is zero by definition.
        """
        vs = [tr.confirmed_speed_px_s for tr in self._tracks_prev
              if tr.hits >= self.cfg.track.min_hits and tr.speed_hist]
        if len(vs) < self.cfg.belt.cargo_min_tracks:
            return None
        return float(np.median(vs)) / max(self.calib.fps, 1e-6)

    # ------------------------------------------------------------------- run
    def run(self) -> dict:
        cfg = self.cfg
        print(f"[source] {self.source.size[0]}x{self.source.size[1]} @ {self.source.fps:.2f} fps"
              f"  live={self.source.is_live}  frames={self.source.frame_count or '?'}")
        print(f"[calib ] {self.calib.describe()}")
        print(f"[detect] backend={self.detector.name}")
        if self._server:
            print(f"[http  ] http://127.0.0.1:{cfg.out.http_port}/  (/state.json /metrics)")

        paused = False
        t_wall = time.perf_counter()
        n = 0
        try:
            while True:
                if not paused:
                    ok, frame, t, idx = self.source.read()
                    if not ok:
                        break
                    t0 = time.perf_counter()
                    snap, fg, tracks, reading = self.step(frame, t, idx)
                    self.metrics.on_timing(time.perf_counter() - t0)
                    n += 1

                    if self._jsonl:
                        self._jsonl.write(snap.to_dict())
                    if cfg.out.print_every and idx % cfg.out.print_every == 0:
                        b = snap.belt_mm_s if self.calib.has_scale else snap.belt_px_s
                        u = "mm/s" if self.calib.has_scale else "px/s"
                        print(f"  f{idx:5d} count={snap.count_total:3d} "
                              f"belt={abs(b):7.1f}{u} conf={snap.belt_conf:.2f} "
                              f"{snap.belt_method:6s} tracks={snap.objects_on_belt} "
                              f"{snap.proc_fps:.0f}fps"
                              + ("  " + " ".join(snap.flags) if snap.flags else ""))

                    if cfg.out.window or cfg.out.save_video:
                        canvas = viz.render(
                            frame, snap, tracks, self.counter, self.calib,
                            self.metrics.belt_history, roi_poly=self.roi_poly,
                            mask=(fg if self.show_mask else None), flash=self._flash,
                            roi_mask=self.roi_mask, min_hits=cfg.track.min_hits)
                        self._flash = max(0, self._flash - 1)
                        if cfg.out.save_video:
                            if self._writer is None:
                                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                                self._writer = cv2.VideoWriter(
                                    cfg.out.save_video, fourcc, self.source.fps,
                                    (canvas.shape[1], canvas.shape[0]))
                            self._writer.write(canvas)
                        if cfg.out.window:
                            cv2.imshow("conveyor monitor", canvas)

                if cfg.out.window:
                    k = cv2.waitKey(1) & 0xFF
                    if k in (27, ord("q")):
                        break
                    if k == ord(" "):
                        paused = not paused
                    if k == ord("m"):
                        self.show_mask = not self.show_mask
                    if k == ord("r"):
                        self.counter.reset()
        finally:
            self.close()

        wall = time.perf_counter() - t_wall
        summary = {
            "frames": n,
            "wall_s": round(wall, 2),
            "mean_fps": round(n / max(wall, 1e-6), 1),
            "count_total": self.counter.total,
            "events": [e.__dict__ for e in self.counter.events],
            "calibration": self.calib.describe(),
            "belt_axis_deg": round(self.calib.axis_deg, 2),
            "axis_learned": self.calib.axis_known,
        }
        print(f"[done  ] {n} frames in {wall:.2f}s = {summary['mean_fps']} fps   "
              f"counted {self.counter.total}   axis {self.calib.axis_deg:+.1f} deg")
        return summary

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
        if self._jsonl:
            self._jsonl.close()
        if self._server:
            self._server.close()
        self.source.release()
        if self.cfg.out.window:
            cv2.destroyAllWindows()
