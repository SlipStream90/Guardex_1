"""Frame acquisition.

Two deliberately different policies:

* **Live camera** - a reader thread keeps only the newest frame. If the
  pipeline falls behind, frames are *dropped*, not queued. On a plant floor a
  stale measurement is worse than a missing one, and an unbounded queue turns
  a transient CPU spike into permanently growing latency.
* **File** - strictly sequential, nothing dropped, timestamps derived from the
  frame index. Measurements are then bit-reproducible, which is what makes the
  accuracy numbers in the validation bench meaningful.
"""
from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from .config import SourceCfg


class FrameSource:
    def __init__(self, cfg: SourceCfg):
        self.cfg = cfg
        self.is_live = cfg.path.strip().lstrip("-").isdigit()
        target: object = int(cfg.path) if self.is_live else cfg.path

        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source: {cfg.path!r}")

        src_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = cfg.fps_override or (src_fps if 1.0 < src_fps < 240.0 else 30.0)
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if not self.is_live and cfg.start_sec > 0:
            self.cap.set(cv2.CAP_PROP_POS_MSEC, cfg.start_sec * 1000.0)

        ok, probe = self.cap.read()
        if not ok or probe is None:
            raise RuntimeError(f"source opened but yields no frames: {cfg.path!r}")
        h, w = probe.shape[:2]
        self.src_size = (w, h)
        long_side = max(w, h)
        self.scale = (cfg.target_long_side / long_side
                      if cfg.target_long_side and long_side > cfg.target_long_side else 1.0)
        self.size = (int(round(w * self.scale)), int(round(h * self.scale)))
        self._pending = self._prep(probe)

        self._idx = 0
        self._t0 = time.perf_counter()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: tuple[np.ndarray, float] | None = None
        self.dropped = 0
        self._thread: threading.Thread | None = None

        if self.is_live and cfg.threaded:
            self._thread = threading.Thread(target=self._pump, daemon=True)
            self._thread.start()

    # ------------------------------------------------------------------ utils
    def _prep(self, frame: np.ndarray) -> np.ndarray:
        if self.scale != 1.0:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        return frame

    def _pump(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                self._stop.set()
                break
            item = (self._prep(frame), time.perf_counter() - self._t0)
            with self._lock:
                if self._latest is not None:
                    self.dropped += 1
                self._latest = item

    # ------------------------------------------------------------------- read
    def read(self) -> tuple[bool, np.ndarray | None, float, int]:
        """Return (ok, frame, timestamp_seconds, frame_index)."""
        if self._pending is not None:
            frame, self._pending = self._pending, None
            self._idx += 1
            return True, frame, self._stamp(), self._idx - 1

        if self.cfg.max_frames and self._idx >= self.cfg.max_frames:
            return False, None, self._stamp(), self._idx

        if self._thread is not None:
            # Live: spin briefly for the newest frame, never queue backlog.
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                with self._lock:
                    item = self._latest
                    self._latest = None
                if item is not None:
                    self._idx += 1
                    return True, item[0], item[1], self._idx - 1
                if self._stop.is_set():
                    return False, None, self._stamp(), self._idx
                time.sleep(0.002)
            return False, None, self._stamp(), self._idx

        ok, frame = self.cap.read()
        if (not ok or frame is None) and self.cfg.loop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None, self._stamp(), self._idx
        self._idx += 1
        return True, self._prep(frame), self._stamp(), self._idx - 1

    def _stamp(self) -> float:
        if self.is_live:
            return time.perf_counter() - self._t0
        return self._idx / self.fps if self.fps else 0.0

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.cap.release()

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()
