"""Geometry: belt travel direction and the pixel -> millimetre scale.

Direction is estimated from the optical-flow field rather than configured,
because a camera gets knocked out of alignment far more often than anyone
updates a config file. Scale cannot be estimated from a single uncalibrated
view, so if nobody supplies a reference length the system reports px/s and
says so, instead of printing a fabricated mm/s.
"""
from __future__ import annotations

import math

import numpy as np

from .config import CalibCfg


class AxisEstimator:
    """Dominant direction of a set of displacement vectors.

    Uses the principal eigenvector of the accumulated outer-product matrix
    (robust to a symmetric spray of noise) and takes the *sign* from the mean
    vector, since an eigenvector is direction-ambiguous.
    """

    def __init__(self, min_mag: float = 0.3, lock_after: int = 900):
        self.min_mag = min_mag
        self.lock_after = lock_after
        self._m = np.zeros((2, 2), dtype=np.float64)
        self._sum = np.zeros(2, dtype=np.float64)
        self.n = 0
        self.locked = False

    def add(self, vecs: np.ndarray) -> None:
        if self.locked or vecs is None or len(vecs) == 0:
            return
        v = np.asarray(vecs, dtype=np.float64).reshape(-1, 2)
        mag = np.linalg.norm(v, axis=1)
        v = v[mag > self.min_mag]
        if len(v) == 0:
            return
        self._m += v.T @ v
        self._sum += v.sum(axis=0)
        self.n += len(v)
        if self.n >= self.lock_after:
            self.locked = True

    @property
    def ready(self) -> bool:
        return self.n >= 60

    def axis(self) -> tuple[float, float] | None:
        if not self.ready:
            return None
        w, vecs = np.linalg.eigh(self._m)
        ax = vecs[:, int(np.argmax(w))]
        if float(ax @ self._sum) < 0:
            ax = -ax
        n = float(np.linalg.norm(ax))
        if n < 1e-9:
            return None
        return float(ax[0] / n), float(ax[1] / n)


class Calibration:
    def __init__(self, cfg: CalibCfg, fps: float):
        self.cfg = cfg
        self.fps = fps
        self.mm_per_px = float(cfg.mm_per_px or 0.0)
        if not self.mm_per_px and cfg.ref_len_mm > 0 and cfg.ref_len_px > 0:
            self.mm_per_px = cfg.ref_len_mm / cfg.ref_len_px

        self._est = AxisEstimator()
        if cfg.belt_axis_deg is None:
            self.axis = (1.0, 0.0)   # provisional until flow says otherwise
            self.axis_fixed = False
            self.axis_known = False
        else:
            r = math.radians(float(cfg.belt_axis_deg))
            self.axis = (math.cos(r), math.sin(r))
            self.axis_fixed = True
            self.axis_known = True

    # -------------------------------------------------------------- direction
    def observe_flow(self, vecs: np.ndarray) -> None:
        if self.axis_fixed:
            return
        self._est.add(vecs)
        a = self._est.axis()
        if a is not None:
            self.axis = a
            self.axis_known = True

    @property
    def cross(self) -> tuple[float, float]:
        ux, uy = self.axis
        return -uy, ux

    @property
    def axis_deg(self) -> float:
        return math.degrees(math.atan2(self.axis[1], self.axis[0]))

    def project(self, vx: float, vy: float) -> float:
        """Signed component of a vector along belt travel."""
        return vx * self.axis[0] + vy * self.axis[1]

    def project_many(self, v: np.ndarray) -> np.ndarray:
        return np.asarray(v, dtype=np.float64).reshape(-1, 2) @ np.array(self.axis)

    # ------------------------------------------------------------------ scale
    @property
    def has_scale(self) -> bool:
        return self.mm_per_px > 0.0

    def px_to_mm(self, px: float) -> float | None:
        return px * self.mm_per_px if self.has_scale else None

    def to_speed(self, px_per_frame: float) -> tuple[float, float | None]:
        """(px/s, mm/s or None) from a per-frame displacement along the axis."""
        px_s = px_per_frame * self.fps
        return px_s, (px_s * self.mm_per_px if self.has_scale else None)

    def describe(self) -> str:
        s = (f"{self.mm_per_px:.3f} mm/px" if self.has_scale else "uncalibrated (px units)")
        return f"{s}, belt axis {self.axis_deg:+.1f} deg, {self.fps:.2f} fps"
