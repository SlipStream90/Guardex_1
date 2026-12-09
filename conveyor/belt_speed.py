"""Belt surface speed from the image itself - no encoder, no contact sensor.

Two independent estimators run every frame and are fused by confidence:

1. **Sparse Lucas-Kanade flow** on Shi-Tomasi corners of the *bare belt*
   (cargo is masked out). Forward-backward consistency rejects bad tracks,
   then median + MAD rejects the rest. This is the method the literature
   settles on, and it is accurate whenever the belt has visible texture.
2. **FFT phase correlation** on the emptiest lane of the belt. This needs no
   corners at all, so it holds up on the smooth, low-texture rubber where
   method 1 runs out of features - the documented failure mode of flow-only
   systems. It is computed on a Hanning-windowed strip and is largely immune
   to a global brightness shift, because the shift lives in the FFT *phase*.

The fused measurement feeds a constant-acceleration Kalman filter whose
measurement noise is divided by the confidence, so a frame where the belt is
buried under cargo widens the covariance instead of yanking the estimate.
"""
from __future__ import annotations

from dataclasses import dataclass

import math

import cv2
import numpy as np

from .calibration import Calibration
from .config import BeltSpeedCfg


@dataclass
class BeltReading:
    px_s: float                 # smoothed speed along the belt axis, px/s
    mm_s: float | None          # same in mm/s when a scale is known
    px_per_frame: float
    confidence: float           # 0..1 fused measurement confidence
    method: str                 # which estimators contributed this frame
    stopped: bool
    n_inliers: int
    raw_px_s: float | None      # pre-filter measurement, for diagnostics


class _Kalman1D:
    """Scalar constant-acceleration filter on speed (px/s)."""

    def __init__(self, q: float, r: float, dt: float):
        self.x = np.zeros((2, 1), dtype=np.float64)       # [v, a]
        self.P = np.diag([1e4, 1e4]).astype(np.float64)
        self.F = np.array([[1.0, dt], [0.0, 1.0]])
        self.H = np.array([[1.0, 0.0]])
        self.Q = q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0],
                               [dt ** 2 / 2.0, dt]])
        self.r = r
        self.initialised = False

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: float, conf: float) -> None:
        if not self.initialised:
            self.x[0, 0] = z
            self.x[1, 0] = 0.0
            self.initialised = True
            return
        R = np.array([[self.r / max(conf, 0.05)]])
        y = np.array([[z]]) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(2) - K @ self.H) @ self.P

    @property
    def v(self) -> float:
        return float(self.x[0, 0])


class BeltSpeedEstimator:
    def __init__(self, cfg: BeltSpeedCfg, calib: Calibration, roi_mask: np.ndarray):
        self.cfg = cfg
        self.calib = calib
        self.roi = roi_mask
        self._prev: np.ndarray | None = None
        self._p0: np.ndarray | None = None
        self._frame = 0
        self._kf = _Kalman1D(cfg.kalman_q, cfg.kalman_r, 1.0 / max(calib.fps, 1e-6))
        self._stop_run = 0
        self._lane_occ: np.ndarray | None = None
        self._hann: dict[tuple[int, int], np.ndarray] = {}
        self._fg_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        self._mu: np.ndarray | None = None
        self._var: np.ndarray | None = None
        self._dynamic: np.ndarray | None = None
        self._axc_maps: dict[int, tuple] = {}
        self._axc_prev: np.ndarray | None = None

        ys, xs = np.nonzero(roi_mask)
        self._bbox = ((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
                      if len(xs) else (0, 0, roi_mask.shape[1], roi_mask.shape[0]))

    # --------------------------------------------------------------- internals
    def _hanning(self, shape: tuple[int, int]) -> np.ndarray:
        key = (shape[0], shape[1])
        if key not in self._hann:
            self._hann[key] = cv2.createHanningWindow((key[1], key[0]), cv2.CV_32F)
        return self._hann[key]

    def _lane_bounds(self, k: int, n: int) -> tuple[int, int, int, int]:
        """k-th lane of the ROI bbox, split across the belt's cross direction."""
        x0, y0, x1, y1 = self._bbox
        horizontal = abs(self.calib.axis[0]) >= abs(self.calib.axis[1])
        if horizontal:                      # travel along x -> lanes stack in y
            edges = np.linspace(y0, y1, n + 1).astype(int)
            return x0, edges[k], x1, edges[k + 1]
        edges = np.linspace(x0, x1, n + 1).astype(int)
        return edges[k], y0, edges[k + 1], y1

    def _pick_lane(self, fg: np.ndarray) -> tuple[int, int, int, int, float]:
        """Choose the lane with the most *moving* content.

        The obvious choice - the lane with the least cargo - is actively
        wrong on a densely loaded belt: the emptiest lane is the one filled
        with static machinery, which correlates perfectly with itself and
        reports a confident zero. The signal lives where things move.
        """
        n = max(2, int(self.cfg.pc_lanes))
        score = np.empty(n, dtype=np.float64)
        for k in range(n):
            a, b, c, d = self._lane_bounds(k, n)
            roi_sub = self.roi[b:d, a:c]
            if not roi_sub.size or roi_sub.mean() < 8:
                score[k] = -1.0
                continue
            if self._dynamic is not None:
                score[k] = float(self._dynamic[b:d, a:c].mean()) / 255.0
            else:
                score[k] = float(fg[b:d, a:c].mean()) / 255.0
        self._lane_occ = score if self._lane_occ is None else 0.8 * self._lane_occ + 0.2 * score
        k = int(np.argmax(self._lane_occ))
        a, b, c, d = self._lane_bounds(k, n)
        return a, b, c, d, float(self._lane_occ[k])

    def _update_static(self, gray: np.ndarray) -> None:
        """Learn which pixels never change - those are machinery, not belt.

        Without this the corner detector happily locks onto a bolt head or a
        painted warning label inside the ROI, measures zero motion, and
        reports "belt stopped" with high confidence while the line runs at
        full speed. A confidently wrong number is the worst possible output,
        so structure is excluded from the surface estimate by construction.
        """
        g = gray.astype(np.float32)
        if self._mu is None:
            self._mu = g.copy()
            self._var = np.zeros_like(g)
            return
        a = 0.02
        d = g - self._mu
        self._mu += a * d
        self._var = (1.0 - a) * (self._var + a * d * d)
        thr = float(self.cfg.static_var) ** 2
        self._dynamic = (self._var > thr).astype(np.uint8) * 255

    # ------------------------------------------------------------------ update
    def update(self, gray: np.ndarray, fg: np.ndarray,
               cargo: float | None = None) -> BeltReading:
        """``gray`` should be illumination-normalised; ``fg`` is the cargo mask.

        ``cargo`` is the median object speed in px/frame, used only as a
        labelled fallback when the belt surface itself carries no texture.
        """
        self._frame += 1
        self._kf.predict()

        if self._prev is None:
            self._prev = gray.copy()
            return self._emit(0.0, "init", 0, None)

        self._update_static(gray)
        cargo_mask = cv2.dilate(fg, self._fg_dilate)
        belt_mask = cv2.bitwise_and(self.roi, cv2.bitwise_not(cargo_mask))
        if (self.cfg.use_static_mask and self._dynamic is not None
                and self._frame > self.cfg.static_warmup):
            belt_mask = cv2.bitwise_and(belt_mask, self._dynamic)

        v_lk, c_lk, n_in = self._lucas_kanade(gray, belt_mask)
        v_pc, c_pc = self._phase_corr(gray, cargo_mask)
        v_ax, c_ax = self._axis_corr(gray)

        # Two independent estimators that disagree are evidence that at least
        # one of them is wrong; trust the pair less, not more.
        if (v_lk is not None and v_pc is not None and c_lk > 0 and c_pc > 0):
            disagree = abs(v_lk - v_pc) / (abs(v_lk) + abs(v_pc) + 0.5)
            if disagree > 0.5:
                penalty = float(np.clip(1.5 - disagree, 0.1, 1.0))
                c_lk *= penalty
                c_pc *= penalty

        num = den = 0.0
        parts: list[str] = []
        if c_lk > 0.0 and v_lk is not None:
            num += c_lk * v_lk; den += c_lk; parts.append("LK")
        if c_pc > 0.0 and v_pc is not None:
            num += c_pc * v_pc; den += c_pc; parts.append("PC")
        if c_ax > 0.0 and v_ax is not None:
            num += c_ax * v_ax; den += c_ax; parts.append("AXC")

        raw_px_s = None
        conf = min(1.0, den) if den > 0.0 else 0.0
        method = "+".join(parts)

        if den > 0.0 and conf >= self.cfg.min_conf:
            raw_px_s = (num / den) * self.calib.fps
        elif self.cfg.cargo_fallback and cargo is not None:
            # The belt surface is featureless. Measure what is riding on it
            # instead, and say so - this is NOT a surface measurement.
            raw_px_s = cargo * self.calib.fps
            conf = 0.5
            method = "CARGO"
        else:
            conf = 0.0
            method = method or "coast"

        if raw_px_s is not None:
            self._kf.update(raw_px_s, conf)

        self._prev = gray.copy()
        return self._emit(conf, method, n_in, raw_px_s)

    def _lucas_kanade(self, gray: np.ndarray, belt_mask: np.ndarray):
        cfg = self.cfg
        need = (self._p0 is None or len(self._p0) < cfg.min_inliers
                or self._frame % max(1, cfg.refresh_every) == 0)
        if need:
            self._p0 = cv2.goodFeaturesToTrack(
                self._prev, maxCorners=cfg.max_corners, qualityLevel=cfg.quality,
                minDistance=cfg.min_distance, mask=belt_mask, blockSize=7)
        if self._p0 is None or len(self._p0) < 3:
            return None, 0.0, 0

        lk = dict(winSize=(cfg.lk_win, cfg.lk_win), maxLevel=cfg.lk_levels,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev, gray, self._p0, None, **lk)
        if p1 is None:
            self._p0 = None
            return None, 0.0, 0
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev, p1, None, **lk)
        if p0r is None:
            self._p0 = None
            return None, 0.0, 0

        a = self._p0.reshape(-1, 2)
        b = p1.reshape(-1, 2)
        back = p0r.reshape(-1, 2)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1)
        ok &= np.linalg.norm(a - back, axis=1) < cfg.fb_err_px

        # A corner that drifted onto cargo is no longer measuring the belt.
        h, w = belt_mask.shape
        bx = np.clip(b[:, 0].astype(int), 0, w - 1)
        by = np.clip(b[:, 1].astype(int), 0, h - 1)
        ok &= belt_mask[by, bx] > 0

        total = int(ok.sum())
        if total < 3:
            self._p0 = None
            return None, 0.0, 0

        vecs = b[ok] - a[ok]
        self.calib.observe_flow(vecs)
        s = self.calib.project_many(vecs)

        med = float(np.median(s))
        mad = float(np.median(np.abs(s - med)))
        sigma = max(1.4826 * mad, 0.05)
        inl = np.abs(s - med) < cfg.mad_k * sigma
        n_in = int(inl.sum())
        if n_in < 3:
            return None, 0.0, 0

        v = float(np.mean(s[inl]))

        # Confidence has three factors, and the third one matters most.
        #   agreement  - what fraction of corners voted together
        #   support    - were there enough of them to mean anything
        #   SNR        - is the measured displacement actually larger than the
        #                scatter around it?
        # Without the SNR term a field of corners jittering on noise produces
        # a tight cluster around zero and scores a confident 1.0. That is how
        # a stationary bolt head convinces the system the belt has stopped.
        agreement = n_in / max(total, 1)
        support = min(1.0, n_in / max(cfg.min_inliers, 1))
        # The 0.5 px floor in the denominator is the point: corners sitting on
        # bolt heads agree perfectly with each other about moving nowhere, and
        # a ratio alone would score that 1.0. Squaring makes the penalty bite.
        snr = abs(v) / (3.0 * sigma + 0.5)
        conf = agreement * support * float(np.clip(snr, 0.0, 1.0)) ** 2
        self._p0 = b[ok][inl].reshape(-1, 1, 2).astype(np.float32)
        return v, float(np.clip(conf, 0.0, 1.0)), n_in

    def _phase_corr(self, gray: np.ndarray, cargo: np.ndarray):
        if not self.cfg.use_phase_corr:
            return None, 0.0
        a, b, c, d, occ = self._pick_lane(cargo)
        if occ > self.cfg.pc_max_fg_frac:
            return None, 0.0
        if (c - a) < 32 or (d - b) < 32:
            return None, 0.0
        # A lane of pure static structure correlates perfectly with itself and
        # would report a rock-solid zero. Require real temporal variation.
        if (self.cfg.use_static_mask and self._dynamic is not None
                and self._frame > self.cfg.static_warmup):
            if float(self._dynamic[b:d, a:c].mean()) / 255.0 < 0.04:
                return None, 0.0

        cur = gray[b:d, a:c].astype(np.float32)
        prv = self._prev[b:d, a:c].astype(np.float32)
        win = self._hanning(cur.shape[:2])
        try:
            (dx, dy), resp = cv2.phaseCorrelate(prv, cur, win)
        except cv2.error:
            return None, 0.0
        v = self.calib.project(dx, dy)
        return float(v), float(np.clip(resp, 0.0, 1.0))

    def _axis_profile(self, gray: np.ndarray) -> np.ndarray | None:
        """Median-collapse a band along the belt into a 1-D intensity profile."""
        key = int(round(math.degrees(math.atan2(self.calib.axis[1], self.calib.axis[0]))))
        maps = self._axc_maps.get(key)
        if maps is None:
            x0, y0, x1, y1 = self._bbox
            corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
            ux, uy = self.calib.axis
            vx, vy = self.calib.cross
            proj = corners @ np.array([ux, uy])
            length = int(proj.max() - proj.min()) - 2
            if length < 48:
                return None
            cx, cy = corners.mean(axis=0)
            band = max(4, int(self.cfg.axc_band))
            s_ax = np.arange(length, dtype=np.float32) - length / 2.0
            s_cr = np.arange(band, dtype=np.float32) - band / 2.0
            S, C = np.meshgrid(s_ax, s_cr)
            mx = (cx + S * ux + C * vx).astype(np.float32)
            my = (cy + S * uy + C * vy).astype(np.float32)
            maps = (mx, my)
            self._axc_maps[key] = maps
        mx, my = maps
        band_img = cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return np.median(band_img, axis=0).astype(np.float32)

    def _axis_corr(self, gray: np.ndarray):
        """Speed from the shift that best aligns consecutive 1-D profiles.

        Collapsing the belt to one dimension makes this both cheap and
        unusually robust: it uses every moving pixel along the line at once,
        so it does not need corners, and it tolerates the heavy motion blur
        that defeats feature tracking. The search is bounded, which doubles
        as a guard against a periodic (slatted) belt aliasing onto the wrong
        repeat, and the peak-to-runner-up ratio reports exactly that
        ambiguity as low confidence instead of a confident wrong answer.
        """
        if not self.cfg.use_axis_corr:
            return None, 0.0
        prof = self._axis_profile(gray)
        if prof is None:
            return None, 0.0
        prev, self._axc_prev = self._axc_prev, prof
        if prev is None or len(prev) != len(prof):
            return None, 0.0
        if float(prof.std()) < self.cfg.axc_min_contrast:
            return None, 0.0

        a = prev - prev.mean()
        b = prof - prof.mean()
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
        full = np.correlate(b, a, mode="full") / denom
        centre = len(a) - 1
        lim = int(self.cfg.axc_max_shift)
        lo, hi = max(0, centre - lim), min(len(full), centre + lim + 1)
        win = full[lo:hi]
        if win.size < 5:
            return None, 0.0

        k = int(np.argmax(win))
        peak = float(win[k])
        if peak <= 0:
            return None, 0.0
        # sub-pixel refinement by parabolic fit around the peak
        shift = float(k + lo - centre)
        if 0 < k < win.size - 1:
            y0_, y1_, y2_ = float(win[k - 1]), peak, float(win[k + 1])
            d = (y0_ - y2_) / (2.0 * (y0_ - 2 * y1_ + y2_) + 1e-9)
            if abs(d) < 1.0:
                shift += d

        # Adjacent lags of a smooth profile always correlate strongly, so the
        # runner-up must be sampled well away from the peak or every genuine
        # measurement looks ambiguous. A *periodic* belt aliases onto a distant
        # repeat, which is exactly what this still catches.
        mask = np.ones(win.size, dtype=bool)
        mask[max(0, k - 8):k + 9] = False
        runner = float(win[mask].max()) if mask.any() else 0.0
        distinct = np.clip(2.0 * (peak - max(runner, 0.0)) / max(peak, 1e-6), 0.0, 1.0)
        conf = float(np.clip(peak, 0.0, 1.0) ** 0.5 * distinct)
        return shift, conf

    # ------------------------------------------------------------------- emit
    def _emit(self, conf: float, method: str, n_in: int, raw_px_s: float | None) -> BeltReading:
        px_s = self._kf.v if self._kf.initialised else 0.0
        mm_s = self.calib.px_to_mm(px_s)

        if self.calib.has_scale:
            moving = abs(mm_s or 0.0) >= self.cfg.stop_mm_s
        else:
            moving = abs(px_s) >= self.cfg.stop_px_s
        self._stop_run = 0 if moving else self._stop_run + 1
        stopped = self._stop_run >= self.cfg.stop_frames

        return BeltReading(
            px_s=px_s, mm_s=mm_s, px_per_frame=px_s / max(self.calib.fps, 1e-6),
            confidence=conf, method=method, stopped=stopped,
            n_inliers=n_in, raw_px_s=raw_px_s,
        )

    @property
    def velocity_px_per_frame(self) -> tuple[float, float]:
        """Belt velocity as an (x, y) pixel vector - the tracker's motion prior."""
        v = (self._kf.v if self._kf.initialised else 0.0) / max(self.calib.fps, 1e-6)
        return v * self.calib.axis[0], v * self.calib.axis[1]
