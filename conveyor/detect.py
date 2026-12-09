"""Object detection on the belt.

Default backend is MOG2 background subtraction. For a *fixed* camera over a
belt this is the right engineering trade: it runs in well under a millisecond
per frame on an ARM core, needs no model, no accelerator and no training data,
and a conveyor is the one scene where "static camera + moving cargo" is
exactly true. A CNN detector is the right answer when the belt carries
visually varied product that must be classified, or when the belt surface is
itself textured and moving (bulk coal, ore), so an ONNX backend is provided
behind the same interface.

The hard part is not finding blobs, it is that **objects touch**. Two boxes
nose-to-tail are one connected component and would count as one. We detect
over-sized blobs by comparing against a running median of known-single areas,
then split them with a distance-transform watershed, searching the peak
threshold so the split produces the number of parts the area implies.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import DetectCfg


@dataclass
class Detection:
    cx: float
    cy: float
    bbox: tuple[int, int, int, int]      # x, y, w, h
    area: float
    split: bool = False                  # came out of a touching-object split
    score: float = 1.0

    @property
    def centroid(self) -> tuple[float, float]:
        return self.cx, self.cy


class Mog2Detector:
    name = "mog2"

    def __init__(self, cfg: DetectCfg, roi_mask: np.ndarray):
        self.cfg = cfg
        self.roi = roi_mask
        h, w = roi_mask.shape[:2]
        area = float(h * w)
        # Resolve resolution-independent settings once, here.
        self.min_area = float(cfg.min_area_px) if cfg.min_area_px > 0 else cfg.min_area_frac * area
        self.max_area = float(cfg.max_area_px) if cfg.max_area_px > 0 else cfg.max_area_frac * area
        self._mscale = (max(h, w) / cfg.ref_long_side) if cfg.ref_long_side else 1.0
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=cfg.history, varThreshold=cfg.var_threshold, detectShadows=True)
        ok_ = self._odd(cfg.open_k * self._mscale)
        ck_ = self._odd(cfg.close_k * self._mscale)
        self._open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok_, ok_))
        self._close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck_, ck_))
        self._areas: deque[float] = deque(maxlen=120)
        self._extents: deque[float] = deque(maxlen=120)
        self._fg_pre: np.ndarray | None = None
        self._kcache: dict[int, np.ndarray] = {}
        self.axis: tuple[float, float] = (1.0, 0.0)  # belt travel, set per frame

    @staticmethod
    def _odd(v: float) -> int:
        k = max(1, int(round(v)))
        return k + 1 - k % 2

    @property
    def median_area(self) -> float | None:
        return float(np.median(self._areas)) if len(self._areas) >= 8 else None

    @property
    def median_extent(self) -> float | None:
        """Typical single-object length *along the belt*.

        Area is the wrong statistic to trigger a split on: real product
        varies several-fold in area, so one large item trivially looks like
        "three medium ones" and gets cut into three. Objects that touch
        extend along the direction of travel, so that is what to measure.
        """
        return float(np.median(self._extents)) if len(self._extents) >= 8 else None

    def _axis_extent(self, w: int, h: int) -> float:
        ux, uy = self.axis
        return abs(w * ux) + abs(h * uy)

    def _close_kernel(self) -> np.ndarray:
        """Closing element elongated *along* belt travel.

        A fast object is smeared by motion blur into several weak fragments
        strung out along its direction of travel. An isotropic kernel big
        enough to rejoin them would also weld neighbouring objects together
        sideways. An anisotropic one closes the gaps the blur created and
        leaves the across-belt separation intact.
        """
        if not self.cfg.directional_close:
            return self._close
        deg = int(round(math.degrees(math.atan2(self.axis[1], self.axis[0])) / 5.0) * 5)
        k = self._kcache.get(deg)
        if k is None:
            L = max(3, int(round(self.cfg.close_along * self._mscale)))
            W = max(1, int(round(self.cfg.close_across * self._mscale)))
            size = int(math.hypot(L, W)) + 2
            size += 1 - size % 2
            k = np.zeros((size, size), np.uint8)
            c = size // 2
            r = math.radians(deg)
            dx, dy = math.cos(r), math.sin(r)
            cv2.line(k, (int(c - dx * L / 2), int(c - dy * L / 2)),
                     (int(c + dx * L / 2), int(c + dy * L / 2)), 1, W)
            self._kcache[deg] = k
        return k

    # ------------------------------------------------------------------ apply
    def apply(self, frame: np.ndarray, learning_rate: float) -> tuple[np.ndarray, list[Detection]]:
        raw = self.bg.apply(frame, learningRate=learning_rate)
        # MOG2 marks shadows 127; a shadow is not cargo.
        fg = np.where(raw == 255, 255, 0).astype(np.uint8)
        fg = cv2.bitwise_and(fg, self.roi)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._open)
        # Keep the pre-closing mask. Closing along the belt is what rejoins
        # motion-blur fragments, but it also fills the very neck between two
        # touching objects that the splitter needs as evidence. Components
        # come from the closed mask; shape evidence comes from this one.
        self._fg_pre = fg.copy()
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._close_kernel())

        dets = self._components(frame, fg)
        return fg, dets

    # ------------------------------------------------------------- components
    def _components(self, frame: np.ndarray, fg: np.ndarray) -> list[Detection]:
        cfg = self.cfg
        n, labels, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
        out: list[Detection] = []
        med = self.median_area

        for i in range(1, n):
            x, y, w, h, area = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                                int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                                float(stats[i, cv2.CC_STAT_AREA]))
            if area < self.min_area or area > self.max_area:
                continue
            if area / max(w * h, 1) < cfg.min_fill:
                continue

            ext = self._axis_extent(w, h)
            med_ext = self.median_extent
            expected = 1
            if cfg.split_touching and med_ext:
                expected = max(1, int(round(ext / med_ext)))
            if (cfg.split_touching and med_ext and expected >= 2
                    and ext > cfg.split_area_ratio * med_ext):
                parts = self._split(frame, labels, i, (x, y, w, h), expected)
                if len(parts) > 1:
                    out.extend(parts)
                    continue

            d = Detection(cx=float(cents[i][0]), cy=float(cents[i][1]),
                          bbox=(x, y, w, h), area=area)
            out.append(d)
            # Only blobs we believe are single items teach the size model.
            self._areas.append(area)
            self._extents.append(ext)

        return out

    # --------------------------------------------------------------- splitting
    def _split(self, frame: np.ndarray, labels: np.ndarray, lbl: int,
               bbox: tuple[int, int, int, int], expected: int) -> list[Detection]:
        """Separate a blob made of touching objects.

        Two strategies, tried in order:

        1. **Distance-transform watershed** - the textbook method. It works
           when the objects leave a visible neck: round product, partial
           overlap, anything with a concave join.
        2. **Axis-projection cut** - for objects touching *flush*. Two cartons
           nose-to-tail form a convex blob, and a convex blob carries no shape
           evidence whatsoever that it is two things: the distance transform
           has a single ridge, not two peaks, so strategy 1 correctly refuses.
           Here we project the blob onto the belt axis and cut where a seam is
           most likely - where the blob narrows, where the image gradient
           *along* the axis spikes (the join line between two boxes), and, as
           a weak prior that keeps the answer sane when neither signal exists,
           at the even spacing implied by the learned single-object size.
        """
        x, y, w, h = bbox
        pad = 2
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1 = min(labels.shape[1], x + w + pad)
        y1 = min(labels.shape[0], y + h + pad)
        sub = (labels[y0:y1, x0:x1] == lbl).astype(np.uint8) * 255
        if sub.size == 0:
            return []
        crop = frame[y0:y1, x0:x1]
        crop = crop if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        crop = np.ascontiguousarray(crop)

        # Shape evidence from the un-closed mask; pixel assignment from the
        # closed one, so parts still carry the full object.
        evid = sub
        if self._fg_pre is not None:
            pre = cv2.bitwise_and(sub, self._fg_pre[y0:y1, x0:x1])
            if float(pre.sum()) > 0.35 * float(sub.sum()):
                evid = pre

        parts = self._split_watershed(crop, evid, x0, y0, expected)
        if len(parts) > 1:
            return parts
        return self._split_projection(crop, evid, x0, y0, expected, assign=sub)

    def _split_watershed(self, crop, sub, x0, y0, expected) -> list[Detection]:
        dt = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        dmax = float(dt.max())
        if dmax <= 0:
            return []

        best: tuple[int, np.ndarray] | None = None
        for rel in (self.cfg.dt_rel_thresh, 0.35, 0.45, 0.55, 0.65, 0.30, 0.70):
            _, peaks = cv2.threshold(dt, rel * dmax, 255, cv2.THRESH_BINARY)
            ncc, markers = cv2.connectedComponents(peaks.astype(np.uint8))
            k = ncc - 1
            if k < 2:
                continue
            if best is None or abs(k - expected) < abs(best[0] - expected):
                best = (k, markers)
            if k == expected:
                break
        if best is None:
            return []

        k, markers = best
        markers = markers.astype(np.int32) + 1
        unknown = cv2.subtract(sub, (markers > 1).astype(np.uint8) * 255)
        markers[unknown == 255] = 0
        # Watershed on the real image gradient, so the cut follows the seam
        # between objects instead of a straight geometric bisector.
        cv2.watershed(crop, markers)

        parts: list[Detection] = []
        for m in range(2, k + 2):
            region = (markers == m).astype(np.uint8)
            a = float(region.sum())
            if a < self.min_area * 0.55:
                continue
            rx, ry, rw, rh = cv2.boundingRect(region)
            mm = cv2.moments(region, binaryImage=True)
            if mm["m00"] <= 0:
                continue
            parts.append(Detection(
                cx=x0 + mm["m10"] / mm["m00"], cy=y0 + mm["m01"] / mm["m00"],
                bbox=(x0 + rx, y0 + ry, rw, rh), area=a, split=True, score=0.9))
        return parts if len(parts) > 1 else []

    def _split_projection(self, crop, sub, x0, y0, expected, assign=None) -> list[Detection]:
        if expected < 2:
            return []
        ys, xs = np.nonzero(sub)
        if len(xs) < 24:
            return []

        ux, uy = self.axis
        t = xs * ux + ys * uy
        tmin, tmax = float(t.min()), float(t.max())
        span = tmax - tmin
        if span < 12:
            return []

        nb = int(max(24, min(256, span)))
        b = np.clip(((t - tmin) / span * (nb - 1)).astype(int), 0, nb - 1)
        width = np.bincount(b, minlength=nb).astype(np.float64)

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        # Only the gradient component along travel marks a seam across the flow.
        along = np.abs(gx * ux + gy * uy)
        edge = np.bincount(b, weights=along[ys, xs].astype(np.float64), minlength=nb)

        ker = np.ones(max(3, nb // 24), dtype=np.float64)
        ker /= ker.sum()

        def smooth(a):
            # Pad with edge values: zero-padding would fabricate a deep
            # narrowing at both ends of every blob.
            pad = len(ker) // 2
            return np.convolve(np.pad(a, pad, mode="edge"), ker, mode="same")[pad:len(a) + pad]

        width_s = smooth(width)
        edge_s = smooth(edge / np.maximum(width, 1.0))
        width_n = width_s / max(width_s.max(), 1e-6)
        edge_n = edge_s / max(edge_s.max(), 1e-6)

        margin = max(2, int(nb * 0.12))
        inner = slice(margin, max(margin + 1, nb - margin))
        # Scale against the blob's *interior*, using a median. The outer
        # boundary of any blob is a huge gradient ridge; letting it into the
        # reference drowns out the far subtler ridge where two cartons meet,
        # and a mean would be dragged up by the seams we are trying to find.
        width_ref = max(float(np.median(width_s[inner])), 1e-6)
        edge_ref = max(float(np.median(edge_s[inner])), 1e-3)

        grid = np.arange(nb, dtype=np.float64)
        prior = np.zeros(nb)
        for i in range(1, expected):
            prior += np.exp(-0.5 * ((grid - nb * i / expected) / (nb * 0.06)) ** 2)
        prior /= max(prior.max(), 1e-6)

        score = 0.45 * (1.0 - width_n) + 0.35 * edge_n + 0.20 * prior

        min_sep = max(2, int(nb / expected * 0.45))
        cand = score.copy()
        cand[:margin] = -1.0
        cand[nb - margin:] = -1.0

        cuts: list[int] = []
        for n_cut in range(expected - 1):
            i = int(np.argmax(cand))
            if cand[i] < 0:
                break
            # The *first* cut must be justified by something visible: the blob
            # pinching in, or a gradient ridge across it. That is what stops a
            # perfectly ordinary large item being sliced up merely for being
            # large. Once a seam proves this blob is a cluster, the remaining
            # cuts may be placed on the size prior with a softer test - the
            # third carton in a row often has no contrast against the second.
            need = self.cfg.split_min_evidence if n_cut == 0 else                 self.cfg.split_min_evidence * 0.45
            narrow_ev = float(np.clip((1.0 - width_s[i] / width_ref) / 0.5, 0.0, 1.0))
            edge_ev = float(np.clip((edge_s[i] / edge_ref - 1.0) / 1.5, 0.0, 1.0))
            if max(narrow_ev, edge_ev) < need:
                break
            cuts.append(i)
            cand[max(0, i - min_sep):min(nb, i + min_sep + 1)] = -1.0
        if not cuts:
            return []

        cuts.sort()
        edges_t = np.array([tmin + (c + 0.5) / (nb - 1) * span for c in cuts])

        # Assign the *full* (closed) blob's pixels using cuts found on the
        # evidence mask, so each part keeps its whole object.
        if assign is not None:
            ys, xs = np.nonzero(assign)
            t = xs * ux + ys * uy
        part_of = np.searchsorted(edges_t, t)

        parts: list[Detection] = []
        for p in range(len(cuts) + 1):
            m = part_of == p
            a = float(m.sum())
            if a < self.min_area * 0.55:
                continue
            px, py = xs[m], ys[m]
            parts.append(Detection(
                cx=x0 + float(px.mean()), cy=y0 + float(py.mean()),
                bbox=(x0 + int(px.min()), y0 + int(py.min()),
                      int(px.max() - px.min()) + 1, int(py.max() - py.min()) + 1),
                area=a, split=True, score=0.75))
        return parts if len(parts) > 1 else []


class OnnxDetector:
    """Optional CNN backend (YOLO-style single-output ONNX).

    Kept behind the same interface so a line carrying varied product, or a
    textured/bulk belt where background subtraction breaks down, can switch
    with one config key. Requires onnxruntime.
    """
    name = "onnx"

    def __init__(self, cfg: DetectCfg, roi_mask: np.ndarray):
        try:
            import onnxruntime as ort
        except ImportError as exc:                              # pragma: no cover
            raise RuntimeError(
                "detect.backend='onnx' needs onnxruntime (pip install onnxruntime)") from exc
        if not cfg.onnx_model:
            raise RuntimeError("detect.backend='onnx' needs detect.onnx_model=<path.onnx>")
        self.cfg = cfg
        self.roi = roi_mask
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                     if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(cfg.onnx_model, providers=providers)
        self.inp = self.sess.get_inputs()[0]
        _, _, self.ih, self.iw = [d if isinstance(d, int) else 640 for d in self.inp.shape]

    def apply(self, frame: np.ndarray, learning_rate: float) -> tuple[np.ndarray, list[Detection]]:
        h, w = frame.shape[:2]
        blob = cv2.resize(frame, (self.iw, self.ih))[:, :, ::-1]
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        pred = self.sess.run(None, {self.inp.name: blob})[0]
        pred = np.squeeze(pred)
        if pred.ndim == 2 and pred.shape[0] < pred.shape[1]:
            pred = pred.T                                   # (N, 4+classes)

        boxes, scores = [], []
        sx, sy = w / self.iw, h / self.ih
        for row in pred:
            cls = row[4:]
            conf = float(cls.max()) if cls.size else float(row[4])
            if conf < self.cfg.onnx_conf:
                continue
            cx, cy, bw, bh = row[:4]
            boxes.append([int((cx - bw / 2) * sx), int((cy - bh / 2) * sy),
                          int(bw * sx), int(bh * sy)])
            scores.append(conf)

        fg = np.zeros((h, w), np.uint8)
        dets: list[Detection] = []
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, self.cfg.onnx_conf, self.cfg.onnx_iou)
            for i in np.array(keep).ravel().astype(int):
                x, y, bw, bh = boxes[i]
                if self.roi[min(max(int(y + bh / 2), 0), h - 1),
                            min(max(int(x + bw / 2), 0), w - 1)] == 0:
                    continue
                cv2.rectangle(fg, (x, y), (x + bw, y + bh), 255, -1)
                dets.append(Detection(cx=x + bw / 2.0, cy=y + bh / 2.0,
                                      bbox=(x, y, bw, bh), area=float(bw * bh),
                                      score=float(scores[i])))
        return fg, dets


def build_detector(cfg: DetectCfg, roi_mask: np.ndarray):
    return {"mog2": Mog2Detector, "onnx": OnnxDetector}[cfg.backend](cfg, roi_mask)
