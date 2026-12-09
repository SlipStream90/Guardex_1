"""Operator HUD.

The annotated video sits above a SCADA-style instrument bar rather than
having numbers painted over the scene: on a real line the operator needs to
see the belt clearly, and a translucent panel over the cargo is exactly where
you least want one. Every headline number carries its own state colour, and
anything the system is unsure about says so rather than quietly showing a
stale value.
"""
from __future__ import annotations

import cv2
import numpy as np

BG      = (22, 20, 18)
PANEL   = (34, 31, 28)
EDGE    = (58, 54, 50)
TXT     = (238, 240, 244)
DIM     = (152, 160, 172)
ACCENT  = (255, 196, 92)
GOOD    = (120, 226, 128)
WARN    = (70, 186, 250)
BAD     = (78, 78, 243)
TRACE   = (200, 170, 110)

BAR_H = 148
F = cv2.FONT_HERSHEY_SIMPLEX
FD = cv2.FONT_HERSHEY_DUPLEX


def _text(img, s, org, scale=0.5, col=TXT, thick=1, font=F):
    cv2.putText(img, s, org, font, scale, col, thick, cv2.LINE_AA)


def _panel(img, x, y, w, h, fill=PANEL, edge=EDGE, alpha=1.0):
    if alpha >= 1.0:
        cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
    else:
        sub = img[y:y + h, x:x + w]
        if sub.size:
            img[y:y + h, x:x + w] = cv2.addWeighted(
                sub, 1 - alpha, np.full_like(sub, fill, dtype=np.uint8), alpha, 0)
    cv2.rectangle(img, (x, y), (x + w, y + h), edge, 1)


def _kpi(img, x, y, w, h, label, value, unit, col=TXT, sub=""):
    _panel(img, x, y, w, h)
    _text(img, label, (x + 12, y + 20), 0.40, DIM, 1)
    _text(img, value, (x + 12, y + 62), 1.15, col, 2, FD)
    tw = cv2.getTextSize(value, FD, 1.15, 2)[0][0]
    if unit:
        _text(img, unit, (x + 16 + tw, y + 62), 0.46, DIM, 1)
    if sub:
        _text(img, sub, (x + 12, y + h - 12), 0.40, DIM, 1)


def _sparkline(img, x, y, w, h, series, col=ACCENT):
    _panel(img, x, y, w, h)
    _text(img, "BELT SPEED TREND", (x + 10, y + 18), 0.38, DIM, 1)
    if len(series) < 2:
        return
    s = np.array(series[-w:], dtype=np.float32)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-6:
        lo, hi = lo - 1.0, hi + 1.0
    pad = 8
    gy0, gy1 = y + 26, y + h - pad
    xs = np.linspace(x + pad, x + w - pad, len(s))
    ys = gy1 - (s - lo) / (hi - lo) * (gy1 - gy0)
    pts = np.stack([xs, ys], axis=1).astype(np.int32)
    cv2.polylines(img, [pts], False, col, 1, cv2.LINE_AA)
    cv2.circle(img, tuple(pts[-1]), 2, TXT, -1, cv2.LINE_AA)


def draw_scene(frame, tracks, counter, calib, roi_poly, flash=0,
               roi_mask=None, min_hits=3):
    """Overlay ROI, counting line, direction arrow and tracks on the video."""
    img = frame.copy()
    h, w = img.shape[:2]

    if roi_poly is not None and len(roi_poly) >= 3:
        cv2.polylines(img, [roi_poly.astype(np.int32)], True, (90, 110, 130), 1, cv2.LINE_AA)

    a, b = counter.line_segment(img.shape)
    col = GOOD if flash <= 0 else (255, 255, 255)
    # Clip the line to the belt: a full-height line across unrelated machinery
    # tells the operator nothing about where counting actually happens.
    seg = _clip_to_roi(a, b, roi_mask)
    if seg is None:
        cv2.line(img, a, b, col, 2 if flash <= 0 else 3, cv2.LINE_AA)
        lx, ly = a
    else:
        (p0, p1) = seg
        cv2.line(img, p0, p1, col, 3 if flash <= 0 else 4, cv2.LINE_AA)
        lx, ly = p0 if p0[1] < p1[1] else p1
    _text(img, "COUNT LINE", (lx + 6, max(ly - 8, 14)), 0.40, col, 1)

    # belt direction arrow
    ux, uy = calib.axis
    cx, cy = int(w * 0.90), int(h * 0.12)
    cv2.arrowedLine(img, (int(cx - ux * 34), int(cy - uy * 34)),
                    (int(cx + ux * 34), int(cy + uy * 34)), ACCENT, 2, cv2.LINE_AA, tipLength=0.35)
    _text(img, "BELT", (cx - 20, cy - 24), 0.36, ACCENT, 1)

    for tr in tracks:
        if tr.hits < min_hits:
            continue                      # provisional: not shown, not counted
        x, y = int(tr.cx - tr.w / 2), int(tr.cy - tr.h / 2)
        bw, bh = int(tr.w), int(tr.h)
        coasting = tr.misses > 0
        c = GOOD if tr.counted else (ACCENT if not coasting else DIM)
        cv2.rectangle(img, (x, y), (x + bw, y + bh), c, 1 if coasting else 2, cv2.LINE_AA)

        if not coasting:
            v = abs(tr.confirmed_speed_px_s)
            lbl = (f"{calib.px_to_mm(v):.0f} mm/s" if calib.has_scale else f"{v:.0f} px/s")
            _text(img, lbl, (x, max(y - 6, 12)), 0.40, c, 1)
            if len(tr.trace) > 2:
                pts = np.array(list(tr.trace)[-14:], dtype=np.int32)
                cv2.polylines(img, [pts], False, TRACE, 1, cv2.LINE_AA)
    return img


def _clip_to_roi(a, b, roi_mask):
    """Trim a line segment to the part that lies inside the ROI."""
    if roi_mask is None:
        return None
    h, w = roi_mask.shape[:2]
    n = 400
    xs = np.linspace(a[0], b[0], n)
    ys = np.linspace(a[1], b[1], n)
    ok = []
    for i in range(n):
        xi, yi = int(xs[i]), int(ys[i])
        if 0 <= xi < w and 0 <= yi < h and roi_mask[yi, xi] > 0:
            ok.append(i)
    if len(ok) < 2:
        return None
    i0, i1 = ok[0], ok[-1]
    return ((int(xs[i0]), int(ys[i0])), (int(xs[i1]), int(ys[i1])))


def render(frame, snap, tracks, counter, calib, belt_hist,
           roi_poly=None, mask=None, flash=0, title="CONVEYOR MONITOR",
           roi_mask=None, min_hits=3):
    scene = draw_scene(frame, tracks, counter, calib, roi_poly, flash,
                       roi_mask=roi_mask, min_hits=min_hits)
    h, w = scene.shape[:2]

    if mask is not None:
        mh = int(h * 0.22)
        mw = int(mh * w / h)
        small = cv2.cvtColor(cv2.resize(mask, (mw, mh)), cv2.COLOR_GRAY2BGR)
        scene[h - mh - 8:h - 8, w - mw - 8:w - 8] = small
        cv2.rectangle(scene, (w - mw - 8, h - mh - 8), (w - 8, h - 8), EDGE, 1)
        _text(scene, "FOREGROUND", (w - mw - 4, h - mh - 12), 0.34, DIM, 1)

    canvas = np.full((h + BAR_H, w, 3), BG, np.uint8)
    canvas[:h] = scene
    y0 = h + 8
    pad = 8
    cw = (w - pad * 5) // 4

    scale_known = calib.has_scale
    unit = "mm/s" if scale_known else "px/s"

    obj = snap.object_speed_mm_s if scale_known else snap.object_speed_px_s
    belt = snap.belt_mm_s if scale_known else snap.belt_px_s

    _kpi(canvas, pad, y0, cw, BAR_H - 16, "OBJECTS PASSED",
         f"{snap.count_total}", "", GOOD,
         f"{snap.throughput_per_min:.0f}/min    on belt {snap.objects_on_belt}")

    _kpi(canvas, pad * 2 + cw, y0, cw, BAR_H - 16, "OBJECT SPEED",
         ("--" if obj is None else f"{obj:.0f}"), unit, TXT,
         ("" if snap.slip_pct is None else f"slip vs belt {snap.slip_pct:+.1f}%"))

    bcol = BAD if snap.belt_stopped else (WARN if snap.belt_conf < 0.3 else TXT)
    _kpi(canvas, pad * 3 + cw * 2, y0, cw, BAR_H - 16, "BELT SPEED",
         ("STOPPED" if snap.belt_stopped else f"{abs(belt):.0f}"),
         ("" if snap.belt_stopped else unit), bcol,
         f"{snap.belt_method}  conf {snap.belt_conf:.2f}")

    _sparkline(canvas, pad * 4 + cw * 3, y0, cw, BAR_H - 16, belt_hist)

    status = f"{title}   {snap.proc_fps:.0f} fps   {snap.latency_ms:.1f} ms/frame   frame {snap.frame}"
    _text(canvas, status, (pad + 2, h + 4), 0.38, DIM, 1)
    if snap.flags:
        msg = "  ".join(snap.flags)
        tw = cv2.getTextSize(msg, F, 0.42, 1)[0][0]
        _text(canvas, msg, (w - tw - pad - 2, h + 4), 0.42, WARN, 1)
    return canvas
