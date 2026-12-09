#!/usr/bin/env python3
"""Synthetic conveyor rig - the validation bench.

Real footage is the honest demo but it has no ground truth, so it can never
answer "how many millimetres per second is this estimate off by?". This
generator renders a belt whose speed, object positions, object speeds and
crossing events are known exactly, and writes them alongside the video. It
deliberately reproduces the conditions the brief calls out:

  * objects that touch, including flush nose-to-tail
  * uneven spacing, including long empty stretches
  * the belt ramping, slowing, stopping dead and restarting
  * changing light: slow drift, a hard step, and a moving highlight
  * sensor noise and motion blur

Usage:
  python tools/make_scene.py --out data/synthetic/bench.mp4 --seconds 40
"""
from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np

W, H = 960, 540
BELT_Y0, BELT_Y1 = 150, 450
TEX_W = 4096


def belt_speed_mm_s(t: float, scenario: str) -> float:
    """Speed profile. The stop is the interesting part."""
    if scenario == "steady":
        return 400.0
    if t < 3.0:
        return 420.0 * (t / 3.0)                 # ramp up
    if t < 11.0:
        return 420.0
    if t < 14.0:
        return 420.0 - 300.0 * (t - 11.0) / 3.0  # slow down
    if t < 17.5:
        return 120.0
    if t < 19.0:
        return 120.0 * max(0.0, 1.0 - (t - 17.5) / 1.0)   # decelerate to a stop
    if t < 23.0:
        return 0.0                                # dead stop
    if t < 26.0:
        return 520.0 * (t - 23.0) / 3.0           # restart, faster
    return 520.0


def make_texture(rng: np.random.Generator) -> np.ndarray:
    h = BELT_Y1 - BELT_Y0
    base = rng.normal(118, 13, (h, TEX_W)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 2.2)
    fine = rng.normal(0, 7, (h, TEX_W)).astype(np.float32)
    tex = base + cv2.GaussianBlur(fine, (0, 0), 0.8)
    # transverse slats every 64 px: real belts are rarely featureless
    for x in range(0, TEX_W, 64):
        tex[:, x:x + 3] *= 0.80
    # scattered scuffs give aperiodic structure to lock onto
    for _ in range(260):
        cx, cy = rng.integers(0, TEX_W), rng.integers(0, h)
        cv2.circle(tex, (int(cx), int(cy)), int(rng.integers(2, 9)),
                   float(rng.normal(100, 18)), -1)
    return np.clip(tex, 0, 255).astype(np.uint8)


class Obj:
    __slots__ = ("id", "x", "y", "w", "h", "col", "slip", "speed_mm_s")

    def __init__(self, oid, x, y, w, h, col, slip):
        self.id = oid; self.x = x; self.y = y
        self.w = w; self.h = h; self.col = col; self.slip = slip
        self.speed_mm_s = 0.0


def draw_object(img: np.ndarray, o: Obj) -> None:
    x0, y0 = int(o.x - o.w / 2), int(o.y - o.h / 2)
    sh = img[y0 + 8:y0 + o.h + 8, x0 + 7:x0 + o.w + 7]
    if sh.size:
        sh[:] = (sh * 0.55).astype(np.uint8)
    top = np.clip(np.array(o.col) * 1.18, 0, 255)
    for i in range(o.h):
        f = i / max(o.h - 1, 1)
        c = tuple(float(v) for v in (top * (1 - f) + np.array(o.col) * 0.72 * f))
        cv2.line(img, (x0, y0 + i), (x0 + o.w, y0 + i), c, 1)
    cv2.rectangle(img, (x0, y0), (x0 + o.w, y0 + o.h),
                  tuple(float(v) for v in np.array(o.col) * 0.5), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic/bench.mp4")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--scenario", default="hard", choices=("hard", "steady"))
    ap.add_argument("--mm-per-px", type=float, default=2.0)
    ap.add_argument("--line-pos", type=float, default=0.60)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    rng = np.random.default_rng(a.seed)
    tex = make_texture(rng)
    mmpp = a.mm_per_px
    line_x = a.line_pos * W

    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    n_frames = int(a.seconds * a.fps)

    # Lanes across the belt. Real single-layer conveyors never stack product,
    # so objects may touch end-to-end *within* a lane but can never overlap
    # across lanes. Without this the bench invents a case the real world does
    # not contain, and then penalises the detector for not solving it.
    N_LANES = 3
    lane_h = (BELT_Y1 - BELT_Y0) / N_LANES
    lane_y = [BELT_Y0 + (i + 0.5) * lane_h for i in range(N_LANES)]
    max_obj_h = int(lane_h - 14)

    offset = 0.0
    objs: list[Obj] = []
    next_id = 1
    next_gap = [float(rng.uniform(80, 240)) for _ in range(N_LANES)]
    spawn_cursor = [0.0] * N_LANES
    frames_gt = []
    crossings = []

    for f in range(n_frames):
        t = f / a.fps
        v_mm = belt_speed_mm_s(t, a.scenario)
        v_px = v_mm / mmpp / a.fps                 # px per frame
        offset += v_px

        # ---- spawn: uneven gaps, with deliberate flush-touching runs ------
        for ln in range(N_LANES):
            spawn_cursor[ln] += v_px
            while spawn_cursor[ln] > next_gap[ln]:
                spawn_cursor[ln] -= next_gap[ln]
                w = int(rng.integers(58, 104))
                h = int(rng.integers(34, max_obj_h))
                y = lane_y[ln] + float(rng.uniform(-4, 4))
                col = np.array([rng.integers(40, 210), rng.integers(40, 210),
                                rng.integers(40, 210)], dtype=np.float32)
                slip = 0.90 if rng.random() < 0.12 else 1.0   # a few items slide
                objs.append(Obj(next_id, -w, y, w, h, col, slip))
                next_id += 1
                r = rng.random()
                if r < 0.20:
                    gap = float(rng.uniform(0, 5))            # touching / flush
                elif r < 0.42:
                    gap = float(rng.uniform(12, 45))          # tight
                elif r < 0.85:
                    gap = float(rng.uniform(90, 230))         # normal
                else:
                    gap = float(rng.uniform(320, 620))        # a gap in the flow
                next_gap[ln] = w + gap

        # ---- advance -------------------------------------------------------
        for o in objs:
            prev_x = o.x
            o.speed_mm_s = v_mm * o.slip
            o.x += v_px * o.slip
            if prev_x <= line_x < o.x:
                crossings.append({"id": o.id, "frame": f, "t": round(t, 4),
                                  "speed_mm_s": round(o.speed_mm_s, 2)})
        objs = [o for o in objs if o.x - o.w / 2 < W + 40]

        # ---- render --------------------------------------------------------
        frame = np.full((H, W, 3), 60, np.uint8)
        cv2.rectangle(frame, (0, 40), (W, BELT_Y0 - 6), (72, 68, 64), -1)
        cv2.rectangle(frame, (0, BELT_Y1 + 6), (W, H), (72, 68, 64), -1)
        idx = (np.arange(W) - int(offset)) % TEX_W
        band = tex[:, idx]
        frame[BELT_Y0:BELT_Y1] = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
        # static machinery, so the scene is not trivially all-moving
        cv2.rectangle(frame, (0, BELT_Y0 - 16), (W, BELT_Y0 - 6), (120, 120, 125), -1)
        cv2.rectangle(frame, (0, BELT_Y1 + 6), (W, BELT_Y1 + 16), (120, 120, 125), -1)
        cv2.rectangle(frame, (690, BELT_Y0 - 70), (760, BELT_Y0 - 16), (150, 150, 155), -1)

        for o in sorted(objs, key=lambda q: q.y):
            draw_object(frame, o)

        # ---- light: slow drift, a hard step, and a travelling highlight ----
        gain = 1.0 + 0.10 * math.sin(2 * math.pi * t / 9.0)
        if 28.0 <= t < 31.0:
            gain *= 0.62                                   # a lamp bank drops out
        if 8.0 <= t < 8.4:
            gain *= 1.45                                   # a brief flare
        fr = frame.astype(np.float32) * gain
        hx = (t * 150.0) % (W + 400) - 200
        xs = np.arange(W, dtype=np.float32)
        hl = 26.0 * np.exp(-0.5 * ((xs - hx) / 110.0) ** 2)
        fr += hl[None, :, None]
        fr += rng.normal(0, 2.6, fr.shape).astype(np.float32)
        frame = np.clip(fr, 0, 255).astype(np.uint8)

        if abs(v_px) > 6:                                   # motion blur when fast
            k = int(np.clip(abs(v_px) / 3.0, 3, 15)) | 1
            ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1.0 / k
            blurred = cv2.filter2D(frame, -1, ker)
            m = np.zeros((H, W), np.uint8)
            cv2.rectangle(m, (0, BELT_Y0), (W, BELT_Y1), 255, -1)
            frame = np.where(m[..., None] > 0, blurred, frame)

        writer.write(frame)
        frames_gt.append({
            "frame": f, "t": round(t, 4),
            "belt_mm_s": round(v_mm, 3),
            "belt_px_s": round(v_mm / mmpp, 3),
            "objects": [{"id": o.id, "cx": round(float(o.x), 2), "cy": round(float(o.y), 2),
                         "speed_mm_s": round(o.speed_mm_s, 2)} for o in objs],
        })

    writer.release()
    gt = {
        "meta": {"w": W, "h": H, "fps": a.fps, "mm_per_px": mmpp,
                 "belt_y0": BELT_Y0, "belt_y1": BELT_Y1,
                 "line_x": line_x, "line_pos": a.line_pos,
                 "scenario": a.scenario, "seed": a.seed,
                 "belt_width_mm": (BELT_Y1 - BELT_Y0) * mmpp},
        "total_crossings": len(crossings),
        "crossings": crossings,
        "frames": frames_gt,
    }
    gt_path = os.path.splitext(a.out)[0] + "_gt.json"
    with open(gt_path, "w", encoding="utf-8") as fh:
        json.dump(gt, fh)
    print(f"wrote {a.out}  ({n_frames} frames, {a.seconds:.0f}s)")
    print(f"wrote {gt_path}  ground-truth crossings = {len(crossings)}")


if __name__ == "__main__":
    main()
