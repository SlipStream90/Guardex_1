#!/usr/bin/env python3
"""Space-time (slit-scan) analysis - the ground-truth instrument.

Two independent, assumption-light measurements you can verify by eye:

``cross``  Sample one column *across* the belt at the counting line, for every
           frame, and stack the columns left to right. Each object that passes
           the line becomes one distinct vertical band. Counting bands is a
           direct, auditable ground truth for the object count.

``along``  Sample one row *along* the belt and stack it over time. A feature
           moving at constant speed draws a straight streak, and the slope of
           that streak is the speed in px/frame - measured without any
           detector, tracker or background model in the loop.

Usage:
  python tools/slitscan.py <video> --mode cross --x 466 --y0 360 --y1 438 --out out/cross.png
  python tools/slitscan.py <video> --mode along --y 400 --x0 0 --x1 666 --out out/along.png
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def build(video: str, mode: str, a: int, b0: int, b1: int) -> np.ndarray:
    cap = cv2.VideoCapture(video)
    strips = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if mode == "cross":
            strips.append(g[b0:b1, a].astype(np.uint8))        # column
        else:
            strips.append(g[a, b0:b1].astype(np.uint8))        # row
    cap.release()
    if not strips:
        raise SystemExit("no frames read")
    return np.stack(strips, axis=1)      # (space, time)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--mode", choices=("cross", "along"), default="cross")
    ap.add_argument("--x", type=int, default=0, help="column, for --mode cross")
    ap.add_argument("--y", type=int, default=0, help="row, for --mode along")
    ap.add_argument("--y0", type=int, default=0)
    ap.add_argument("--y1", type=int, default=0)
    ap.add_argument("--x0", type=int, default=0)
    ap.add_argument("--x1", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()

    if a.mode == "cross":
        img = build(a.video, "cross", a.x, a.y0, a.y1)
    else:
        img = build(a.video, "along", a.y, a.x0, a.x1)

    norm = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    eq = cv2.createCLAHE(3.0, (8, 8)).apply(norm)
    out = cv2.applyColorMap(eq, cv2.COLORMAP_BONE)
    if a.scale != 1.0:
        out = cv2.resize(out, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_NEAREST)
    # tick marks every 30 frames (1 s at 30 fps) along the time axis
    step = int(30 * a.scale)
    for k in range(0, out.shape[1], step):
        cv2.line(out, (k, out.shape[0] - 6), (k, out.shape[0] - 1), (0, 200, 255), 1)
        if (k // step) % 5 == 0:
            cv2.putText(out, str(k // step), (k + 2, 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.35, (0, 220, 255), 1)
    cv2.imwrite(a.out, out)
    print(f"{a.mode}: {img.shape[0]} px space x {img.shape[1]} frames -> {a.out}")


if __name__ == "__main__":
    main()
