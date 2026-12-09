#!/usr/bin/env python3
"""Commissioning check: is the camera actually static?

Every belt-speed method here assumes a fixed camera. If the camera drifts,
vibrates or is panned, that motion is added to the belt's and the number is
wrong in a way that looks perfectly plausible. Run this before trusting a new
install - or before trusting a clip you found.

Motion is estimated from a reference band of the frame that should contain
only static scene (by default the top 22%, usually ceiling/structure), so a
moving belt elsewhere in the frame does not pollute the estimate.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--band", type=float, default=0.22,
                    help="fraction of frame height, from the top, assumed static")
    ap.add_argument("--tol", type=float, default=3.0, help="px of drift considered acceptable")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    prev = None
    cum = np.zeros(2)
    track = []
    steps = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        band = g[:max(8, int(g.shape[0] * a.band))]
        if prev is not None:
            p0 = cv2.goodFeaturesToTrack(prev, 250, 0.01, 6)
            if p0 is not None and len(p0) > 15:
                p1, st, _ = cv2.calcOpticalFlowPyrLK(
                    prev, band, p0, None, winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
                if p1 is not None and (st.ravel() == 1).sum() > 10:
                    m = st.ravel() == 1
                    d = np.median(p1.reshape(-1, 2)[m] - p0.reshape(-1, 2)[m], axis=0)
                    cum += d
                    steps.append(float(np.hypot(*d)))
            track.append(cum.copy())
        prev = band
    cap.release()

    if not track:
        raise SystemExit("not enough frames")
    T = np.array(track)
    excursion = float(np.hypot(T[:, 0] - T[0, 0], T[:, 1] - T[0, 1]).max())
    total = float(np.hypot(*T[-1]))
    step = float(np.mean(steps)) if steps else 0.0

    print(f"frames analysed      {len(T)}")
    print(f"mean per-frame step  {step:8.3f} px")
    print(f"total drift          {total:8.1f} px  (dx={T[-1][0]:+.1f}, dy={T[-1][1]:+.1f})")
    print(f"max excursion        {excursion:8.1f} px")
    if excursion <= a.tol:
        print(f"VERDICT: static (<= {a.tol} px). Belt-speed estimates are trustworthy.")
    elif excursion < 25:
        print("VERDICT: slight drift/vibration. Usable, but expect noise in belt speed.")
    else:
        print("VERDICT: the camera MOVES. Belt speed from optical flow will be wrong -\n"
              "         it will read camera motion plus belt motion. Fix the mount.")


if __name__ == "__main__":
    main()
