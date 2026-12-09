#!/usr/bin/env python3
"""Score a run against synthetic ground truth.

Reports the three numbers the brief asks for, each against truth:
  * count          - matched crossings, false positives, misses
  * belt speed     - MAE / MAPE per frame, and separately during the stop
  * object speed   - error on each counted item
Plus the operational question: did it notice the belt had stopped?
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def match(pred_t, gt_t, tol=0.6):
    """Greedy nearest-time matching; returns (pairs, unmatched_pred, unmatched_gt)."""
    used = set()
    pairs = []
    for i, p in enumerate(pred_t):
        best, bd = None, tol
        for j, g in enumerate(gt_t):
            if j in used:
                continue
            d = abs(p - g)
            if d < bd:
                best, bd = j, d
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return (pairs,
            [i for i in range(len(pred_t)) if i not in {a for a, _ in pairs}],
            [j for j in range(len(gt_t)) if j not in used])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--tol", type=float, default=0.6)
    a = ap.parse_args()

    gt = json.load(open(a.gt, encoding="utf-8"))
    rec = load_jsonl(a.jsonl)
    summ = json.load(open(a.summary, encoding="utf-8"))

    gt_frames = {f["frame"]: f for f in gt["frames"]}
    fps = gt["meta"]["fps"]

    # ---------------- belt speed ----------------
    err, rel, stopped_flags, gt_stopped = [], [], [], []
    for r in rec:
        g = gt_frames.get(r["frame"])
        if g is None or r["frame"] < a.warmup:
            continue
        pred = abs(r.get("belt_mm_s") or 0.0)
        true = abs(g["belt_mm_s"])
        err.append(pred - true)
        if true > 25:
            rel.append(abs(pred - true) / true)
        stopped_flags.append(bool(r.get("belt_stopped")))
        gt_stopped.append(true < 1e-6)

    err = np.array(err); rel = np.array(rel)
    sf = np.array(stopped_flags); gs = np.array(gt_stopped)

    print("=" * 66)
    print("BELT SPEED")
    print(f"  frames scored      {len(err)}")
    print(f"  MAE                {np.abs(err).mean():8.2f} mm/s")
    print(f"  median abs error   {np.median(np.abs(err)):8.2f} mm/s")
    print(f"  MAPE (moving)      {rel.mean()*100:8.2f} %")
    print(f"  bias               {err.mean():+8.2f} mm/s")
    if gs.any():
        tp = int((sf & gs).sum()); fn = int((~sf & gs).sum()); fp = int((sf & ~gs).sum())
        print(f"  stop detection     {tp}/{int(gs.sum())} stopped frames flagged"
              f"  (missed {fn}, false {fp})")

    # ---------------- count ----------------
    pred_ev = summ.get("events", [])
    pred_t = [e["t"] for e in pred_ev]
    gt_t = [c["t"] for c in gt["crossings"]]
    pairs, fp_i, fn_j = match(pred_t, gt_t, a.tol)
    print("COUNT")
    print(f"  ground truth       {len(gt_t)}")
    print(f"  reported           {len(pred_t)}")
    print(f"  matched            {len(pairs)}")
    print(f"  false positives    {len(fp_i)}")
    print(f"  misses             {len(fn_j)}")
    acc = 100.0 * (1 - abs(len(pred_t) - len(gt_t)) / max(len(gt_t), 1))
    print(f"  count accuracy     {acc:8.2f} %   (|pred-true|/true)")

    # ---------------- object speed ----------------
    if pairs:
        de = []
        for i, j in pairs:
            p = pred_ev[i].get("speed_mm_s")
            if p is None:
                continue
            t = gt["crossings"][j]["speed_mm_s"]
            if t > 1e-6:
                de.append((abs(p) - t) / t)
        if de:
            de = np.array(de)
            print("OBJECT SPEED (at the counting line)")
            print(f"  matched items      {len(de)}")
            print(f"  MAPE               {np.abs(de).mean()*100:8.2f} %")
            print(f"  bias               {de.mean()*100:+8.2f} %")
    print(f"THROUGHPUT  pipeline mean {summ.get('mean_fps')} fps over {summ.get('frames')} frames")
    print("=" * 66)


if __name__ == "__main__":
    main()
