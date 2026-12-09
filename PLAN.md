# Plan of action

## Short version

1. Measure the belt from its **own surface**, not its cargo — so slip is measurable.
2. Fuse **three estimators** (optical flow, phase correlation, axis correlation) by confidence.
3. Make confidence **hard to fool** — the system must be able to say it doesn't know.
4. **MOG2 by default** (sub-ms, no GPU, no weights); ONNX behind the same interface.
5. Split **touching objects** only on visible evidence, never on size alone.
6. Exploit that it's a conveyor: tracks **born at belt velocity**, coast through occlusions.
7. **Bench with exact ground truth** for accuracy; real footage, checked against detector-free references, for the demo.

---

## The problem, restated

A fixed camera watches a belt. Produce three live numbers — **how many objects
have passed**, **how fast each object is moving**, **how fast the belt is
moving** — and keep producing them while the line misbehaves: objects touching,
uneven spacing, the belt slowing or stopping, the light changing.

The third number is not a restatement of the second. Object speed and belt
speed are only equal when nothing slips; the difference between them *is* the
diagnostic the plant actually wants.

## Approach

**1. Measure the belt from its own surface, not from its cargo.**
Sparse Lucas–Kanade flow on Shi–Tomasi corners of bare belt (cargo masked
out), with forward–backward rejection and median/MAD outlier rejection. This
is the established non-contact method in the literature. Its documented
failure modes are low belt texture and changing light, so it does not run
alone.

**2. Fuse independent estimators, weighted by confidence.**
Three run every frame:
- **LK** sparse flow — accurate where the belt has corners.
- **PC** FFT phase correlation on a belt lane — needs no corners, and the
  shift lives in the FFT *phase*, so a global brightness change barely moves it.
- **AXC** 1-D correlation of a profile sampled *along* travel — uses every
  moving pixel on the line at once, survives heavy motion blur, and its
  bounded search doubles as an anti-aliasing guard for slatted belts.

Each returns a confidence; measurement noise is divided by it, so a bad frame
widens the Kalman covariance instead of yanking the estimate.

**3. Refuse to answer rather than answer wrongly.**
The worst output on a factory floor is a confident wrong number. Confidence
therefore includes a signal-to-noise term, and a static-structure mask keeps
the corner detector off bolt heads and painted labels — otherwise a field of
perfectly still corners agrees perfectly that the belt has stopped. When the
belt surface genuinely carries no measurable texture, the system falls back
to the consensus of tracked cargo and **labels that reading `CARGO`**, and
suppresses slip, because slip against that estimate is zero by construction.

**4. Detection sized to the hardware.**
Default is MOG2 background subtraction: sub-millisecond on an ARM core, no
model, no accelerator, no training data, and a fixed camera over a belt is the
one scene where "static background, moving cargo" is exactly true. An ONNX
backend sits behind the same interface for lines carrying visually varied
product or textured/bulk belts, where a CNN earns its cost.

**5. Treat touching objects as the real problem.**
Two cartons nose-to-tail are one connected component. Splitting is tried in
two ways — distance-transform watershed for anything with a neck, then an
axis-projection cut for flush contact, which a convex blob gives no shape
evidence for. A cut must be justified by visible evidence (a narrowing, or a
gradient ridge across the blob); the size prior may choose *where* to cut but
never, on its own, that a large object should be cut at all.

**6. Exploit the fact that it is a conveyor.**
Everything moves one way at nearly one speed and never reverses. Tracks are
born at belt velocity instead of zero, so their speed is usable immediately;
and when a track goes unmatched — usually because it merged into a neighbour,
not because it vanished — it coasts at belt speed rather than on its own stale
estimate. That is what carries an object through an occluder.

**7. Validate against truth, demonstrate on reality.**
Real footage is the honest demo but has no ground truth, so it can never
answer "how many mm/s off is this?". A synthetic bench with exact per-frame
ground truth answers that. For the real clip, ground truth for belt speed was
obtained independently by space–time (slit-scan) analysis, which involves no
detector, tracker or background model.

## Deliverables

| | |
|---|---|
| `conveyor/` | the real-time system |
| `tools/make_scene.py` | synthetic bench + exact ground truth |
| `tools/evaluate.py` | scores a run against that ground truth |
| `tools/slitscan.py` | independent space–time measurement |
| `tools/measure_drift.py` | commissioning check: is the camera actually static? |
| `out/demo_*.mp4` | video of it running |
| `NOTES.md` | what I found, in my own words |
