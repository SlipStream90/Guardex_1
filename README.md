# Conveyor Monitor

Real-time conveyor analytics from a single fixed camera. Three live numbers:

1. **How many objects have passed** — line counting with latched hysteresis
2. **The speed of each object** — per-track, reported at the counting line
3. **The speed of the belt itself** — measured from the belt *surface*, fused
   from three independent estimators

Plus the number that only exists because 2 and 3 are measured separately:
**slip**, the difference between what the belt is doing and what the cargo is
doing.

Classical CV by default — no GPU, no model file, no training data. An ONNX
detector backend is available behind the same interface for lines where a
background model is not enough.

![demo](docs/demo_frame.png)

---

## Quick start

```bash
pip install -r requirements.txt

# real CCTV footage
python -m conveyor.app --config config/cctv.json

# synthetic bench, which has exact ground truth
python tools/make_scene.py --out data/synthetic/bench.mp4 --seconds 40
python -m conveyor.app --config config/synthetic.json

# a live camera
python -m conveyor.app --set source.path=0 --set source.threaded=true
```

Useful flags: `--no-window`, `--save-video out.mp4`, `--save-jsonl out.jsonl`,
`--http-port 8731`, `--summary out.json`, `--set a.b=c`.

---

## Measured results

### Synthetic bench — exact ground truth, 40 s, 1200 frames

The bench deliberately contains everything the brief warns about: flush
touching objects, uneven gaps, a ramp from 0 to 520 mm/s, a slowdown, a **full
4-second dead stop**, a restart, a lamp dropout to 0.62x, a 1.45x flare, a
travelling highlight, sensor noise and speed-dependent motion blur.

| | result |
|---|---|
| **Count** | **76 reported vs 78 true — 97.4%** (71 matched, 5 FP, 7 missed) |
| **Belt speed** | **MAE 5.05 mm/s, MAPE 2.56%**, bias −0.93 mm/s |
| **Stop detection** | **134 of 136 stopped frames flagged** (2 missed, 6 false) |
| throughput | 21.8 fps at 960x540 *while also encoding the HUD video*; 28 fps headless |
| **Object speed** | **MAPE 6.47%**, bias +0.40% |

```bash
python tools/evaluate.py --gt data/synthetic/bench_gt.json \
       --jsonl out/synth.jsonl --summary out/synth_summary.json
```

### Real CCTV footage — 854x480, 30 fps, 21 s, dense parcel traffic

No ground truth ships with a found clip, so both numbers were checked against
independent measurements:

| | |
|---|---|
| **Belt speed** | pipeline **458 px/s**; space–time reference **450–480 px/s** (15–16 px/frame) |
| **Count** | pipeline **46**; independent brightness-pulse tally **42–50** |
| estimator mix | LK+AXC 551 frames, AXC 17, **CARGO fallback never needed** |
| mean confidence | 0.84 |
| object speed | 437.5 px/s, median slip **−5.7%** |

The belt-speed reference is a 1-D space–time correlation that uses no
detector, tracker or background model. The count reference is a brightness
pulse-counter at the counting line that likewise uses neither MOG2 nor the
tracker; it returns 42–50 across thresholds from +10 to +22 grey levels, so
46 sits inside a plateau rather than on a knife edge. A hand tally of a
80-frame window independently found 9 crossings, a rate consistent with these.

**These numbers are corrected ones, and the correction is the most important
result on this clip — see `NOTES.md`.** An earlier version of this ROI reached
below the parcel-carrying surface into the sorter's rail, where regularly
spaced hardware passes the camera. That inflated the count to **102**, about
double the truth, and dragged the belt-speed estimate to 540 px/s. Worse, my
first "independent" belt-speed reference was sampled from the same
contaminated band, so reference and pipeline agreed to 0.1% while **both were
measuring the wrong surface**.

### Resolution vs accuracy — the edge-deployment trade

Same clip, same config, only the processing resolution changed:

| long side | fps | belt speed (rescaled) | objects tracked |
|---|---|---|---|
| 854 (native) | 32 | 540 px/s (truth 540) | 10.1 |
| 720 | 40 | 541 px/s | 8.3 |
| 640 | 50 | 545 px/s | 7.0 |
| 480 | 69 | 594 px/s | 5.4 |

**Belt speed survives downscaling; counting does not.** Belt speed holds to
within 1% down to 640 because it is a global measurement over many pixels.
Counting degrades steadily because separating two *touching* parcels needs
enough pixels across the seam. Choose resolution by the smallest gap you must
resolve, not by the object size.

(Measured single-threaded in Python on a laptop CPU. The heavy lifting is in
OpenCV's C++; an ARM edge box with NEON is the realistic target.)

---

## How it works

```
capture → ROI → ┬→ belt speed: LK + phase correlation + axis correlation
                │              → confidence-weighted Kalman fusion
                └→ MOG2 → split touching → SORT-style tracker
                                         → line counter → metrics
                                                        → HUD / JSONL / Prometheus
```

### Belt speed: three estimators, fused by confidence

| | what it is | why it is there |
|---|---|---|
| **LK** | sparse Lucas–Kanade on Shi–Tomasi corners of bare belt, forward–backward checked, median/MAD rejection | accurate where the belt has texture |
| **PC** | FFT phase correlation on a belt lane, Hanning windowed | needs no corners; shift lives in the FFT phase, so brightness changes barely move it |
| **AXC** | 1-D correlation of an intensity profile sampled *along* travel, parabolic sub-pixel peak | uses every moving pixel at once; survives heavy motion blur; bounded search doubles as an anti-aliasing guard |

Each returns a confidence. Measurement noise is divided by it, so a bad frame
widens the Kalman covariance rather than yanking the estimate. Disagreement
between estimators further penalises confidence.

**Confidence is designed to be hard to fool.** It includes a signal-to-noise
term, so a field of corners that agree perfectly that nothing is moving scores
*low*, not high — see `NOTES.md`. A static-structure mask, built online from
each pixel's temporal variance, keeps the corner detector off bolt heads and
painted labels in the first place.

When the belt surface genuinely has no measurable texture, the estimate falls
back to the consensus of tracked cargo, **labels the reading `CARGO`**, and
suppresses slip — because slip against that estimate is zero by construction.

### Touching objects

Two cartons nose-to-tail are one connected component. Two strategies run:

1. **Distance-transform watershed** — for anything with a visible neck.
2. **Axis-projection cut** — for *flush* contact, where a convex blob offers no
   shape evidence at all, using the width profile and gradient ridges along
   the travel axis.

A cut must be justified by visible evidence. The size prior may choose *where*
to cut; it may never on its own decide *that* a large object should be cut.
Shape evidence is taken from the mask **before** directional closing, since the
closing that rejoins motion-blur fragments also fills the very neck the
splitter needs.

Unit-tested behaviour (`7/8`, insensitive to the threshold across 0.20–0.45):
flush pair → 2, flush triple → 3, necked pair → 2, one big slab → 1, big
single → 1, two far apart → 2. Known limit: four flush low-contrast items read
as fewer, because the size prior rounds 3.5x the learned extent to 3.

### Counting

A track must clear a hysteresis band on *both* sides, and the side it was last
clearly on is **latched**. Without latching, an object moving 6 px per frame
through a 12 px band never registers a crossing — the first version counted
zero for exactly this reason.

### Because it is a conveyor

Everything moves one way at nearly one speed and never reverses. Tracks are
**born at belt velocity** rather than zero, so their speed is usable
immediately; and an unmatched track **coasts at belt speed** instead of on its
own stale estimate — which is what carries an object through an occluder or a
merge.

### Changing light

A lighting jump freezes MOG2 learning for a moment, then the learning rate is
boosted to re-adapt. Phase correlation is largely immune to it by construction.

---

## Commissioning

Every method here assumes a fixed camera. Check it first:

```bash
python tools/measure_drift.py data/footage/conveyor_cctv.mp4
```

Then get a scale, so the numbers are mm/s and not px/s — measure two marks a
known distance apart along the belt and set `calib.ref_len_mm` /
`calib.ref_len_px` (or `calib.mm_per_px` directly). **Without a scale the
system reports px/s and says so**, on screen and in telemetry, rather than
inventing units.

Independent cross-check of belt speed, detector-free:

```bash
python tools/slitscan.py data/footage/conveyor_cctv.mp4 --mode along
```

---

## Output

- **HUD** — annotated video plus an instrument bar: objects passed, object
  speed, belt speed, belt-speed trend, throughput/min, slip, estimator in use,
  confidence, and flags (`BELT STOPPED`, `LOW CONFIDENCE`, `UNCALIBRATED`).
- **JSONL** — one record per frame (`--save-jsonl`).
- **Prometheus + JSON** — `--http-port 8731` serves `/metrics`, `/state.json`,
  `/healthz`.
- **Summary** — totals and crossing events (`--summary`).

---

## Sample frames

`docs/frames/` — the hard cases the brief names, each a real frame of output:

| frame | what it shows |
|---|---|
| `bench_01_normal_running.png` | steady running, all three numbers live |
| `bench_02_touching_objects.png` | flush-touching items separated and counted individually |
| `bench_03_belt_dead_stop.png` | belt stopped: `STOPPED` in red, `BELT STOPPED` flag, object speed blanked to `--` because nothing is on the line |
| `bench_04_lamp_dropout.png` | illumination at 0.62x, estimate holding |
| `bench_05_flare.png` | 1.45x flare, estimate holding |
| `cctv_*.png` | the real parcel line at three points in the run |

The dead-stop frame is the one to look at. Every number on it either reports a
measurement or admits it has none; nothing on the bar is stale.

## Demo videos

| file | what it shows |
|---|---|
| `out/demo_cctv.mp4` | running on the real parcel line |
| `out/demo_bench.mp4` | running on the synthetic bench, including the dead stop and the lamp dropout |

## Layout

```
conveyor/     capture, calibration, belt_speed, detect, track, counter,
              metrics, telemetry, viz, pipeline, config, app
tools/        make_scene.py    synthetic bench + exact ground truth
              evaluate.py      scores a run against that ground truth
              slitscan.py      detector-free space-time measurement
              measure_drift.py commissioning check: is the camera static?
config/       cctv.json, synthetic.json
```

## Footage

See `data/footage/ATTRIBUTION.md`. The demo clip is CC BY 4.0 from Wikimedia
Commons; that file also records the camera-drift measurements used to select
it and to reject several better-looking candidates.

## Limits

- Needs a fixed camera. `tools/measure_drift.py` checks this.
- Single-layer product. Stacked or overlapping objects are out of scope.
- Four or more flush low-contrast items may under-count (see above).
- Counting accuracy is verified on the bench, not on the real clip.
- `CARGO` readings are not independent of the cargo; slip is suppressed there.
- **The ROI is the highest-risk setting.** If it includes any surface other
  than the carrying face — a return run, a sorter rail, an adjacent conveyor —
  the system will count that surface's hardware and blend its speed in, with
  high confidence. Crop the actual counted detections and look at them before
  believing any figure from a new install; `tools/measure_drift.py` checks the
  camera, but nothing checks the ROI except your eyes.
