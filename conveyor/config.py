"""Typed configuration for the conveyor monitor.

Everything tunable lives here so a plant engineer can commission a new line by
editing one JSON file instead of touching code. Nested dataclasses are merged
from JSON, then from CLI ``--set a.b=c`` overrides.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from typing import Any


@dataclass
class SourceCfg:
    path: str = "0"              # video file path, or camera index as a string
    loop: bool = False           # restart file sources at EOF (demo convenience)
    start_sec: float = 0.0       # skip intro frames
    max_frames: int = 0          # 0 = run to EOF
    target_long_side: int = 960  # downscale before processing; the main speed lever
    threaded: bool = True        # drop-old-frames capture thread (live cameras)
    fps_override: float = 0.0    # trust this instead of container metadata


@dataclass
class RoiCfg:
    # Belt surface as a normalised polygon [[x,y], ...] in 0..1 frame coords.
    # Empty = whole frame. Masking off static machinery is the single biggest
    # win for both false positives and CPU cost.
    polygon: list = field(default_factory=list)
    # Holes punched out of the ROI: fixed machinery that sits over the belt
    # (guard rails, scanner gantries, support posts).
    exclude: list = field(default_factory=list)


@dataclass
class CalibCfg:
    """Pixel -> millimetre scale.

    Preferred: give a reference length you physically measured on the line
    (belt width, a tote's long edge) plus its pixel length in the *resized*
    frame. mm_per_px wins if set directly. With neither, the system stays
    honest and reports px/s instead of inventing a scale.
    """
    mm_per_px: float = 0.0
    ref_len_mm: float = 0.0
    ref_len_px: float = 0.0
    belt_axis_deg: float | None = None  # None = estimate from optical flow


@dataclass
class BeltSpeedCfg:
    max_corners: int = 300
    quality: float = 0.01
    min_distance: int = 8
    lk_win: int = 21
    lk_levels: int = 3
    fb_err_px: float = 1.2       # forward-backward consistency gate
    refresh_every: int = 5       # re-seed corners every N frames
    min_inliers: int = 10
    mad_k: float = 3.0           # robust outlier rejection width
    use_phase_corr: bool = True
    use_axis_corr: bool = True   # 1-D correlation of a profile sampled along travel
    axc_band: int = 14           # rows averaged across the belt to form the profile
    axc_max_shift: int = 60      # px/frame search limit; also an anti-aliasing guard
    axc_min_contrast: float = 2.0
    pc_max_fg_frac: float = 0.25 # skip phase corr if the strip is full of cargo
    pc_lanes: int = 5            # split ROI into lanes, use the emptiest
    static_var: float = 18.0     # pixels quieter than this are structure, not belt
    static_warmup: int = 40
    use_static_mask: bool = True
    cargo_fallback: bool = True  # if the belt surface is featureless, use the cargo
    cargo_min_tracks: int = 2
    min_conf: float = 0.12       # below this the surface estimate is not trusted
    stop_mm_s: float = 20.0
    stop_px_s: float = 8.0       # used when no mm scale is known
    stop_frames: int = 4
    kalman_q: float = 120.0
    kalman_r: float = 60.0


@dataclass
class DetectCfg:
    backend: str = "mog2"        # mog2 | onnx
    history: int = 400
    var_threshold: float = 28.0
    learning_rate: float = 0.004
    # Area gates. Prefer the *_frac forms: they are fractions of the frame
    # area and therefore survive a change of processing resolution. Absolute
    # pixel values silently stop matching anything when you downscale, because
    # area falls with the square of the scale factor.
    min_area_frac: float = 0.0017
    max_area_frac: float = 0.45
    min_area_px: int = 0          # >0 overrides min_area_frac
    max_area_px: int = 0          # >0 overrides max_area_frac
    ref_long_side: int = 960      # morphology sizes below are quoted at this size
    min_fill: float = 0.22       # blob area / bbox area, kills spidery noise
    open_k: int = 3
    close_k: int = 9
    directional_close: bool = True   # bridge motion-blur fragments along travel
    close_along: int = 23
    close_across: int = 7
    split_touching: bool = True
    split_area_ratio: float = 1.45  # blob longer than this x median single -> split
    split_min_evidence: float = 0.30  # a seam must actually be visible to cut
    dt_rel_thresh: float = 0.45     # distance-transform peak threshold
    onnx_model: str = ""
    onnx_conf: float = 0.35
    onnx_iou: float = 0.50


@dataclass
class TrackCfg:
    max_dist_px: float = 80.0
    max_age: int = 20            # frames a track may coast unmatched
    min_hits: int = 3            # before it is allowed to count
    kalman_q: float = 14.0
    kalman_r: float = 10.0
    use_belt_prior: bool = True  # coast occluded tracks at belt speed
    size_penalty: float = 0.25


@dataclass
class CountCfg:
    line_pos: float = 0.55       # position along the belt axis, 0..1 of frame
    hysteresis_px: float = 6.0   # must clear this band on both sides
    min_track_len: int = 4
    direction: int = 1           # +1 with belt axis, -1 against, 0 either


@dataclass
class HealthCfg:
    lighting_jump: float = 10.0  # mean-intensity delta flagged as a light change
    freeze_frames: int = 12      # hold BG learning after a jump, then re-adapt


@dataclass
class OutCfg:
    window: bool = True
    save_video: str = ""
    save_jsonl: str = ""
    http_port: int = 0           # >0 serves /state.json and /metrics
    print_every: int = 60
    show_mask: bool = False


@dataclass
class Config:
    source: SourceCfg = field(default_factory=SourceCfg)
    roi: RoiCfg = field(default_factory=RoiCfg)
    calib: CalibCfg = field(default_factory=CalibCfg)
    belt: BeltSpeedCfg = field(default_factory=BeltSpeedCfg)
    detect: DetectCfg = field(default_factory=DetectCfg)
    track: TrackCfg = field(default_factory=TrackCfg)
    count: CountCfg = field(default_factory=CountCfg)
    health: HealthCfg = field(default_factory=HealthCfg)
    out: OutCfg = field(default_factory=OutCfg)

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def _merge(obj: Any, data: dict) -> None:
        valid = {f.name: f for f in fields(obj)}
        for k, v in data.items():
            if k not in valid:
                raise KeyError(f"unknown config key: {k}")
            cur = getattr(obj, k)
            if is_dataclass(cur) and isinstance(v, dict):
                Config._merge(cur, v)
            else:
                setattr(obj, k, v)

    @classmethod
    def load(cls, path: str | None = None, overrides: list[str] | None = None) -> "Config":
        cfg = cls()
        if path:
            with open(path, "r", encoding="utf-8") as fh:
                cls._merge(cfg, json.load(fh))
        for ov in overrides or []:
            if "=" not in ov:
                raise ValueError(f"--set expects key=value, got {ov!r}")
            key, raw = ov.split("=", 1)
            target = cfg
            parts = key.split(".")
            for p in parts[:-1]:
                target = getattr(target, p)
            leaf = parts[-1]
            if not hasattr(target, leaf):
                raise KeyError(f"unknown config key: {key}")
            cur = getattr(target, leaf)
            setattr(target, leaf, _coerce(raw, cur))
        return cfg

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def _coerce(raw: str, like: Any) -> Any:
    """Parse a CLI string into the type of the value it replaces."""
    if isinstance(like, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(like, int) and not isinstance(like, bool):
        return int(float(raw))
    if isinstance(like, float):
        return float(raw)
    if isinstance(like, (list, dict)) or like is None:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw
