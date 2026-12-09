"""CLI entry point:  python -m conveyor.app --config config/cctv.json"""
from __future__ import annotations

import argparse
import json
import sys

from .config import Config
from .pipeline import Pipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="conveyor", description="Real-time conveyor monitor: count, object speed, belt speed")
    ap.add_argument("--config", help="JSON config file")
    ap.add_argument("--source", help="override source.path (file or camera index)")
    ap.add_argument("--save-video", help="write the annotated view here")
    ap.add_argument("--save-jsonl", help="write per-frame telemetry here")
    ap.add_argument("--http-port", type=int, help="serve /state.json and /metrics")
    ap.add_argument("--no-window", action="store_true", help="headless")
    ap.add_argument("--summary", help="write the run summary JSON here")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config key, e.g. --set count.line_pos=0.4")
    a = ap.parse_args(argv)

    cfg = Config.load(a.config, a.set)
    if a.source:
        cfg.source.path = a.source
    if a.save_video:
        cfg.out.save_video = a.save_video
    if a.save_jsonl:
        cfg.out.save_jsonl = a.save_jsonl
    if a.http_port:
        cfg.out.http_port = a.http_port
    if a.no_window:
        cfg.out.window = False

    summary = Pipeline(cfg).run()
    if a.summary:
        with open(a.summary, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
