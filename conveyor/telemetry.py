"""Getting the numbers off the box.

Two sinks, both optional and both non-blocking:

* **JSONL** - one record per frame, append-only. This is the audit trail; it
  is what you replay when the shift supervisor disputes a count.
* **HTTP** - ``/state.json`` for dashboards, ``/metrics`` in Prometheus text
  format so the line can be scraped by whatever the plant already runs, and
  ``/healthz`` for a liveness probe. Served from a daemon thread so a hung
  or disconnected client can never stall the vision loop.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class JsonlWriter:
    def __init__(self, path: str, flush_every: int = 30, append: bool = False):
        # Truncate by default: a run's log must describe that run, not a
        # silent concatenation of every run that came before it.
        self.fh = open(path, "a" if append else "w",
                       encoding="utf-8", buffering=1 << 16)
        self.flush_every = flush_every
        self._n = 0

    def write(self, record: dict) -> None:
        self.fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._n += 1
        if self._n % self.flush_every == 0:
            self.fh.flush()

    def close(self) -> None:
        try:
            self.fh.flush()
            self.fh.close()
        except Exception:
            pass


_PAGE = """<!doctype html><meta charset=utf-8><title>Conveyor monitor</title>
<style>body{background:#11141a;color:#e8eef7;font:14px/1.5 system-ui,sans-serif;margin:0;padding:24px}
h1{font-size:15px;letter-spacing:.14em;text-transform:uppercase;color:#7d8aa0;font-weight:600}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;max-width:900px}
.c{background:#1a1f28;border:1px solid #262d3a;border-radius:10px;padding:16px}
.k{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:#7d8aa0}
.v{font-size:30px;font-variant-numeric:tabular-nums;margin-top:6px;font-weight:600}
.u{font-size:13px;color:#7d8aa0;font-weight:400}
.f{margin-top:18px;color:#f0b849;font-size:13px}</style>
<h1>Conveyor monitor</h1><div class=g id=g></div><div class=f id=f></div><script>
const F=[["count_total","Objects passed",""],["object_speed_mm_s","Object speed","mm/s"],
["belt_mm_s","Belt speed","mm/s"],["throughput_per_min","Throughput","/min"],
["objects_on_belt","On belt",""],["proc_fps","Pipeline","fps"]];
async function t(){try{const s=await(await fetch('state.json')).json();
document.getElementById('g').innerHTML=F.map(([k,l,u])=>{let v=s[k];
if(v===null||v===undefined)v=(k.includes('mm')?s[k.replace('mm_s','px_s')]:'-'),u=(k.includes('mm')?'px/s':u);
return `<div class=c><div class=k>${l}</div><div class=v>${v}<span class=u> ${u}</span></div></div>`}).join('');
document.getElementById('f').textContent=(s.flags||[]).join('  |  ');}catch(e){}}
t();setInterval(t,500);</script>"""


class MetricsServer:
    def __init__(self, port: int, provider: Callable[[], dict]):
        self.port = port
        self.provider = provider
        handler = self._make_handler()
        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def _make_handler(self):
        provider = self.provider

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):            # keep the console clean
                pass

            def _send(self, body: bytes, ctype: str) -> None:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_GET(self):                      # noqa: N802
                path = self.path.split("?")[0].rstrip("/") or "/"
                if path in ("/", "/index.html"):
                    self._send(_PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/state.json":
                    self._send(json.dumps(provider()).encode(), "application/json")
                elif path == "/healthz":
                    self._send(b"ok", "text/plain")
                elif path == "/metrics":
                    self._send(_prom(provider()).encode(), "text/plain; version=0.0.4")
                else:
                    self.send_error(404)

        return Handler

    def close(self) -> None:
        try:
            self.httpd.shutdown()
            self.httpd.server_close()
        except Exception:
            pass


def _prom(s: dict) -> str:
    rows = [
        ("conveyor_objects_total", "counter", s.get("count_total")),
        ("conveyor_throughput_per_minute", "gauge", s.get("throughput_per_min")),
        ("conveyor_belt_speed_mm_s", "gauge", s.get("belt_mm_s")),
        ("conveyor_belt_speed_px_s", "gauge", s.get("belt_px_s")),
        ("conveyor_belt_confidence", "gauge", s.get("belt_conf")),
        ("conveyor_belt_stopped", "gauge", int(bool(s.get("belt_stopped")))),
        ("conveyor_object_speed_mm_s", "gauge", s.get("object_speed_mm_s")),
        ("conveyor_object_slip_percent", "gauge", s.get("slip_pct")),
        ("conveyor_objects_on_belt", "gauge", s.get("objects_on_belt")),
        ("conveyor_pipeline_fps", "gauge", s.get("proc_fps")),
        ("conveyor_latency_ms", "gauge", s.get("latency_ms")),
    ]
    out = []
    for name, kind, val in rows:
        if val is None:
            continue
        out.append(f"# TYPE {name} {kind}\n{name} {val}")
    return "\n".join(out) + "\n"
