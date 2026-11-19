"""Live end-to-end check against a RUNNING web server (not part of pytest).

  python -m src.web --port 8765          (terminal 1)
  python -m tests.web_e2e_check --port 8765 [--backend offline|gemini] [--save outputs/web_check]

Checks: page + static load, MJPEG stream delivers frames (fps measured), WebSocket events from the
real agent, frames change while the robot moves, success at the outlet, duplicate-command
rejection (409), refusal without motion, layout/reset only when idle, next command after reset.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import httpx
import websockets


class Mjpeg(threading.Thread):
    """Reads multipart JPEG frames from /stream.mjpg and records (time, sha1, bytes)."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.frames, self.stop = url, [], threading.Event()

    def run(self):
        with httpx.stream("GET", self.url, timeout=None) as r:
            buf = b""
            for chunk in r.iter_bytes():
                buf += chunk
                while True:
                    s = buf.find(b"\xff\xd8")
                    e = buf.find(b"\xff\xd9", s + 2)
                    if s < 0 or e < 0:
                        break
                    jpg = buf[s:e + 2]
                    buf = buf[e + 2:]
                    self.frames.append((time.time(), hashlib.sha1(jpg).hexdigest(), jpg))
                if self.stop.is_set():
                    return


async def ws_collect(url, events, stop):
    async with websockets.connect(url, max_size=None) as ws:
        while not stop.is_set():
            try:
                msg = await asyncio.wait_for(ws.recv(), 0.5)
            except asyncio.TimeoutError:
                continue
            events.append(json.loads(msg))


def start_ws(url, events, stop):
    t = threading.Thread(target=lambda: asyncio.run(ws_collect(url, events, stop)), daemon=True)
    t.start()
    return t


def wait_idle(base, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = httpx.get(base + "/api/status").json()
        if not s["busy"]:
            return s
        time.sleep(0.5)
    raise TimeoutError("server stayed busy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--backend", default="offline")
    ap.add_argument("--save", default="outputs/web_check")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    out = Path(a.save)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    def check(name, ok, detail=""):
        report[name] = {"pass": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)

    # 1. page + static
    page = httpx.get(base + "/")
    js = httpx.get(base + "/static/app.js")
    css = httpx.get(base + "/static/style.css")
    check("1_page_loads", page.status_code == 200 and "PickAgent" in page.text and js.status_code == 200
          and css.status_code == 200, f"html {len(page.text)}B, js {len(js.text)}B, css {len(css.text)}B")

    events, stop = [], threading.Event()
    start_ws(base.replace("http", "ws") + "/ws", events, stop)
    mj = Mjpeg(base + "/stream.mjpg")
    mj.start()
    time.sleep(3)
    idle = [f for f in mj.frames]
    fps_idle = (len(idle) - 1) / (idle[-1][0] - idle[0][0]) if len(idle) > 2 else 0
    check("2_live_stream", len(idle) >= 20, f"{len(idle)} frames in ~3 s idle -> {fps_idle:.1f} fps")
    (out / "idle.jpg").write_bytes(idle[-1][2])

    # set layout A (only when idle)
    r = httpx.post(base + "/api/layout", json={"layout": "A"})
    wait_idle(base)
    check("layout_change_when_idle", r.status_code == 202, f"HTTP {r.status_code}")

    # 3+4+5+6: real command
    n0 = len(mj.frames)
    ev0 = len(events)
    r = httpx.post(base + "/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": a.backend})
    check("3_command_accepted", r.status_code == 202, f"HTTP {r.status_code} {r.text[:80]}")
    time.sleep(0.3)
    dup = httpx.post(base + "/api/command", json={"instruction": "빨간 굿즈 하나 줘.", "backend": a.backend})
    lay = httpx.post(base + "/api/layout", json={"layout": "B"})
    rst = httpx.post(base + "/api/reset")
    check("9_duplicate_command_rejected", dup.status_code == 409, f"HTTP {dup.status_code}")
    check("layout_and_reset_blocked_while_busy", lay.status_code == 409 and rst.status_code == 409,
          f"layout {lay.status_code}, reset {rst.status_code}")
    t0 = time.time()
    st = wait_idle(base)
    run_frames = mj.frames[n0:]
    uniq = len({h for _, _, h in [(f[0], 0, f[1]) for f in run_frames]})
    dur = run_frames[-1][0] - run_frames[0][0] if len(run_frames) > 1 else 0
    check("4_frames_change_while_moving", uniq > 0.8 * len(run_frames) and len(run_frames) > 100,
          f"{len(run_frames)} frames / {dur:.1f} s = {len(run_frames)/max(dur,1e-6):.1f} fps, {uniq} distinct")
    for k, i in enumerate((0.15, 0.35, 0.55, 0.75, 0.95)):
        (out / f"run_{k}_{int(i*100)}pct.jpg").write_bytes(run_frames[int(i * (len(run_frames) - 1))][2])
    evs = events[ev0:]
    kinds = [e["kind"] for e in evs]
    states = [e["data"]["state"] for e in evs if e["kind"] == "state"]
    stages = [e["data"]["stage"] for e in evs if e["kind"] == "stage" and e["data"]["stage"]]
    perc = next((e["data"] for e in evs if e["kind"] == "perception"), None)
    check("5_detection_and_state_events", perc is not None and "PERCEPTION" in states and "EXECUTING" in states,
          f"states {states}; detections {[(d['color'], d['grid_cell']) for d in (perc or {}).get('detections', [])]}")
    stage_seq = [s for i, s in enumerate(stages) if i == 0 or stages[i - 1] != s]
    check("stage_events_from_controller", {"Approaching", "Grasping", "Lifting", "Transporting", "Placing",
                                           "Returning Home"} <= set(stages), f"{stage_seq}")
    fin = next((e["data"] for e in reversed(evs) if e["kind"] == "final"), {})
    ver = fin.get("verification") or {}
    check("6_outlet_success", fin.get("success") and ver.get("observed_cell") == "C3",
          f"{fin.get('message')} | checks {ver.get('checks')}")
    report["run1_timing_s"] = round(time.time() - t0, 1)

    # 7: refusal -> robot must not move
    n1 = len(mj.frames)
    time.sleep(1)
    r = httpx.post(base + "/api/command", json={"instruction": "노란 굿즈 뽑아줘.", "backend": a.backend})
    ev1 = len(events)
    wait_idle(base)
    evs = events[ev1 - 3:]
    fin = next((e["data"] for e in reversed(evs) if e["kind"] == "final"), {})
    stages = [e for e in evs if e["kind"] == "stage" and e["data"]["stage"]]
    check("7_refusal_blocks_motion", fin.get("outcome") == "rejected" and not fin.get("executed") and not stages,
          f"{fin.get('outcome')}: {fin.get('message')} | motion stage events: {len(stages)}")
    (out / "refusal.jpg").write_bytes(mj.frames[-1][2])

    # 8: reset then next command (layout B, red)
    r1 = httpx.post(base + "/api/layout", json={"layout": "B"})
    wait_idle(base)
    r2 = httpx.post(base + "/api/reset")
    wait_idle(base)
    ev2 = len(events)
    r3 = httpx.post(base + "/api/command", json={"instruction": "빨간 굿즈 하나 줘.", "backend": a.backend})
    wait_idle(base)
    fin = next((e["data"] for e in reversed(events[ev2:]) if e["kind"] == "final"), {})
    check("8_reset_then_next_command", r1.status_code == r2.status_code == r3.status_code == 202 and fin.get("success"),
          f"{fin.get('message')}")
    (out / "after_second.jpg").write_bytes(mj.frames[-1][2])

    st = httpx.get(base + "/api/status").json()
    report["stats"] = st["stats"]
    stop.set()
    mj.stop.set()
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    n_pass = sum(1 for v in report.values() if isinstance(v, dict) and v.get("pass"))
    n_all = sum(1 for v in report.values() if isinstance(v, dict) and "pass" in v)
    print(f"\n{n_pass}/{n_all} checks passed; stats {st['stats']}")
    return 0 if n_pass == n_all else 1


if __name__ == "__main__":
    sys.exit(main())
