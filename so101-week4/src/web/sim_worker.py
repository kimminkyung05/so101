"""Simulation thread for the web UI.

ONE thread owns the MujocoEnv, every MuJoCo renderer (OpenGL contexts are thread-bound) and runs
the agent. HTTP/WebSocket handlers never touch MuJoCo: they read the latest JPEG from FrameBuffer
and events from EventBus, so streaming and API calls cannot block each other.

Live video: a step callback paces physics to wall-clock time (speed x real time) and renders the
selected camera whenever 1/fps WALL seconds have passed. If the GPU is slower than the target,
the robot still moves at real speed and only the frame rate drops. Because the hook runs inside
the controller's own physics loop, every frame shows the real intermediate state of the task.
One renderer (640x480) is shared by the stream and perception: a second OpenGL context made
every frame pay a context switch on Windows.
While Gemini is thinking, PumpingPerceiver keeps stepping/rendering so the stream never freezes.
"""
from __future__ import annotations

import collections
import concurrent.futures
import queue
import threading
import time
import traceback

import cv2
import numpy as np

from src import config
from src.simulation.layouts import LAYOUTS, apply_layout

STAGE_LABELS = {
    "pre_grasp": "Approaching", "approach": "Approaching", "grasp": "Grasping", "lift": "Lifting",
    "transport": "Transporting", "place": "Placing", "release": "Placing",
    "retreat": "Returning Home", "home": "Returning Home", "safe_home": "Returning Home",
}
CAMERAS = ("user_cam", "top_cam", "front_cam")


class Busy(RuntimeError):
    pass


class Stopped(RuntimeError):
    """Week 4: an operator stop is latched; it must be cleared before the next job."""


class FrameBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.frame_id = 0
        self.sim_time = 0.0

    def set(self, jpeg: bytes, sim_time: float):
        with self._lock:
            self.jpeg, self.sim_time = jpeg, sim_time
            self.frame_id += 1

    def get(self):
        with self._lock:
            return self.frame_id, self.jpeg, self.sim_time


class EventBus:
    """Thread-safe fan-out from the sim thread to asyncio WebSocket clients."""

    def __init__(self, history: int = 300):
        self._lock = threading.Lock()
        self._subs: list = []
        self.history = collections.deque(maxlen=history)
        self._seq = 0

    def subscribe(self, loop, q):
        with self._lock:
            self._subs.append((loop, q))
            return list(self.history)

    def unsubscribe(self, q):
        with self._lock:
            self._subs = [(lp, qq) for lp, qq in self._subs if qq is not q]

    def publish(self, kind: str, payload=None):
        with self._lock:
            self._seq += 1
            ev = {"seq": self._seq, "t": round(time.time(), 3), "kind": kind, "data": payload}
            if kind not in ("stats",):
                self.history.append(ev)
            subs = list(self._subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except RuntimeError:          # loop closed
                pass


class PumpingPerceiver:
    """Runs the (network-bound) perceiver in a helper thread while the sim thread keeps
    stepping physics and rendering frames, so the live stream keeps flowing during Gemini calls."""

    def __init__(self, inner, worker: "SimWorker"):
        self.inner, self.worker = inner, worker
        self.name = getattr(inner, "name", "perceiver")
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="perceive")

    def perceive(self, rgb, camera, instruction):
        fut = self._pool.submit(self.inner.perceive, rgb, camera, instruction)
        while not fut.done():
            self.worker.env.step(self.worker.steps_per_frame)
        return fut.result()


class SimWorker(threading.Thread):
    def __init__(self, bus: EventBus, frames: FrameBuffer, *, fps: float = 15.0, speed: float = 1.0,
                 width: int = 640, height: int = 480, camera: str = "user_cam", layout: str = "A",
                 jpeg_quality: int = 80):
        super().__init__(name="sim-worker", daemon=True)
        self.bus, self.frames = bus, frames
        self.fps, self.speed, self.width, self.height = fps, speed, width, height
        self.camera, self.layout, self.jpeg_quality = camera, layout, jpeg_quality
        self.jobs: queue.Queue = queue.Queue()
        self._busy_lock = threading.Lock()
        self.busy = False
        self.ready = threading.Event()
        self.stopping = threading.Event()
        self.env = None
        self.client = None
        self.state = "IDLE"
        self.stage = None
        self.current_job: dict | None = None
        self.last_result: dict | None = None
        self.last_perception: dict | None = None
        self.last_decision: dict | None = None
        self.highlight: dict = {}
        self.stats = {"fps": 0.0, "render_ms": 0.0, "realtime_factor": 0.0}
        self._render_times = collections.deque(maxlen=60)
        self._frame_walls = collections.deque(maxlen=60)
        self._pinholes: dict = {}
        self._last_stats_pub = 0.0
        self.error: str | None = None
        # week 4: controller report (state / preflight / plan / runtime checks) and operator stop
        self.ctl_info: dict | None = None
        self.stop_latched: dict | None = None
        self._active_ctl = None

    # ------------------------------------------------------------------ public (any thread)
    @property
    def steps_per_frame(self) -> int:
        return max(1, int(round(1.0 / self.fps / config_timestep())))

    def submit(self, kind: str, **args) -> dict:
        with self._busy_lock:
            if self.stop_latched is not None:
                raise Stopped("operator stop is latched; inspect the robot and clear it first")
            if self.busy:
                raise Busy(f"robot is busy ({self.current_job['kind'] if self.current_job else 'job'})")
            self.busy = True
            job = {"kind": kind, "args": args, "id": f"{kind}-{int(time.time() * 1000)}"}
            self.current_job = job
        self.jobs.put(job)
        self.bus.publish("busy", {"busy": True, "job": job})
        return job

    def request_stop(self) -> dict:
        """Week 4 emergency stop (any thread). Only sets the controller's stop flag (threading.Event);
        the sim thread halts at the next control tick and holds the current pose. Latched until cleared."""
        with self._busy_lock:
            ctl = self._active_ctl
            if not self.busy or ctl is None:
                return {"ok": False, "code": "idle", "message": "실행 중인 작업이 없습니다."}
            if not hasattr(ctl, "request_stop"):
                return {"ok": False, "code": "stop_unsupported",
                        "message": "MuJoCo 컨트롤러는 비상 정지를 지원하지 않습니다. 실물 컨트롤러(실물 스택/Dry-run)에서만 동작합니다."}
            ctl.request_stop()
            self.stop_latched = {"t": time.strftime("%H:%M:%S"), "controller": getattr(ctl, "name", "?"),
                                 "stage": self.stage, "state": self.state}
        self.bus.publish("stop", {"latched": self.stop_latched})
        return {"ok": True, "latched": self.stop_latched}

    def clear_stop(self) -> dict:
        with self._busy_lock:
            if self.busy:
                return {"ok": False, "code": "busy", "message": "작업이 끝난 뒤 해제할 수 있습니다."}
            was, self.stop_latched = self.stop_latched, None
        self.bus.publish("stop", {"latched": None, "cleared": was})
        return {"ok": True, "cleared": was}

    def set_camera(self, cam: str):
        if cam not in CAMERAS:
            raise ValueError(f"unknown camera {cam}")
        self.camera = cam                       # read by the sim thread on the next frame

    def snapshot(self) -> dict:
        return {"busy": self.busy, "state": self.state, "stage": self.stage, "layout": self.layout,
                "layouts": all_scenes(), "camera": self.camera,
                "cameras": list(CAMERAS), "stats": dict(self.stats), "last_result": self.last_result,
                "last_perception": self.last_perception, "last_decision": self.last_decision,
                "layout_placements": _placements(self.layout), "outlet": config.OUTLET_CELL,
                "job": self.current_job, "error": self.error,
                "controller_info": self.ctl_info, "stop_latched": self.stop_latched}

    def stop(self):
        self.stopping.set()

    # ------------------------------------------------------------------ sim thread
    def run(self):
        try:
            self._build_env(self.layout)
            self._render_publish()
            self.ready.set()
            while not self.stopping.is_set():
                try:
                    job = self.jobs.get_nowait()
                except queue.Empty:
                    self.env.step(self.steps_per_frame)     # idle: keep physics + video alive
                    continue
                self._run_job(job)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            self.bus.publish("error", {"message": self.error, "trace": traceback.format_exc()})
            self.ready.set()
        finally:
            if self.env is not None:
                self.env.close()

    def _run_job(self, job):
        kind, args = job["kind"], job["args"]
        try:
            if kind == "command":
                self._run_command(**args)
            elif kind == "layout":
                self.layout = args["layout"]
                self._reset_scene(f"layout {self.layout}")
            elif kind == "reset":
                self._reset_scene("reset")
        except Exception as e:  # noqa: BLE001 - report, never kill the sim thread
            msg = f"{type(e).__name__}: {e}"
            from src.agent.user_messages import build_user_message
            self.last_result = {"outcome": "error", "success": False, "message": msg, "executed": False}
            self.last_result["user"] = build_user_message(self.last_result)
            self.bus.publish("result", self.last_result)
            self.bus.publish("log", {"line": traceback.format_exc()})
            self.state = "FAILED"
            self.bus.publish("state", {"state": "FAILED", "note": msg})
        finally:
            with self._busy_lock:
                self.busy = False
                self.current_job = None
                self._active_ctl = None
            self.stage = None
            self.bus.publish("busy", {"busy": False})
            self.bus.publish("stage", {"stage": None, "raw": None})

    def _build_env(self, name: str):
        """(Re)create the MuJoCo environment for a week-2 layout or a week-3 goods scene. Runs in the sim
        thread: the old env (and its OpenGL renderers) is closed here, the new one is created here."""
        from src.simulation.goods import make_env
        from src.simulation.goods_scenes import SCENES
        from src.simulation.mujoco_env import MujocoEnv
        if self.env is not None:
            self.env.close()
        if name in SCENES:
            self.env = make_env(list(SCENES[name].goods))
            self._env_kind = "goods"
        else:
            self.env = MujocoEnv()
            apply_layout(self.env, name)
            self._env_kind = "layout"
        self._env_scene = name
        self._pinholes = {}
        self._anchor = None
        self._last_frame_wall = 0.0
        self.env.step_callbacks.append(self._on_step)

    def _reset_scene(self, why: str):
        from src.simulation.goods_scenes import SCENES
        if self.layout in SCENES or getattr(self, "_env_kind", "layout") == "goods":
            self._build_env(self.layout)          # new model (different goods) -> rebuild
        else:
            apply_layout(self.env, self.layout)
        self.highlight, self.last_perception, self.last_decision, self.last_result = {}, None, None, None
        self.state, self.stage = "IDLE", None
        self.bus.publish("scene", {"layout": self.layout, "placements": _placements(self.layout), "why": why})
        self.bus.publish("state", {"state": "IDLE", "note": why})

    def _run_command(self, instruction: str, backend: str, mode: str, perception: str = "json",
                     depth: bool = True, multistep: bool = False, controller: str = "mujoco"):
        from src.agent.factory import build_sim_agent
        client = None
        if backend == "gemini":
            if self.client is None:
                from src.agent.gemini_client import make_client
                self.client = make_client()
            client = self.client
        run_id = time.strftime("web_%Y%m%d_%H%M%S")
        agent = build_sim_agent(self.env, backend="gemini" if backend == "gemini" else "opencv", client=client,
                                log=lambda s: self.bus.publish("log", {"line": s}), run_id=run_id,
                                perception_mode=perception, use_depth=depth, controller=controller)
        agent.multistep = multistep
        agent.perceiver = PumpingPerceiver(agent.perceiver, self)
        agent.on_event = self._agent_event
        # MujocoTaskController reports stages through its PickPlaceController; RealSO101Controller directly
        getattr(agent.controller, "pp", agent.controller).on_stage = self._on_stage_change
        self._trace_controller(agent.controller)
        # a new command starts from a clean slate: no stale detections / decision / result on screen
        self.highlight, self.last_perception, self.last_decision, self.last_result = {}, None, None, None
        self.bus.publish("command", {"instruction": instruction, "backend": backend, "mode": mode,
                                     "perception": perception, "depth": depth, "multistep": multistep,
                                     "controller": controller,
                                     "run_id": run_id})
        res = agent.run_function_calling(instruction) if mode == "fc" else agent.run(instruction)
        self.last_result = {"outcome": res.outcome, "success": res.success, "message": res.message,
                            "executed": res.executed, "attempts": res.attempts, "state_path": res.state_path,
                            "final_position": res.final_position, "timings": res.timings,
                            "failures": res.failures, "run_id": run_id,
                            "verification": res.verification, "tool_calls": res.tool_calls,
                            "error_type": (res.error or {}).get("type"), "user": res.user}
        self.bus.publish("final", self.last_result)
        self._publish_controller(agent.controller, phase="after")
        with self._busy_lock:
            self._active_ctl = None

    # ------------------------------------------------------------------ agent / controller hooks (sim thread)
    def _agent_event(self, kind, payload):
        if kind == "state":
            self.state = payload["state"]
        elif kind == "perception":
            arts = payload.get("artifacts", {})
            det_img = [v for k, v in arts.items() if k.endswith("_detection")]
            payload["detection_image"] = ("/artifacts/" + det_img[-1].replace("\\", "/").split("/")[-1]) if det_img else None
            self.last_perception = payload
        elif kind == "decision":
            self.last_decision = payload
            req = payload.get("request") or {}
            self.highlight = {"source": req.get("source_cell"), "target": req.get("target_cell")}
        self.bus.publish(kind, payload)

    # ------------------------------------------------------------------ week 4: controller report (sim thread)
    def _publish_controller(self, ctl, req=None, resp=None, phase="idle"):
        from src.web.controller_report import controller_report
        info = controller_report(ctl, req, resp, phase)
        if phase == "after" and self.ctl_info:          # keep the last task's plan / checks on screen
            for k in ("request", "response", "plan", "motion", "checks"):
                if k in self.ctl_info and k not in info:
                    info[k] = self.ctl_info[k]
        self.ctl_info = info
        self.bus.publish("controller", info)

    def _trace_controller(self, ctl):
        """Wrap execute() to publish the controller report before and after every task (same thread)."""
        with self._busy_lock:
            self._active_ctl = ctl
        orig = ctl.execute

        def traced(req):
            self._publish_controller(ctl, req, phase="executing")
            resp = orig(req)
            self._publish_controller(ctl, req, resp, phase="done")
            return resp
        ctl.execute = traced
        self._publish_controller(ctl, phase="ready")

    def _on_stage_change(self, raw):
        self.stage = STAGE_LABELS.get(raw, raw)
        self.bus.publish("stage", {"stage": self.stage, "raw": raw})

    # ------------------------------------------------------------------ frames + pacing (sim thread)
    def _on_step(self, env):
        sim_t = env.data.time
        now = time.perf_counter()
        if self._anchor is None or sim_t < self._anchor[1]:
            self._anchor = (now, sim_t)              # first step or after a reset
        wall0, sim0 = self._anchor
        behind = now - (wall0 + (sim_t - sim0) / self.speed)      # > 0: physics lags real time
        since = now - self._last_frame_wall
        # Render when a frame is due, but never starve physics: while physics is behind real time,
        # skip frames (it catches up in < 1 ms per step) - except one frame per 0.5 s to stay live.
        if since >= 1.0 / self.fps and (behind < 0.02 or since > 0.5):
            self._last_frame_wall = now
            self._render_publish()
        delay = wall0 + (sim_t - sim0) / self.speed - time.perf_counter()
        if delay > 0.002:
            time.sleep(delay)
        elif delay < -0.5:                           # far behind (e.g. GPU stall): re-anchor, don't burst
            self._anchor = (time.perf_counter(), sim_t)

    def _pinhole(self, cam):
        if cam not in self._pinholes:
            from src.vision.camera import SimCamera
            self._pinholes[cam] = SimCamera(self.env, cam, self.width, self.height).pinhole()
        return self._pinholes[cam]

    def _render_publish(self):
        t0 = time.perf_counter()
        cam = self.camera
        rgb = self.env.render(cam, self.height, self.width, fast=True)     # shared renderer
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self._draw_overlay(bgr, cam)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if ok:
            self.frames.set(buf.tobytes(), float(self.env.data.time))
        now = time.perf_counter()
        self._render_times.append((now - t0) * 1000)
        self._frame_walls.append(now)
        if now - self._last_stats_pub > 1.0 and len(self._frame_walls) > 2:
            span = self._frame_walls[-1] - self._frame_walls[0]
            self.stats = {"fps": round((len(self._frame_walls) - 1) / span, 1) if span > 0 else 0.0,
                          "render_ms": round(float(np.mean(self._render_times)), 1),
                          "sim_time": round(float(self.env.data.time), 2), "target_fps": self.fps,
                          "speed": self.speed}
            self._last_stats_pub = now
            self.bus.publish("stats", self.stats)

    def _draw_overlay(self, bgr, cam):
        """Grid cells, outlet and the current source/target projected into the live image."""
        grid = self.env.grid
        pin = self._pinhole(cam)
        h = grid.cell_size / 2
        from src.simulation.grid_mapping import ALL_CELLS
        for cell in ALL_CELLS:
            c = grid.cell_center(cell)
            try:
                pts = np.int32([pin.world_to_pixel([c[0] + dx, c[1] + dy, 0.001])
                                for dx, dy in ((h, h), (h, -h), (-h, -h), (-h, h))])
                lbl = pin.world_to_pixel([c[0] + 0.6 * h, c[1] + 0.75 * h, 0.001])
            except ValueError:
                continue
            color, thick = (90, 90, 90), 1
            if cell == config.OUTLET_CELL:
                color, thick = (40, 40, 40), 2
            if cell == self.highlight.get("source"):
                color, thick = (60, 200, 60), 3
            if cell == self.highlight.get("target") and self.highlight.get("source"):
                color, thick = (0, 170, 255), 3
            cv2.polylines(bgr, [pts], True, color, thick, cv2.LINE_AA)
            cv2.putText(bgr, cell, (int(lbl[0]), int(lbl[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (30, 30, 30), 1, cv2.LINE_AA)


def config_timestep() -> float:
    return 0.005    # so101.xml option timestep (checked in tests against the model)


def all_scenes() -> dict:
    """Week-2 layouts + week-3 goods scenes (name -> description) for the dashboard."""
    from src.simulation.goods_scenes import SCENES
    out = {k: f"[2주차] {v.description}" for k, v in LAYOUTS.items()}
    out.update({k: f"[3주차] {v.description}" for k, v in SCENES.items()})
    return out


def _placements(layout):
    from src.simulation.goods_scenes import SCENES
    from src.simulation.grid_mapping import DEFAULT_GRID
    out = {}
    if layout in SCENES:
        for g in SCENES[layout].goods:
            out[g.id] = {"cell": DEFAULT_GRID.world_to_cell(g.x, g.y) or "outside grid", "color": g.color,
                         "shape": g.shape, "stacked": bool(g.z is not None and g.z > 0.03)}
        return out
    for name, where in LAYOUTS[layout].placements.items():
        out[name] = where if isinstance(where, str) else "outside grid"
    return out
