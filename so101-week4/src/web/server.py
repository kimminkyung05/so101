"""PickAgent web server (FastAPI).

  GET  /                 dashboard (static HTML/JS/CSS)
  GET  /stream.mjpg      live MuJoCo camera (MJPEG, multipart/x-mixed-replace)
  GET  /api/frame.jpg    latest single frame
  GET  /api/status       snapshot (state, stage, busy, layout, fps, last perception/result)
  POST /api/command      {"instruction", "backend": "gemini"|"offline", "mode": "pipeline"|"fc"}
  POST /api/layout       {"layout": "A"|"B"|"E2"|"E3"}   (only when idle)
  POST /api/reset        re-apply the current layout      (only when idle)
  POST /api/camera       {"camera": "user_cam"|"top_cam"|"front_cam"}
  WS   /ws               live events: state, stage, perception, decision, execution, verification,
                         final, log, busy, scene, stats
The Gemini API key is only read on the server (.env); it is never sent to the browser.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import config
from src.simulation.layouts import LAYOUTS
from src.web.sim_worker import CAMERAS, Busy, EventBus, FrameBuffer, SimWorker, Stopped

STATIC = Path(__file__).parent / "static"
MAX_INSTRUCTION = 200


class CommandIn(BaseModel):
    instruction: str = Field(..., min_length=1, max_length=MAX_INSTRUCTION)
    backend: str = "gemini"
    mode: str = "pipeline"
    perception: str = "json"          # gemini: "json" | "function_call"
    depth: bool = True                # week 3: RGB-D pose
    multistep: bool = False           # week 3: move one blocking object first
    controller: str = "mujoco"        # week 4: mujoco | real-sim | real-dry-run


class LayoutIn(BaseModel):
    layout: str


class CameraIn(BaseModel):
    camera: str


def gemini_configured() -> bool:
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    return bool(os.environ.get("GEMINI_API_KEY"))


def create_app(*, fps: float = 15.0, speed: float = 1.0, layout: str = "A", camera: str = "user_cam") -> FastAPI:
    bus, frames = EventBus(), FrameBuffer()
    worker = SimWorker(bus, frames, fps=fps, speed=speed, layout=layout, camera=camera)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        config.OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
        worker.start()
        await asyncio.get_running_loop().run_in_executor(None, worker.ready.wait, 60)
        yield
        worker.stop()
        await asyncio.get_running_loop().run_in_executor(None, worker.join, 10)

    app = FastAPI(title="PickAgent", lifespan=lifespan)
    app.state.worker, app.state.bus, app.state.frames = worker, bus, frames
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    config.OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
    app.mount("/artifacts", StaticFiles(directory=config.OUTPUT_IMAGES), name="artifacts")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    async def status():
        return {**worker.snapshot(), "gemini_configured": gemini_configured(), "frame_id": frames.get()[0]}

    @app.get("/api/frame.jpg")
    async def frame():
        _, jpeg, _ = frames.get()
        if jpeg is None:
            raise HTTPException(503, "no frame yet")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/stream.mjpg")
    async def stream():
        async def gen():
            last = -1
            while not worker.stopping.is_set():
                fid, jpeg, _ = frames.get()
                if jpeg is not None and fid != last:
                    last = fid
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                           + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                await asyncio.sleep(0.01)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    def _busy(e):
        from src.agent.user_messages import MSG_BUSY
        raise HTTPException(409, {"code": "busy", "message": MSG_BUSY, "detail": str(e)})

    @app.post("/api/command", status_code=202)
    async def command(cmd: CommandIn):
        text = cmd.instruction.strip()
        if not text:
            raise HTTPException(400, "empty instruction")
        if cmd.backend not in ("gemini", "offline") or cmd.mode not in ("pipeline", "fc"):
            raise HTTPException(400, "backend must be gemini|offline, mode pipeline|fc")
        if cmd.perception not in ("json", "function_call"):
            raise HTTPException(400, "perception must be json|function_call")
        from src.agent.factory import CONTROLLERS
        if cmd.controller not in CONTROLLERS:
            raise HTTPException(400, f"controller must be one of {', '.join(CONTROLLERS)}")
        if cmd.mode == "fc" and cmd.backend != "gemini":
            raise HTTPException(400, "function calling mode needs the gemini backend")
        if cmd.backend == "gemini" and not gemini_configured():
            raise HTTPException(400, "GEMINI_API_KEY is not configured on the server; use offline")
        try:
            return worker.submit("command", instruction=text, backend=cmd.backend, mode=cmd.mode,
                                 perception=cmd.perception, depth=cmd.depth, multistep=cmd.multistep,
                                 controller=cmd.controller)
        except Busy as e:
            _busy(e)
        except Stopped as e:
            _stopped(e)

    # ---------------------------------------------------------------- week 4: stop / hardware
    def _stopped(e):
        raise HTTPException(409, {"code": "stopped", "message": "비상 정지 상태입니다. 로봇 상태를 확인한 뒤 '정지 해제'를 눌러 주세요.",
                                  "detail": str(e)})

    @app.post("/api/stop")
    async def stop():
        r = worker.request_stop()
        if not r["ok"]:
            raise HTTPException(409, r)
        return r

    @app.post("/api/stop/clear")
    async def stop_clear():
        r = worker.clear_stop()
        if not r["ok"]:
            raise HTTPException(409, r)
        return r

    hw_cache: dict = {}

    @app.get("/api/hardware")
    async def hardware(refresh: bool = False):
        from src.web.controller_report import hardware_status
        if refresh or "v" not in hw_cache:
            hw_cache["v"] = await asyncio.get_running_loop().run_in_executor(None, hardware_status)
        return hw_cache["v"]

    @app.post("/api/layout", status_code=202)
    async def layout(body: LayoutIn):
        from src.simulation.goods_scenes import SCENES
        if body.layout not in LAYOUTS and body.layout not in SCENES:
            raise HTTPException(400, f"unknown layout {body.layout}")
        try:
            return worker.submit("layout", layout=body.layout)
        except Busy as e:
            _busy(e)
        except Stopped as e:
            _stopped(e)

    @app.post("/api/reset", status_code=202)
    async def reset():
        try:
            return worker.submit("reset")
        except Busy as e:
            _busy(e)
        except Stopped as e:
            _stopped(e)

    @app.post("/api/camera")
    async def camera_(body: CameraIn):
        if body.camera not in CAMERAS:
            raise HTTPException(400, f"unknown camera {body.camera}")
        worker.set_camera(body.camera)
        return {"camera": body.camera}

    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue()
        history = bus.subscribe(asyncio.get_running_loop(), q)
        try:
            await sock.send_json({"kind": "hello", "data": {**worker.snapshot(),
                                                          "gemini_configured": gemini_configured()},
                                  "history": history[-80:]})
            while True:
                ev = await q.get()
                await sock.send_json(ev)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            bus.unsubscribe(q)

    return app
