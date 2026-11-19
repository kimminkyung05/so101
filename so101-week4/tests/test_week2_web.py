"""Web server (FastAPI) with the REAL agent + MuJoCo controller, offline backend, 4x sim speed.
The live MJPEG/WebSocket check against a running server is tests/web_e2e_check.py."""
import time

import pytest
from fastapi.testclient import TestClient

from src.web.server import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(fps=10, speed=4.0, layout="A")
    with TestClient(app) as c:
        yield c


def wait_idle(c, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = c.get("/api/status").json()
        if not s["busy"]:
            return s
        time.sleep(0.2)
    raise TimeoutError


def test_page_and_static(client):
    r = client.get("/")
    assert r.status_code == 200 and "PickAgent" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_frames_are_produced(client):
    f0 = client.get("/api/status").json()["frame_id"]
    time.sleep(1.0)
    f1 = client.get("/api/status").json()["frame_id"]
    assert f1 > f0
    r = client.get("/api/frame.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"


def test_command_runs_real_agent_and_blocks_duplicates(client):
    assert client.post("/api/layout", json={"layout": "A"}).status_code == 202
    wait_idle(client)
    f0 = client.get("/api/status").json()["frame_id"]
    r = client.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline"})
    assert r.status_code == 202
    assert client.post("/api/command", json={"instruction": "빨간 굿즈 하나 줘.", "backend": "offline"}).status_code == 409
    assert client.post("/api/reset").status_code == 409
    assert client.post("/api/layout", json={"layout": "B"}).status_code == 409
    s = wait_idle(client)
    res = s["last_result"]
    assert res["success"] and res["outcome"] == "completed"
    assert res["verification"]["observed_cell"] == "C3"
    assert s["last_perception"]["backend"] == "opencv"
    assert s["frame_id"] - f0 > 20                      # video kept flowing during execution


def test_refusal_does_not_move_robot(client):
    client.post("/api/reset")
    wait_idle(client)
    r = client.post("/api/command", json={"instruction": "노란 굿즈 뽑아줘.", "backend": "offline"})
    assert r.status_code == 202
    s = wait_idle(client)
    assert s["last_result"]["outcome"] == "rejected" and not s["last_result"]["executed"]


def test_slow_renderer_does_not_starve_physics():
    """Regression: with a 0.2 s render (slow/throttled GPU) physics must still track real time;
    only the frame rate drops. (Before the fix a render ran on every step -> sim ~0.02x.)"""
    from src.simulation.mujoco_env import MujocoEnv
    from src.web.sim_worker import EventBus, FrameBuffer, SimWorker
    w = SimWorker(EventBus(), FrameBuffer(), fps=15, speed=1.0)
    w.env = env = MujocoEnv()
    w._anchor, w._last_frame_wall, renders = None, 0.0, []
    w._render_publish = lambda: (renders.append(1), time.sleep(0.2))
    env.step_callbacks.append(w._on_step)
    t0, s0 = time.perf_counter(), env.data.time
    while time.perf_counter() - t0 < 2.0:
        env.step(13)
    wall, sim = time.perf_counter() - t0, env.data.time - s0
    env.close()
    assert sim / wall > 0.8, f"physics ran at {sim / wall:.2f}x real time"
    assert 3 <= len(renders) <= 12                         # ~4 fps with a 0.2 s renderer


@pytest.mark.parametrize("body,code", [
    ({"instruction": "", "backend": "offline"}, 422),
    ({"instruction": "x" * 201, "backend": "offline"}, 422),
    ({"instruction": "파란 굿즈", "backend": "cloud"}, 400),
    ({"instruction": "파란 굿즈", "backend": "offline", "mode": "fc"}, 400),
])
def test_invalid_commands(client, body, code):
    assert client.post("/api/command", json=body).status_code == code


def test_websocket_hello(client):
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["kind"] == "hello" and "state" in hello["data"]
        import os
        key = os.environ.get("GEMINI_API_KEY")                # loaded on the server side by create_app
        assert not key or key not in str(hello)               # the key value never leaves the server
        assert key is None or key not in client.get("/api/status").text
