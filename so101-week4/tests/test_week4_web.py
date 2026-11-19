"""Week 4: controller selection in the web dashboard (offline backend, 4x sim speed)."""
import time

import pytest
from fastapi.testclient import TestClient

from src.web.server import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(fps=10, speed=4.0, layout="A")
    with TestClient(app) as c:
        yield c


def wait_idle(c, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = c.get("/api/status").json()
        if not s["busy"]:
            return s
        time.sleep(0.2)
    raise TimeoutError


def run(c, layout, instruction, controller):
    assert c.post("/api/layout", json={"layout": layout}).status_code == 202
    wait_idle(c)
    r = c.post("/api/command", json={"instruction": instruction, "backend": "offline", "controller": controller})
    assert r.status_code == 202, r.text
    return wait_idle(c)["last_result"]


def test_page_has_controller_selector(client):
    html = client.get("/").text
    for v in ("mujoco", "real-sim", "real-dry-run"):
        assert f'value="{v}"' in html


def test_unknown_controller_rejected(client):
    r = client.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline",
                                          "controller": "real-hardware"})
    assert r.status_code == 400


def test_real_stack_controller_from_web(client):
    res = run(client, "A", "초록 굿즈 뽑아줘.", "real-sim")
    assert res["outcome"] == "completed" and res["success"], res["message"]
    assert res["verification"]["observed_cell"] == "C3"


def test_real_dry_run_from_web_moves_nothing(client):
    res = run(client, "A", "빨간 굿즈 뽑아줘.", "real-dry-run")
    assert res["outcome"] == "dry_run" and not res["success"] and not res["executed"]
    assert res["user"]["kind"] == "dry_run"


def test_default_controller_unchanged(client):
    res = run(client, "B", "파란 굿즈 뽑아줘.", "mujoco")
    assert res["outcome"] == "completed"


# ------------------------------------------------------------------ controller report, stop, hardware panel
def test_hardware_panel_is_blocked_and_read_only(client):
    h = client.get("/api/hardware").json()
    assert h["status"] == "BLOCKED" and h["web_can_drive_hardware"] is False
    assert h["joint_map"]["verified"] is False and h["blockers"]


def test_controller_report_real_stack(client):
    run(client, "A", "파란 굿즈 뽑아줘.", "real-sim")
    info = client.get("/api/status").json()["controller_info"]
    assert info["controller"] == "real_so101" and info["mode"] == "hardware" and info["bus"] == "SimSO101Bus"
    assert info["preflight"]["ok"] is True and info["stop_supported"] is True
    assert info["plan"]["waypoints"] > 10 and info["plan"]["safety_problems"] == []
    assert info["motion"]["commands_sent"] > 100 and info["response"]["moved"] is True
    grip = [r for r in info["checks"] if r["check"].startswith("그리퍼")]
    assert [r["stage"] for r in grip] == ["grasp", "lift", "transport"] and all(r["ok"] for r in grip)
    assert info["limits"]["pose_tolerance_mm"] == 15.0


def test_controller_report_dry_run_and_mujoco(client):
    run(client, "A", "빨간 굿즈 뽑아줘.", "real-dry-run")
    info = client.get("/api/status").json()["controller_info"]
    assert info["response"]["dry_run"] is True and info["response"]["moved"] is False
    assert info["checks"] == [] and info["bus"] is None and info["preflight"]["ok"] is False
    run(client, "A", "초록 굿즈 뽑아줘.", "mujoco")
    info = client.get("/api/status").json()["controller_info"]
    assert info["controller"] == "mujoco" and info["stop_supported"] is False and "preflight" not in info
    assert [r["check"] for r in info["checks"]] == ["도착 자세 오차", "집은 물체 확인", "들어 올린 높이", "운반 중 유지", "도착 자세 오차"]
    assert all(r["ok"] for r in info["checks"])


def test_stop_rules(client):
    wait_idle(client)
    r = client.post("/api/stop")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "idle"
    assert client.post("/api/layout", json={"layout": "A"}).status_code == 202
    wait_idle(client)
    client.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline", "controller": "mujoco"})
    r = client.post("/api/stop")
    assert r.status_code == 409 and r.json()["detail"]["code"] in ("stop_unsupported", "idle")
    wait_idle(client)


def test_emergency_stop_from_web(client):
    assert client.post("/api/layout", json={"layout": "A"}).status_code == 202
    wait_idle(client)
    assert client.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline",
                                             "controller": "real-sim"}).status_code == 202
    t0 = time.time()
    while client.get("/api/status").json()["stage"] in (None, "") and time.time() - t0 < 60:
        time.sleep(0.05)                                           # wait until the arm is moving
    r = client.post("/api/stop")
    assert r.status_code == 200 and r.json()["ok"]
    s = wait_idle(client)
    res = s["last_result"]
    assert res["outcome"] == "failed" and not res["success"]
    assert s["controller_info"]["response"]["failed_stage"] == "aborted"
    assert s["stop_latched"] is not None
    # latched: no new command / layout / reset until cleared
    for url, body in (("/api/command", {"instruction": "빨간 굿즈 뽑아줘.", "backend": "offline"}),
                      ("/api/layout", {"layout": "B"}), ("/api/reset", None)):
        r = client.post(url, json=body) if body else client.post(url)
        assert r.status_code == 409 and r.json()["detail"]["code"] == "stopped"
    assert client.post("/api/stop/clear").status_code == 200
    assert client.get("/api/status").json()["stop_latched"] is None
    assert client.post("/api/reset").status_code == 202
    wait_idle(client)


def test_check_rows_unit():
    from src.web.controller_report import check_rows
    rows = check_rows([{"stage": "grasp", "event": "gripper_check", "gripper_rad": -0.1, "empty_threshold_rad": 0.05},
                       {"stage": "approach", "event": "pose_check", "ee_error_mm": 4.2},
                       {"stage": "transport", "event": "aborted", "detail": "stop"},
                       {"stage": "planning", "event": "plan_validated"}])
    assert [r["ok"] for r in rows] == [False, True, False]
