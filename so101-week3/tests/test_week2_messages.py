"""User-facing messages: success / clarify / rejected / robot failure / Gemini 429 / recognition failure /
busy. Gemini is never called: the 429 is simulated with the server's real error text."""
import time
from types import SimpleNamespace

import pytest

from src.agent.dispense import join_korean
from src.agent.factory import build_mock_agent
from src.agent.gemini_client import GeminiUnavailable, generate
from src.agent.user_messages import (MSG_BUSY, MSG_GRASP, MSG_RATE_LIMIT, MSG_RECOGNITION, build_user_message,
                                     format_wait)
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.vision.object_detector import Detection
from src.vision.request_perception import PerceptionFormatError, PerceptionResult, RequestReading

# Real shape of the error google-genai raises for the free-tier daily limit (shortened, same fields)
DAILY_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'You exceeded your current quota ... "
             "limit: 20, model: gemini-robotics-er-2-preview ... Please retry in 49m40.995709925s.', "
             "'status': 'RESOURCE_EXHAUSTED', 'details': [{'@type': 'type.googleapis.com/google.rpc.QuotaFailure', "
             "'violations': [{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', 'quotaValue': '20'}]}, "
             "{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '2980s'}]}}")
NO_DELAY_429 = "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'status': 'RESOURCE_EXHAUSTED'}}"
DEV_WORDS = ("RESOURCE_EXHAUSTED", "429", "quota", "Traceback", "{", "GeminiUnavailable")


class RaisingClient:
    def __init__(self, text):
        self.models, self.text, self.calls = self, text, 0

    def generate_content(self, **_):
        self.calls += 1
        raise RuntimeError(self.text)


def assert_user_clean(u):
    for field in ("title", "message", "hint"):
        for w in DEV_WORDS:
            assert w not in (u.get(field) or ""), (field, w, u)


# ------------------------------------------------------------------ Gemini error classification
def test_daily_429_classified_and_not_retried():
    c = RaisingClient(DAILY_429)
    with pytest.raises(GeminiUnavailable) as ei:
        generate(c, "x")
    e = ei.value
    assert (e.kind, e.scope, e.retry_after_s) == ("rate_limit", "daily", 2980.0)
    assert c.calls == 1                                    # daily limit: fail fast, no waiting / hammering


def test_429_without_retry_delay_has_no_time():
    t = time.time()
    c = RaisingClient(NO_DELAY_429)
    with pytest.raises(GeminiUnavailable) as ei:
        generate(c, "x", retries=0)
    assert ei.value.kind == "rate_limit" and ei.value.retry_after_s is None
    assert time.time() - t < 5


def test_other_api_error_is_unavailable():
    with pytest.raises(GeminiUnavailable) as ei:
        generate(RaisingClient("403 PERMISSION_DENIED api key invalid"), "x", retries=0)
    assert ei.value.kind == "unavailable"


def test_format_wait():
    assert format_wait(2980) == "약 50분" and format_wait(45) == "약 45초" and format_wait(5400) == "약 1시간 30분"


@pytest.mark.parametrize("items,text", [(["A1", "C1"], "A1과 C1"), (["B2", "C1"], "B2와 C1"),
                                        (["A1", "B1", "C1"], "A1, B1, C1")])
def test_korean_particle(items, text):
    assert join_korean(items) == text


# ------------------------------------------------------------------ agent results -> user messages (mock robot)
def det(color, cell=None, xy=None):
    xy = xy or tuple(G.cell_center(cell)[:2])
    return Detection(f"{color} cube", color, G.world_to_cell(*xy), (float(xy[0]), float(xy[1])), [0, 0, 1, 1])


def perc(dets, color, status="ok"):
    return PerceptionResult(dets, RequestReading("dispense", color, status, "", [], "t"), "t")


WORLD = {"red_box": [0.20, 0.07, 0.015], "blue_box": [0.27, 0.0, 0.015], "green_box": [0.20, -0.07, 0.015],
         "blue_box_2": [0.27, -0.07, 0.015]}
SCENE_A = [det("red", "A2"), det("blue", "B1"), det("green", "C2")]


class Perceiver:
    name = "test"

    def __init__(self, outcome):
        self.outcome, self.calls = outcome, 0

    def perceive(self, rgb, camera, instruction):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def run(outcome, script=None):
    p = Perceiver(outcome)
    agent, ctl = build_mock_agent(p, WORLD, G, log=lambda *_: None, script=script)
    r = agent.run("요청")
    return r, ctl, p


def test_success_message():
    r, _, _ = run(perc(SCENE_A, "blue"))
    assert r.user["kind"] == "success" and r.user["message"] == "파란 굿즈를 배출구로 옮겼습니다."


def test_e1_not_found_message():
    r, ctl, _ = run(perc(SCENE_A, "yellow"))
    assert r.user["kind"] == "rejected"
    assert r.user["message"] == "요청하신 노란 굿즈를 찾을 수 없습니다. 다른 굿즈를 선택해 주세요."
    assert ctl.calls == []                                   # robot never moved


def test_e2_ambiguous_message_lists_real_cells():
    r, ctl, _ = run(perc([det("blue", "C1"), det("red", "B2"), det("blue", "A1")], "blue"))
    u = r.user
    assert u["kind"] == "clarify" and u["candidates"] == ["A1", "C1"]
    assert u["message"] == "파란 굿즈가 2개 발견되었습니다. A1과 C1 중 어떤 굿즈를 원하시나요?"
    assert r.state_path[-1] == "AWAITING_USER" and ctl.calls == []


def test_e3_out_of_workspace_message():
    r, ctl, _ = run(perc([det("green", xy=(0.20, 0.165))], "green"))
    assert r.user["message"] == "요청하신 굿즈가 로봇의 작업 범위 밖에 있어 이동할 수 없습니다."
    assert ctl.calls == []


def test_e4_grasp_failure_message():
    r, _, _ = run(perc(SCENE_A, "blue"), script=[("grasp", "grasp failed: nothing held between both jaws")] * 3)
    u = r.user
    assert u["kind"] == "failed" and u["message"] == MSG_GRASP
    assert u["failed_stage"] == "grasp" and u["failed_stage_ko"] == "집기" and u["attempts"] == 3
    assert_user_clean(u)


def test_gemini_429_message():
    """Simulated daily-limit 429: API error type, real server wait time, no fake detections, no retry,
    robot untouched, developer text kept out of the user message."""
    err = GeminiUnavailable("Gemini call failed: " + DAILY_429, kind="rate_limit", scope="daily",
                            retry_after_s=2980.0)
    r, ctl, p = run(err)
    u = r.user
    assert u["kind"] == "api_error" and u["message"] == MSG_RATE_LIMIT
    assert u["hint"] == "서버 안내 기준 약 50분 후 다시 사용할 수 있습니다."
    assert r.error["type"] == "api_rate_limit" and "RESOURCE_EXHAUSTED" in r.error["detail"]  # kept for devs
    assert r.perception == [] and not r.executed and ctl.calls == []
    assert p.calls == 1                                      # no pointless re-capture after a 429
    assert_user_clean(u)


def test_gemini_429_without_server_time_shows_no_time():
    r, _, _ = run(GeminiUnavailable("Gemini call failed: " + NO_DELAY_429, kind="rate_limit"))
    assert r.user["kind"] == "api_error" and r.user["hint"] is None


def test_recognition_failure_message():
    r, ctl, p = run(PerceptionFormatError("model did not call report_scene"))
    assert r.user["kind"] == "recognition_error" and r.user["message"] == MSG_RECOGNITION
    assert p.calls == 2 and ctl.calls == []                 # re-captured once, then stopped


def test_api_down_is_not_a_recognition_failure():
    r, _, _ = run(GeminiUnavailable("Gemini call failed: connection reset", kind="unavailable"))
    assert r.user["kind"] == "api_error" and "연결하지 못했습니다" in r.user["message"]


def test_build_user_message_for_system_error():
    u = build_user_message({"outcome": "error", "executed": False, "message": "Traceback ... KeyError"})
    assert u["kind"] == "system_error"
    assert_user_clean(u)


# ------------------------------------------------------------------ web: busy + 429 end to end (no API)
def test_web_messages(monkeypatch):
    from fastapi.testclient import TestClient

    import src.agent.factory as factory
    from src.web.server import create_app

    real_build = factory.build_sim_agent
    raise_429 = {"on": False}

    def build(*a, **k):
        agent = real_build(*a, **k)
        if raise_429["on"]:
            agent.perceiver = Perceiver(GeminiUnavailable("Gemini call failed: " + DAILY_429, kind="rate_limit",
                                                          scope="daily", retry_after_s=2980.0))
        return agent
    monkeypatch.setattr(factory, "build_sim_agent", build)

    def wait(c):
        for _ in range(600):
            s = c.get("/api/status").json()
            if not s["busy"]:
                return s
            time.sleep(0.2)
        raise TimeoutError

    with TestClient(create_app(fps=10, speed=4.0)) as c:
        # busy -> Korean 409 message
        assert c.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline"}).status_code == 202
        r = c.post("/api/command", json={"instruction": "빨간 굿즈 하나 줘.", "backend": "offline"})
        assert r.status_code == 409 and r.json()["detail"]["message"] == MSG_BUSY
        s = wait(c)
        assert s["last_result"]["user"]["message"] == "파란 굿즈를 배출구로 옮겼습니다."
        # simulated 429 through the real web path
        c.post("/api/reset")
        wait(c)
        raise_429["on"] = True
        assert c.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline"}).status_code == 202
        s = wait(c)
        u = s["last_result"]["user"]
        assert u["kind"] == "api_error" and u["message"] == MSG_RATE_LIMIT
        assert s["last_result"]["error_type"] == "api_rate_limit"
        assert s["last_perception"] is None                 # no stale / fake detections on screen
        assert_user_clean(u)
