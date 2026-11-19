"""Choosing between same-colour candidates: location words in the request + candidate click (web)."""
import time

import pytest

from src.agent.dispense import decide
from src.agent.location import parse_location
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.vision.object_detector import Detection
from src.vision.request_perception import PerceptionResult, parse_request_offline


@pytest.mark.parametrize("text,loc", [
    ("A1의 파란 굿즈 뽑아줘", {"col": "A", "row": 1}),
    ("c1 파란 굿즈 줘", {"col": "C", "row": 1}),
    ("왼쪽 위 파란 굿즈 줘", {"col": "A", "row": 1}),
    ("맨 위 오른쪽 파란 굿즈", {"col": "C", "row": 1}),
    ("왼쪽 가운데 빨간 굿즈 줘", {"col": "A", "row": 2}),
    ("가운데 초록 상자 가져다줘", {"col": "B", "row": 2}),
    ("오른쪽에 있는 파란 굿즈 줘", {"col": "C"}),
    ("아래쪽 빨간 굿즈 줘", {"row": 3}),
    ("파란 굿즈 뽑아줘.", None), ("빨간 굿즈 하나 줘.", None), ("초록색 상자 가져다줘.", None),
])
def test_parse_location(text, loc):
    got = parse_location(text)
    assert (None if got is None else {k: v for k, v in got.items() if k != "text"}) == loc


def det(color, cell):
    return Detection(f"{color} cube", color, cell, tuple(G.cell_center(cell)[:2]), [0, 0, 1, 1])


TWO_BLUE = [det("blue", "C1"), det("red", "B2"), det("blue", "A1")]


@pytest.mark.parametrize("text,code,cell", [
    ("파란 굿즈 뽑아줘.", "ambiguous", None),
    ("A1의 파란 굿즈 뽑아줘.", "ok", "A1"),
    ("왼쪽 위 파란 굿즈 줘", "ok", "A1"),
    ("오른쪽 파란 굿즈 줘", "ok", "C1"),
    ("위쪽 파란 굿즈 줘", "ambiguous", None),          # both blue cubes are in the top row
    ("B2의 파란 굿즈 줘", "not_found", None),           # red is there, not blue
])
def test_decide_with_location(text, code, cell):
    d = decide(PerceptionResult(TWO_BLUE, parse_request_offline(text), "t"), lambda c: (True, "ok"))
    assert d.code == code
    assert (d.request.source_cell if d.request else None) == cell


def test_location_overrules_model_ambiguity_only_when_resolved():
    from src.vision.request_perception import RequestReading
    r = RequestReading("dispense", "blue", "ambiguous", "", [0, 2], "gemini", location={"col": "A", "row": 1})
    assert decide(PerceptionResult(TWO_BLUE, r, "t"), lambda c: (True, "ok")).code == "ok"
    r.location = None
    assert decide(PerceptionResult(TWO_BLUE, r, "t"), lambda c: (True, "ok")).code == "ambiguous"


def test_clarify_message_offers_choice():
    from src.agent.factory import build_mock_agent

    class P:
        name = "t"

        def perceive(self, *_):
            return PerceptionResult(TWO_BLUE, parse_request_offline("파란 굿즈 뽑아줘."), "t")
    world = {"blue_box": [0.27, 0.07, 0.015], "blue_box_2": [0.27, -0.07, 0.015], "red_box": [0.2, 0.0, 0.015]}
    agent, _ = build_mock_agent(P(), world, G, log=lambda *_: None)
    u = agent.run("파란 굿즈 뽑아줘.").user
    assert u["candidates"] == ["A1", "C1"] and u["color_ko"] == "파란"
    assert u["hint"] == "아래 후보를 누르거나 'A1의 파란 굿즈 뽑아줘'처럼 위치를 함께 말씀해 주세요."


# ------------------------------------------------------------------ real MuJoCo: layout E2 (blue A1 + blue C1)
@pytest.mark.parametrize("text,picked,left_alone", [
    ("A1의 파란 굿즈 뽑아줘.", "blue_box", "blue_box_2"),
    ("오른쪽 위 파란 굿즈 줘", "blue_box_2", "blue_box"),
])
def test_follow_up_moves_the_chosen_cube(env, text, picked, left_alone):
    from src.agent.factory import build_sim_agent
    from src.simulation.layouts import apply_layout
    apply_layout(env, "E2")
    other_before = env.object_state(left_alone).position.copy()
    r = build_sim_agent(env, backend="opencv", log=lambda *_: None, save_artifacts=False).run(text)
    assert r.success, r.message
    assert env.object_state(picked).grid_cell == "C3"
    assert abs(env.object_state(left_alone).position - other_before).max() < 0.005


def test_web_clarify_then_pick(monkeypatch):
    """Ambiguous request -> AWAITING_USER, then the follow-up a candidate click sends -> success."""
    from fastapi.testclient import TestClient

    from src.web.server import create_app

    def wait(c):
        for _ in range(600):
            s = c.get("/api/status").json()
            if not s["busy"]:
                return s
            time.sleep(0.2)
        raise TimeoutError

    with TestClient(create_app(fps=10, speed=4.0, layout="E2")) as c:
        wait(c)
        c.post("/api/command", json={"instruction": "파란 굿즈 뽑아줘.", "backend": "offline"})
        s = wait(c)
        u = s["last_result"]["user"]
        assert u["kind"] == "clarify" and u["candidates"] == ["A1", "C1"] and s["state"] == "AWAITING_USER"
        assert not s["last_result"]["executed"]
        # what the [A1] button sends
        c.post("/api/command", json={"instruction": f"A1의 {u['color_ko']} 굿즈 뽑아줘.", "backend": "offline"})
        s = wait(c)
        assert s["last_result"]["success"], s["last_result"]["user"]
        assert s["last_result"]["user"]["message"] == "파란 굿즈를 배출구로 옮겼습니다."
        assert s["last_decision"]["request"]["source_cell"] == "A1"
