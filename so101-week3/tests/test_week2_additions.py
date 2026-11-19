"""Week-2 additions: function-call perception, box checks, perception retry, wrong-object
verification and the wrong-pick diagnosis experiments."""
from types import SimpleNamespace

import pytest

from src.agent.factory import build_mock_agent
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.simulation.layouts import apply_layout
from src.vision.camera import SimCamera
from src.vision.object_detector import Detection
from src.vision.request_perception import (GeminiRequestPerceiver, PerceptionFormatError, PerceptionResult,
                                           RequestReading, check_box)


@pytest.mark.parametrize("box,ok", [
    ([100, 200, 300, 400], True), ([0, 0, 1000, 1000], True),
    ([100, 200, 300], False), ([100, 200, 1200, 400], False), ([-5, 0, 10, 10], False),
    ([300, 200, 100, 400], False), (["a", 1, 2, 3], False), ([True, 1, 2, 3], False), (None, False),
])
def test_check_box(box, ok):
    assert (check_box(box)[1] is None) == ok


class FCClient:
    """Fake genai client that answers with a report_scene function call."""

    def __init__(self, args=None, text=None):
        self.models, self.args, self.text, self.seen = self, args, text, []

    def generate_content(self, model, contents, config):
        self.seen.append(config)
        calls = [SimpleNamespace(name="report_scene", args=self.args)] if self.args is not None else []
        return SimpleNamespace(function_calls=calls, text=self.text)


def _box_for(env, body, pad=30):
    pin = SimCamera(env).pinhole()
    p = env.object_state(body).position
    u, v = pin.world_to_pixel([p[0], p[1], 0.03])
    return [int((v - pad) / pin.height * 1000), int((u - pad) / pin.width * 1000),
            int((v + pad) / pin.height * 1000), int((u + pad) / pin.width * 1000)]


def test_function_call_perception(env):
    apply_layout(env, "A")
    args = {"objects": [{"label": "blue cube", "color": "blue", "box_2d": _box_for(env, "blue_box")},
                        {"label": "red cube", "color": "red", "box_2d": [100, 200, 1300, 400]}],   # out of range
            "request": {"action": "dispense", "color": "blue", "status": "ok", "matching_indices": [0]}}
    client = FCClient(args)
    cam = SimCamera(env)
    res = GeminiRequestPerceiver(client, env.grid, mode="function_call").perceive(cam.capture(), cam.pinhole(),
                                                                                   "파란 굿즈 뽑아줘")
    cfg = client.seen[0]
    assert cfg.tools and cfg.tool_config.function_calling_config.mode == "ANY"     # model is forced to call
    assert res.mode == "function_call" and res.request.color == "blue"
    assert [d.grid_cell for d in res.detections] == ["B1"]
    assert len(res.rejected_boxes) == 1 and "out of range" in res.rejected_boxes[0]["error"]


def test_function_call_missing_is_an_error(env):
    cam = SimCamera(env)
    with pytest.raises(PerceptionFormatError):
        GeminiRequestPerceiver(FCClient(None, text="I see a blue cube"), env.grid,
                               mode="function_call").perceive(cam.capture(), cam.pinhole(), "x")


# ------------------------------------------------------------------ perception retry (mock controller)
def det(color, cell):
    xy = tuple(G.cell_center(cell)[:2])
    return Detection(f"{color} cube", color, cell, xy, [0, 0, 1, 1])


WORLD = {"red_box": [0.20, 0.07, 0.015], "blue_box": [0.27, 0.0, 0.015], "green_box": [0.20, -0.07, 0.015]}
GOOD = PerceptionResult([det("red", "A2"), det("blue", "B1"), det("green", "C2")],
                        RequestReading("dispense", "blue", "ok", "", [1], "test"), "test")


class Flaky:
    name = "flaky"

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    def perceive(self, rgb, camera, instruction):
        self.calls += 1
        o = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(o, Exception):
            raise o
        return o


def test_perception_retry_recovers():
    p = Flaky([RuntimeError("temporary API error"), GOOD])
    agent, _ = build_mock_agent(p, WORLD, G, log=lambda *_: None)
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.success and p.calls == 2
    assert r.failures[0]["stage"] == "perception"


def test_perception_retry_only_once():
    p = Flaky([RuntimeError("down")])
    agent, ctl = build_mock_agent(p, WORLD, G, log=lambda *_: None)
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.outcome == "failed" and not r.executed and p.calls == 2 and ctl.calls == []


def test_empty_detection_is_retried():
    empty = PerceptionResult([], RequestReading("dispense", "blue", "not_found", "", [], "t"), "t")
    p = Flaky([empty, GOOD])
    agent, _ = build_mock_agent(p, WORLD, G, log=lambda *_: None)
    assert agent.run("파란 굿즈 뽑아줘").success and p.calls == 2


def test_wrong_colour_delivered_fails_verification():
    """Detection labelled blue sits on the RED cube -> red is carried -> colour check fails."""
    wrong = PerceptionResult([det("blue", "A2"), det("red", "B1")],
                             RequestReading("dispense", "blue", "ok", "", [0], "t"), "t")
    agent, ctl = build_mock_agent(Flaky([wrong]), WORLD, G, log=lambda *_: None)
    r = agent.run("파란 굿즈 뽑아줘")
    assert not r.success
    assert r.verification["checks"]["delivered_requested_color"] is False
    assert ctl.calls[0].expected_sim_body == "red_box"


# ------------------------------------------------------------------ diagnosis experiments (MuJoCo, offline)
def test_wrong_pick_diagnosis_experiments():
    from src.diagnostics import run
    out = {r["id"]: r for r in run("opencv", tag="pytest_diag")}
    assert out["D1"]["diagnosed_stage"] == "target_selection"
    assert out["D2"]["diagnosed_stage"] == "coordinate_transform"
    assert out["D3"]["diagnosed_stage"] == "robot_control"
    assert all(r["pass"] for r in out.values())
