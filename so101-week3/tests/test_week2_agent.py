"""Week 2: decision logic, Agent<->Controller contract, Mock-controller agent flow, physics checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from src import config
from src.agent.dispense import decide
from src.agent.factory import build_mock_agent
from src.robot.task_interface import RESPONSE_KEYS, MujocoTaskController, TaskRequest
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.simulation.layouts import apply_layout
from src.vision.object_detector import Detection
from src.vision.request_perception import PerceptionResult, RequestReading


def quiet(*_):
    pass


def det(color, cell=None, xy=None):
    xy = xy or tuple(G.cell_center(cell)[:2])
    return Detection(f"{color} cube", color, G.world_to_cell(*xy), (float(xy[0]), float(xy[1])), [0, 0, 1, 1])


def perc(dets, color, status="ok", action="dispense"):
    return PerceptionResult(dets, RequestReading(action, color, status, "", [], "test"), "test")


ALWAYS = lambda c: (True, "ok")  # noqa: E731
SCENE_A = [det("red", "A2"), det("blue", "B1"), det("green", "C2")]


# ------------------------------------------------------------------ decision (Python is the authority)
def test_decide_ok():
    d = decide(perc(SCENE_A, "blue"), ALWAYS)
    assert d.ok and d.request.source_cell == "B1" and d.request.target_cell == "C3"


@pytest.mark.parametrize("dets,color,status,code", [
    (SCENE_A, "yellow", "ok", "not_found"),
    (SCENE_A, "blue", "not_found", "not_found"),                       # model says no -> conservative
    ([det("blue", "A1"), det("blue", "C1")], "blue", "ok", "ambiguous"),  # model says ok, Python counts 2
    ([det("green", xy=(0.20, 0.165))], "green", "ok", "out_of_workspace"),
    ([det("red", "C3")], "red", "ok", "already_in_outlet"),
    ([det("red", "A1"), det("blue", "C3")], "red", "ok", "outlet_occupied"),
    (SCENE_A, None, "unsupported", "unsupported"),
])
def test_decide_refusals(dets, color, status, code):
    d = decide(perc(dets, color, status), ALWAYS)
    assert not d.ok and d.code == code and d.request is None


def test_decide_unreachable():
    d = decide(perc(SCENE_A, "red"), lambda c: (c != "A2", "too far"))
    assert d.code == "unreachable"


# ------------------------------------------------------------------ request / response schema
def test_task_request_validation():
    TaskRequest("pick_and_place", "blue_1", "blue", (0.27, 0.0), "B1", "C3").validate()
    for bad in (TaskRequest("throw", "x", "blue", (0.2, 0.0), "B1", "C3"),
                TaskRequest("pick_and_place", "x", "blue", (0.2, 0.0), "B1", "D9"),
                TaskRequest("pick_and_place", "x", "blue", (float("nan"), 0.0), "B1", "C3")):
        with pytest.raises(Exception):
            bad.validate()


# ------------------------------------------------------------------ Mock controller agent flow
class ScriptedPerceiver:
    name = "scripted"

    def __init__(self, results):
        self.results = list(results)

    def perceive(self, rgb, camera, instruction):
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


WORLD = {"red_box": [0.20, 0.07, 0.015], "blue_box": [0.27, 0.0, 0.015], "green_box": [0.20, -0.07, 0.015]}


def mock_agent(results, **kw):
    return build_mock_agent(ScriptedPerceiver(results), WORLD, G, log=quiet, **kw)


def test_mock_success():
    agent, ctl = mock_agent([perc(SCENE_A, "blue")])
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.outcome == "completed" and r.success and r.attempts == 1
    assert r.state_path == ["IDLE", "PERCEPTION", "PLANNING", "EXECUTING", "VERIFYING", "COMPLETED"]
    assert ctl.calls[0].source_xy == SCENE_A[1].world_xy          # controller got the PERCEIVED coordinates
    assert set(r.task_responses[0]) == set(RESPONSE_KEYS)


def test_mock_failure_then_retry_success():
    agent, ctl = mock_agent([perc(SCENE_A, "blue")], script=[("grasp", "grasp failed: slipped")])
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.success and r.attempts == 2 and r.failures[0]["stage"] == "grasp"
    assert "REPLANNING" in r.state_path and ctl.home_calls >= 1
    # failure and success responses share one schema
    assert set(r.task_responses[0]) == set(r.task_responses[1]) == set(RESPONSE_KEYS)
    assert r.task_responses[0]["failed_stage"] == "grasp" and r.task_responses[1]["failed_stage"] is None


def test_mock_retry_limit():
    agent, ctl = mock_agent([perc(SCENE_A, "blue")], script=[("grasp", "x")] * 5)
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.outcome == "failed" and r.attempts == 3 and r.state_path[-1] == "FAILED"
    assert len(ctl.calls) == 3 and ctl.home_calls >= 3


def test_mock_refusals_never_call_controller():
    for p, outcome in ((perc(SCENE_A, "yellow"), "rejected"),
                       (perc([det("blue", "A1"), det("blue", "C1")], "blue"), "clarification_needed"),
                       (perc([det("green", xy=(0.2, 0.165))], "green"), "rejected")):
        agent, ctl = mock_agent([p])
        r = agent.run("...")
        assert r.outcome == outcome and not r.executed and ctl.calls == []
    assert r.state_path[-1] == "FAILED"


def test_mock_ambiguous_state():
    agent, _ = mock_agent([perc([det("blue", "A1"), det("blue", "C1")], "blue")])
    assert agent.run("파란 굿즈 뽑아줘").state_path[-1] == "AWAITING_USER"


def test_mock_controller_claims_success_but_world_disagrees():
    """Controller says success, but the verifier measures the world -> not completed."""
    agent, ctl = mock_agent([perc(SCENE_A, "blue")])
    original = ctl.execute

    def lying_execute(req):
        r = original(req)
        ctl.world[req.expected_sim_body] = [0.27, 0.0, 0.015]      # object did not actually move
        return r
    ctl.execute = lying_execute
    r = agent.run("파란 굿즈 뽑아줘")
    assert not r.success and r.outcome == "failed"
    assert all(f["stage"] == "verification" for f in r.failures)


# ------------------------------------------------------------------ Gemini function calling (scripted model)
def _resp(calls=(), text=None):
    from google.genai import types
    return SimpleNamespace(function_calls=[SimpleNamespace(name=n, args=a) for n, a in calls], text=text,
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))])


class ScriptedClient:
    def __init__(self, turns):
        self.turns, self.models = list(turns), self

    def generate_content(self, **_):
        return self.turns.pop(0)


def test_function_calling_on_mock():
    client = ScriptedClient([_resp([("perceive_scene", {})]), _resp([("plan_dispense", {})]),
                             _resp([("execute_task", {"task_id": "task_1"})]), _resp([("verify_task", {})]),
                             _resp(text="파란 굿즈를 배출구로 옮겼습니다.")])
    agent, _ = build_mock_agent(ScriptedPerceiver([perc(SCENE_A, "blue")]), WORLD, G, log=quiet, client=client)
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert r.success and [c["tool"] for c in r.tool_calls] == ["perceive_scene", "plan_dispense",
                                                                 "execute_task", "verify_task"]


def test_function_calling_model_skips_execution():
    client = ScriptedClient([_resp([("perceive_scene", {})]), _resp([("execute_task", {"task_id": "task_9"})]),
                             _resp(text="완료했습니다!")])
    agent, ctl = build_mock_agent(ScriptedPerceiver([perc(SCENE_A, "blue")]), WORLD, G, log=quiet, client=client)
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert not r.success and ctl.calls == []


# ------------------------------------------------------------------ MuJoCo controller contract
def test_mujoco_controller_plans_from_request_coordinates(env):
    """A 4 mm perception error is tolerated -> proves the plan uses the request, not the simulator."""
    apply_layout(env, "A")
    ctl = MujocoTaskController(env, log=quiet)
    p = env.object_state("green_box").position
    req = TaskRequest("pick_and_place", "green_1", "green", (p[0] + 0.004, p[1] - 0.003), "C2", "C3",
                      expected_sim_body="green_box")
    r = ctl.execute(req)
    assert r.success, r.failure_reason
    assert r.final_cell == "C3" and r.position_error_mm < 10
    assert set(r.to_dict()) == set(RESPONSE_KEYS)


def _wrong_object_request(env):
    red = env.object_state("red_box").position
    return TaskRequest("pick_and_place", "blue_1", "blue", (red[0], red[1]), "A2", "C3",
                       expected_sim_body="blue_box")


def test_wrong_object_rejected_by_planner(env):
    """Layer 1: coordinates point at the RED cube while blue is requested -> the collision check
    predicts the jaws hitting another cube -> refused before any motion."""
    apply_layout(env, "A")
    ctl = MujocoTaskController(env, log=quiet)
    q0 = env.arm_qpos()
    r = ctl.execute(_wrong_object_request(env))
    assert not r.success and r.failed_stage == "planning" and "red_box" in r.failure_reason
    np.testing.assert_allclose(env.arm_qpos(), q0, atol=0.02)


def test_wrong_object_caught_at_grasp(env, monkeypatch):
    """Layer 2: if the planner's scene model does not know the other cube (as on real hardware),
    the runtime identity check after the grasp catches the wrong object -> fail + safe home."""
    apply_layout(env, "A")
    ctl = MujocoTaskController(env, log=quiet)
    monkeypatch.setattr(ctl.pp.planner, "collisions", lambda *a, **k: [])
    r = ctl.execute(_wrong_object_request(env))
    assert not r.success and r.failed_stage == "grasp" and "wrong object" in r.failure_reason
    assert r.grasped_object == "red_box"
    assert np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05
    assert env.object_state("blue_box").grid_cell == "B1"
    assert env.object_state("red_box").grid_cell == "A2"           # dropped back, not carried away


def test_mujoco_controller_validation_failure_schema(env):
    r = MujocoTaskController(env, log=quiet).execute(
        TaskRequest("pick_and_place", "x", "blue", (0.2, 0.0), "B2", "Z9", expected_sim_body="blue_box"))
    assert not r.success and r.failed_stage == "validation" and set(r.to_dict()) == set(RESPONSE_KEYS)
