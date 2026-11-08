"""Agent tests: offline pipeline, rejection, retries with injected faults, mocked Gemini function calling."""
from types import SimpleNamespace

import numpy as np

from src import config
from src.agent.agent import PickPlaceAgent
from src.robot.controller import MujocoRobot, PickPlaceController


def quiet(*_):
    pass


# ------------------------------------------------------------------ deterministic pipeline (offline)
def test_pipeline_offline_success(env):
    agent = PickPlaceAgent(env, client=None, log=quiet)
    r = agent.run_pipeline("맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘.")
    assert r.success, r.message
    assert r.command == {"action": "pick_and_place", "object": "red_box", "source_grid": "A2", "target_grid": "C1"}
    assert r.state_path[-1] == "COMPLETED"
    assert env.object_state("red_box").grid_cell == "C1"      # judged from the simulator, not text


def test_pipeline_rejects_without_moving(env):
    agent = PickPlaceAgent(env, client=None, log=quiet)
    before_q = env.arm_qpos()
    for text in ("초록색 상자를 C1으로 옮겨줘.", "빨간 상자를 D4로 옮겨줘.", "빨간 상자를 B3으로 옮겨줘."):
        r = agent.run_pipeline(text)
        assert not r.success
        assert r.state_path[-1] == "FAILED"
    np.testing.assert_allclose(env.arm_qpos(), before_q, atol=0.02)
    assert env.object_state("red_box").grid_cell == "A2"


class FaultyRobot(MujocoRobot):
    """Opens the gripper as soon as the held cube is lifted, for the first `sabotage` grasps."""

    def __init__(self, env, sabotage: int):
        super().__init__(env)
        self.sabotage, self.grasps, self._last_g = sabotage, 0, 1.0

    def move(self, q_arm, gripper, duration):
        if gripper < 0.1 <= self._last_g:
            self.grasps += 1
        self._last_g = gripper
        if gripper < 0.1 and self.grasps <= self.sabotage and self.env.ee_pose()[0][2] > 0.02:
            gripper = config.GRIPPER_OPEN
        super().move(q_arm, gripper, duration)


def test_pipeline_recovers_after_dropped_object(env):
    ctl = PickPlaceController(env, robot=FaultyRobot(env, sabotage=1))
    agent = PickPlaceAgent(env, client=None, log=quiet, controller=ctl)
    r = agent.run_pipeline("A2의 빨간 상자를 C1으로 옮겨줘.")
    assert r.success, r.message
    assert r.attempts == 2
    assert r.failures and r.failures[0]["stage"] in ("lift", "transport")
    assert "REPLANNING" in r.state_path


def test_pipeline_stops_at_retry_limit(env):
    ctl = PickPlaceController(env, robot=FaultyRobot(env, sabotage=99))
    agent = PickPlaceAgent(env, client=None, log=quiet, controller=ctl, max_retries=2)
    r = agent.run_pipeline("A2의 빨간 상자를 C1으로 옮겨줘.")
    assert not r.success
    assert r.state_path[-1] == "FAILED"
    assert len(r.failures) == 3                       # 1 attempt + 2 retries, then stop
    assert np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.1   # parked safely


# ------------------------------------------------------------------ Gemini function calling (mocked model)
def _call(name, **args):
    return SimpleNamespace(name=name, args=args)


def _resp(calls=(), text=None):
    from google.genai import types
    return SimpleNamespace(function_calls=list(calls), text=text,
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=[]))])


class ScriptedClient:
    """Stands in for genai.Client: returns scripted model turns, records tool results it is sent."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.seen.append(contents[-1])
        return self.turns.pop(0)


def fc_agent(env, turns):
    client = ScriptedClient(turns)
    return PickPlaceAgent(env, client=client, use_vision=False, use_gemini_parser=False, log=quiet), client


def test_function_calling_happy_path(env):
    agent, _ = fc_agent(env, [
        _resp([_call("detect_objects")]),
        _resp([_call("plan_pick_and_place", object_id="red_box", source_grid="A2", target_grid="C1")]),
        _resp([_call("execute_robot_action", plan_id="plan_1")]),
        _resp([_call("verify_task")]),
        _resp(text="빨간 상자를 C1으로 옮겼습니다."),
    ])
    r = agent.run_function_calling("맨 왼쪽에 있는 빨간 상자를 오른쪽 맨 위로 옮겨줘.")
    assert r.success
    assert [c["tool"] for c in r.tool_calls] == ["detect_objects", "plan_pick_and_place",
                                                  "execute_robot_action", "verify_task"]
    assert r.state_path[-1] == "COMPLETED"


def test_model_claiming_success_without_acting_is_not_success(env):
    agent, _ = fc_agent(env, [_resp([_call("detect_objects")]), _resp(text="성공했습니다!")])
    r = agent.run_function_calling("A2의 빨간 상자를 C1으로 옮겨줘.")
    assert not r.success
    assert env.object_state("red_box").grid_cell == "A2"


def test_tool_errors_are_returned_not_raised(env):
    agent, client = fc_agent(env, [
        _resp([_call("execute_robot_action", plan_id="plan_99")]),     # no plan
        _resp([_call("plan_pick_and_place", object_id="red_box", target_grid="C1")]),   # no perception yet
        _resp([_call("detect_objects")]),
        _resp([_call("plan_pick_and_place", object_id="red_box", target_grid="Z9")]),   # invalid cell
        _resp([_call("launch_missiles")]),                               # unknown tool
        _resp(text="실행할 수 없습니다."),
    ])
    r = agent.run_function_calling("빨간 상자를 Z9로 옮겨줘.")
    assert not r.success
    oks = [c["ok"] for c in r.tool_calls]
    assert oks == [False, False, True, False, False]
    assert env.object_state("red_box").grid_cell == "A2"
    np.testing.assert_allclose(env.arm_qpos(), config.HOME_ARM_QPOS, atol=0.02)
