"""Week 4: natural language -> detection -> TaskRequest -> controller -> TaskResponse -> verification,
through the Gemini function-calling driver (scripted model, offline) and the deterministic loop.

The scripted client stands in for Gemini: it decides WHICH tool to call; every tool runs for real
(perceiver, dispense.decide, controller, verifier). Real Gemini calls are in src/week4_validation.py.
"""
import pytest

from src.agent.factory import build_mock_agent, build_real_agent, build_sim_agent
from src.robot.real_so101 import RealSO101Controller
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.simulation.layouts import apply_layout
from tests.week4_helpers import (SCENE_A, WORLD_A, ScriptedClient, ScriptedPerceiver, det, fake_stack, kin,
                                 model_turn, perc, quiet)

T = model_turn


def fc_agent(perception, turns, **kw):
    client = ScriptedClient(turns)
    agent, ctl = build_mock_agent(ScriptedPerceiver(perception), WORLD_A, G, log=quiet, client=client, **kw)
    return agent, ctl, client


class _SnapshotOnly:
    def snapshot(self):
        pass


def tools(r):
    return [c["tool"] for c in r.tool_calls]


# ------------------------------------------------------------------ Gemini tool calling on the Mock controller
def test_fc_success_full_chain():
    agent, ctl, client = fc_agent([perc(SCENE_A, "blue")], [
        T([("perceive_scene", {})]), T([("plan_dispense", {})]), T([("execute_task", {"task_id": "task_1"})]),
        T([("verify_task", {})]), T(text="파란 굿즈를 배출구로 옮겼습니다.")])
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert r.outcome == "completed" and r.success
    assert tools(r) == ["perceive_scene", "plan_dispense", "execute_task", "verify_task"]
    assert r.state_path == ["IDLE", "PERCEPTION", "PLANNING", "EXECUTING", "VERIFYING", "COMPLETED"]
    # the TaskRequest the controller received carries the PERCEIVED coordinates, robot_base frame
    req = ctl.calls[0]
    assert req.source_xy == SCENE_A[1].world_xy and req.frame == "robot_base" and req.target_cell == "C3"
    assert r.task_responses[0]["controller"] == "mock"
    # the model was given the tool declarations and the system prompt on every turn
    cfg = client.requests[0]["config"]
    names = {f.name for t in cfg.tools for f in t.function_declarations}
    assert {"perceive_scene", "plan_dispense", "execute_task", "verify_task", "request_replan"} <= names


def test_fc_grasp_failure_retry_then_success():
    agent, ctl, _ = fc_agent([perc(SCENE_A, "blue")], [
        T([("perceive_scene", {})]), T([("plan_dispense", {})]), T([("execute_task", {"task_id": "task_1"})]),
        T([("request_replan", {"reason": "grasp failed"})]), T([("perceive_scene", {})]),
        T([("plan_dispense", {})]), T([("execute_task", {"task_id": "task_2"})]), T([("verify_task", {})]),
        T(text="두 번째 시도에 성공했습니다.")], script=[("grasp", "grasp failed: slipped")])
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert r.success and r.attempts == 2 and "REPLANNING" in r.state_path
    assert r.task_responses[0]["failed_stage"] == "grasp" and ctl.home_calls >= 1


def test_fc_retry_limit_is_enforced_by_python():
    turns = [T([("perceive_scene", {})]), T([("plan_dispense", {})])]
    for k in range(1, 4):
        turns += [T([("execute_task", {"task_id": f"task_{k}"})]), T([("request_replan", {"reason": "x"})]),
                  T([("perceive_scene", {})]), T([("plan_dispense", {})])]
    turns += [T(text="실패했습니다.")]
    agent, ctl, _ = fc_agent([perc(SCENE_A, "blue")], turns, script=[("grasp", "x")] * 9)
    r = agent.run_function_calling("파란 굿즈 뽑아줘", max_turns=30)
    assert not r.success and r.outcome == "failed" and len(ctl.calls) == 3       # 1 + max_retries(2)


@pytest.mark.parametrize("scene,color,outcome,last_state", [
    (SCENE_A, "yellow", "rejected", "FAILED"),                                         # 실행 불가: not found
    ([det("green", xy=(0.20, 0.165))], "green", "rejected", "FAILED"),                 # 실행 불가: out of workspace
    ([det("blue", "A1"), det("blue", "C1")], "blue", "clarification_needed", "AWAITING_USER"),   # 모호
])
def test_fc_refusals_never_reach_the_controller(scene, color, outcome, last_state):
    agent, ctl, _ = fc_agent([perc(scene, color)], [
        T([("perceive_scene", {})]), T([("plan_dispense", {})]),
        T([("execute_task", {"task_id": "task_1"})]),            # a misbehaving model tries anyway
        T(text="...")])
    r = agent.run_function_calling("...")
    assert r.outcome == outcome and not r.executed and ctl.calls == []
    assert r.state_path[-1] == last_state


def test_fc_unsupported_request():
    agent, ctl, _ = fc_agent([perc(SCENE_A, None, status="unsupported", action="other")],
                             [T([("perceive_scene", {})]), T([("plan_dispense", {})]), T(text="무슨 색인가요?")])
    r = agent.run_function_calling("안녕")
    assert r.outcome == "rejected" and r.decision["code"] == "unsupported" and ctl.calls == []


def test_fc_model_claiming_success_without_verification():
    agent, _, _ = fc_agent([perc(SCENE_A, "blue")], [
        T([("perceive_scene", {})]), T([("plan_dispense", {})]), T([("execute_task", {"task_id": "task_1"})]),
        T(text="완료했습니다!")])
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert not r.success and r.outcome == "failed"


def test_fc_unknown_tool_is_rejected():
    agent, ctl, _ = fc_agent([perc(SCENE_A, "blue")], [T([("move_joints", {"q": [0, 0, 0, 0, 0]})]), T(text="x")])
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert r.tool_calls[0]["ok"] is False and ctl.calls == [] and not r.success


# ------------------------------------------------------------------ the same agent on the real controller
def test_fc_with_real_controller_dry_run():
    ctl = RealSO101Controller(None, kin(), mode="dry_run", log=quiet)
    client = ScriptedClient([T([("perceive_scene", {})]), T([("plan_dispense", {})]),
                             T([("execute_task", {"task_id": "task_1"})]),
                             T([("request_replan", {"reason": "?"})]), T(text="모의 실행이었습니다.")])
    agent = build_real_agent(ctl, None, ScriptedPerceiver([perc(SCENE_A, "blue")]), G, log=quiet, client=client,
                             save_artifacts=False)
    agent.verifier = _SnapshotOnly()                     # verify() is never reached in a dry run
    r = agent.run_function_calling("파란 굿즈 뽑아줘")
    assert r.outcome == "dry_run" and not r.success and not r.executed
    assert r.tool_calls[-1] == {"tool": "request_replan", "args": {"reason": "?"}, "ok": False}
    assert r.task_responses[0]["dry_run"] is True and r.user["kind"] == "dry_run"


def test_operator_stop_is_not_retried():
    ctl, robot, bus = fake_stack()
    bus.on_send = lambda a: ctl.request_stop() if len(bus.sent) == 50 else None
    agent = build_real_agent(ctl, None, ScriptedPerceiver([perc(SCENE_A, "blue")]), G, log=quiet,
                             save_artifacts=False)
    agent.verifier = _SnapshotOnly()
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.outcome == "failed" and r.attempts == 1 and r.task_responses[0]["failed_stage"] == "aborted"
    assert "REPLANNING" not in r.state_path


# ------------------------------------------------------------------ end to end in MuJoCo (offline perception)
def test_sim_agent_with_real_stack_controller(env):
    """Agent -> RealSO101Controller -> JointMap -> SimSO101Bus -> physics; verified by the sim verifier."""
    apply_layout(env, "A")
    agent = build_sim_agent(env, backend="opencv", controller="real-sim", log=quiet, save_artifacts=False)
    r = agent.run("초록 굿즈 뽑아줘")
    assert r.outcome == "completed", r.message
    assert r.task_responses[-1]["controller"] == "real_so101"
    assert env.object_state("green_box").grid_cell == "C3"


def test_real_agent_camera_only_verification(env):
    """build_real_agent: no simulator access in the agent; camera-only verification (MuJoCo images)."""
    from src.agent.factory import build_real_controller
    from src.robot.sim_bus import SimSO101Bus
    from src.vision.camera import SimCamera
    from src.vision.request_perception import OfflinePerceiver
    apply_layout(env, "A")
    bus = SimSO101Bus(env)
    ctl = build_real_controller(bus=bus, joint_map=bus.jm, mode="hardware", hardware_enabled=True, kin=kin(),
                                sleep=bus.sleep, log=quiet)
    agent = build_real_agent(ctl, SimCamera(env, "top_cam"), OfflinePerceiver(env.grid), env.grid, log=quiet,
                             save_artifacts=False)
    r = agent.run("파란 굿즈 뽑아줘")
    assert r.outcome == "completed", r.message
    v = r.verification
    assert v["checks"] == {"camera_sees_object_in_outlet": True, "near_outlet_center": True,
                           "source_vacated": True, "other_objects_untouched": True}
    assert env.object_state("blue_box").grid_cell == "C3"                 # scored with ground truth


def test_sim_agent_real_dry_run_controller(env):
    apply_layout(env, "A")
    q0 = env.arm_qpos().copy()
    agent = build_sim_agent(env, backend="opencv", controller="real-dry-run", log=quiet, save_artifacts=False)
    r = agent.run("빨간 굿즈 뽑아줘")
    assert r.outcome == "dry_run" and not r.executed
    assert (env.arm_qpos() == q0).all() and env.object_state("red_box").grid_cell == "A2"
