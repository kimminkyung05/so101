"""Week 4: MuJoCo regression - 3-cube pick & place, reset + next request, failure + recovery, API shapes."""
import numpy as np
import pytest

from src import config
from src.agent.factory import build_sim_agent
from src.robot.task_interface import RESPONSE_KEYS
from src.simulation.layouts import LAYOUTS, apply_layout
from tests.week4_helpers import quiet


def agent(env, **kw):
    return build_sim_agent(env, backend="opencv", log=quiet, save_artifacts=False, **kw)


@pytest.mark.parametrize("instruction,body", [("파란 굿즈 뽑아줘", "blue_box"), ("빨간 굿즈 뽑아줘", "red_box"),
                                              ("초록 굿즈 뽑아줘", "green_box")])
def test_three_cubes_layout_a(env, instruction, body):
    apply_layout(env, "A")
    before = {o.name: o.position.copy() for o in env.all_objects()}
    r = agent(env).run(instruction)
    assert r.outcome == "completed", r.message
    o = env.object_state(body)
    assert o.grid_cell == config.OUTLET_CELL
    assert env.grid.distance_to_cell_center(config.OUTLET_CELL, *o.position[:2]) < 0.02
    for n, p in before.items():                                          # nothing else moved
        if n != body:
            assert np.linalg.norm(env.object_state(n).position - p) < 0.01
    assert set(r.task_responses[-1]) == set(RESPONSE_KEYS) and r.task_responses[-1]["controller"] == "mujoco"
    assert np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05


def test_reset_then_next_requests(env):
    """Same env: deliver, outlet now occupied -> refuse; reset; next request works; again."""
    apply_layout(env, "A")
    a = agent(env)
    assert a.run("파란 굿즈 뽑아줘").outcome == "completed"
    r = a.run("빨간 굿즈 뽑아줘")
    assert r.outcome == "rejected" and r.decision["code"] == "outlet_occupied" and not r.executed
    apply_layout(env, "A")
    r = a.run("빨간 굿즈 뽑아줘")
    assert r.outcome == "completed" and r.state_path[0] == "IDLE"
    apply_layout(env, "B")                                               # every colour moved
    r = a.run("파란 굿즈 뽑아줘")
    assert r.outcome == "completed" and r.task_requests[-1]["source_cell"] == "A3"


def test_grasp_fault_detected_and_recovered(env):
    apply_layout(env, "A")
    r = agent(env, fault="gripper_stuck_open").run("파란 굿즈 뽑아줘")
    assert r.outcome == "failed" and r.attempts == 3
    assert all(t["failed_stage"] == "grasp" for t in r.task_responses)
    assert np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05
    assert env.object_state("blue_box").grid_cell == "B1"
    assert r.user["kind"] == "failed"


def test_api_error_response_shapes(env):
    """Refusals carry a decision (code + message) and no task; failures carry TaskResponses."""
    apply_layout(env, "E2")
    r = agent(env).run("파란 굿즈 뽑아줘")
    assert r.outcome == "clarification_needed" and r.decision["code"] == "ambiguous"
    assert r.task_requests == [] and r.task_responses == [] and len(r.decision["candidates"]) == 2
    apply_layout(env, "E3")
    r = agent(env).run("초록 굿즈 뽑아줘")
    assert r.outcome == "rejected" and r.decision["code"] == "out_of_workspace"
    d = r.to_dict()
    for k in ("run_id", "outcome", "success", "message", "executed", "state_path", "user"):
        assert k in d


def test_all_week2_layouts_load(env):
    """'Week 3 environments' do not exist in this repository; the week-2 layouts are the full set."""
    for name in LAYOUTS:
        apply_layout(env, name)
        assert len([o for o in env.all_objects() if o.position[2] > 0]) >= 3
