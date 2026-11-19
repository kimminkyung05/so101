"""Week 4: one contract, every controller (Mock, MuJoCo, Real dry-run, Real on fake bus, Real on MuJoCo bus)."""
import json

import numpy as np
import pytest

from src import config
from src.robot.real_so101 import RealSO101Controller
from src.robot.sim_bus import SimSO101Bus
from src.robot.task_interface import (FAILURE_STAGES, RESPONSE_KEYS, ROBOT_STATE_KEYS, ControllerInterface,
                                      MockController, MujocoTaskController, TaskRequest, TaskResponse)
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.simulation.layouts import apply_layout
from tests.week4_helpers import WORLD_A, fake_stack, kin, quiet

KINDS = ["mock", "mujoco", "real_dry_run", "real_fake_bus", "real_sim_bus"]


def make(kind, env):
    if kind == "mock":
        return MockController(WORLD_A, G)
    if kind == "mujoco":
        apply_layout(env, "A")
        return MujocoTaskController(env, log=quiet)
    if kind == "real_dry_run":
        return RealSO101Controller(None, kin(), mode="dry_run", log=quiet)
    if kind == "real_fake_bus":
        return fake_stack()[0]
    if kind == "real_sim_bus":
        from src.agent.factory import build_real_controller
        apply_layout(env, "A")
        bus = SimSO101Bus(env)
        return build_real_controller(bus=bus, joint_map=bus.jm, mode="hardware", hardware_enabled=True,
                                     kin=kin(), sleep=bus.sleep, log=quiet)
    raise ValueError(kind)


def good_request(**kw):
    return TaskRequest("pick_and_place", "blue_1", "blue", (0.27, 0.0), "B1", "C3", expected_sim_body="blue_box", **kw)


@pytest.mark.parametrize("kind", KINDS)
def test_implements_protocol(kind, env):
    ctl = make(kind, env)
    assert isinstance(ctl, ControllerInterface)
    assert ctl.name in ("mock", "mujoco", "real_so101")


@pytest.mark.parametrize("kind", KINDS)
def test_robot_state_schema(kind, env):
    st = make(kind, env).robot_state()
    assert set(ROBOT_STATE_KEYS) <= set(st)
    json.dumps(st)
    if st["arm_joints_rad"] is not None:
        assert len(st["arm_joints_rad"]) == 5
        assert isinstance(st["gripper_rad"], float)


@pytest.mark.parametrize("kind", KINDS)
def test_check_reachable_is_pure(kind, env):
    ctl = make(kind, env)
    before = ctl.robot_state()
    ok, why = ctl.check_reachable("B1")
    assert ok is True and isinstance(why, str)
    assert ctl.robot_state()["arm_joints_rad"] == before["arm_joints_rad"]      # no motion
    if hasattr(ctl, "robot") and getattr(ctl.robot, "bus", None) is not None and hasattr(ctl.robot.bus, "sent"):
        assert ctl.robot.bus.sent == []                                         # nothing sent to the bus


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("bad", [dict(target_cell="Z9"), dict(source_xy=(float("nan"), 0.0)),
                                 dict(frame="camera"), dict(speed_scale=0.0), dict(task_type="throw")])
def test_invalid_request_is_a_validation_response(kind, bad, env):
    ctl = make(kind, env)
    fields = dict(task_type="pick_and_place", object_id="blue_1", object_color="blue", source_xy=(0.27, 0.0),
                  source_cell="B1", target_cell="C3", expected_sim_body="blue_box")
    fields.update(bad)
    r = ctl.execute(TaskRequest(**fields))
    assert isinstance(r, TaskResponse) and not r.success
    assert r.failed_stage == "validation" and r.failure_reason
    assert set(r.to_dict()) == set(RESPONSE_KEYS) and r.controller == ctl.name
    json.dumps(r.to_dict())


@pytest.mark.parametrize("kind", KINDS)
def test_execute_outcome_schema(kind, env):
    ctl = make(kind, env)
    r = ctl.execute(good_request())
    assert set(r.to_dict()) == set(RESPONSE_KEYS) and r.controller == ctl.name
    assert r.success == (r.failed_stage is None)
    assert r.failed_stage is None or r.failed_stage in FAILURE_STAGES
    if kind == "real_dry_run":
        assert r.dry_run and not r.success and r.failed_stage == "dry_run"
    else:
        assert r.success, r.failure_reason
        assert not r.dry_run
    json.dumps(r.to_dict(), default=str)


@pytest.mark.parametrize("kind", KINDS)
def test_safe_home_is_idempotent(kind, env):
    ctl = make(kind, env)
    ctl.safe_home()
    ctl.safe_home()
    st = ctl.robot_state()
    assert st["at_home"] in (True, None)
    if kind in ("mujoco", "real_fake_bus", "real_sim_bus"):
        np.testing.assert_allclose(st["arm_joints_rad"], config.HOME_ARM_QPOS, atol=0.05)


def test_week2_request_construction_still_works():
    """Backward compatibility: week-2 positional construction + new optional fields with defaults."""
    r = TaskRequest("pick_and_place", "blue_1", "blue", (0.27, 0.0), "B1", "C3", 0.1, "blue_box")
    r.validate()
    d = r.to_dict()
    assert d["frame"] == "robot_base" and d["speed_scale"] == 1.0 and d["request_id"] is None
    assert d["source_yaw_deg"] == pytest.approx(5.7, abs=0.1)
    resp = TaskResponse(True, "blue_1", "C3")
    assert resp.controller is None and resp.dry_run is False
