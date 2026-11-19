"""Week 4: RealSO101Controller safety behaviour without hardware (fake bus + MuJoCo-backed bus)."""
import numpy as np
import pytest

from src import config
from src.robot.real_so101 import (ARM_MOTORS, JointMap, MotionAborted, RealSO101Controller, SafetyViolation)
from src.robot.sim_bus import SimSO101Bus
from src.robot.task_interface import TaskRequest
from src.simulation.layouts import apply_layout
from tests.week4_helpers import VERIFIED, fake_stack, home_real, kin, quiet

REQ = dict(task_type="pick_and_place", object_id="blue_1", object_color="blue", source_xy=(0.27, 0.0),
           source_cell="B1", target_cell="C3")


def req(**kw):
    return TaskRequest(**{**REQ, **kw})


def at_home(bus, jm=VERIFIED):
    q, _ = jm.real_to_sim({f"{m}.pos": v for m, v in bus.pos.items()})
    return np.linalg.norm(q - np.array(config.HOME_ARM_QPOS)) < 0.05


# ------------------------------------------------------------------ explicit hardware option
def test_hardware_mode_requires_explicit_enable():
    ctl, robot, _ = fake_stack()
    with pytest.raises(PermissionError):
        RealSO101Controller(robot, kin(), mode="hardware")                 # hardware_enabled missing
    with pytest.raises(ValueError):
        RealSO101Controller(None, kin(), mode="hardware", hardware_enabled=True)


def test_dry_run_never_sends_commands():
    ctl, _, bus = fake_stack(mode="dry_run")
    r = ctl.execute(req())
    ctl.safe_home()
    assert r.dry_run and not r.success and r.failed_stage == "dry_run" and "NO motion" in r.failure_reason
    assert bus.sent == []
    plan = next(e for e in r.events if e.get("event") == "plan_validated")
    assert plan["safety_problems"] == [] and plan["waypoints"] > 10


def test_dry_run_without_any_hardware():
    ctl = RealSO101Controller(None, kin(), mode="dry_run", log=quiet)
    assert ctl.robot_state()["connected"] is False
    assert ctl.preflight()["ok"] is False
    r = ctl.execute(req())
    assert r.dry_run and r.failed_stage == "dry_run"


# ------------------------------------------------------------------ preflight gates
@pytest.mark.parametrize("setup,problem", [
    (dict(connected=False), "connected"),
    (dict(calibrated=False), "calibrated"),
    (dict(jm=JointMap(verified=False)), "joint_map_verified"),
])
def test_preflight_blocks_motion(setup, problem):
    ctl, _, bus = fake_stack(**setup)
    pf = ctl.preflight()
    assert not pf["ok"] and pf["checks"][problem] is False
    r = ctl.execute(req())
    assert not r.success and r.failed_stage == "hardware" and "preflight" in r.failure_reason
    assert bus.sent == []


def test_preflight_rejects_pose_outside_limits():
    start = home_real()
    start["elbow_flex"] = 99.0                                   # deg, beyond the 1.69 rad joint limit
    ctl, _, bus = fake_stack(start=start)
    pf = ctl.preflight()
    assert not pf["ok"] and pf["checks"]["joints_within_limits"] is False
    assert ctl.execute(req()).failed_stage == "hardware" and bus.sent == []


# ------------------------------------------------------------------ limits on every command
def test_joint_limit_violation_is_never_sent():
    _, robot, bus = fake_stack()
    q = np.array(config.HOME_ARM_QPOS)
    q[ARM_MOTORS.index("wrist_flex")] = 1.70                    # beyond the hard limit
    with pytest.raises(SafetyViolation):
        robot.move(q, 0.0, 1.0)
    assert bus.sent == []


def test_tool_below_table_is_never_sent():
    _, robot, bus = fake_stack()
    q = kin().ik.solve([0.25, 0.0, -0.02], None).qpos              # 2 cm into the table
    with pytest.raises(SafetyViolation):
        robot.move(q, 0.0, 1.0)
    assert bus.sent == []


def test_steps_and_speed_are_bounded():
    clock = {"t": 0.0}
    stamps = []
    ctl, robot, bus = fake_stack(on_send=lambda a: stamps.append(clock["t"]))
    robot.sleep = lambda s: clock.__setitem__("t", clock["t"] + s)      # simulated time
    r = ctl.execute(req(speed_scale=0.5))
    assert r.success, r.failure_reason
    arm = np.radians([[a[f"{m}.pos"] for m in ARM_MOTORS] for a in bus.sent])
    steps = np.abs(np.diff(arm, axis=0)).max(axis=1)
    assert steps.max() <= robot.limits.max_step_rad + 1e-9
    speed = steps / np.diff(stamps)                                     # rad/s between consecutive commands
    assert speed.max() <= robot.limits.max_joint_speed * 0.5 * 1.01


# ------------------------------------------------------------------ runtime checks
def test_full_task_on_fake_bus():
    ctl, robot, bus = fake_stack()
    r = ctl.execute(req())
    assert r.success and r.failed_stage is None and r.grasped_object == "blue_1"
    checks = [e for e in r.events if e.get("event") == "gripper_check"]
    assert [c["stage"] for c in checks] == ["grasp", "lift", "transport"]
    assert at_home(bus)


def test_grasp_failure_detected_from_gripper_feedback_and_homes():
    ctl, _, bus = fake_stack(grip_stop=None)                 # jaws close on nothing
    r = ctl.execute(req())
    assert not r.success and r.failed_stage == "grasp" and "nothing held" in r.failure_reason
    assert at_home(bus)


def test_emergency_stop_holds_and_blocks_further_tasks():
    ctl, robot, bus = fake_stack()
    n_at_stop = {}

    def on_send(_):
        if len(bus.sent) == 120 and not ctl.stop_event.is_set():
            ctl.request_stop()
            n_at_stop["n"] = len(bus.sent)
    bus.on_send = on_send
    r = ctl.execute(req())
    assert not r.success and r.failed_stage == "aborted"
    assert len(bus.sent) <= n_at_stop["n"] + 1                  # only the hold command after the stop
    assert not at_home(bus)                                     # no automatic motion after a stop
    again = ctl.execute(req())
    assert again.failed_stage == "aborted" and len(bus.sent) <= n_at_stop["n"] + 1
    with pytest.raises(MotionAborted):
        robot.move(np.array(config.HOME_ARM_QPOS), 0.0, 1.0)
    ctl.clear_stop()
    ctl.safe_home()
    assert at_home(bus)


def test_bus_disconnect_mid_task_is_a_hardware_failure():
    ctl, _, bus = fake_stack(fail_after=40)
    r = ctl.execute(req())
    assert not r.success and r.failed_stage == "hardware" and "write failed" in r.failure_reason


def test_stalled_joint_is_detected_by_tracking_error():
    ctl, _, _ = fake_stack(stuck=("elbow_flex",))
    r = ctl.execute(req())
    assert not r.success and r.failed_stage == "hardware" and "tracking error" in r.failure_reason


# ------------------------------------------------------------------ the same stack against MuJoCo physics
def _sim_stack(env, layout="A"):
    from src.agent.factory import build_real_controller
    apply_layout(env, layout)
    bus = SimSO101Bus(env)
    ctl = build_real_controller(bus=bus, joint_map=bus.jm, mode="hardware", hardware_enabled=True, kin=kin(),
                                sleep=bus.sleep, log=quiet)
    return ctl, bus


def test_real_stack_picks_in_physics(env):
    ctl, _ = _sim_stack(env)
    p = env.object_state("blue_box").position
    r = ctl.execute(req(source_xy=(p[0] + 0.003, p[1] - 0.003)))        # 4 mm perception error
    assert r.success, r.failure_reason
    o = env.object_state("blue_box")
    assert o.grid_cell == "C3" and env.grid.distance_to_cell_center("C3", *o.position[:2]) < 0.012
    g = next(e for e in r.events if e.get("event") == "gripper_check")
    assert g["gripper_rad"] > 0.1                                        # holding the 3 cm cube


def test_real_stack_detects_empty_grasp_in_physics(env):
    ctl, _ = _sim_stack(env)
    r = ctl.execute(req(source_xy=tuple(env.grid.cell_center("B2")[:2]), source_cell="B2"))   # B2 is empty
    assert not r.success and r.failed_stage == "grasp"
    assert np.linalg.norm(env.arm_qpos() - np.array(config.HOME_ARM_QPOS)) < 0.05
    assert {o.name: o.grid_cell for o in env.all_objects() if o.grid_cell} == \
        {"red_box": "A2", "blue_box": "B1", "green_box": "C2"}


def test_real_stack_stop_in_physics(env):
    ctl, bus = _sim_stack(env)
    calls = {"n": 0}
    orig = bus.send_action

    def counting(a):
        calls["n"] += 1
        if calls["n"] == 200:
            ctl.request_stop()
        return orig(a)
    bus.send_action = counting
    r = ctl.execute(req())
    assert r.failed_stage == "aborted"
    q = env.arm_qpos().copy()
    env.step(500)                                                        # 1 s later: still holding
    assert np.max(np.abs(env.arm_qpos() - q)) < 0.02
    assert env.object_state("blue_box").grid_cell != "C3"
