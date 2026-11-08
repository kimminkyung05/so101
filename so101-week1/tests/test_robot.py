import numpy as np
import pytest

from src import config
from src.robot.controller import PickPlaceController
from src.robot.gripper import grasp_state
from src.robot.inverse_kinematics import SO101IK, top_down_rotation
from src.simulation.grid_mapping import ALL_CELLS

EXPECTED_ACTUATORS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def test_scene_loads_with_robot_table_and_objects(env):
    m = env.model
    assert [m.actuator(i).name for i in range(m.nu)] == EXPECTED_ACTUATORS
    for name in ("table", "red_box", "blue_box", "grid_x0", "grid_y3"):
        m.geom(name)
    assert env.object_state("red_box").grid_cell == "A2"
    assert env.object_state("blue_box").grid_cell == "B3"
    assert abs(env.object_state("red_box").position[2] - 0.015) < 1e-3     # resting on the table


def test_actuator_ranges(env):
    r = env.model.actuator_ctrlrange
    assert np.all(r[:, 0] < 0) and np.all(r[:, 1] > 0)
    with pytest.raises(ValueError):
        env.set_arm_ctrl(np.array([3.0, 0, 0, 0, 0]))       # outside shoulder_pan range is refused


def test_joint_target_is_tracked(env):
    target = np.array([0.3, -0.4, 0.2, 0.5, 1.0])
    env.set_arm_ctrl(target)
    env.step(600)
    np.testing.assert_allclose(env.arm_qpos(), target, atol=0.03)


def test_gripper_open_close(env):
    env.set_gripper_ctrl(config.GRIPPER_OPEN)
    env.step(300)
    assert env.gripper_qpos() > config.GRIPPER_OPEN - 0.05
    env.set_gripper_ctrl(config.GRIPPER_CLOSED)
    env.step(300)
    assert env.gripper_qpos() < 0.05


def test_ik_round_trip(env):
    ik = SO101IK(env.model)
    target = np.array([0.22, 0.03, 0.03])
    res = ik.solve(target, top_down_rotation(np.pi / 2))
    assert res.success
    pos, rot = ik.forward(res.qpos)
    np.testing.assert_allclose(pos, target, atol=2e-3)
    assert rot[2, 0] < -0.99                   # tool axis points down


def test_unreachable_target_fails(env):
    ik = SO101IK(env.model)
    assert not ik.solve([0.60, 0.0, 0.02], top_down_rotation(0.0)).success


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_every_cell_reachable(env, cell):
    ok, why = PickPlaceController(env).check_reachable(cell)
    assert ok, why


def test_planner_rejects_target_outside_workspace(env):
    from src.robot.motion_planner import PlanningError
    ctl = PickPlaceController(env)
    obj = env.object_state("red_box")
    with pytest.raises(PlanningError):
        ctl.planner.plan_pick_and_place(obj.position, obj.yaw, [0.55, 0.0], object_body="red_box")


def test_physical_pick_and_place_a2_to_c1(env):
    """The cube must be carried by friction between both jaws - no teleporting, no welding."""
    ctl = PickPlaceController(env)
    start = env.object_state("red_box").position.copy()
    plan = ctl.plan("red_box", "C1")
    assert plan.stages() == ["pre_grasp", "approach", "grasp", "lift", "transport", "place", "release",
                             "retreat", "home"]
    # step through manually to observe the grasp
    max_z, held_while_high = 0.0, False
    for wp in plan.waypoints:
        ctl.robot.move(wp.q_arm, wp.gripper, wp.duration)
        if wp.stage == "grasp":
            ctl.robot.wait(0.4)
            gs = grasp_state(env, "red_box")
            assert gs.fixed_jaw_contact and gs.moving_jaw_contact
        z = env.object_state("red_box").position[2]
        if z > 0.05:
            held_while_high = held_while_high or grasp_state(env, "red_box").is_grasping
        max_z = max(max_z, z)
    ctl.robot.wait(0.5)
    assert max_z > start[2] + 0.03            # it was really lifted
    assert held_while_high                    # ...while in contact with both jaws
    o = env.object_state("red_box")
    assert o.grid_cell == "C1"
    assert env.grid.distance_to_cell_center("C1", *o.position[:2]) < 0.01
    assert abs(o.position[2] - 0.015) < 2e-3  # resting on the table after release
    assert not grasp_state(env, "red_box").fixed_jaw_contact
    assert env.object_state("blue_box").grid_cell == "B3"     # neighbour untouched


def test_controller_execute_and_verify_blue_b3_to_c3(env):
    from src.verification.task_verifier import TaskVerifier
    ctl = PickPlaceController(env)
    res = ctl.execute(ctl.plan("blue_box", "C3"), "blue_box", log=lambda *_: None)
    assert res.success, res.reason
    v = TaskVerifier(env).verify("blue_box", "C3")
    assert v.success, v.to_dict()
