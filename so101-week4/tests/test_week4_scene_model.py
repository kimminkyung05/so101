"""Week 4 failure fixes for the real controller stack in dense scenes (week-3 scenes: 2/9 -> 7/9).

1. scene model: the real planner knew no other objects -> detected goods become collision shapes
2. command rate: a 30 Hz goal staircase jolted the arm and a held ball slipped out -> 100 Hz
3. no-slip contacts: a held capsule crept out of the jaws during a long (speed-limited) carry
"""
import numpy as np
import pytest

from src import config
from src.robot.scene_model import OBSTACLE_PREFIX, obstacles_from_detections, source_of
from src.robot.task_interface import TaskRequest
from src.vision.object_detector import Detection
from tests.week4_helpers import kin, quiet


def _det(color, x, y, shape="cube", z=None, support=0.0, yaw=0.0):
    d = Detection(label=f"{color} {shape}", color=color, grid_cell=None, world_xy=(x, y), yaw=yaw)
    d.shape = shape
    if z is not None:
        d.xyz = (x, y, z)
    d.support_z = support
    return d


def test_obstacles_exclude_target_and_name_detections():
    dets = [_det("red", 0.20, 0.04), _det("blue", 0.20, 0.0), _det("purple", 0.26, -0.03, "cylinder", z=0.02)]
    obs = obstacles_from_detections(dets, ["red_1", "blue_1", "purple_1"], target_index=1)
    names = [o["name"] for o in obs]
    assert names == [OBSTACLE_PREFIX + "red_1", OBSTACLE_PREFIX + "purple_1"]       # target left out
    cyl = obs[1]
    assert cyl["kind"] == "cylinder" and cyl["half"][0] > 0.015                     # inflated radius
    assert source_of("obs_purple_1") == "purple_1" and source_of("obs_pink_1_support") == "pink_1"
    assert source_of("red_cube") is None


def test_stacked_detection_gets_support_column_even_as_target():
    top = _det("blue", 0.20, 0.07, z=0.045, support=0.03)
    obs = obstacles_from_detections([top], ["blue_1"], target_index=0)
    assert [o["name"] for o in obs] == ["obs_blue_1_support"]                       # the hidden cube below
    assert obs[0]["pos"][2] == pytest.approx(0.015, abs=1e-3)


def test_kinematic_model_predicts_collision_with_perceived_obstacle():
    k = kin()
    q = np.array(config.HOME_ARM_QPOS)
    pos = k.tool_pose(q)[0]
    try:
        assert not k.collisions(q, config.GRIPPER_OPEN)
        k.set_obstacles([{"name": "obs_box_1", "source_id": "box_1", "kind": "box",
                          "pos": [float(pos[0]), float(pos[1]), float(pos[2])], "yaw": 0.0,
                          "half": [0.02, 0.02, 0.02]}])
        hits = k.collisions(q, config.GRIPPER_OPEN)
        assert any("obs_box_1" in h for h in hits)
    finally:
        k.set_obstacles([])
    assert not k.collisions(q, config.GRIPPER_OPEN)


def test_obstacles_field_is_optional_and_backward_compatible():
    r = TaskRequest("pick_and_place", "blue_1", "blue", (0.2, 0.0), "B2", "C3")
    assert r.obstacles is None
    r.validate()


def test_control_rate_and_noslip_defaults():
    from src.robot.real_so101 import SafetyLimits
    lim = SafetyLimits.from_model(kin())
    assert lim.control_hz >= 100 and lim.max_joint_speed == 0.5 and lim.max_step_rad == 0.05   # limits unchanged
    assert config.NOSLIP_ITERATIONS > 0


def _real_agent(env):
    from src.agent.factory import build_sim_agent
    a = build_sim_agent(env, backend="opencv", log=quiet, run_id=None, save_artifacts=False, use_depth=True,
                        controller="real-sim")
    a.multistep = True
    return a


def test_real_stack_crowded5_ball_without_touching_neighbours():
    """Was: dropped in transport (30 Hz) / pushed neighbours (no scene model)."""
    from src.simulation.goods import make_env
    from src.simulation.goods_scenes import SCENES
    env = make_env(list(SCENES["crowded5"].goods))
    try:
        before = {o.name: o.position.copy() for o in env.all_objects() if o.name != "orange_ball"}
        res = _real_agent(env).run("주황 공 줘.")
        assert res.outcome == "completed", res.message
        assert env.object_state("orange_ball").grid_cell == "C3"
        moved = {n: float(np.linalg.norm(env.object_state(n).position - p)) for n, p in before.items()}
        assert max(moved.values()) < 0.005, moved
    finally:
        env.close()


def test_real_stack_occluded_moves_capsule_first():
    """Was: capsule relocation dropped in transport. The blocker is named by the PERCEIVED scene model."""
    from src.simulation.goods import make_env
    from src.simulation.goods_scenes import SCENES
    env = make_env(list(SCENES["occluded"].goods))
    try:
        agent = _real_agent(env)
        res = agent.run("초록 굿즈 뽑아줘.")
        assert res.outcome == "completed", res.message
        assert agent.relocations and agent.relocations[0]["success"]
        assert env.object_state("green_cube").grid_cell == "C3"
    finally:
        env.close()
