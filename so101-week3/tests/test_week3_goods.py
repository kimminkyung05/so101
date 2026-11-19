"""Week 3: 3D goods, dense / occluded / stacked scenes, RGB-D pose, grasp candidates, multi-step."""
import numpy as np
import pytest

from src import config
from src.simulation.goods import GOODS_DIR, Good, make_env, stability_report
from src.simulation.goods_scenes import MAIN_SCENES, SCENES
from src.vision.camera import SimCamera
from src.vision.color_detector import OpenCVColorDetector
from src.vision.pose3d import enrich_detections


@pytest.fixture(scope="module")
def catalog_env():
    g = [Good("red_cube", "cube", "red", 0.20, 0.07), Good("orange_ball", "sphere", "orange", 0.27, 0.0),
         Good("purple_cyl", "cylinder", "purple", 0.20, -0.07),
         Good("pink_capsule", "capsule", "pink", 0.27, 0.07, yaw=np.pi / 2),
         Good("shark", "mesh", "gray", 0.27, -0.07, mesh="shark")]
    env = make_env(g)
    yield env
    env.close()


# ------------------------------------------------------------------ scenes / registry
@pytest.mark.parametrize("name", list(SCENES))
def test_scene_is_physically_stable(name):
    env = make_env(list(SCENES[name].goods))
    rep = stability_report(env)
    env.close()
    assert rep["stable"], rep
    assert rep["max_penetration_mm"] <= 1.5


def test_registry_keeps_id_colour_size_pose(catalog_env):
    info = catalog_env.object_info["pink_capsule"]
    assert info["shape"] == "capsule" and info["color"] == "pink" and info["symmetry"] == "elongated"
    assert info["size"] == [0.012, 0.016] or info["size"][:2] == [0.012, 0.016]
    assert info["initial_pose"]["yaw_deg"] == 90.0 and len(info["initial_quat"]) == 4


def test_visual_and_collision_geoms_are_separate(catalog_env):
    m = catalog_env.model
    for name in catalog_env.active_objects:
        col, vis = m.geom(name), m.geom(f"{name}_visual")
        assert col.contype[0] == 1 and col.group[0] == 3            # physics, hidden
        assert vis.contype[0] == 0 and vis.conaffinity[0] == 0       # rendering only
    import mujoco
    assert m.geom("shark_visual").type[0] == mujoco.mjtGeom.mjGEOM_MESH
    assert m.geom("shark").type[0] == mujoco.mjtGeom.mjGEOM_MESH        # convex-hull collision, not a bounding box


def test_mesh_asset_has_license():
    lic = (GOODS_DIR / "gso_weisshai_shark" / "LICENSE.txt").read_text(encoding="utf-8")
    assert "CC BY 4.0" in lic and "Google" in lic


def test_week2_scene_unchanged(env):
    assert {o.name: o.grid_cell for o in env.all_objects()} == {"red_box": "A2", "blue_box": "B3"}


# ------------------------------------------------------------------ perception
def test_colour_and_2d_shape_detection(catalog_env):
    cam = SimCamera(catalog_env)
    dets = OpenCVColorDetector(catalog_env.grid).detect(cam.capture(), cam.pinhole())
    got = {(d.color, d.shape) for d in dets}
    assert got == {("red", "cube"), ("orange", "round"), ("purple", "round"), ("pink", "capsule")}  # grey toy: no


def test_depth_resolves_sphere_vs_cylinder_and_heights(catalog_env):
    cam = SimCamera(catalog_env)
    pin = cam.pinhole()
    dets = OpenCVColorDetector(catalog_env.grid).detect(cam.capture(), pin)
    enrich_detections(dets, cam.capture_depth(), pin, catalog_env.grid)
    by = {d.color: d for d in dets}
    assert by["orange"].shape == "sphere" and by["purple"].shape == "cylinder"
    for d, body in ((by["orange"], "orange_ball"), (by["purple"], "purple_cyl"), (by["red"], "red_cube")):
        p = catalog_env.object_state(body).position
        assert np.linalg.norm(np.array(d.xyz) - p) < 0.004, (body, d.xyz, p)
    assert abs(np.degrees(by["pink"].yaw)) > 80                      # capsule axis along y


def test_depth_finds_stacked_objects():
    env = make_env(list(SCENES["stacked5"].goods))
    cam = SimCamera(env)
    pin = cam.pinhole()
    dets = OpenCVColorDetector(env.grid).detect(cam.capture(), pin)
    plane = {d.color: d.world_xy for d in dets}
    enrich_detections(dets, cam.capture_depth(), pin, env.grid)
    blue = next(d for d in dets if d.color == "blue")
    truth = env.object_state("blue_cube").position
    assert blue.support_z > 0.02 and abs(blue.xyz[2] - truth[2]) < 0.003     # knows it sits on a cube
    e_plane = np.hypot(*(np.array(plane["blue"]) - truth[:2]))
    e_depth = np.hypot(*(np.array(blue.world_xy) - truth[:2]))
    assert e_depth < 0.001 < e_plane                                         # plane projection has parallax
    env.close()


# ------------------------------------------------------------------ grasp candidates
def test_yaw_candidates_follow_symmetry():
    from src.robot.motion_planner import wrap_pi, yaw_candidates
    xy = np.array([0.2, 0.0])
    assert len(yaw_candidates(xy, 0.0, "box")) == 4
    assert len(yaw_candidates(xy, 0.0, "round")) == 8
    cap = yaw_candidates(xy, np.pi / 2, "elongated")                         # capsule axis along y
    assert len(cap) == 2 and all(abs(wrap_pi(c)) < 1e-9 or abs(abs(wrap_pi(c)) - np.pi) < 1e-9 for c in cap)


def test_carried_object_clearance_rejects_path_over_tall_stack():
    from src.robot.controller import PickPlaceController
    from src.robot.motion_planner import PlanningError
    goods = [Good("red_cube", "cube", "red", 0.20, 0.07), Good("stack_base", "cube", "green", 0.165, 0.0),
             Good("tall", "cylinder", "purple", 0.165, 0.0, z=0.0301 + 0.0201)]
    env = make_env(goods)
    ctl = PickPlaceController(env)
    ctl.planner.set_world_state(env.data.qpos)
    with pytest.raises(PlanningError) as ei:
        ctl.planner.plan_pick_and_place(env.object_state("red_cube").position, 0.0,
                                        env.grid.cell_center("C3")[:2], env.arm_qpos(), object_body="red_cube")
    assert "carried object would hit" in str(ei.value) or "collision" in str(ei.value)
    env.close()


# ------------------------------------------------------------------ real picks (offline perception, MuJoCo)
def _pick(scene, k, multistep=False, use_depth=True):
    from src.agent.factory import build_sim_agent
    sc = SCENES[scene]
    env = make_env(list(sc.goods))
    agent = build_sim_agent(env, backend="opencv", log=lambda *_: None, save_artifacts=False, use_depth=use_depth)
    agent.multistep = multistep
    before = {o.name: o.position.copy() for o in env.all_objects()}
    res = agent.run(sc.tasks[k][0])
    target = sc.tasks[k][1]
    p = env.object_state(target).position
    moved = {n: float(np.linalg.norm(env.object_state(n).position - b)) for n, b in before.items() if n != target}
    env.close()
    return res, env.grid.world_to_cell(p[0], p[1]), moved


def test_crowded_middle_cube():
    res, cell, moved = _pick("crowded3", 0)
    assert res.success and cell == config.OUTLET_CELL and max(moved.values()) < 0.01


def test_cylinder_and_sphere_in_crowded5():
    for k in (0, 1):
        res, cell, moved = _pick("crowded5", k)
        assert res.success and cell == config.OUTLET_CELL, (k, res.message)


def test_top_of_stack_needs_depth():
    res, cell, _ = _pick("stacked5", 0)
    assert res.success and cell == config.OUTLET_CELL


def test_blocked_grasp_does_not_move_robot_and_is_not_retried():
    res, cell, moved = _pick("occluded", 0)
    assert not res.success and not res.executed and res.attempts == 1
    assert res.user["kind"] == "rejected" and "움직이지 않았습니다" in res.user["message"]
    assert max(moved.values()) < 0.001


def test_multistep_moves_the_blocker_first():
    res, cell, moved = _pick("occluded", 0, multistep=True)
    assert res.success and cell == config.OUTLET_CELL
    assert [m["object"] for m in res.relocations] == ["pink_capsule"] and res.relocations[0]["success"]
    assert "먼저 옮겼습니다" in res.user["message"]


def test_main_scenes_constant():
    assert MAIN_SCENES == ("baseline", "crowded3", "crowded5", "occluded", "stacked5")


def test_verifier_does_not_fail_gray_toy_on_missing_colour_range():
    """Live run 2026-11-19: the shark reached the outlet (3 mm) but the OpenCV image re-check has no
    'gray' range, so it always 'missed' it and the agent reported failure. Now: skipped, not failed."""
    from src.simulation.goods import Good, make_env
    from src.simulation.grid_mapping import DEFAULT_GRID
    from src.verification.dispense_verifier import SimDispenseVerifier
    from src.vision.camera import SimCamera
    x, y = DEFAULT_GRID.cell_center("C3")[:2]
    env = make_env([Good("gray_shark", "mesh", "gray", float(x), float(y), mesh="shark")])
    try:
        v = SimDispenseVerifier(env, SimCamera(env, "top_cam"))
        v.snapshot()
        r = v.verify("gray_shark", "C3", requested_color="gray")
        assert "camera_sees_object_in_outlet" not in r.checks
        assert r.image_check["agrees"] is None and "skipped" in r.image_check
        assert r.success, r.checks
    finally:
        env.close()
