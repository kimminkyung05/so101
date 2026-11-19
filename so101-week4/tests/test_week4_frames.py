"""Week 4: coordinate frames, camera calibration path and joint-unit conversion."""
import json

import numpy as np
import pytest

from src.robot.frames import (T_WORLD_BASE_SIM, Transform, base_point_to_pixel, base_to_world, camera_ray_to_plane,
                              mujoco_cam_to_opencv, world_to_base)
from src.robot.real_so101 import ARM_MOTORS, HardwareFault, JointMap
from src.simulation.grid_mapping import ALL_CELLS
from src.simulation.grid_mapping import DEFAULT_GRID as G
from src.simulation.layouts import apply_layout
from src.vision.camera import PinholeCamera, SimCamera
from src.vision.real_camera import CameraCalibration, RealCamera
from src.vision.request_perception import OfflinePerceiver


def _rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))


# ------------------------------------------------------------------ rigid transforms
def test_transform_inverse_and_compose():
    a = Transform(_rot(0.3, -0.2, 1.1), np.array([0.1, -0.4, 0.7]))
    b = Transform(_rot(-1.0, 0.5, 0.2), np.array([0.0, 0.2, -0.1]))
    p = np.array([[0.2, 0.1, 0.0], [-0.3, 0.05, 0.4]])
    np.testing.assert_allclose(a.inverse().apply(a.apply(p)), p, atol=1e-12)
    np.testing.assert_allclose((a @ b).apply(p), a.apply(b.apply(p)), atol=1e-12)
    np.testing.assert_allclose(Transform.from_matrix(a.matrix()).apply(p), a.apply(p), atol=1e-12)


def test_transform_validate_rejects_bad_rotation():
    with pytest.raises(ValueError):
        Transform(np.diag([1.0, 1.0, -1.0]), np.zeros(3)).validate()      # reflection
    with pytest.raises(ValueError):
        Transform(np.eye(3) * 1.1, np.zeros(3)).validate()                # not orthonormal


def test_sim_world_equals_robot_base():
    """scene.xml: base at the world origin, same axes -> TaskRequest coordinates = MuJoCo world."""
    np.testing.assert_allclose(T_WORLD_BASE_SIM.matrix(), np.eye(4))
    p = np.array([0.27, -0.07, 0.015])
    np.testing.assert_allclose(world_to_base(p), p)
    np.testing.assert_allclose(base_to_world(p), p)


def test_robot_base_matches_mujoco_base_body(env):
    """The SO-101 base body is at the world origin with identity orientation (checks the frame claim)."""
    m, d = env.model, env.data
    bid = m.body("base").id
    np.testing.assert_allclose(d.xpos[bid][:2], [0, 0], atol=1e-9)
    np.testing.assert_allclose(d.xmat[bid].reshape(3, 3)[:2, 0], [1, 0], atol=1e-6)     # base +x = world +x


@pytest.mark.parametrize("cell", ALL_CELLS)
def test_grid_cells_in_robot_base(cell):
    c = G.cell_center(cell)
    assert G.world_to_cell(c[0], c[1]) == cell
    assert 0.12 <= c[0] <= 0.28 and abs(c[1]) <= 0.071          # all cells in front of the robot


# ------------------------------------------------------------------ camera: MuJoCo <-> OpenCV calibration
def test_mujoco_and_opencv_camera_models_agree(env):
    sim = SimCamera(env, "top_cam").pinhole()
    calib = CameraCalibration.from_pinhole(sim)
    cv_model = calib.pinhole()
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = np.array([rng.uniform(0.1, 0.3), rng.uniform(-0.1, 0.1), rng.choice([0.0, 0.03])])
        uv_sim = sim.world_to_pixel(p)
        np.testing.assert_allclose(cv_model.world_to_pixel(p), uv_sim, atol=1e-6)
        np.testing.assert_allclose(base_point_to_pixel(p, calib.K, calib.t_base_camera), uv_sim, atol=1e-6)
        back = camera_ray_to_plane(*uv_sim, calib.K, calib.t_base_camera, plane_z=p[2])
        np.testing.assert_allclose(back, p, atol=1e-6)
        np.testing.assert_allclose(sim.pixel_to_table(*uv_sim, plane_z=p[2]), p, atol=1e-6)


def test_principal_point_offset_round_trip():
    # MuJoCo camera with identity rotation looks straight down (along -z); in OpenCV axes z points down
    assert np.allclose(mujoco_cam_to_opencv(np.eye(3)), np.diag([1.0, -1.0, -1.0]))
    cam = PinholeCamera(640, 480, 500.0, np.array([0.2, 0.0, 0.6]), np.eye(3), cx=330.5, cy=228.0)
    for p in ([0.2, 0.0, 0.0], [0.27, -0.07, 0.03], [0.13, 0.07, 0.0]):
        uv = cam.world_to_pixel(p)
        np.testing.assert_allclose(cam.pixel_to_table(*uv, plane_z=p[2]), p, atol=1e-9)
    np.testing.assert_allclose(cam.world_to_pixel([0.2, 0.0, 0.0]), [330.5, 228.0], atol=1e-9)


def test_calibration_json_round_trip_and_validation(tmp_path, env):
    calib = CameraCalibration.from_pinhole(SimCamera(env, "top_cam").pinhole())
    path = tmp_path / "cam.json"
    calib.save(path)
    loaded = CameraCalibration.load(path)
    np.testing.assert_allclose(loaded.K, calib.K)
    np.testing.assert_allclose(loaded.t_base_camera.matrix(), calib.t_base_camera.matrix(), atol=1e-12)
    d = json.loads(path.read_text())
    d["K"][1][1] *= 1.1                                                    # fx != fy
    with pytest.raises(ValueError):
        CameraCalibration.from_dict(d)
    d = json.loads(path.read_text())
    d["T_base_camera"][2][3] = -0.2                                        # camera under the table
    with pytest.raises(ValueError):
        CameraCalibration.from_dict(d)


class _Frames:
    def __init__(self, img):
        self.img = img

    def read(self):
        return self.img


def test_real_camera_checks_frame_shape_and_undistorts(env):
    calib = CameraCalibration.from_pinhole(SimCamera(env, "top_cam").pinhole())
    img = SimCamera(env, "top_cam").capture()
    assert RealCamera(_Frames(img), calib).capture().shape == img.shape
    with pytest.raises(ValueError):
        RealCamera(_Frames(img[:240]), calib).capture()
    calib.dist = np.array([0.05, 0, 0, 0, 0])
    out = RealCamera(_Frames(img), calib).capture()
    assert out.shape == img.shape and not np.array_equal(out, img)       # remap applied


def test_detection_to_robot_coordinates_error(env):
    """Image -> table projection through the REAL-camera path (calibration JSON model) in MuJoCo:
    every detected cube within 5 mm of its true position (ground truth used only to score)."""
    apply_layout(env, "A")
    sim_cam = SimCamera(env, "top_cam")
    real_cam = RealCamera(_Frames(sim_cam.capture()), CameraCalibration.from_pinhole(sim_cam.pinhole()))
    perc = OfflinePerceiver(env.grid).perceive(real_cam.capture(), real_cam.pinhole(), "파란 굿즈 뽑아줘")
    truth = {o.color: o.position[:2] for o in env.all_objects() if o.grid_cell}
    assert {d.color for d in perc.detections} == set(truth)
    for d in perc.detections:
        err = float(np.hypot(*(np.array(d.world_xy) - truth[d.color])))
        assert err < 0.005, f"{d.color}: {err*1000:.1f} mm"
        assert d.grid_cell == G.world_to_cell(*truth[d.color])


# ------------------------------------------------------------------ joint units (sim rad <-> LeRobot deg / %)
def test_joint_map_round_trip_with_signs_and_offsets():
    jm = JointMap({m: s for m, s in zip(ARM_MOTORS, (1, -1, 1, -1, 1))},
                  {m: o for m, o in zip(ARM_MOTORS, (2.5, -90.0, 90.0, 0.0, -3.0))})
    q = np.array([0.3, -0.2, -1.4, 0.5, 1.57])
    act = jm.sim_to_real(q, 0.7)
    assert set(act) == {f"{m}.pos" for m in ARM_MOTORS} | {"gripper.pos"}
    assert act["shoulder_lift.pos"] == pytest.approx(-np.degrees(-0.2) - 90.0)
    q2, g2 = jm.real_to_sim(act)
    np.testing.assert_allclose(q2, q, atol=1e-12)
    assert g2 == pytest.approx(0.7)


def test_gripper_units():
    jm = JointMap()
    lo, hi = jm.gripper_sim_range
    assert jm.sim_to_real(np.zeros(5), lo)["gripper.pos"] == pytest.approx(0.0)
    assert jm.sim_to_real(np.zeros(5), hi)["gripper.pos"] == pytest.approx(100.0)
    assert jm.sim_to_real(np.zeros(5), 5.0)["gripper.pos"] == 100.0          # clipped to the LeRobot range


def test_joint_map_rejects_bad_files():
    with pytest.raises(HardwareFault):
        JointMap().real_to_sim({"shoulder_pan.pos": 0.0})
    d = JointMap().to_dict()
    d["sign"]["elbow_flex"] = 0.5
    with pytest.raises(ValueError):
        JointMap.from_dict(d)


def test_shipped_joint_map_is_not_marked_verified():
    """Hardware execution is refused with the shipped map until it has been measured on the arm."""
    assert JointMap.load().verified is False
