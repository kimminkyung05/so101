"""Coordinate frames and units shared by every controller (week 4).

Frames (all right-handed, positions in METRES, angles in RADIANS)
------------------------------------------------------------------
robot_base : origin at the centre of the SO-101 base mount on the table top, +x = straight ahead of
             the robot, +y = robot's left, +z = up. The table top is z = 0. THIS is the frame of
             every position in a TaskRequest / TaskResponse.
world      : simulation world frame. In scene.xml the robot base sits at the world origin with the
             same axes, so T_world_base = identity in MuJoCo. On the real setup "world" is not used;
             if a fixture frame is ever introduced it must be related through `T_world_base`.
camera     : OpenCV convention: +x right in the image, +y down, +z along the optical axis
             (out of the lens). Extrinsics are stored as T_base_camera (camera pose in robot_base).
             MuJoCo cameras use a different axis convention (look along -z, +y up); see
             `mujoco_cam_to_opencv`.
grid       : 3x3 cells A1..C3 on the table, defined in robot_base by `GridMap` (centre (0.20, 0) m,
             7 cm cells). Cell names are a convenience; coordinates are authoritative.

Joint / gripper units
---------------------
Controller API (all controllers): arm joints in rad, in the MuJoCo/URDF joint convention of
`models/robotstudio_so101/so101.xml`; gripper opening in rad of the `gripper` joint
(-0.17 = squeezed shut, 0.7 = GRIPPER_OPEN, 1.75 = fully open).
LeRobot SO-101 follower (hardware): `<motor>.pos` in DEGREES for arm joints (use_degrees=True, 0 deg
= middle of the calibrated range) and 0..100 for the gripper. Conversion lives in
`src/robot/real_so101.py::JointMap`; it is NOT identity and must be measured on the real arm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UNITS = {"position": "m", "rotation": "rad", "arm_joint": "rad", "gripper": "rad (gripper joint angle)",
         "time": "s"}
FRAMES = ("robot_base", "world", "camera")
REQUEST_FRAME = "robot_base"

# MuJoCo camera axes (x right, y up, z backwards) -> OpenCV camera axes (x right, y down, z forward)
_MJ_TO_CV = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class Transform:
    """Rigid transform T_a_b: maps points expressed in frame b into frame a (p_a = R p_b + t)."""
    rotation: np.ndarray
    translation: np.ndarray

    @staticmethod
    def identity() -> "Transform":
        return Transform(np.eye(3), np.zeros(3))

    @staticmethod
    def from_matrix(m) -> "Transform":
        m = np.asarray(m, float)
        return Transform(m[:3, :3].copy(), m[:3, 3].copy())

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = self.rotation, self.translation
        return m

    def apply(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        return p @ self.rotation.T + self.translation

    def inverse(self) -> "Transform":
        rt = self.rotation.T
        return Transform(rt, -rt @ self.translation)

    def __matmul__(self, other: "Transform") -> "Transform":
        return Transform(self.rotation @ other.rotation, self.rotation @ other.translation + self.translation)

    def validate(self) -> None:
        r = self.rotation
        if r.shape != (3, 3) or np.asarray(self.translation).shape != (3,):
            raise ValueError("transform must be 3x3 rotation + 3 translation")
        if not np.allclose(r @ r.T, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-4):
            raise ValueError("rotation is not orthonormal / right-handed")


# MuJoCo scene: robot base at world origin with identical axes.
T_WORLD_BASE_SIM = Transform.identity()


def world_to_base(p_world, t_world_base: Transform = T_WORLD_BASE_SIM) -> np.ndarray:
    return t_world_base.inverse().apply(p_world)


def base_to_world(p_base, t_world_base: Transform = T_WORLD_BASE_SIM) -> np.ndarray:
    return t_world_base.apply(p_base)


def mujoco_cam_to_opencv(r_world_cam_mj: np.ndarray) -> np.ndarray:
    """Rotation of a MuJoCo camera (world-from-camera, MuJoCo axes) -> OpenCV camera axes."""
    return np.asarray(r_world_cam_mj, float) @ _MJ_TO_CV


def opencv_cam_to_mujoco(r_base_cam_cv: np.ndarray) -> np.ndarray:
    return np.asarray(r_base_cam_cv, float) @ _MJ_TO_CV


def camera_ray_to_plane(u: float, v: float, K: np.ndarray, t_base_camera: Transform,
                        plane_z: float = 0.0) -> np.ndarray:
    """Undistorted pixel (u, v) -> point on the horizontal plane z = plane_z in robot_base (OpenCV camera)."""
    d_cam = np.linalg.solve(np.asarray(K, float), np.array([u, v, 1.0]))
    d = t_base_camera.rotation @ d_cam
    o = t_base_camera.translation
    if abs(d[2]) < 1e-9:
        raise ValueError("ray parallel to the table")
    s = (plane_z - o[2]) / d[2]
    if s <= 0:
        raise ValueError("table plane is behind the camera")
    return o + s * d


def base_point_to_pixel(p_base, K: np.ndarray, t_base_camera: Transform) -> np.ndarray:
    pc = t_base_camera.inverse().apply(p_base)
    if pc[2] <= 0:
        raise ValueError("point is behind the camera")
    uvw = np.asarray(K, float) @ pc
    return uvw[:2] / uvw[2]
