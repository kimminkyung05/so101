"""Numerical inverse kinematics for the SO-101 arm (MuJoCo Jacobian, damped least squares).

The SO-101 has 5 arm DOF (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll)
plus a gripper. A top-down grasp needs 3 (position) + 2 (tool pointing down) + 1 (yaw about
the vertical) = 6 constraints. Because pan/lift/elbow/wrist_flex all move in a vertical plane
and wrist_roll rotates about the tool axis, a vertical tool pose with arbitrary yaw is still
reachable with 5 joints, so we solve the full 6D pose with a DLS solver.

Frame convention of the `gripperframe` site (verified with forward kinematics):
  * site x-axis : approach direction (points out of the fingertips)
  * site z-axis : jaw closing axis (fixed jaw <-> moving jaw)
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
EE_SITE = "gripperframe"


def top_down_rotation(closing_yaw: float) -> np.ndarray:
    """Rotation matrix for a vertical (pointing down) tool whose jaw-closing axis has `closing_yaw`."""
    x = np.array([0.0, 0.0, -1.0])
    z = np.array([np.cos(closing_yaw), np.sin(closing_yaw), 0.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rotation_error(r_target: np.ndarray, r_current: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) that rotates r_current into r_target."""
    r_err = r_target @ r_current.T
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r_err.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


@dataclass
class IKResult:
    success: bool
    qpos: np.ndarray          # 5 arm joint values
    pos_error: float          # metres
    rot_error: float          # radians
    iterations: int


class SO101IK:
    """IK solver working on a private MjData copy, so the running simulation is never touched."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = model.site(EE_SITE).id
        self.joint_ids = [model.joint(n).id for n in ARM_JOINTS]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dadr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        # limits = intersection of joint range and actuator ctrlrange (they differ in the 6th decimal)
        self.lower = model.jnt_range[self.joint_ids, 0].copy()
        self.upper = model.jnt_range[self.joint_ids, 1].copy()
        for k, name in enumerate(ARM_JOINTS):
            try:
                lo, hi = model.actuator(name).ctrlrange
                self.lower[k], self.upper[k] = max(self.lower[k], lo), min(self.upper[k], hi)
            except KeyError:
                pass

    # ------------------------------------------------------------------ FK
    def forward(self, q_arm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = q_arm
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return (self.data.site_xpos[self.site_id].copy(),
                self.data.site_xmat[self.site_id].reshape(3, 3).copy())

    # ------------------------------------------------------------------ IK
    def solve(self, target_pos, target_rot=None, q_init=None, *, max_iters: int = 300,
              pos_tol: float = 1.5e-3, rot_tol: float = 0.035, rot_weight: float = 0.15,
              damping: float = 1e-3, restarts: int = 6, seed: int = 0) -> IKResult:
        target_pos = np.asarray(target_pos, dtype=float)
        rng = np.random.default_rng(seed)
        seeds = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=float).copy())
        seeds.append(np.array([0.0, -0.5, 0.5, 1.2, 1.57]))
        for _ in range(restarts):
            seeds.append(rng.uniform(self.lower * 0.8, self.upper * 0.8))

        best: IKResult | None = None
        for q0 in seeds:
            res = self._solve_from(target_pos, target_rot, q0, max_iters, pos_tol, rot_tol,
                                   rot_weight, damping)
            if best is None or (res.success and not best.success) or (
                    res.success == best.success and
                    res.pos_error + 0.05 * res.rot_error < best.pos_error + 0.05 * best.rot_error):
                best = res
            if res.success:
                break
        return best

    def _solve_from(self, target_pos, target_rot, q0, max_iters, pos_tol, rot_tol, w, damping):
        q = np.clip(q0, self.lower, self.upper)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        pe = re = np.inf
        for it in range(max_iters):
            pos, rot = self.forward(q)
            e_pos = target_pos - pos
            pe = float(np.linalg.norm(e_pos))
            if target_rot is not None:
                e_rot = rotation_error(target_rot, rot)
                re = float(np.linalg.norm(e_rot))
            else:
                e_rot = np.zeros(3)
                re = 0.0
            if pe < pos_tol and re < rot_tol:
                return IKResult(True, q, pe, re, it)
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
            jp = jacp[:, self.dadr]
            if target_rot is not None:
                J = np.vstack([jp, w * jacr[:, self.dadr]])
                e = np.concatenate([e_pos, w * e_rot])
            else:
                J, e = jp, e_pos
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(J.shape[0]), e)
            step = np.linalg.norm(dq)
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, self.lower, self.upper)
        return IKResult(pe < pos_tol and re < rot_tol, q, pe, re, max_iters)
