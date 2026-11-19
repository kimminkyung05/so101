"""SimSO101Bus: the SO101Bus protocol on top of MuJoCo (week 4, hardware-in-the-loop stand-in).

RealSO101Controller -> SO101HardwareRobot -> JointMap (rad <-> deg / 0..100) -> SimSO101Bus -> MuJoCo.
It lets the complete real-arm stack (unit conversion, step/speed limiting, safety checks, servo-
feedback grasp detection, stop) run against PHYSICS instead of an ideal fake servo. Time advances
only through `sleep` (pass `bus.sleep` to SO101HardwareRobot). It is still a simulation: it does
not prove anything about the real servos, cabling or calibration.
"""
from __future__ import annotations

import numpy as np

from src.robot.real_so101 import ARM_MOTORS, JointMap


class SimSO101Bus:
    def __init__(self, env, joint_map: JointMap | None = None, *, calibrated: bool = True):
        self.env = env
        self.jm = joint_map or JointMap(verified=True, notes="simulation: identity map is exact")
        self._connected, self._calibrated = True, calibrated
        self.sent: list[dict] = []

    @property
    def is_connected(self):
        return self._connected

    @property
    def is_calibrated(self):
        return self._calibrated

    def connect(self):
        self._connected = True

    def disconnect(self):
        self._connected = False

    def get_observation(self):
        return self.jm.sim_to_real(self.env.arm_qpos(), self.env.gripper_qpos())

    def send_action(self, action):
        q, g = self.jm.real_to_sim(action)
        self.env.set_arm_ctrl(q)
        self.env.set_gripper_ctrl(g)
        self.sent.append(dict(action))
        return dict(action)

    def sleep(self, seconds: float) -> None:
        self.env.step(max(1, int(round(seconds / self.env.model.opt.timestep))))


__all__ = ["SimSO101Bus", "ARM_MOTORS", "np"]
