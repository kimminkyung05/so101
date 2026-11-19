"""Fault injection for recovery tests (simulation only).

GripperStuckOpenRobot: the gripper actuator ignores close commands and stays at GRIPPER_OPEN,
i.e. a servo / cable fault. The arm itself works normally. The grasp check must catch it.
"""
from __future__ import annotations

from src import config
from src.robot.controller import MujocoRobot

FAULTS = {
    "gripper_stuck_open": "gripper servo ignores close commands (stays at GRIPPER_OPEN = 0.7 rad)",
}


class GripperStuckOpenRobot(MujocoRobot):
    def __init__(self, env):
        super().__init__(env)
        self.blocked_close_commands = 0

    def move(self, q_arm, gripper, duration):
        if gripper < config.GRIPPER_OPEN - 1e-6:
            self.blocked_close_commands += 1
            gripper = config.GRIPPER_OPEN
        super().move(q_arm, gripper, duration)


def make_robot(env, fault: str | None):
    if fault is None:
        return None
    if fault == "gripper_stuck_open":
        return GripperStuckOpenRobot(env)
    raise ValueError(f"unknown fault '{fault}' (known: {', '.join(FAULTS)})")
