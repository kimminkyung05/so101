"""Gripper grasp sensing (simulation): a grasp counts only if BOTH jaws physically touch the object."""
from __future__ import annotations

from dataclasses import dataclass

FIXED_JAW_BODY = "gripper"                 # fixed jaw is part of the `gripper` link
MOVING_JAW_BODY = "moving_jaw_so101_v1"


@dataclass
class GraspState:
    fixed_jaw_contact: bool
    moving_jaw_contact: bool
    gripper_qpos: float

    @property
    def is_grasping(self) -> bool:
        return self.fixed_jaw_contact and self.moving_jaw_contact

    def to_dict(self) -> dict:
        return {"fixed_jaw_contact": self.fixed_jaw_contact, "moving_jaw_contact": self.moving_jaw_contact,
                "gripper_qpos": round(self.gripper_qpos, 3), "is_grasping": self.is_grasping}


def grasp_state(env, object_name: str) -> GraspState:
    bodies = env.contact_bodies(object_name)
    return GraspState(FIXED_JAW_BODY in bodies, MOVING_JAW_BODY in bodies, env.gripper_qpos())
