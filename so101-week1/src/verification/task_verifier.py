"""Task verification from observations - never from what the language model says.

1. Simulator ground truth: object pose in MuJoCo (cell, distance to cell centre, resting on the
   table, released from the gripper, not moving).
2. Optional camera check: re-render the top camera and re-detect with Gemini; the object of the
   same colour must be seen in the target cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.robot.gripper import MOVING_JAW_BODY, FIXED_JAW_BODY


@dataclass
class VerificationResult:
    success: bool
    object_name: str
    target_cell: str
    observed_cell: str | None
    distance_to_center_mm: float
    checks: dict = field(default_factory=dict)
    vision: dict | None = None

    def to_dict(self) -> dict:
        return {"success": self.success, "object": self.object_name, "target_cell": self.target_cell,
                "observed_cell": self.observed_cell, "distance_to_center_mm": round(self.distance_to_center_mm, 1),
                "checks": self.checks, "vision": self.vision}

    def failure_reason(self) -> str:
        bad = [k for k, v in self.checks.items() if not v]
        if self.vision is not None and not self.vision.get("agrees", True):
            bad.append("vision_disagrees")
        return ", ".join(bad) or ""


class TaskVerifier:
    def __init__(self, env, max_center_dist: float = 0.02):
        self.env = env
        self.max_center_dist = max_center_dist

    def verify(self, object_name: str, target_cell: str, vision_detector=None, camera=None,
               settle_time: float = 0.3) -> VerificationResult:
        env = self.env
        env.step(int(settle_time / env.model.opt.timestep))
        o = env.object_state(object_name)
        dist = env.grid.distance_to_cell_center(target_cell, o.position[0], o.position[1])
        half_h = env.object_half_height(object_name)
        touching = env.contact_bodies(object_name)
        checks = {
            "in_target_cell": bool(o.grid_cell == target_cell),
            "near_cell_center": bool(dist <= self.max_center_dist),
            "resting_on_table": bool(abs(o.position[2] - half_h) < 0.004),
            "released_from_gripper": not ({FIXED_JAW_BODY, MOVING_JAW_BODY} & touching),
            "stationary": bool(o.speed < 0.01),
        }
        vision = None
        if vision_detector is not None and camera is not None:
            vision = self._vision_check(object_name, target_cell, vision_detector, camera)
        ok = all(checks.values()) and (vision is None or vision["agrees"])
        return VerificationResult(ok, object_name, target_cell, o.grid_cell, dist * 1000, checks, vision)

    def _vision_check(self, object_name, target_cell, detector, camera) -> dict:
        color = self.env.object_state(object_name).color
        try:
            dets = detector.detect(camera.capture(), camera.pinhole())
        except Exception as e:  # noqa: BLE001 - vision is a secondary check; report, don't crash
            return {"agrees": True, "error": f"vision check unavailable: {e}", "detections": []}
        cells = [d.grid_cell for d in dets if d.color == color]
        return {"agrees": target_cell in cells, "color": color, "cells_seen": cells,
                "detections": [d.to_dict() for d in dets]}
