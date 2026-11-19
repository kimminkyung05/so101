"""Week-2 verification: did the REQUESTED cube reach the outlet, and nothing else move?

SimDispenseVerifier  : measures the MuJoCo state (requested cube in outlet cell, near centre,
                       resting, released, stationary; other cubes not displaced) and re-checks
                       the camera image with OpenCV (a cube of that colour is seen in the outlet).
MockDispenseVerifier : same result schema, reads the MockController world.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.robot.gripper import FIXED_JAW_BODY, MOVING_JAW_BODY
from src.vision.color_detector import HSV_RANGES, OpenCVColorDetector

MAX_CENTER_DIST = 0.02     # m
MAX_OTHER_SHIFT = 0.01     # m - other cubes must stay put


@dataclass
class DispenseVerification:
    success: bool
    object_body: str | None
    target_cell: str
    observed_cell: str | None
    final_position: list[float] | None
    distance_to_center_mm: float | None
    checks: dict = field(default_factory=dict)
    others_displacement_mm: dict = field(default_factory=dict)
    image_check: dict | None = None

    def failure_reason(self) -> str:
        bad = [k for k, v in self.checks.items() if not v]
        return ", ".join(bad)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class SimDispenseVerifier:
    def __init__(self, env, camera=None):
        self.env, self.camera = env, camera
        self._snapshot: dict[str, np.ndarray] = {}

    def snapshot(self) -> None:
        self._snapshot = {o.name: o.position.copy() for o in self.env.all_objects()}

    def verify(self, body: str, target_cell: str, settle: float = 0.3,
               requested_color: str | None = None) -> DispenseVerification:
        env = self.env
        env.step(int(settle / env.model.opt.timestep))
        o = env.object_state(body)
        dist = env.grid.distance_to_cell_center(target_cell, o.position[0], o.position[1])
        others = {n: round(float(np.linalg.norm(env.object_state(n).position - p)) * 1000, 1)
                  for n, p in self._snapshot.items() if n != body}
        checks = {
            # the cube that was carried must be the colour the user asked for (wrong-object check)
            "delivered_requested_color": requested_color is None or o.color == requested_color,
            "requested_object_in_outlet": bool(o.grid_cell == target_cell),
            "near_outlet_center": bool(dist <= MAX_CENTER_DIST),
            "resting_on_table": bool(abs(o.position[2] - env.object_half_height(body)) < 0.004),
            "released_from_gripper": not ({FIXED_JAW_BODY, MOVING_JAW_BODY} & env.contact_bodies(body)),
            "stationary": bool(o.speed < 0.01),
            "other_objects_untouched": all(v <= MAX_OTHER_SHIFT * 1000 for v in others.values()),
        }
        image = None
        if self.camera is not None and o.color not in HSV_RANGES:
            # e.g. the gray toy: OpenCV has no HSV range for it, so the image cannot confirm OR deny.
            # Record that instead of counting a guaranteed miss as a delivery failure (week-3 live run:
            # the shark was in the outlet at 3 mm but the agent reported failure).
            image = {"color": o.color, "cells_seen": [], "agrees": None,
                     "skipped": f"no OpenCV colour range for '{o.color}' - state checks only"}
        elif self.camera is not None:
            dets = OpenCVColorDetector(env.grid).detect(self.camera.capture(), self.camera.pinhole())
            seen = [d.grid_cell for d in dets if d.color == o.color]
            image = {"color": o.color, "cells_seen": seen, "agrees": target_cell in seen}
            checks["camera_sees_object_in_outlet"] = image["agrees"]
        return DispenseVerification(all(checks.values()), body, target_cell, o.grid_cell,
                                    [round(float(v), 4) for v in o.position], round(dist * 1000, 1),
                                    checks, others, image)


class MockDispenseVerifier:
    def __init__(self, controller):
        self.ctl = controller
        self._snapshot = {}

    def snapshot(self):
        self._snapshot = {k: list(v) for k, v in self.ctl.world.items()}

    def verify(self, body, target_cell, settle=0.0, requested_color=None):
        p = self.ctl.world.get(body)
        cell = self.ctl.grid.world_to_cell(*p[:2]) if p else None
        dist = self.ctl.grid.distance_to_cell_center(target_cell, *p[:2]) if p else None
        moved = {k: round(float(np.hypot(v[0] - self._snapshot[k][0], v[1] - self._snapshot[k][1])) * 1000, 1)
                 for k, v in self.ctl.world.items() if k != body and k in self._snapshot}
        checks = {"delivered_requested_color": requested_color is None or (body or "").startswith(requested_color),
                  "requested_object_in_outlet": cell == target_cell,
                  "other_objects_untouched": all(v <= MAX_OTHER_SHIFT * 1000 for v in moved.values())}
        return DispenseVerification(all(checks.values()), body, target_cell, cell, p,
                                    None if dist is None else round(dist * 1000, 1), checks, moved)
