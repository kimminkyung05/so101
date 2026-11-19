"""CameraDispenseVerifier (week 4): verification from the camera ONLY - usable on the real robot.

The simulation verifier reads MuJoCo state; a real setup has no ground truth. This verifier
compares two camera observations (before / after execution) with a detector:
  * requested colour is seen inside the outlet cell, near its centre
  * one cube of that colour left its source (count outside the outlet dropped by one)
  * every other colour is seen in the same cells as before (nothing else moved)
Same result schema as SimDispenseVerifier (DispenseVerification). `body` is the tracking key the
agent's body_resolver produced; for real runs that is the colour name.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from src.verification.dispense_verifier import MAX_CENTER_DIST, DispenseVerification
from src.vision.color_detector import OpenCVColorDetector


class CameraDispenseVerifier:
    def __init__(self, camera, grid, detector=None, settle=None):
        self.camera, self.grid = camera, grid
        self.detector = detector or OpenCVColorDetector(grid)
        self.settle = settle                     # optional callable(seconds) to let the scene settle
        self._before: list = []

    def _detect(self):
        return self.detector.detect(self.camera.capture(), self.camera.pinhole())

    def snapshot(self) -> None:
        self._before = self._detect()

    def verify(self, body, target_cell, settle: float = 0.3, requested_color=None) -> DispenseVerification:
        if self.settle:
            self.settle(settle)
        color = requested_color or body
        after = self._detect()
        in_outlet = [d for d in after if d.color == color and d.grid_cell == target_cell]
        best = min(in_outlet, key=lambda d: self.grid.distance_to_cell_center(target_cell, *d.world_xy), default=None)
        dist = self.grid.distance_to_cell_center(target_cell, *best.world_xy) if best else None

        def cells(dets, c, outlet_too=True):
            return Counter(d.grid_cell for d in dets if d.color == c and (outlet_too or d.grid_cell != target_cell))

        src_before = sum(cells(self._before, color, False).values())
        src_after = sum(cells(after, color, False).values())
        others = {c for c in {d.color for d in self._before + after} if c != color}
        moved = {c: {"before": sorted(map(str, cells(self._before, c).elements())),
                     "after": sorted(map(str, cells(after, c).elements()))}
                 for c in others if cells(self._before, c) != cells(after, c)}
        checks = {
            "camera_sees_object_in_outlet": best is not None,
            "near_outlet_center": dist is not None and dist <= MAX_CENTER_DIST,
            "source_vacated": src_after == src_before - 1,
            "other_objects_untouched": not moved,
        }
        final = [round(float(best.world_xy[0]), 4), round(float(best.world_xy[1]), 4), None] if best else None
        return DispenseVerification(all(checks.values()), body, target_cell, best.grid_cell if best else None, final,
                                    None if dist is None else round(dist * 1000, 1), checks,
                                    {c: -1.0 for c in moved},
                                    {"color": color, "cells_seen": [d.grid_cell for d in after if d.color == color],
                                     "agrees": best is not None, "moved_other_colors": moved,
                                     "source": "camera only (no simulator state)"})


__all__ = ["CameraDispenseVerifier", "np"]
